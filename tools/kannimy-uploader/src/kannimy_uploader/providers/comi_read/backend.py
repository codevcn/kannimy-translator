"""Low-level backend for `comiread-cli` (>= 0.4.2): env allowlist, URL policy, strict JSON, CBZ verifier."""

from __future__ import annotations

from decimal import Decimal
import hashlib
import os
from pathlib import Path
import re
import stat
from typing import Any, Mapping
import unicodedata
from urllib.parse import urlsplit, urlunsplit
import xml.etree.ElementTree as ET
import zipfile

from kannimy_uploader.backends.subprocess_runner import (
    SubprocessOutcome,
    build_sanitized_env,
    parse_strict_json_object,
    redact_secrets,
    redact_value,
    resolve_executable,
    run_isolated_subprocess,
)
from kannimy_uploader.contracts import ValidatedChapter
from kannimy_uploader.errors import (
    ArchiveValidationError,
    AuthRequiredError,
    BackendParseError,
    BinaryIncompatibleError,
    InsufficientStorageError,
    InvalidArgumentError,
    RemoteConflictError,
    RemoteRejectedError,
    ServiceUnavailableError,
    SubprocessTimeoutError,
    UncertainStateError,
    UpdateAvailableError,
)
from kannimy_uploader.integrity import compute_sha256, natural_sort_key, parse_chapter_number
from kannimy_uploader.paths import is_symlink_or_reparse_point, validate_safe_single_segment

PROVIDER_ID = "comi_read"
BINARY_NAME = "comiread-cli"
ENV_BIN_VAR = "KANNIMY_COMIREAD_BIN"
ENV_INGEST_KEY_VAR = "COMI_INGEST_KEY"
ENV_KEY_SERVER_VAR = "KANNIMY_COMIREAD_KEY_SERVER"
MIN_VERSION = (0, 4, 2)

MAX_ARCHIVE_ENTRIES = 10_000
MAX_ARCHIVE_TOTAL_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
MAX_ARCHIVE_SINGLE_ENTRY_BYTES = 128 * 1024 * 1024  # 128 MiB
MAX_COMIC_INFO_XML_BYTES = 2 * 1024 * 1024  # 2 MiB
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif", ".bmp", ".tif", ".tiff"})

_VERSION_RE = re.compile(r"comiread-cli\s+(\d+)\.(\d+)\.(\d+)")
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def parse_version_tuple(raw: str) -> tuple[int, int, int] | None:
    m = _VERSION_RE.search(raw or "")
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def validate_server_url(raw_url: str) -> str:
    """Enforce HTTPS outside loopback, reject userinfo/query/fragment, preserve case-sensitive path."""
    clean = (raw_url or "").strip()
    if not clean or clean.startswith("-"):
        raise InvalidArgumentError(f"Invalid server URL: {raw_url!r}", provider=PROVIDER_ID)
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in clean) or "\\" in clean:
        raise InvalidArgumentError(f"Server URL contains unsafe characters: {raw_url!r}", provider=PROVIDER_ID)
    try:
        parsed = urlsplit(clean)
        port = parsed.port
    except ValueError as exc:
        raise InvalidArgumentError(f"Malformed server URL: {raw_url!r}", provider=PROVIDER_ID) from exc

    scheme = parsed.scheme.lower()
    if scheme not in ("https", "http"):
        raise InvalidArgumentError(
            f"Unsupported server URL scheme '{scheme}': must be https:// (or http:// on loopback).",
            provider=PROVIDER_ID,
        )
    if parsed.username is not None or parsed.password is not None:
        raise InvalidArgumentError("Server URL must not contain embedded credentials.", provider=PROVIDER_ID)
    if parsed.query or parsed.fragment:
        raise InvalidArgumentError("Server URL must not contain query parameters or fragments.", provider=PROVIDER_ID)
    host = (parsed.hostname or "").lower()
    if not host:
        raise InvalidArgumentError(f"Server URL missing hostname: {raw_url!r}", provider=PROVIDER_ID)
    if scheme == "http" and host not in _LOOPBACK_HOSTS:
        raise InvalidArgumentError(
            f"HTTPS is required for non-localhost Comi Read server URLs (got '{scheme}://{host}').",
            provider=PROVIDER_ID,
        )
    default_port = 443 if scheme == "https" else 80
    host_fmt = f"[{host}]" if ":" in host else host
    netloc = f"{host_fmt}:{port}" if (port is not None and port != default_port) else host_fmt
    canon_path = parsed.path.rstrip("/")
    return urlunsplit((scheme, netloc, canon_path, "", ""))


class ComiReadBackend:
    """Encapsulates subprocess execution and strict JSON/exit-code mapping for `comiread-cli`."""

    def __init__(self, *, base_env: Mapping[str, str] | None = None) -> None:
        self._base_env = base_env

    def _current_env_source(self) -> Mapping[str, str]:
        return os.environ if self._base_env is None else self._base_env

    def active_secrets(self) -> tuple[str, ...]:
        val = self._current_env_source().get(ENV_INGEST_KEY_VAR, "")
        return (val,) if val else ()

    def resolve_binary(self) -> Path:
        return resolve_executable(
            BINARY_NAME,
            env_override_var=ENV_BIN_VAR,
            base_env=self._base_env,
            provider_id=PROVIDER_ID,
        )

    def _allow_ingest_key_for_server(self, *, profile: str, server: str) -> bool:
        """Bind shell COMI_INGEST_KEY strictly to the configured profile server or explicit ENV_KEY_SERVER_VAR."""
        env_src = self._current_env_source()
        if not env_src.get(ENV_INGEST_KEY_VAR):
            return False
        canon_target = validate_server_url(server)
        explicit_bound = env_src.get(ENV_KEY_SERVER_VAR, "").strip()
        if explicit_bound:
            canon_bound = validate_server_url(explicit_bound)
            if canon_target != canon_bound:
                raise AuthRequiredError(
                    f"Refusing to send {ENV_INGEST_KEY_VAR} to unbound server '{canon_target}' "
                    f"(bound via {ENV_KEY_SERVER_VAR} to '{canon_bound}').",
                    provider=PROVIDER_ID,
                    reason_code="ingest_key_destination_unbound",
                )
            return True
        # Otherwise bind strictly to the saved profile's canonical serverUrl!
        try:
            cfg = self.config_show(profile=profile)
        except Exception as exc:
            raise AuthRequiredError(
                f"Cannot verify {ENV_INGEST_KEY_VAR} destination binding for profile '{profile}'. "
                f"Set {ENV_KEY_SERVER_VAR}='{canon_target}' or configure profile server first.",
                provider=PROVIDER_ID,
                reason_code="ingest_key_destination_unbound",
            ) from exc
        cfg_srv = cfg.get("serverUrl")
        if not isinstance(cfg_srv, str) or not cfg_srv.strip():
            raise AuthRequiredError(
                f"Profile '{profile}' has no saved serverUrl to bind {ENV_INGEST_KEY_VAR}. "
                f"Set {ENV_KEY_SERVER_VAR}='{canon_target}' explicitly or use Credential Manager auth login.",
                provider=PROVIDER_ID,
                reason_code="ingest_key_destination_unbound",
            )
        canon_cfg = validate_server_url(cfg_srv)
        if canon_target != canon_cfg:
            raise AuthRequiredError(
                f"Refusing to send {ENV_INGEST_KEY_VAR} to '{canon_target}' (profile '{profile}' is bound to '{canon_cfg}').",
                provider=PROVIDER_ID,
                reason_code="ingest_key_destination_unbound",
            )
        return True

    def _run(
        self,
        args: list[str],
        *,
        timeout_s: float,
        allow_ingest_key: bool,
    ) -> SubprocessOutcome:
        exe = self.resolve_binary()
        allowed_extra = (ENV_INGEST_KEY_VAR,) if allow_ingest_key else ()
        env = build_sanitized_env(base_env=self._base_env, allowed_extra_keys=allowed_extra)
        return run_isolated_subprocess(
            exe,
            args,
            env=env,
            timeout_s=timeout_s,
            provider_id=PROVIDER_ID,
            secrets_to_redact=self.active_secrets(),
        )

    def _check_stdout_integrity(self, out: SubprocessOutcome, *, is_mutation: bool) -> None:
        problems: list[str] = []
        if out.stdout_truncated:
            problems.append("stdout truncated")
        if out.stdout_decode_error:
            problems.append("stdout UTF-8 decode error")
        if out.reader_incomplete:
            problems.append("output reader did not finish")
        if problems:
            msg = f"Unreliable CLI output ({', '.join(problems)})."
            if is_mutation:
                raise UncertainStateError(msg, provider=PROVIDER_ID)
            raise BackendParseError(msg, provider=PROVIDER_ID)

    def get_version(self, *, timeout_s: float = 15.0) -> tuple[str, tuple[int, int, int] | None]:
        out = self._run(["--version"], timeout_s=timeout_s, allow_ingest_key=False)
        self._check_stdout_integrity(out, is_mutation=False)
        text = (out.stdout or out.stderr).strip()
        if out.returncode != 0:
            safe = redact_secrets(f"comiread-cli --version failed (exit {out.returncode}): {text}", extra_secrets=self.active_secrets())[:500]
            raise BackendParseError(safe, provider=PROVIDER_ID)
        ver_tuple = parse_version_tuple(text)
        return text.splitlines()[0].strip() if text else "", ver_tuple

    def ensure_compatible(self, *, timeout_s: float = 15.0) -> tuple[Path, str]:
        exe = self.resolve_binary()
        raw_ver, ver_tuple = self.get_version(timeout_s=timeout_s)
        if ver_tuple is None or ver_tuple < MIN_VERSION:
            min_str = ".".join(str(x) for x in MIN_VERSION)
            raise BinaryIncompatibleError(
                f"comiread-cli >= {min_str} is required for --chapter-dir and decimal chapter fixes (detected: {raw_ver!r}).",
                provider=PROVIDER_ID,
            )
        return exe, raw_ver

    def _safe_error_text(self, payload: dict[str, Any] | None, outcome: SubprocessOutcome) -> str:
        msg = ""
        if payload and isinstance(payload.get("error"), str):
            msg = payload["error"]
        elif outcome.stderr.strip():
            msg = outcome.stderr.strip().splitlines()[-1]
        elif outcome.stdout.strip():
            msg = outcome.stdout.strip()
        # Redact BEFORE truncating so secrets straddling the cut boundary never leak partial text!
        return redact_secrets(msg, extra_secrets=self.active_secrets())[:500]

    def _parse_json_or_none(self, raw: str) -> dict[str, Any] | None:
        if not (raw or "").strip():
            return None
        return parse_strict_json_object(raw, provider_id=PROVIDER_ID, label="comiread-cli stdout")

    def _sanitize_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        return redact_value(payload, extra_secrets=self.active_secrets())

    def config_show(self, *, profile: str, timeout_s: float = 30.0) -> dict[str, Any]:
        args = ["config", "show", "--profile", validate_safe_single_segment(profile, label="profile"), "--json"]
        out = self._run(args, timeout_s=timeout_s, allow_ingest_key=False)
        self._check_stdout_integrity(out, is_mutation=False)
        payload = parse_strict_json_object(out.stdout, provider_id=PROVIDER_ID, label="comiread-cli config show")
        payload = self._sanitize_payload(payload)
        if out.returncode != 0 or payload.get("ok") is not True:
            raise BackendParseError(
                self._safe_error_text(payload, out) or "comiread-cli config show failed.",
                provider=PROVIDER_ID,
            )
        return payload

    def auth_status(self, *, profile: str, server: str, timeout_s: float = 60.0) -> tuple[int, dict[str, Any]]:
        valid_server = validate_server_url(server)
        allow_key = self._allow_ingest_key_for_server(profile=profile, server=valid_server)
        args = [
            "auth", "status",
            "--profile", validate_safe_single_segment(profile, label="profile"),
            "--server", valid_server,
            "--json",
        ]
        out = self._run(args, timeout_s=timeout_s, allow_ingest_key=allow_key)
        self._check_stdout_integrity(out, is_mutation=False)
        payload = self._sanitize_payload(self._parse_json_or_none(out.stdout) or {})
        if out.returncode in (0, 3):
            return out.returncode, payload
        if out.returncode == 10:
            raise UpdateAvailableError("comiread-cli reported update available.", provider=PROVIDER_ID)
        raise BackendParseError(
            self._safe_error_text(payload, out) or f"auth status failed (exit {out.returncode}).",
            provider=PROVIDER_ID,
        )

    def libraries(self, *, profile: str, server: str, timeout_s: float = 60.0) -> dict[str, Any]:
        valid_server = validate_server_url(server)
        allow_key = self._allow_ingest_key_for_server(profile=profile, server=valid_server)
        args = [
            "libraries",
            "--profile", validate_safe_single_segment(profile, label="profile"),
            "--server", valid_server,
            "--json",
        ]
        out = self._run(args, timeout_s=timeout_s, allow_ingest_key=allow_key)
        self._check_stdout_integrity(out, is_mutation=False)
        raw_payload = self._parse_json_or_none(out.stdout)
        payload = self._sanitize_payload(raw_payload) if raw_payload is not None else None
        if out.returncode == 3:
            raise AuthRequiredError(self._safe_error_text(payload, out) or "Authentication required.", provider=PROVIDER_ID)
        if out.returncode == 10:
            raise UpdateAvailableError("comiread-cli reported update available.", provider=PROVIDER_ID)
        if out.returncode != 0 or not payload or payload.get("ok") is not True:
            raise BackendParseError(
                self._safe_error_text(payload, out) or f"libraries failed (exit {out.returncode}).",
                provider=PROVIDER_ID,
            )
        return payload

    def pack_chapter(
        self,
        *,
        series_dir: Path,
        chapter_id: str,
        output_ns: str,
        out_dir: Path,
        timeout_s: float = 300.0,
    ) -> dict[str, Any]:
        args = [
            "pack",
            "--mode", "kannimy",
            "--input", str(series_dir),
            "--chapter-dir", chapter_id,
            "--variant", output_ns,
            "--out", str(out_dir),
            "--json",
        ]
        # Offline command: NEVER pass COMI_INGEST_KEY.
        out = self._run(args, timeout_s=timeout_s, allow_ingest_key=False)
        self._check_stdout_integrity(out, is_mutation=False)
        payload = parse_strict_json_object(out.stdout, provider_id=PROVIDER_ID, label="comiread-cli pack")
        if out.returncode == 2:
            raise InvalidArgumentError(
                self._safe_error_text(payload, out) or "comiread-cli pack rejected arguments.",
                provider=PROVIDER_ID,
            )
        if out.returncode != 0 or payload.get("ok") is not True:
            raise BackendParseError(
                self._safe_error_text(payload, out) or f"comiread-cli pack failed (exit {out.returncode}).",
                provider=PROVIDER_ID,
            )
        return payload

    def _is_tainted_session_id(self, value: str) -> bool:
        secrets = self.active_secrets()
        if any(s in value for s in secrets if s):
            return True
        return redact_secrets(value, extra_secrets=secrets) != value

    def _validate_session_id(self, upload_id: Any) -> str:
        """Validate session ID format and reject any secret taint before argv construction or persistence."""
        if (
            not isinstance(upload_id, str)
            or not upload_id.strip()
            or upload_id != upload_id.strip()
            or upload_id.startswith("-")
            or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in upload_id)
        ):
            raise UncertainStateError(
                "Resume session ID is missing or malformed; refusing to dispatch.",
                provider=PROVIDER_ID,
                reason_code="invalid_session_id",
            )
        if self._is_tainted_session_id(upload_id):
            raise UncertainStateError(
                "Resume session ID contains sensitive secret material; refusing to dispatch.",
                provider=PROVIDER_ID,
                reason_code="tainted_session_id",
            )
        return upload_id

    def _classify_mutation_outcome(
        self,
        out: SubprocessOutcome,
        *,
        expected_library_id: str,
        expected_archive_sha256: str | None = None,
        expected_upload_id: str | None = None,
    ) -> dict[str, Any]:
        self._check_stdout_integrity(out, is_mutation=True)
        try:
            raw_payload = self._parse_json_or_none(out.stdout)
        except BackendParseError as exc:
            raise UncertainStateError(
                redact_secrets(f"Unparseable response after remote mutation: {exc.message}", extra_secrets=self.active_secrets()),
                provider=PROVIDER_ID,
                reason_code="uncertain_receipt",
            ) from exc

        # Reject storing or reusing any uploadId tainted by active secret material or auth patterns!
        if isinstance(raw_payload, dict) and "uploadId" in raw_payload:
            raw_uid = raw_payload["uploadId"]
            if isinstance(raw_uid, str) and raw_uid and self._is_tainted_session_id(raw_uid):
                raise UncertainStateError(
                    "Response uploadId contained sensitive secret material; refusing to persist tainted session ID.",
                    provider=PROVIDER_ID,
                    reason_code="tainted_session_id",
                )

        payload = self._sanitize_payload(raw_payload) if raw_payload is not None else None

        if out.returncode in (0, 5):
            if not payload or payload.get("ok") is not True:
                raise UncertainStateError(
                    f"Exit {out.returncode} returned without ok=true confirmation.",
                    provider=PROVIDER_ID,
                    reason_code="uncertain_receipt",
                )
            ret_exit = payload.get("exitCode")
            if type(ret_exit) is not int or ret_exit != out.returncode:
                raise UncertainStateError(
                    f"Exit {out.returncode} requires integer payload exitCode={out.returncode} (got {ret_exit!r}).",
                    provider=PROVIDER_ID,
                    reason_code="uncertain_receipt",
                )
            ret_lib = payload.get("libraryId")
            if ret_lib is None or str(ret_lib).strip() == "":
                raise UncertainStateError(
                    f"Exit {out.returncode} response omitted libraryId; cannot confirm target destination.",
                    provider=PROVIDER_ID,
                    reason_code="uncertain_receipt",
                )
            if str(ret_lib) != str(expected_library_id):
                if out.returncode == 5:
                    raise RemoteRejectedError(
                        f"Duplicate reported in different library ({ret_lib!r} != {expected_library_id!r}); refusing false success.",
                        provider=PROVIDER_ID,
                        reason_code="duplicate_destination_mismatch",
                    )
                raise UncertainStateError(
                    f"Exit 0 response libraryId mismatch ({ret_lib!r} != {expected_library_id!r}).",
                    provider=PROVIDER_ID,
                    reason_code="uncertain_receipt",
                )
            # Distinguish genuinely absent jobStatus (allowed on exit 5 duplicate per Comi Read 0.4.2 README §6)
            # from present-but-malformed values (null, empty, whitespace, dict, list, int, bool).
            if "jobStatus" in payload:
                raw_js = payload["jobStatus"]
                if not isinstance(raw_js, str) or not raw_js.strip():
                    raise UncertainStateError(
                        f"Exit {out.returncode} response contains malformed jobStatus (expected non-empty string).",
                        provider=PROVIDER_ID,
                        reason_code="uncertain_receipt",
                    )
            if expected_upload_id is not None:
                if out.returncode == 0:
                    if "uploadId" not in payload:
                        raise UncertainStateError(
                            "Resume exit 0 response omitted uploadId; cannot confirm requested session.",
                            provider=PROVIDER_ID,
                            reason_code="uncertain_receipt",
                        )
                    ret_uid = payload["uploadId"]
                    if not isinstance(ret_uid, str) or not ret_uid.strip() or ret_uid != expected_upload_id:
                        raise UncertainStateError(
                            "Resume response uploadId does not match requested session.",
                            provider=PROVIDER_ID,
                            reason_code="uncertain_receipt",
                        )
                elif "uploadId" in payload:
                    # Exit 5 duplicate per Comi Read 0.4.2 README §6 may omit uploadId;
                    # when present, it MUST strictly match the requested session.
                    ret_uid = payload["uploadId"]
                    if not isinstance(ret_uid, str) or not ret_uid.strip() or ret_uid != expected_upload_id:
                        raise UncertainStateError(
                            "Resume duplicate response uploadId does not match requested session.",
                            provider=PROVIDER_ID,
                            reason_code="uncertain_receipt",
                        )
            if "sha256" in payload:
                srv_sha = payload["sha256"]
                if not isinstance(srv_sha, str) or not srv_sha.strip():
                    raise UncertainStateError(
                        "Server returned invalid non-string or empty sha256 receipt.",
                        provider=PROVIDER_ID,
                        reason_code="uncertain_receipt",
                    )
                if expected_archive_sha256 is not None and srv_sha.strip().lower() != expected_archive_sha256.lower():
                    raise UncertainStateError(
                        "Server-confirmed sha256 does not match uploaded local archive.",
                        provider=PROVIDER_ID,
                        reason_code="uncertain_receipt",
                    )
            if out.returncode == 5:
                if payload.get("duplicate") is not True:
                    raise UncertainStateError(
                        "Exit 5 returned without duplicate=true confirmation.",
                        provider=PROVIDER_ID,
                        reason_code="uncertain_receipt",
                    )
                if not isinstance(payload.get("finalPath"), str) or not payload["finalPath"].strip():
                    raise UncertainStateError(
                        "Exit 5 duplicate response omitted finalPath; keeping UNCERTAIN for verification.",
                        provider=PROVIDER_ID,
                        reason_code="uncertain_receipt",
                    )
            else:
                if payload.get("duplicate") is True:
                    raise UncertainStateError(
                        "Contradictory exit 0 response with duplicate=true (expected exit 5).",
                        provider=PROVIDER_ID,
                        reason_code="uncertain_receipt",
                    )
            return payload

        err_msg = self._safe_error_text(payload, out) or f"comiread-cli exited {out.returncode}."
        if isinstance(payload, dict):
            if "ok" in payload and payload["ok"] is not False:
                raise UncertainStateError(
                    f"Contradictory error payload ok={payload['ok']!r} for process exit {out.returncode}.",
                    provider=PROVIDER_ID,
                    reason_code="uncertain_receipt",
                )
            if "exitCode" in payload:
                ret_exit = payload["exitCode"]
                if type(ret_exit) is not int or ret_exit != out.returncode:
                    raise UncertainStateError(
                        f"Contradictory error payload exitCode={ret_exit!r} for process exit {out.returncode}.",
                        provider=PROVIDER_ID,
                        reason_code="uncertain_receipt",
                    )
            if payload.get("duplicate") is True:
                raise UncertainStateError(
                    f"Contradictory duplicate=true payload on non-5 exit {out.returncode}.",
                    provider=PROVIDER_ID,
                    reason_code="uncertain_receipt",
                )
            if "libraryId" in payload:
                ret_lib = payload["libraryId"]
                if ret_lib is None or str(ret_lib).strip() == "" or str(ret_lib) != str(expected_library_id):
                    raise UncertainStateError(
                        f"Contradictory libraryId={ret_lib!r} in error payload for exit {out.returncode}.",
                        provider=PROVIDER_ID,
                        reason_code="uncertain_receipt",
                    )
            if "sha256" in payload:
                srv_sha = payload["sha256"]
                if not isinstance(srv_sha, str) or not srv_sha.strip():
                    raise UncertainStateError(
                        f"Malformed sha256 receipt in error payload for exit {out.returncode}.",
                        provider=PROVIDER_ID,
                        reason_code="uncertain_receipt",
                    )
                if expected_archive_sha256 is not None and srv_sha.strip().lower() != expected_archive_sha256.lower():
                    raise UncertainStateError(
                        f"Contradictory sha256 receipt in error payload for exit {out.returncode}.",
                        provider=PROVIDER_ID,
                        reason_code="uncertain_receipt",
                    )
            if "jobStatus" in payload:
                raw_js = payload["jobStatus"]
                if not isinstance(raw_js, str) or not raw_js.strip():
                    raise UncertainStateError(
                        f"Malformed jobStatus in error payload for exit {out.returncode}.",
                        provider=PROVIDER_ID,
                        reason_code="uncertain_receipt",
                    )
                if raw_js.strip().lower() == "completed":
                    raise UncertainStateError(
                        f"Contradictory jobStatus='completed' in error payload for exit {out.returncode}.",
                        provider=PROVIDER_ID,
                        reason_code="uncertain_receipt",
                    )

        upload_id: str | None = None
        if isinstance(payload, dict) and "uploadId" in payload and payload["uploadId"] is not None:
            raw_err_uid = payload["uploadId"]
            if not isinstance(raw_err_uid, str) or not raw_err_uid.strip():
                if out.returncode not in (2, 3, 4, 10):
                    raise UncertainStateError(
                        "Error response returned malformed uploadId.",
                        provider=PROVIDER_ID,
                        reason_code="uncertain_receipt",
                    )
            else:
                upload_id = self._validate_session_id(raw_err_uid)

        extra_details: dict[str, Any] = {}
        if upload_id is not None:
            if expected_upload_id is not None and upload_id != expected_upload_id:
                raise UncertainStateError(
                    "Error response returned mismatched uploadId during resume.",
                    provider=PROVIDER_ID,
                    reason_code="uncertain_receipt",
                )
            extra_details["upload_id"] = upload_id

        if out.returncode == 3:
            raise AuthRequiredError(err_msg, provider=PROVIDER_ID, details=extra_details)
        if out.returncode == 10:
            raise UpdateAvailableError(err_msg, provider=PROVIDER_ID, details=extra_details)
        if out.returncode == 4:
            lower = err_msg.lower()
            if "507" in lower or "insufficient storage" in lower or "disk" in lower:
                raise InsufficientStorageError(err_msg, provider=PROVIDER_ID, details=extra_details)
            if "503" in lower or "service unavailable" in lower or "maintenance" in lower:
                raise ServiceUnavailableError(err_msg, provider=PROVIDER_ID, details=extra_details)
            if "409" in lower or "conflict" in lower:
                raise RemoteConflictError(err_msg, provider=PROVIDER_ID, details=extra_details)
            raise RemoteRejectedError(err_msg, provider=PROVIDER_ID, details=extra_details)
        if out.returncode == 2:
            raise InvalidArgumentError(err_msg, provider=PROVIDER_ID, details=extra_details)
        # Per Comi Read 0.4.2 README §7 (E3), ONLY exit 1 is a documented resumable transfer/runtime error.
        # Undocumented exit codes (e.g. 137 SIGKILL, -1, 255) MUST remain UNCERTAIN with no auto-resume.
        if out.returncode == 1 and upload_id is not None:
            raise UncertainStateError(
                err_msg,
                provider=PROVIDER_ID,
                reason_code="resumable_session_open",
                details={"upload_id": upload_id},
            )
        raise UncertainStateError(err_msg, provider=PROVIDER_ID, reason_code="uncertain_state")

    def upload_archive(
        self,
        *,
        archive_path: Path,
        library_id: str,
        profile: str,
        server: str,
        wait_scan: bool,
        overwrite: bool,
        expected_archive_sha256: str | None = None,
        timeout_s: float = 1800.0,
    ) -> tuple[int, dict[str, Any]]:
        valid_server = validate_server_url(server)
        allow_key = self._allow_ingest_key_for_server(profile=profile, server=valid_server)
        args = [
            "upload",
            "--mode", "cbz",
            "--input", str(archive_path),
            "--library", library_id,
            "--profile", validate_safe_single_segment(profile, label="profile"),
            "--server", valid_server,
        ]
        if wait_scan:
            args.append("--wait-scan")
        if overwrite:
            args.append("--overwrite")
        args.append("--json")
        try:
            out = self._run(args, timeout_s=timeout_s, allow_ingest_key=allow_key)
        except SubprocessTimeoutError as exc:
            raise UncertainStateError(
                f"Upload timed out; remote state may have committed: {exc.message}",
                provider=PROVIDER_ID,
            ) from exc
        payload = self._classify_mutation_outcome(
            out,
            expected_library_id=library_id,
            expected_archive_sha256=expected_archive_sha256,
        )
        return out.returncode, payload

    def resume_archive(
        self,
        *,
        upload_id: str,
        archive_path: Path,
        library_id: str,
        profile: str,
        server: str,
        wait_scan: bool,
        overwrite: bool,
        expected_archive_sha256: str | None = None,
        timeout_s: float = 1800.0,
    ) -> tuple[int, dict[str, Any]]:
        valid_upload_id = self._validate_session_id(upload_id)
        valid_server = validate_server_url(server)
        allow_key = self._allow_ingest_key_for_server(profile=profile, server=valid_server)
        args = [
            "resume",
            "--session", valid_upload_id,
            "--input", str(archive_path),
            "--library", library_id,
            "--profile", validate_safe_single_segment(profile, label="profile"),
            "--server", valid_server,
        ]
        if wait_scan:
            args.append("--wait-scan")
        if overwrite:
            args.append("--overwrite")
        args.append("--json")
        try:
            out = self._run(args, timeout_s=timeout_s, allow_ingest_key=allow_key)
        except SubprocessTimeoutError as exc:
            raise UncertainStateError(
                f"Resume timed out; keeping session open for reconciliation: {exc.message}",
                provider=PROVIDER_ID,
                reason_code="resumable_session_open",
                details={"upload_id": valid_upload_id},
            ) from exc
        payload = self._classify_mutation_outcome(
            out,
            expected_library_id=library_id,
            expected_archive_sha256=expected_archive_sha256,
            expected_upload_id=valid_upload_id,
        )
        return out.returncode, payload


def _stream_zip_member_sha256(zf: zipfile.ZipFile, info: zipfile.ZipInfo, *, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with zf.open(info, "r") as fh:
        for chunk in iter(lambda: fh.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_cbz_archive(
    archive_path: Path,
    *,
    staging_dir: Path,
    chapter: ValidatedChapter,
) -> str:
    """Strictly verify packed `.cbz` against an exact allowlist (ComicInfo.xml + translated pages + optional cover)."""
    if is_symlink_or_reparse_point(archive_path) or not archive_path.is_file():
        raise ArchiveValidationError(f"Packed archive missing or symlink/reparse: {archive_path}", provider=PROVIDER_ID)
    resolved_staging = staging_dir.resolve()
    resolved_archive = archive_path.resolve()
    if not resolved_archive.is_relative_to(resolved_staging):
        raise ArchiveValidationError(f"Packed archive escapes staging directory: {resolved_archive}", provider=PROVIDER_ID)

    try:
        zf = zipfile.ZipFile(resolved_archive, "r")
    except zipfile.BadZipFile as exc:
        raise ArchiveValidationError(f"Packed archive is not a valid ZIP/CBZ: {exc}", provider=PROVIDER_ID) from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ARCHIVE_ENTRIES:
            raise ArchiveValidationError(
                f"Archive exceeds entry cap ({len(infos)} > {MAX_ARCHIVE_ENTRIES}).",
                provider=PROVIDER_ID,
            )

        seen_norm_names: set[str] = set()
        total_uncompressed = 0
        image_entries: list[zipfile.ZipInfo] = []
        cover_entries: list[zipfile.ZipInfo] = []
        comic_info_entry: zipfile.ZipInfo | None = None

        for info in infos:
            name = info.filename
            if info.is_dir() or name.endswith("/"):
                raise ArchiveValidationError(f"Directory entry blocked in archive: {name!r}", provider=PROVIDER_ID)
            if not name or "\x00" in name or "\\" in name or "/" in name or ":" in name:
                raise ArchiveValidationError(f"Unsafe archive entry path (root-level single files only): {name!r}", provider=PROVIDER_ID)
            validate_safe_single_segment(name, label="archive entry")

            norm_name = unicodedata.normalize("NFC", name).casefold()
            if norm_name in seen_norm_names:
                raise ArchiveValidationError(f"Duplicate or case-colliding archive entry: {name!r}", provider=PROVIDER_ID)
            seen_norm_names.add(norm_name)

            unix_ftype = stat.S_IFMT((info.external_attr >> 16) & 0o177777)
            if unix_ftype not in (0, stat.S_IFREG):
                raise ArchiveValidationError(f"Non-regular/special file entry blocked in archive: {name!r}", provider=PROVIDER_ID)

            if info.file_size > MAX_ARCHIVE_SINGLE_ENTRY_BYTES:
                raise ArchiveValidationError(f"Archive entry exceeds single-file cap: {name!r}", provider=PROVIDER_ID)
            total_uncompressed += info.file_size
            if total_uncompressed > MAX_ARCHIVE_TOTAL_UNCOMPRESSED_BYTES:
                raise ArchiveValidationError("Archive exceeds total uncompressed size cap.", provider=PROVIDER_ID)

            ext = Path(name).suffix.lower()
            if norm_name == "comicinfo.xml":
                if comic_info_entry is not None:
                    raise ArchiveValidationError("Duplicate ComicInfo.xml entry.", provider=PROVIDER_ID)
                comic_info_entry = info
            elif ext in IMAGE_EXTENSIONS:
                stem_norm = unicodedata.normalize("NFC", Path(name).stem).casefold()
                if stem_norm == "000_cover":
                    cover_entries.append(info)
                else:
                    image_entries.append(info)
            else:
                # Strict allowlist: reject ANY unrelated/unexpected file (e.g. unrelated.txt, scripts, metadata)!
                raise ArchiveValidationError(f"Unexpected disallowed entry inside CBZ archive: {name!r}", provider=PROVIDER_ID)

        bad_member = zf.testzip()
        if bad_member is not None:
            raise ArchiveValidationError(f"Corrupt ZIP CRC detected in member: {bad_member!r}", provider=PROVIDER_ID)

        if comic_info_entry is None:
            raise ArchiveValidationError("Packed CBZ is missing ComicInfo.xml.", provider=PROVIDER_ID)
        if comic_info_entry.file_size > MAX_COMIC_INFO_XML_BYTES:
            raise ArchiveValidationError(
                f"ComicInfo.xml exceeds size cap ({comic_info_entry.file_size} > {MAX_COMIC_INFO_XML_BYTES}).",
                provider=PROVIDER_ID,
            )
        xml_bytes = zf.read(comic_info_entry)
        try:
            xml_text = xml_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ArchiveValidationError(f"ComicInfo.xml is not valid UTF-8: {exc}", provider=PROVIDER_ID) from exc
        upper_xml = xml_text.upper()
        if "<!DOCTYPE" in upper_xml or "<!ENTITY" in upper_xml:
            raise ArchiveValidationError("ComicInfo.xml contains disallowed DTD/ENTITY declarations.", provider=PROVIDER_ID)
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            raise ArchiveValidationError(f"Malformed ComicInfo.xml: {exc}", provider=PROVIDER_ID) from exc
        if root.tag != "ComicInfo":
            raise ArchiveValidationError(f"ComicInfo.xml has unexpected root element: {root.tag!r}.", provider=PROVIDER_ID)

        series_elem = root.findtext("Series")
        if series_elem is None or series_elem.strip() != chapter.series_title.strip():
            raise ArchiveValidationError(
                f"ComicInfo.xml <Series> mismatch: archive={series_elem!r} != expected={chapter.series_title!r}.",
                provider=PROVIDER_ID,
            )
        num_elem = root.findtext("Number")
        if num_elem is None:
            raise ArchiveValidationError("ComicInfo.xml missing <Number> element.", provider=PROVIDER_ID)
        xml_num: Decimal = parse_chapter_number(num_elem)
        expected_num: Decimal = parse_chapter_number(chapter.chapter_number)
        if xml_num != expected_num:
            raise ArchiveValidationError(
                f"ComicInfo.xml chapter Number mismatch: archive={xml_num} != expected={expected_num}.",
                provider=PROVIDER_ID,
            )
        expected_total_pages = chapter.page_count + (1 if chapter.has_cover else 0)
        pc_elem = root.findtext("PageCount")
        if pc_elem is not None and pc_elem.strip():
            if not pc_elem.strip().isdigit() or int(pc_elem.strip()) != expected_total_pages:
                raise ArchiveValidationError(
                    f"ComicInfo.xml <PageCount> mismatch: archive={pc_elem!r} != expected={expected_total_pages}.",
                    provider=PROVIDER_ID,
                )

        image_entries.sort(key=lambda zi: natural_sort_key(zi.filename))
        if len(image_entries) != chapter.page_count:
            raise ArchiveValidationError(
                f"Archive image page count mismatch: archive={len(image_entries)} != expected={chapter.page_count}.",
                provider=PROVIDER_ID,
            )

        for info, expected_fn in zip(image_entries, chapter.translated_files):
            expected_sha = chapter.translated_sha256[expected_fn].lower()
            entry_sha = _stream_zip_member_sha256(zf, info)
            if entry_sha != expected_sha:
                raise ArchiveValidationError(
                    f"Archive page SHA-256 mismatch for '{info.filename}' vs '{expected_fn}'.",
                    provider=PROVIDER_ID,
                )

        if chapter.has_cover:
            if len(cover_entries) != 1:
                raise ArchiveValidationError(
                    f"Expected 1 cover entry (000_cover.*) in archive, found {len(cover_entries)}.",
                    provider=PROVIDER_ID,
                )
            if chapter.cover_sha256:
                actual_cov_sha = _stream_zip_member_sha256(zf, cover_entries[0])
                if actual_cov_sha != chapter.cover_sha256.lower():
                    raise ArchiveValidationError(
                        "Archive cover entry SHA-256 mismatch against series cover.",
                        provider=PROVIDER_ID,
                    )
        elif cover_entries:
            raise ArchiveValidationError("Archive contains unexpected cover entry.", provider=PROVIDER_ID)

    return compute_sha256(resolved_archive).lower()
