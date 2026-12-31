"""Comi Read `UploadProvider` adapter implementing the safe 2-phase pack -> upload/resume workflow."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any, Mapping

from kannimy_uploader.backends.subprocess_runner import redact_secrets, redact_value
from kannimy_uploader.contracts import (
    AuthStatus,
    DestinationUploadRecord,
    PreparedArtifact,
    ProviderAvailability,
    ProviderCapabilities,
    UploadDestination,
    UploadOptions,
    UploadResult,
    UploadTarget,
    ValidatedChapter,
)
from kannimy_uploader.errors import (
    ArchiveValidationError,
    AuthRequiredError,
    BinaryIncompatibleError,
    BinaryNotFoundError,
    InsufficientStorageError,
    InvalidArgumentError,
    RemoteConflictError,
    RemoteRejectedError,
    ServiceUnavailableError,
    UncertainStateError,
    UnsupportedCapabilityError,
    UpdateAvailableError,
)
from kannimy_uploader.paths import (
    atomic_write_from_stream,
    ensure_no_reparse_ancestors,
    is_symlink_or_reparse_point,
    safe_rmtree_owned_temp,
)
from kannimy_uploader.providers.comi_read.backend import (
    ComiReadBackend,
    PROVIDER_ID,
    validate_server_url,
    verify_cbz_archive,
)


class ComiReadProvider:
    """UploadProvider backed by external `comiread-cli` (>= 0.4.2)."""

    provider_id = PROVIDER_ID
    capabilities = ProviderCapabilities(
        supports_dry_run=True,
        supports_resume=True,
        supports_wait_scan=True,
        supports_overwrite=True,
        supports_targets=True,
        supports_duplicate_detection=True,
        artifact_format="cbz",
        auth_modes=["windows_credential_manager", "comi_ingest_key_env"],
    )

    def __init__(
        self,
        *,
        backend: ComiReadBackend | None = None,
        base_env: Mapping[str, str] | None = None,
    ) -> None:
        self._backend = backend if backend is not None else ComiReadBackend(base_env=base_env)

    def _secrets(self) -> tuple[str, ...]:
        return self._backend.active_secrets()

    def availability(self) -> ProviderAvailability:
        try:
            exe, version = self._backend.ensure_compatible()
            return ProviderAvailability(
                available=True,
                binary_path=str(exe),
                version=version,
                compatible=True,
            )
        except BinaryIncompatibleError as exc:
            try:
                exe = self._backend.resolve_binary()
                bin_str = str(exe)
            except BinaryNotFoundError:
                bin_str = None
            return ProviderAvailability(
                available=False,
                binary_path=bin_str,
                compatible=False,
                reason=redact_secrets(exc.message, extra_secrets=self._secrets()),
            )
        except (BinaryNotFoundError, Exception) as exc:
            return ProviderAvailability(
                available=False,
                compatible=False,
                reason=redact_secrets(str(exc), extra_secrets=self._secrets()),
            )

    def resolve_destination(
        self,
        *,
        server: str | None,
        profile: str | None,
        target: str | None,
        require_target: bool = True,
    ) -> UploadDestination:
        eff_profile = (profile or "default").strip() or "default"
        eff_server = server.strip() if isinstance(server, str) and server.strip() else None
        eff_target = target.strip() if isinstance(target, str) and target.strip() else None

        if eff_server is None or (require_target and eff_target is None):
            cfg = self._backend.config_show(profile=eff_profile)
            cfg_server_raw = cfg.get("serverUrl")
            cfg_server = (
                validate_server_url(cfg_server_raw.strip())
                if isinstance(cfg_server_raw, str) and cfg_server_raw.strip()
                else None
            )
            explicit_server = validate_server_url(eff_server) if eff_server is not None else None
            if eff_server is None:
                eff_server = cfg_server
            if require_target and eff_target is None:
                # Never inherit defaultLibraryId from profile when explicit server differs from profile server!
                if explicit_server is not None and (cfg_server is None or explicit_server != cfg_server):
                    raise InvalidArgumentError(
                        f"Explicit server '{explicit_server}' differs from profile '{eff_profile}' server ({cfg_server!r}); "
                        "pass --target <id> explicitly.",
                        provider=PROVIDER_ID,
                    )
                cfg_lib = cfg.get("defaultLibraryId")
                if cfg_lib is not None and str(cfg_lib).strip():
                    eff_target = str(cfg_lib).strip()

        if not eff_server:
            raise InvalidArgumentError(
                "Missing Comi Read server URL. Pass --server https://<url> or configure a saved profile.",
                provider=PROVIDER_ID,
            )
        canon_server = validate_server_url(eff_server)
        if require_target and not eff_target:
            raise InvalidArgumentError(
                "Missing target library ID. Pass --target <id> (see `kannimy-uploader targets`).",
                provider=PROVIDER_ID,
            )
        return UploadDestination(
            provider_id=PROVIDER_ID,
            server=canon_server,
            profile=eff_profile,
            target_id=eff_target or "",
        )

    def auth_status(self, destination: UploadDestination, *, timeout_s: float = 60.0) -> AuthStatus:
        self._backend.ensure_compatible()
        if not destination.server:
            raise InvalidArgumentError("Destination server URL is required for auth-status.", provider=PROVIDER_ID)
        rc, payload = self._backend.auth_status(
            profile=destination.profile,
            server=destination.server,
            timeout_s=timeout_s,
        )
        safe = redact_value(payload, extra_secrets=self._secrets())
        if rc == 3 or not safe.get("authenticated"):
            return AuthStatus(
                authenticated=False,
                server_url=destination.server,
                details={"exit_code": rc, "message": safe.get("error") or "Not logged in."},
            )
        return AuthStatus(
            authenticated=True,
            auth_type=safe.get("authType"),
            server_url=safe.get("serverUrl") or destination.server,
            username=safe.get("username"),
            credential_store=safe.get("credentialStore"),
            details={"isAdmin": safe.get("isAdmin"), "expiresAtUtc": safe.get("expiresAtUtc")},
        )

    def list_targets(self, destination: UploadDestination, *, timeout_s: float = 60.0) -> list[UploadTarget]:
        self._backend.ensure_compatible()
        if not destination.server:
            raise InvalidArgumentError("Destination server URL is required for targets.", provider=PROVIDER_ID)
        payload = self._backend.libraries(
            profile=destination.profile,
            server=destination.server,
            timeout_s=timeout_s,
        )
        targets: list[UploadTarget] = []
        for item in payload.get("libraries") or []:
            if not isinstance(item, dict):
                continue
            lid = item.get("id")
            name = item.get("name")
            if lid is None or not isinstance(name, str):
                continue
            targets.append(
                UploadTarget(
                    target_id=str(lid),
                    name=redact_secrets(name, extra_secrets=self._secrets()),
                    target_type=str(item.get("type")) if item.get("type") is not None else None,
                    details={"folderCount": item.get("folderCount")},
                )
            )
        return targets

    def prepare(
        self,
        chapter: ValidatedChapter,
        staging_dir: Path,
        *,
        timeout_s: float = 300.0,
    ) -> PreparedArtifact:
        self._backend.ensure_compatible()
        ensure_no_reparse_ancestors(staging_dir, label="staging_dir")
        staging_dir.mkdir(parents=True, exist_ok=True)
        resolved_staging = staging_dir.resolve()
        # Exclusive fresh pack temp directory owned solely by this attempt!
        pack_tmp = Path(tempfile.mkdtemp(prefix=".pack_", dir=str(resolved_staging)))

        try:
            payload = self._backend.pack_chapter(
                series_dir=chapter.series_dir,
                chapter_id=chapter.chapter_id,
                output_ns=chapter.output_ns,
                out_dir=pack_tmp,
                timeout_s=timeout_s,
            )
            items = payload.get("packed")
            if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
                raise ArchiveValidationError(
                    f"Expected exactly 1 packed archive for '{chapter.chapter_id}', got {len(items) if isinstance(items, list) else 'invalid'}.",
                    provider=PROVIDER_ID,
                )
            entry = items[0]
            out_path_raw = entry.get("outputPath")
            if not isinstance(out_path_raw, str) or not out_path_raw.strip():
                raise ArchiveValidationError("comiread-cli pack did not return outputPath.", provider=PROVIDER_ID)

            # Check raw path ancestors/reparse BEFORE resolving; NEVER unlink untrusted outputPath directly!
            raw_packed = Path(out_path_raw)
            ensure_no_reparse_ancestors(raw_packed, stop_at=pack_tmp, label="packed archive")
            if is_symlink_or_reparse_point(raw_packed):
                raise ArchiveValidationError("comiread-cli pack returned symlink/reparse outputPath.", provider=PROVIDER_ID)
            if not raw_packed.resolve().is_relative_to(pack_tmp.resolve()):
                raise ArchiveValidationError(
                    "comiread-cli pack returned outputPath outside uploader-owned temp directory.",
                    provider=PROVIDER_ID,
                )

            archive_sha = verify_cbz_archive(raw_packed, staging_dir=pack_tmp, chapter=chapter)
            reported_sha = entry.get("sha256")
            if isinstance(reported_sha, str) and reported_sha.lower() != archive_sha:
                raise ArchiveValidationError(
                    f"Archive SHA-256 mismatch vs comiread-cli output ({archive_sha} != {reported_sha}).",
                    provider=PROVIDER_ID,
                )

            final_name = f"{archive_sha}.cbz"
            final_path = resolved_staging / final_name
            _, copied_sha, size_bytes = atomic_write_from_stream(
                final_path,
                raw_packed,
                allowed_parent=resolved_staging,
                label="staged CBZ archive",
            )
            if copied_sha.lower() != archive_sha:
                raise ArchiveValidationError("Staged CBZ SHA-256 changed during stream copy.", provider=PROVIDER_ID)
            final_sha = verify_cbz_archive(final_path, staging_dir=resolved_staging, chapter=chapter)
            if final_sha != archive_sha:
                raise ArchiveValidationError("Finalized CBZ SHA-256 changed after staging write.", provider=PROVIDER_ID)

            return PreparedArtifact(
                provider_id=PROVIDER_ID,
                artifact_path=final_path,
                relative_path=final_name,
                archive_sha256=final_sha,
                size_bytes=size_bytes,
                page_count=chapter.page_count,
                has_cover=chapter.has_cover,
                metadata=redact_value(
                    {"packed_series": entry.get("series"), "packed_chapter": entry.get("chapter")},
                    extra_secrets=self._secrets(),
                ),
            )
        finally:
            # ONLY clean up the uploader-owned exclusive pack_tmp (never an arbitrary outputPath from subprocess!).
            safe_rmtree_owned_temp(pack_tmp, allowed_parent=resolved_staging, label="pack temp dir")

    def verify_artifact(self, chapter: ValidatedChapter, artifact: PreparedArtifact) -> None:
        actual_sha = verify_cbz_archive(
            artifact.artifact_path,
            staging_dir=artifact.artifact_path.parent,
            chapter=chapter,
        )
        if actual_sha != artifact.archive_sha256.lower():
            raise ArchiveValidationError(
                f"Staged archive SHA-256 changed before upload ({actual_sha} != {artifact.archive_sha256}).",
                provider=PROVIDER_ID,
            )

    def _safe_session_id(self, raw_uid: Any) -> str | None:
        """Return raw_uid only when it is a well-formed, untainted string (never redact into a fake session ID)."""
        if (
            not isinstance(raw_uid, str)
            or not raw_uid.strip()
            or raw_uid != raw_uid.strip()
            or raw_uid.startswith("-")
            or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_uid)
        ):
            return None
        secrets = self._secrets()
        if any(s in raw_uid for s in secrets if s):
            return None
        if redact_secrets(raw_uid, extra_secrets=secrets) != raw_uid:
            return None
        return raw_uid

    def is_session_id_unsafe(self, upload_id: object) -> bool:
        """Public provider hook so runner/CLI can validate stored session IDs against active provider secrets."""
        return self._safe_session_id(upload_id) is None

    def redact_for_display(self, value: Any) -> Any:
        """Recursively redact active provider secrets before emitting ledger/result/status output."""
        return redact_value(value, extra_secrets=self._secrets())

    def _convert_payload_to_result(
        self,
        rc: int,
        payload: dict[str, Any],
        *,
        archive_sha256: str,
        wait_scan: bool,
    ) -> UploadResult:
        safe = redact_value(payload, extra_secrets=self._secrets())
        raw_uid = payload.get("uploadId")
        upload_id = self._safe_session_id(raw_uid) if "uploadId" in payload and raw_uid is not None else None
        if "uploadId" in payload and raw_uid is not None and upload_id is None:
            return UploadResult(
                status="UNCERTAIN",
                upload_id=None,
                archive_sha256=archive_sha256,
                scan_status=None,
                remote_receipt={"status": safe.get("status"), "libraryId": safe.get("libraryId")},
                reason_code="tainted_session_id",
                message="Response uploadId was malformed or contained sensitive secret material.",
                global_stop=True,
                exit_code=6,
            )

        # Only record server-confirmed fields (never copy local archive_sha256 as serverSha256!).
        receipt: dict[str, Any] = {
            "status": safe.get("status"),
            "finalPath": safe.get("finalPath"),
            "libraryId": safe.get("libraryId"),
            "jobId": safe.get("jobId"),
            "jobStatus": safe.get("jobStatus"),
            "serverSha256": safe.get("sha256") if isinstance(safe.get("sha256"), str) else None,
        }
        # Distinguish truly absent jobStatus from present-but-malformed values (null, dict, list, empty, bool, int).
        if "jobStatus" in payload:
            job_status_raw = payload["jobStatus"]
            if not isinstance(job_status_raw, str) or not job_status_raw.strip():
                return UploadResult(
                    status="UNCERTAIN",
                    upload_id=None,
                    archive_sha256=archive_sha256,
                    scan_status=None,
                    remote_receipt=receipt,
                    reason_code="uncertain_receipt",
                    message="Server returned malformed jobStatus (expected non-empty string).",
                    global_stop=True,
                    exit_code=6,
                )
            job_status: str | None = job_status_raw.strip().lower()
        else:
            job_status = None
        # Shared scan-state gate for BOTH exit 0 and exit 5 (never accept failed/queued/unknown as terminal success!).
        if job_status in ("failed", "error"):
            return UploadResult(
                status="FAILED_PERMANENT",
                upload_id=upload_id,
                archive_sha256=archive_sha256,
                scan_status=job_status,
                remote_receipt=receipt,
                reason_code="scan_failed",
                message=f"Server scan job reported {job_status}.",
                global_stop=False,
                exit_code=1,
            )
        if job_status in ("pending", "queued", "running", "in_progress"):
            return UploadResult(
                status="SCAN_PENDING",
                upload_id=upload_id,
                archive_sha256=archive_sha256,
                scan_status=job_status,
                remote_receipt=receipt,
                reason_code="scan_pending",
                message=f"Server scan job still {job_status}.",
                global_stop=False,
                exit_code=1,
            )

        if rc == 5:
            # Per Comi Read 0.4.2 README §6, duplicate exit 5 may genuinely omit jobStatus (already indexed on server).
            if job_status in (None, "completed"):
                return UploadResult(
                    status="DUPLICATE",
                    upload_id=upload_id,
                    archive_sha256=archive_sha256,
                    scan_status=job_status or "duplicate",
                    remote_receipt=receipt,
                    reason_code="duplicate",
                    exit_code=0,
                )
            return UploadResult(
                status="UNCERTAIN",
                upload_id=None,
                archive_sha256=archive_sha256,
                scan_status=job_status,
                remote_receipt=receipt,
                reason_code="scan_status_unconfirmed",
                message=f"Unrecognized server scan status on duplicate response: {job_status!r}.",
                global_stop=True,
                exit_code=6,
            )

        if job_status == "completed":
            return UploadResult(
                status="UPLOADED",
                upload_id=upload_id,
                archive_sha256=archive_sha256,
                scan_status="completed",
                remote_receipt=receipt,
                reason_code="uploaded",
                exit_code=0,
            )

        # Missing or unrecognized jobStatus (for BOTH --wait-scan and --no-wait-scan):
        # never mark terminal UPLOADED or prune archive before scan completion is confirmed!
        if not wait_scan and upload_id and job_status is None:
            return UploadResult(
                status="SCAN_PENDING",
                upload_id=upload_id,
                archive_sha256=archive_sha256,
                scan_status="unconfirmed",
                remote_receipt=receipt,
                reason_code="scan_pending",
                message="Upload accepted without waiting for scan; keeping archive and session open until scan completes.",
                global_stop=False,
                exit_code=1,
            )
        return UploadResult(
            status="UNCERTAIN",
            upload_id=None,
            archive_sha256=archive_sha256,
            scan_status=job_status,
            remote_receipt=receipt,
            reason_code="scan_status_unconfirmed",
            message=f"Missing or unrecognized server scan status: {job_status!r}.",
            global_stop=True,
            exit_code=6,
        )

    def _exception_to_result(
        self,
        exc: Exception,
        *,
        archive_sha256: str,
        fallback_upload_id: str | None = None,
    ) -> UploadResult:
        """Map backend exceptions without downgrading contradictory or unsafe responses to SESSION_OPEN.

        Outcome classification:
        - Confirmed resumable session: `UncertainStateError(reason_code="resumable_session_open")`
          carrying a validated, untainted `details["upload_id"]` -> `SESSION_OPEN` (exit 1).
        - Contradictory receipt / SHA mismatch / session mismatch / malformed JSON / missing uploadId
          on resume -> `UNCERTAIN` (exit 6, `global_stop=True`, `upload_id=None`).
        - Tainted or invalid session ID -> `UNCERTAIN` (exit 6, `global_stop=True`, `upload_id=None`).
        - Unknown remote mutation outcome -> `UNCERTAIN` (exit 6, `global_stop=True`, `upload_id=None`).
        """
        secrets = self._secrets()
        safe_msg = redact_secrets(str(exc), extra_secrets=secrets)
        safe_fallback = self._safe_session_id(fallback_upload_id)
        if isinstance(exc, AuthRequiredError):
            uid = self._safe_session_id(exc.details.get("upload_id")) or safe_fallback
            return UploadResult(
                status="FAILED_RETRYABLE",
                upload_id=uid,
                archive_sha256=archive_sha256,
                reason_code="auth_required",
                message=redact_secrets(exc.message, extra_secrets=secrets),
                global_stop=True,
                exit_code=exc.exit_code,
            )
        if isinstance(exc, InsufficientStorageError):
            uid = self._safe_session_id(exc.details.get("upload_id")) or safe_fallback
            return UploadResult(
                status="FAILED_RETRYABLE",
                upload_id=uid,
                archive_sha256=archive_sha256,
                reason_code="insufficient_storage",
                message=redact_secrets(exc.message, extra_secrets=secrets),
                global_stop=True,
                exit_code=exc.exit_code,
            )
        if isinstance(exc, ServiceUnavailableError):
            uid = self._safe_session_id(exc.details.get("upload_id")) or safe_fallback
            return UploadResult(
                status="FAILED_RETRYABLE",
                upload_id=uid,
                archive_sha256=archive_sha256,
                reason_code="service_unavailable",
                message=redact_secrets(exc.message, extra_secrets=secrets),
                global_stop=True,
                exit_code=exc.exit_code,
            )
        if isinstance(exc, RemoteConflictError):
            uid = self._safe_session_id(exc.details.get("upload_id")) or safe_fallback
            return UploadResult(
                status="CONFLICT",
                upload_id=uid,
                archive_sha256=archive_sha256,
                reason_code="remote_conflict",
                message=redact_secrets(exc.message, extra_secrets=secrets),
                global_stop=False,
                exit_code=exc.exit_code,
            )
        if isinstance(exc, RemoteRejectedError):
            uid = self._safe_session_id(exc.details.get("upload_id")) or safe_fallback
            return UploadResult(
                status="FAILED_PERMANENT",
                upload_id=uid,
                archive_sha256=archive_sha256,
                reason_code=exc.reason_code,
                message=redact_secrets(exc.message, extra_secrets=secrets),
                global_stop=False,
                exit_code=exc.exit_code,
            )
        if isinstance(exc, UpdateAvailableError):
            return UploadResult(
                status="FAILED_PERMANENT",
                upload_id=safe_fallback,
                archive_sha256=archive_sha256,
                reason_code=exc.reason_code,
                message=redact_secrets(exc.message, extra_secrets=secrets),
                global_stop=True,
                exit_code=10,
            )
        if isinstance(exc, (InvalidArgumentError, UnsupportedCapabilityError)):
            return UploadResult(
                status="FAILED_PERMANENT",
                upload_id=safe_fallback,
                archive_sha256=archive_sha256,
                reason_code=exc.reason_code,
                message=redact_secrets(exc.message, extra_secrets=secrets),
                global_stop=True,
                exit_code=exc.exit_code,
            )
        if isinstance(exc, UncertainStateError):
            if exc.reason_code == "resumable_session_open":
                safe_uid = self._safe_session_id(exc.details.get("upload_id"))
                if safe_uid is not None:
                    return UploadResult(
                        status="SESSION_OPEN",
                        upload_id=safe_uid,
                        archive_sha256=archive_sha256,
                        reason_code="session_open",
                        message=redact_secrets(exc.message, extra_secrets=secrets),
                        global_stop=False,
                        exit_code=1,
                    )
            return UploadResult(
                status="UNCERTAIN",
                upload_id=None,
                archive_sha256=archive_sha256,
                reason_code=exc.reason_code or "uncertain_state",
                message=redact_secrets(exc.message, extra_secrets=secrets),
                global_stop=True,
                exit_code=6,
            )
        return UploadResult(
            status="UNCERTAIN",
            upload_id=None,
            archive_sha256=archive_sha256,
            reason_code="uncertain_state",
            message=safe_msg,
            global_stop=True,
            exit_code=6,
        )

    def upload(
        self,
        artifact: PreparedArtifact,
        destination: UploadDestination,
        options: UploadOptions,
    ) -> UploadResult:
        if options.overwrite and not self.capabilities.supports_overwrite:
            raise UnsupportedCapabilityError("Provider does not support --overwrite.", provider=PROVIDER_ID)
        try:
            rc, payload = self._backend.upload_archive(
                archive_path=artifact.artifact_path,
                library_id=destination.target_id,
                profile=destination.profile,
                server=destination.server,
                wait_scan=options.wait_scan,
                overwrite=options.overwrite,
                expected_archive_sha256=artifact.archive_sha256,
                timeout_s=options.timeout_upload_s,
            )
            return self._convert_payload_to_result(
                rc, payload, archive_sha256=artifact.archive_sha256, wait_scan=options.wait_scan
            )
        except Exception as exc:
            return self._exception_to_result(exc, archive_sha256=artifact.archive_sha256)

    def resume(
        self,
        state: DestinationUploadRecord,
        artifact_path: Path,
        destination: UploadDestination,
        options: UploadOptions,
    ) -> UploadResult:
        if not state.upload_id:
            raise UncertainStateError(
                "Cannot resume upload without a valid upload_id; reconcile remote state first.",
                provider=PROVIDER_ID,
                reason_code="invalid_session_id",
            )
        try:
            valid_uid = self._backend._validate_session_id(state.upload_id)
            rc, payload = self._backend.resume_archive(
                upload_id=valid_uid,
                archive_path=artifact_path,
                library_id=destination.target_id,
                profile=destination.profile,
                server=destination.server,
                wait_scan=options.wait_scan,
                overwrite=options.overwrite,
                expected_archive_sha256=state.archive_sha256,
                timeout_s=options.timeout_upload_s,
            )
            return self._convert_payload_to_result(
                rc,
                payload,
                archive_sha256=state.archive_sha256 or "",
                wait_scan=options.wait_scan,
            )
        except Exception as exc:
            return self._exception_to_result(
                exc,
                archive_sha256=state.archive_sha256 or "",
                fallback_upload_id=state.upload_id,
            )
