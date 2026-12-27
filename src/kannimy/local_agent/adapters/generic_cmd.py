"""Generic external AI CLI adapter using composition over AntigravityHandoffAdapter (TR-06)."""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from ...contracts import RegionsArtifact, TranslationRequest, TranslationResponse
from ...workspace import resolve_output_path
from ..base import AdapterCapabilities, LocalAgentAdapter
from ..characters import PronounRelationshipRegistry, PronounTransitionRejectedError
from ..chunking import DialogueBoundaryChunker
from ..glossary import GlossaryManager
from ..strict_validator import TranslationValidationError
from ..subprocess_runner import (
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_TIMEOUT_S,
    _safe_rmtree,
    build_cli_env,
    create_isolated_attempt_dir,
    load_cmd_file,
    redact_cli_text,
    render_argv,
    resolve_executable,
    run_isolated_subprocess,
    validate_argv_template,
    validate_max_output_bytes,
    validate_timeout_s,
)
from ..vi_pack import ViPackBundle
from .antigravity_handoff import AntigravityHandoffAdapter, _handoff_parts

# Static, non-echoing retry hints keyed strictly by validation exception class (TR06-R1-A07).
# Never injects dynamic exception strings, model prose, JSON keys, or region IDs back into prompt instructions.
_STATIC_RETRY_HINTS: dict[str, str] = {
    "MalformedJsonError": "Previous output was not valid JSON matching the schema (check syntax, duplicate keys, and allowed root fields).",
    "UncontrolledProseError": "Previous output included conversational prose or invalid markdown fences. Emit a single JSON object only.",
    "MissingRegionIdError": "Previous output omitted one or more requested region_id values.",
    "UnknownRegionIdError": "Previous output included an unknown region_id not present in the request.",
    "DuplicateRegionIdError": "Previous output duplicated one or more region_id values.",
    "InvalidTranslationTypeError": "Previous output had an empty/non-string translation or invalid continues_from field type.",
    "StaleResponseError": "Previous output did not echo the exact schema_version, request_id, and artifact_sha256.",
    "PronounTransitionRejectedError": "Previous output proposed a pronoun_updates transition rejected by the guarded transition policy.",
}


class TranslateLockError(RuntimeError):
    """Raised when another translate runner already holds translate.lock for this namespace."""


@contextmanager
def acquire_translate_lock(handoff_dir: Path, *, timeout_s: float = 0.0) -> Iterator[None]:
    """
    Exclusive coordination lock preventing concurrent translate runners on the same namespace.

    Distinct from handoff/state.lock — never holds state.lock while waiting for an external AI CLI.
    """
    lock_file = handoff_dir / "translate.lock"
    handoff_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    fd: int | None = None
    while True:
        try:
            fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode("ascii"))
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TranslateLockError(
                    f"Another translate runner holds '{lock_file}'. Wait for it to exit before retrying."
                )
            time.sleep(0.05)
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)
        try:
            lock_file.unlink(missing_ok=True)
        except OSError:
            pass


def _short_retry_feedback(exc: Exception) -> str:
    """
    Build a static, injection-safe retry hint keyed solely by validation exception class.

    Never echoes dynamic exception text, stderr, failed model response, JSON keys, or region IDs.
    """
    err_type = type(exc).__name__
    hint = _STATIC_RETRY_HINTS.get(
        err_type,
        "Previous output failed strict response validation against the required contract.",
    )
    return (
        "\n\n## Retry Validation Feedback (Previous Attempt Rejected)\n"
        f"Error class: `{err_type}`\n"
        f"Guidance: {hint}\n"
        "Return EXACTLY ONE valid JSON object matching the required schema with ALL requested region_id(s) "
        "once, exact request_id and artifact_sha256, non-empty strings, valid pronoun_updates (if any), "
        "and NO surrounding prose.\n"
    )


def _compute_handoff_guard_from_bytes(
    state: dict[str, Any],
    entry: dict[str, Any],
    *,
    req_bytes: bytes,
    prompt_bytes: bytes,
) -> dict[str, Any]:
    """Compute commit guard strictly from the exact request/prompt bytes read for execution (TR06-R1-A01)."""
    persisted_pronouns = state.get("pronoun_state") or {}
    pron_digest = hashlib.sha256(
        json.dumps(persisted_pronouns, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "artifact_sha256": state.get("artifact_sha256"),
        "request_id": entry.get("request_id"),
        "request_file": entry.get("request_file"),
        "prompt_file": entry.get("prompt_file"),
        "revision_count": int(entry.get("revision_count", 0)),
        "request_sha256": hashlib.sha256(req_bytes).hexdigest(),
        "prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "pronoun_state_sha256": pron_digest,
    }


def _default_estimate_chunk_count(artifact: RegionsArtifact) -> int:
    translatable = [
        r for r in artifact.regions
        if not r.ocr_empty
        and r.source_text.strip()
        and getattr(r, "translation_required", True)
        and r.inpaint_method != "skipped_page_number"
    ]
    return len(DialogueBoundaryChunker().split_regions(translatable))


class GenericCmdAdapter(LocalAgentAdapter):
    """
    Execute an arbitrary user-configured non-interactive AI CLI sequentially over handoff chunks.

    Composes AntigravityHandoffAdapter as the single source of truth for chunking, state.json,
    continuity, pronoun transitions, revisions, and StrictTranslationValidator checks.
    """

    def __init__(
        self,
        *,
        argv_template: Sequence[str] | None = None,
        cmd_file: str | Path | None = None,
        input_mode: str = "stdin",
        output_mode: str = "stdout",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = 1,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        pass_env: Sequence[str] = (),
        base_env: Mapping[str, str] | None = None,
        vi_pack: ViPackBundle | None = None,
        chunker: DialogueBoundaryChunker | None = None,
        pronoun_registry: PronounRelationshipRegistry | None = None,
        glossary_manager: GlossaryManager | None = None,
        handoff_adapter: AntigravityHandoffAdapter | None = None,
        adapter_name: str = "generic_cmd",
    ) -> None:
        if argv_template is not None and cmd_file is not None:
            raise ValueError("Specify either argv_template or cmd_file, not both.")
        if input_mode not in ("stdin", "file"):
            raise ValueError(f"Unsupported input_mode: {input_mode!r} (expected 'stdin' or 'file').")
        if output_mode not in ("stdout", "file"):
            raise ValueError(f"Unsupported output_mode: {output_mode!r} (expected 'stdout' or 'file').")
        timeout_val = validate_timeout_s(timeout_s)
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0 or max_retries > 3:
            raise ValueError(f"max_retries must be between 0 and 3, got {max_retries!r}.")
        max_bytes = validate_max_output_bytes(max_output_bytes)

        if cmd_file is not None:
            self._argv_template: list[str] | None = load_cmd_file(cmd_file)
        elif argv_template is not None:
            self._argv_template = validate_argv_template(argv_template)
        else:
            self._argv_template = None

        if self._argv_template is not None:
            if input_mode == "file" and "{prompt_file}" not in self._argv_template:
                raise ValueError("input_mode='file' requires '{prompt_file}' placeholder in argv template.")
            if output_mode == "file" and "{output_file}" not in self._argv_template:
                raise ValueError("output_mode='file' requires '{output_file}' placeholder in argv template.")

        self._input_mode = input_mode
        self._output_mode = output_mode
        self._timeout_s = timeout_val
        self._max_retries = int(max_retries)
        self._max_output_bytes = max_bytes
        self._pass_env = tuple(str(k) for k in pass_env)
        self._base_env = dict(base_env) if base_env is not None else None
        self._adapter_name = adapter_name
        self._handoff = handoff_adapter or AntigravityHandoffAdapter(
            vi_pack=vi_pack,
            chunker=chunker,
            pronoun_registry=pronoun_registry,
            glossary_manager=glossary_manager,
            adapter_name=adapter_name,
        )

    @property
    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name=self._adapter_name,
            mode="cli",
            supports_chunking=True,
            supports_sequential_state=True,
            implemented=True,
            notes="Non-interactive external AI CLI runner (shell=False, allowlist env, Job Object cleanup).",
        )

    def _resolve_command_template(self, env: Mapping[str, str]) -> list[str]:
        if not self._argv_template:
            raise ValueError(
                f"Adapter '{self._adapter_name}' requires --cmd-file (JSON argv list) to execute."
            )
        exe = resolve_executable(self._argv_template[0], env=env)
        return [str(exe), *self._argv_template[1:]]

    def _effective_env(self) -> tuple[dict[str, str], list[str], Mapping[str, str]]:
        host_env = self._base_env if self._base_env is not None else os.environ
        scoped, key_names = build_cli_env(base_env=host_env, pass_env=self._pass_env)
        return scoped, key_names, host_env

    def prepare_handoff(
        self,
        artifact: RegionsArtifact,
        *,
        series_dir: Path,
        chapter_id: str,
        series_reference: dict,
        lore_text: str = "",
        glossary: dict[str, str] | None = None,
        output_ns: str | None = None,
        continuity_summary: str = "",
        continuity_provenance: dict | None = None,
    ) -> list[TranslationRequest]:
        return self._handoff.prepare_handoff(
            artifact,
            series_dir=series_dir,
            chapter_id=chapter_id,
            series_reference=series_reference,
            lore_text=lore_text,
            glossary=glossary,
            output_ns=output_ns,
            continuity_summary=continuity_summary,
            continuity_provenance=continuity_provenance,
        )

    def submit_response(
        self,
        series_dir: Path,
        chapter_id: str,
        response_raw: str | dict,
        *,
        request_id: str | None = None,
        output_ns: str | None = None,
        replace: bool = False,
        expected_handoff_guard: dict[str, Any] | None = None,
    ) -> TranslationResponse:
        return self._handoff.submit_response(
            series_dir,
            chapter_id,
            response_raw,
            request_id=request_id,
            output_ns=output_ns,
            replace=replace,
            expected_handoff_guard=expected_handoff_guard,
        )

    def load_merged_translations(
        self,
        series_dir: Path,
        chapter_id: str,
        artifact: RegionsArtifact,
        *,
        output_ns: str | None = None,
    ) -> dict[str, str]:
        return self._handoff.load_merged_translations(series_dir, chapter_id, artifact, output_ns=output_ns)

    def write_effective_reading_order(
        self,
        series_dir: Path,
        chapter_id: str,
        artifact: RegionsArtifact,
        *,
        output_ns: str | None = None,
    ) -> tuple[Path, dict[str, str]]:
        return self._handoff.write_effective_reading_order(series_dir, chapter_id, artifact, output_ns=output_ns)

    def build_plan(
        self,
        artifact: RegionsArtifact,
        *,
        series_dir: Path,
        chapter_id: str,
        output_ns: str | None = None,
    ) -> dict[str, Any]:
        """Read-only execution plan for --dry-run (never creates handoff or spawns AI CLI)."""
        scoped_env, allowed_env_keys, redaction_env = self._effective_env()
        resolved_template = self._resolve_command_template(scoped_env)
        if self._input_mode == "file" and "{prompt_file}" not in resolved_template:
            raise ValueError("input_mode='file' requires '{prompt_file}' placeholder in argv template.")
        if self._output_mode == "file" and "{output_file}" not in resolved_template:
            raise ValueError("output_mode='file' requires '{output_file}' placeholder in argv template.")
        # Validate placeholder compatibility against input/output mode without exposing prompt data.
        dummy_placeholders = {
            "{prompt_file}": "<isolated_temp>/prompt.txt",
            "{request_file}": "<isolated_temp>/request.json",
            "{output_file}": "<isolated_temp>/response.json",
            "{request_id}": "<request_id>",
            "{chapter_id}": chapter_id,
            "{chunk_index}": "<chunk_index>",
            "{total_chunks}": "<total_chunks>",
        }
        render_argv(
            resolved_template,
            dummy_placeholders,
            input_mode=self._input_mode,
            output_mode=self._output_mode,
        )
        redacted_template = [
            redact_cli_text(tok, env_for_redaction=redaction_env, pass_env=self._pass_env)
            for tok in resolved_template
        ]

        state_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, "state.json"))
        if state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("artifact_sha256") != artifact.artifact_sha256:
                raise ValueError(
                    "Existing handoff/state.json artifact_sha256 does not match current regions.json."
                )
            chunks = state.get("chunks") or []
            total_chunks = len(chunks)
            pending_chunks = sum(1 for c in chunks if c.get("status") == "PENDING")
            submitted_chunks = sum(1 for c in chunks if c.get("status") == "SUBMITTED")
            handoff_exists = True
        else:
            total_chunks = _default_estimate_chunk_count(artifact)
            pending_chunks = total_chunks
            submitted_chunks = 0
            handoff_exists = False

        return {
            "status": "DRY_RUN",
            "agent": self._adapter_name,
            "executable": redacted_template[0],
            "argv_template": redacted_template,
            "input_mode": self._input_mode,
            "output_mode": self._output_mode,
            "timeout_s": self._timeout_s,
            "max_retries": self._max_retries,
            "max_output_bytes": self._max_output_bytes,
            "allowed_env_keys": allowed_env_keys,
            "handoff_exists": handoff_exists,
            "chunks_total": total_chunks,
            "chunks_submitted": submitted_chunks,
            "chunks_pending": pending_chunks,
            "note": (
                "No handoff created, no state modified, no AI CLI spawned. "
                "GenericCmdAdapter runs trusted user-configured executables (not an OS filesystem sandbox)."
            ),
        }

    def run_pending_chunks(
        self,
        series_dir: Path,
        chapter_id: str,
        artifact: RegionsArtifact,
        *,
        output_ns: str | None = None,
        verify_source_fn: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        """
        Execute all remaining PENDING handoff chunks sequentially via the configured AI CLI.

        Assumes caller holds translate.lock (or caller lets pipeline hold it around prepare+run).
        Never holds handoff/state.lock while waiting for the subprocess.
        """
        scoped_env, allowed_env_keys, redaction_env = self._effective_env()
        resolved_template = self._resolve_command_template(scoped_env)

        state = self._handoff._load_state(series_dir, chapter_id, output_ns)
        if state.get("artifact_sha256") != artifact.artifact_sha256:
            raise ValueError(
                "Handoff state artifact_sha256 does not match current regions.json — refusing to run."
            )

        chunks_total = len(state["chunks"])
        skipped_submitted = sum(1 for c in state["chunks"] if c["status"] == "SUBMITTED")
        executed_ids: list[str] = []
        attempts_total = 0

        while True:
            state = self._handoff._load_state(series_dir, chapter_id, output_ns)
            if state.get("artifact_sha256") != artifact.artifact_sha256:
                raise ValueError("Handoff state artifact_sha256 mismatch during translate loop.")

            next_pending = next((c for c in state["chunks"] if c["status"] == "PENDING"), None)
            if next_pending is None:
                break

            req_id = str(next_pending["request_id"])
            chunk_idx = int(next_pending["chunk_index"])
            req_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, next_pending["request_file"]))
            prompt_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, next_pending["prompt_file"]))
            # Read request and prompt bytes ONCE and bind guard SHA-256 directly to those exact bytes (TR06-R1-A01).
            req_bytes = req_path.read_bytes()
            prompt_bytes = prompt_path.read_bytes()
            base_prompt = prompt_bytes.decode("utf-8")
            guard = _compute_handoff_guard_from_bytes(
                state,
                next_pending,
                req_bytes=req_bytes,
                prompt_bytes=prompt_bytes,
            )

            uses_request_file = "{request_file}" in resolved_template
            retry_hint = ""
            last_exc: Exception | None = None
            committed = False

            for attempt in range(self._max_retries + 1):
                attempts_total += 1
                # Always verify source integrity BEFORE every attempt (TR06-R1-A08).
                if verify_source_fn is not None:
                    verify_source_fn()
                attempt_prompt = base_prompt + retry_hint
                attempt_dir = create_isolated_attempt_dir(prefix="kannimy-cli-")
                try:
                    temp_prompt_path = attempt_dir / "prompt.txt"
                    temp_req_path = attempt_dir / "request.json"
                    temp_out_path = attempt_dir / "response.json"

                    if self._input_mode == "file":
                        temp_prompt_path.write_text(attempt_prompt, encoding="utf-8")
                    if uses_request_file:
                        temp_req_path.write_bytes(req_bytes)

                    placeholders = {
                        "{prompt_file}": str(temp_prompt_path) if self._input_mode == "file" else "",
                        "{request_file}": str(temp_req_path) if uses_request_file else "",
                        "{output_file}": str(temp_out_path) if self._output_mode == "file" else "",
                        "{request_id}": req_id,
                        "{chapter_id}": chapter_id,
                        "{chunk_index}": str(chunk_idx),
                        "{total_chunks}": str(chunks_total),
                    }
                    argv = render_argv(
                        resolved_template,
                        placeholders,
                        input_mode=self._input_mode,
                        output_mode=self._output_mode,
                    )

                    sub_exc: BaseException | None = None
                    result = None
                    try:
                        result = run_isolated_subprocess(
                            argv,
                            env=scoped_env,
                            cwd=attempt_dir,
                            stdin_text=attempt_prompt if self._input_mode == "stdin" else None,
                            output_mode=self._output_mode,
                            output_file=temp_out_path if self._output_mode == "file" else None,
                            timeout_s=self._timeout_s,
                            max_output_bytes=self._max_output_bytes,
                            secret_env_for_redaction=redaction_env,
                            pass_env=self._pass_env,
                        )
                    except BaseException as exc:
                        sub_exc = exc

                    # Always verify source integrity AFTER subprocess exits — EVEN on failure paths (TR06-R1-A08).
                    if verify_source_fn is not None:
                        verify_source_fn()
                    if sub_exc is not None:
                        raise sub_exc
                    assert result is not None

                    try:
                        self.submit_response(
                            series_dir,
                            chapter_id,
                            result.output_text,
                            request_id=req_id,
                            output_ns=output_ns,
                            expected_handoff_guard=guard,
                        )
                        committed = True
                        executed_ids.append(req_id)
                        break
                    except (TranslationValidationError, PronounTransitionRejectedError) as exc:
                        redacted_err = redact_cli_text(
                            str(exc),
                            env_for_redaction=redaction_env,
                            pass_env=self._pass_env,
                        )
                        safe_exc = type(exc)(redacted_err)
                        last_exc = safe_exc
                        if attempt < self._max_retries:
                            retry_hint = _short_retry_feedback(exc)
                            continue
                        raise safe_exc from None
                finally:
                    _safe_rmtree(attempt_dir)

            if not committed and last_exc is not None:
                raise last_exc

        final_state = self._handoff._load_state(series_dir, chapter_id, output_ns)
        pending_remaining = sum(1 for c in final_state["chunks"] if c["status"] == "PENDING")
        return {
            "status": "OK",
            "agent": self._adapter_name,
            "executable": resolved_template[0],
            "chunks_total": len(final_state["chunks"]),
            "chunks_skipped_submitted": skipped_submitted,
            "chunks_executed": len(executed_ids),
            "pending_remaining": pending_remaining,
            "attempts_total": attempts_total,
            "request_ids_executed": executed_ids,
            "allowed_env_keys": allowed_env_keys,
        }
