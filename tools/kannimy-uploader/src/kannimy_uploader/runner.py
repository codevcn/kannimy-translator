"""Provider-agnostic Unified Upload Flow orchestrator for 1 or N chapters.

Boundary invariant: this module stays strictly decoupled from archive formats,
external service CLIs, and transport-specific status codes.
"""

from __future__ import annotations

from pathlib import Path

from kannimy_uploader.backends.subprocess_runner import redact_secrets, redact_value
from kannimy_uploader.contracts import (
    BatchSummary,
    BatchUploadResult,
    ChapterSelection,
    ChapterUploadResult,
    DestinationUploadRecord,
    PreparedArtifact,
    UploadDestination,
    UploadOptions,
    UploadProvider,
    UploadResult,
    ValidatedChapter,
)
from kannimy_uploader.errors import (
    EXIT_AUTH,
    EXIT_INVALID,
    EXIT_OK,
    EXIT_REJECTED,
    EXIT_RUNTIME,
    EXIT_UNCERTAIN,
    InvalidArgumentError,
    PreUploadGateError,
    UncertainStateError,
    UploaderError,
)
from kannimy_uploader.integrity import compute_sha256, format_decimal_number
from kannimy_uploader.ledger import (
    chapter_upload_lock,
    load_upload_state,
    make_or_update_record,
    save_upload_state,
    staging_dir_for,
    utc_now_iso,
)
from kannimy_uploader.paths import ensure_contained_path, is_symlink_or_reparse_point
from kannimy_uploader.preflight import resolve_selected_chapters, validate_chapter_for_upload
from kannimy_uploader.registry import UploadRegistry

_PENDING_SCAN_STATES = frozenset({"pending", "queued", "running", "in_progress"})
_CLEAR_SESSION_ID_REASONS = frozenset({"tainted_session_id", "invalid_session_id"})
_EXIT_UPDATE_AVAILABLE = 10


def _is_unsafe_session_id(uid: object) -> bool:
    if not isinstance(uid, str):
        return True
    if not uid.strip() or uid != uid.strip() or uid.startswith("-"):
        return True
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in uid):
        return True
    return redact_secrets(uid) != uid


def _session_id_unsafe_for_provider(provider: UploadProvider, uid: object) -> bool:
    """Delegate to provider secret-aware validator when available, plus generic hygiene checks."""
    validator = getattr(provider, "is_session_id_unsafe", None)
    if callable(validator):
        if bool(validator(uid)):
            return True
    return _is_unsafe_session_id(uid)


def _scrub_for_provider(provider: UploadProvider, value: object):
    scrubber = getattr(provider, "redact_for_display", None)
    if callable(scrubber):
        return scrubber(value)
    return redact_value(value)


def _summarize(results: list[ChapterUploadResult]) -> BatchSummary:
    counts = {
        "planned": 0,
        "uploaded": 0,
        "duplicate": 0,
        "skipped": 0,
        "failed": 0,
        "uncertain": 0,
        "not_attempted": 0,
    }
    for r in results:
        key = r.status.lower()
        if key in counts:
            counts[key] += 1
    return BatchSummary(requested=len(results), **counts)


def _compute_batch_outcome(
    results: list[ChapterUploadResult],
    *,
    dry_run: bool,
    gate_failed: bool,
    error_exits: list[int],
) -> tuple[str, int]:
    if gate_failed:
        return "GATE_FAILED", EXIT_INVALID
    if dry_run:
        return "DRY_RUN", EXIT_OK
    summary = _summarize(results)
    # Preserve specific exit codes (6 > 3 > 10 > 4 > 2 > 1) even when earlier chapters succeeded!
    if summary.uncertain > 0:
        return "UNCERTAIN", EXIT_UNCERTAIN
    succeeded = summary.uploaded + summary.duplicate + summary.skipped
    if summary.failed == 0 and summary.not_attempted == 0:
        return "OK", EXIT_OK
    prioritized_exit = EXIT_RUNTIME
    for code in (EXIT_UNCERTAIN, EXIT_AUTH, _EXIT_UPDATE_AVAILABLE, EXIT_REJECTED, EXIT_INVALID):
        if code in error_exits:
            prioritized_exit = code
            break
    if succeeded > 0:
        return "PARTIAL_FAILURE", prioritized_exit
    return "FAILED", prioritized_exit


def _matches_completed_record(
    record: DestinationUploadRecord,
    chapter: ValidatedChapter,
    staging_dir: Path,
) -> bool:
    if record.status not in ("UPLOADED", "DUPLICATE"):
        return False
    if record.scan_status and record.scan_status.lower() in _PENDING_SCAN_STATES:
        return False
    if (
        record.source_artifact_sha256 != chapter.artifact_sha256
        or record.handoff_revision_sha256 != chapter.handoff_revision_sha256
        or record.input_fingerprint != chapter.input_fingerprint
    ):
        return False
    if not record.archive_sha256:
        return False
    if record.archive_pruned is True:
        return True
    if not record.archive_relative_path:
        # Never infer intentional prune from archive_relative_path=None without explicit archive_pruned=True!
        return False
    try:
        arc_path = ensure_contained_path(staging_dir, record.archive_relative_path, label="cached archive")
    except UploaderError:
        return False
    if not arc_path.is_file() or is_symlink_or_reparse_point(arc_path):
        return False
    return compute_sha256(arc_path).lower() == record.archive_sha256.lower()


def _resolve_cached_artifact(
    provider: UploadProvider,
    chapter: ValidatedChapter,
    record: DestinationUploadRecord,
    staging_dir: Path,
) -> PreparedArtifact | None:
    if not record.archive_relative_path or not record.archive_sha256:
        return None
    if record.input_fingerprint != chapter.input_fingerprint:
        return None
    try:
        arc_path = ensure_contained_path(staging_dir, record.archive_relative_path, label="cached archive")
        if not arc_path.is_file() or is_symlink_or_reparse_point(arc_path):
            return None
        art = PreparedArtifact(
            provider_id=provider.provider_id,
            artifact_path=arc_path,
            relative_path=record.archive_relative_path,
            archive_sha256=record.archive_sha256.lower(),
            size_bytes=arc_path.stat().st_size,
            page_count=chapter.page_count,
            has_cover=chapter.has_cover,
        )
        provider.verify_artifact(chapter, art)
        return art
    except Exception:
        return None


def _safe_prune_archive(staging_dir: Path, rel_path: str | None) -> bool:
    if not rel_path:
        return False
    try:
        target = ensure_contained_path(staging_dir, rel_path, label="prune archive")
        if target.is_file() and not is_symlink_or_reparse_point(target):
            target.unlink()
            return True
    except Exception:
        return False
    return False


def _result_to_chapter_status(res: UploadResult) -> str:
    if res.status == "UPLOADED":
        return "UPLOADED"
    if res.status == "DUPLICATE":
        return "DUPLICATE"
    if res.status == "UNCERTAIN":
        return "UNCERTAIN"
    return "FAILED"


def run_unified_upload(
    registry: UploadRegistry,
    *,
    service: str,
    selection: ChapterSelection,
    server: str | None,
    profile: str | None,
    target: str | None,
    options: UploadOptions,
    resume_only: bool = False,
) -> BatchUploadResult:
    """Execute the single Unified Upload Flow for 1 or N chapters (or resume existing sessions)."""
    provider = registry.get(service)
    if options.overwrite and not provider.capabilities.supports_overwrite:
        raise InvalidArgumentError(f"Service '{provider.provider_id}' does not support --overwrite.")

    selected, warnings = resolve_selected_chapters(selection)

    # Upfront fail-closed Pre-Upload Gate across ALL selected chapters.
    validated: list[ValidatedChapter] = []
    gate_results: list[ChapterUploadResult] = []
    gate_failed = False

    for cid, ch_num in selected:
        num_str = format_decimal_number(ch_num)
        try:
            vc = validate_chapter_for_upload(
                selection.series_dir,
                cid,
                selection.output_ns,
                allow_needs_review=options.allow_needs_review,
            )
            validated.append(vc)
            gate_results.append(
                ChapterUploadResult(
                    chapter_id=cid,
                    chapter_number=vc.chapter_number,
                    status="PLANNED",
                    preserved_region_count=vc.preserved_region_count,
                    needs_review_count=vc.needs_review_count,
                    warnings=list(vc.warnings),
                )
            )
        except PreUploadGateError as exc:
            gate_failed = True
            gate_results.append(
                ChapterUploadResult(
                    chapter_id=cid,
                    chapter_number=num_str,
                    status="FAILED",
                    reason_code=exc.reason_code,
                    message=redact_secrets(exc.message),
                    needs_review_count=int(exc.details.get("needs_review_count", 0)),
                )
            )

    if gate_failed:
        return BatchUploadResult(
            service=provider.provider_id,
            status="GATE_FAILED",
            output_ns=selection.output_ns,
            warnings=warnings,
            summary=_summarize(gate_results),
            results=gate_results,
            exit_code=EXIT_INVALID,
        )

    # Dry-run: read-only, zero ledger writes, zero packing, zero network; FAIL if destination cannot be resolved!
    if options.dry_run:
        try:
            dest = provider.resolve_destination(
                server=server, profile=profile, target=target, require_target=True
            )
        except UploaderError as exc:
            for r in gate_results:
                r.status = "FAILED"
                r.reason_code = "destination_unresolved"
                r.message = redact_secrets(exc.message)
            return BatchUploadResult(
                service=provider.provider_id,
                status="GATE_FAILED",
                output_ns=selection.output_ns,
                warnings=warnings,
                summary=_summarize(gate_results),
                results=gate_results,
                exit_code=EXIT_INVALID,
            )
        dest_key = dest.destination_key()
        dest_summary = {
            "server": dest.server,
            "profile": dest.profile,
            "target_id": dest.target_id,
        }
        for r in gate_results:
            r.destination_key = dest_key
        return BatchUploadResult(
            service=provider.provider_id,
            status="DRY_RUN",
            output_ns=selection.output_ns,
            destination_key=dest_key,
            destination_summary=dest_summary,
            warnings=warnings,
            summary=_summarize(gate_results),
            results=gate_results,
            exit_code=EXIT_OK,
        )

    destination: UploadDestination = provider.resolve_destination(
        server=server, profile=profile, target=target, require_target=True
    )
    dest_key = destination.destination_key()
    dest_summary = {
        "server": destination.server,
        "profile": destination.profile,
        "target_id": destination.target_id,
    }

    final_results: list[ChapterUploadResult] = []
    error_exits: list[int] = []
    halted = False

    for vc in validated:
        if halted:
            final_results.append(
                ChapterUploadResult(
                    chapter_id=vc.chapter_id,
                    chapter_number=vc.chapter_number,
                    status="NOT_ATTEMPTED",
                    reason_code="batch_stopped",
                    destination_key=dest_key,
                    preserved_region_count=vc.preserved_region_count,
                    needs_review_count=vc.needs_review_count,
                    warnings=list(vc.warnings),
                )
            )
            continue

        try:
            ch_res, stop_batch, err_exit = _execute_single_chapter(
                provider=provider,
                chapter=vc,
                destination=destination,
                dest_key=dest_key,
                options=options,
                resume_only=resume_only,
            )
        except Exception as exc:
            # Never lose completed results[] of earlier chapters on an unexpected exception!
            ch_res = ChapterUploadResult(
                chapter_id=vc.chapter_id,
                chapter_number=vc.chapter_number,
                status="UNCERTAIN",
                reason_code="unexpected_exception",
                message=redact_secrets(f"Unexpected error: {exc}"),
                destination_key=dest_key,
                preserved_region_count=vc.preserved_region_count,
                needs_review_count=vc.needs_review_count,
                warnings=list(vc.warnings),
            )
            stop_batch = True
            err_exit = EXIT_UNCERTAIN

        final_results.append(ch_res)
        if err_exit is not None:
            error_exits.append(int(err_exit))
        if stop_batch:
            halted = True

    batch_status, exit_code = _compute_batch_outcome(
        final_results,
        dry_run=False,
        gate_failed=False,
        error_exits=error_exits,
    )
    return BatchUploadResult(
        service=provider.provider_id,
        status=batch_status,  # type: ignore[arg-type]
        output_ns=selection.output_ns,
        destination_key=dest_key,
        destination_summary=dest_summary,
        warnings=warnings,
        summary=_summarize(final_results),
        results=final_results,
        exit_code=exit_code,
    )


def _execute_single_chapter(
    *,
    provider: UploadProvider,
    chapter: ValidatedChapter,
    destination: UploadDestination,
    dest_key: str,
    options: UploadOptions,
    resume_only: bool,
) -> tuple[ChapterUploadResult, bool, int | None]:
    staging_dir = staging_dir_for(
        chapter.series_dir, chapter.chapter_id, chapter.output_ns, provider.provider_id, dest_key
    )
    try:
        with chapter_upload_lock(chapter.series_dir, chapter.chapter_id, chapter.output_ns):
            fresh = validate_chapter_for_upload(
                chapter.series_dir,
                chapter.chapter_id,
                chapter.output_ns,
                allow_needs_review=options.allow_needs_review,
            )
            # Refuse mutation if input changed between upfront batch gate and lock acquisition!
            if fresh.input_fingerprint != chapter.input_fingerprint:
                return (
                    ChapterUploadResult(
                        chapter_id=fresh.chapter_id,
                        chapter_number=fresh.chapter_number,
                        status="FAILED",
                        reason_code="input_changed_during_run",
                        message="Chapter inputs changed after batch Pre-Upload Gate; aborting before mutation.",
                        destination_key=dest_key,
                        preserved_region_count=fresh.preserved_region_count,
                        needs_review_count=fresh.needs_review_count,
                        warnings=list(fresh.warnings),
                    ),
                    True,
                    EXIT_INVALID,
                )

            state = load_upload_state(
                fresh.series_dir,
                fresh.chapter_id,
                fresh.output_ns,
                provider_id=provider.provider_id,
                series_slug=fresh.series_slug,
            )
            existing = state.destinations.get(dest_key)

            # Validate ANY stored upload_id against active provider secrets BEFORE any early return or ledger echo!
            if existing is not None and existing.upload_id is not None and _session_id_unsafe_for_provider(provider, existing.upload_id):
                msg = "Ledger upload_id is malformed or contains sensitive secret material; cleared and promoted to UNCERTAIN."
                prom = existing.model_copy(
                    update={
                        "status": "UNCERTAIN",
                        "upload_id": None,
                        "last_error": msg,
                        "updated_at": utc_now_iso(),
                    }
                )
                state = make_or_update_record(state, destination_key=dest_key, record=prom)
                save_upload_state(fresh.series_dir, state)
                return (
                    ChapterUploadResult(
                        chapter_id=fresh.chapter_id,
                        chapter_number=fresh.chapter_number,
                        status="UNCERTAIN",
                        reason_code="tainted_session_id",
                        message=msg,
                        archive_sha256=existing.archive_sha256,
                        upload_id=None,
                        destination_key=dest_key,
                        preserved_region_count=fresh.preserved_region_count,
                        needs_review_count=fresh.needs_review_count,
                        warnings=list(fresh.warnings),
                    ),
                    True,
                    EXIT_UNCERTAIN,
                )

            # Explicit state transition table for every LedgerStatus:
            if existing is not None:
                # A. Completed states (UPLOADED / DUPLICATE)
                if existing.status in ("UPLOADED", "DUPLICATE"):
                    if _matches_completed_record(existing, fresh, staging_dir):
                        reason = "already_duplicate" if existing.status == "DUPLICATE" else "already_uploaded"
                        return (
                            ChapterUploadResult(
                                chapter_id=fresh.chapter_id,
                                chapter_number=fresh.chapter_number,
                                status="SKIPPED",
                                reason_code=reason,
                                archive_sha256=existing.archive_sha256,
                                upload_id=existing.upload_id,
                                destination_key=dest_key,
                                scan_status=existing.scan_status,
                                preserved_region_count=fresh.preserved_region_count,
                                needs_review_count=fresh.needs_review_count,
                                warnings=list(fresh.warnings),
                                remote_receipt=existing.remote_receipt,
                            ),
                            False,
                            None,
                        )
                    if not options.overwrite:
                        return (
                            ChapterUploadResult(
                                chapter_id=fresh.chapter_id,
                                chapter_number=fresh.chapter_number,
                                status="FAILED",
                                reason_code="completed_record_mismatch",
                                message="Existing completed record does not match current inputs/archive. Pass --overwrite only after user approval.",
                                archive_sha256=existing.archive_sha256,
                                upload_id=existing.upload_id,
                                destination_key=dest_key,
                                preserved_region_count=fresh.preserved_region_count,
                                needs_review_count=fresh.needs_review_count,
                                warnings=list(fresh.warnings),
                            ),
                            not options.continue_on_error,
                            EXIT_REJECTED,
                        )

                # B. UNCERTAIN -> never auto-retry!
                elif existing.status == "UNCERTAIN":
                    return (
                        ChapterUploadResult(
                            chapter_id=fresh.chapter_id,
                            chapter_number=fresh.chapter_number,
                            status="UNCERTAIN",
                            reason_code="uncertain_state_requires_reconcile",
                            message=existing.last_error or "Previous upload outcome is uncertain; reconcile before retrying.",
                            archive_sha256=existing.archive_sha256,
                            upload_id=existing.upload_id,
                            destination_key=dest_key,
                            preserved_region_count=fresh.preserved_region_count,
                            needs_review_count=fresh.needs_review_count,
                            warnings=list(fresh.warnings),
                        ),
                        True,
                        EXIT_UNCERTAIN,
                    )

                # C. CONFLICT -> block blind re-upload unless explicit --overwrite!
                elif existing.status == "CONFLICT" and not options.overwrite:
                    return (
                        ChapterUploadResult(
                            chapter_id=fresh.chapter_id,
                            chapter_number=fresh.chapter_number,
                            status="FAILED",
                            reason_code="remote_conflict",
                            message=existing.last_error or "Previous attempt hit remote conflict; confirm before passing --overwrite.",
                            archive_sha256=existing.archive_sha256,
                            upload_id=existing.upload_id,
                            destination_key=dest_key,
                            preserved_region_count=fresh.preserved_region_count,
                            needs_review_count=fresh.needs_review_count,
                            warnings=list(fresh.warnings),
                        ),
                        not options.continue_on_error,
                        EXIT_REJECTED,
                    )

                # C2. FAILED_PERMANENT after remote acceptance/scan failure -> NEVER blind re-upload!
                elif existing.status == "FAILED_PERMANENT" and (
                    existing.upload_id
                    or existing.remote_receipt is not None
                    or existing.scan_status is not None
                ):
                    msg = (
                        existing.last_error
                        or "Previous upload reached remote state before failing (e.g. scan_failed); reconcile before re-uploading."
                    )
                    return (
                        ChapterUploadResult(
                            chapter_id=fresh.chapter_id,
                            chapter_number=fresh.chapter_number,
                            status="UNCERTAIN",
                            reason_code="scan_failed_requires_reconcile",
                            message=msg,
                            archive_sha256=existing.archive_sha256,
                            upload_id=existing.upload_id,
                            destination_key=dest_key,
                            scan_status=existing.scan_status,
                            preserved_region_count=fresh.preserved_region_count,
                            needs_review_count=fresh.needs_review_count,
                            warnings=list(fresh.warnings),
                            remote_receipt=existing.remote_receipt,
                        ),
                        True,
                        EXIT_UNCERTAIN,
                    )

                # C3. UPLOADING left behind (crash or failed final ledger commit) -> UNCERTAIN, never auto-resume!
                elif existing.status == "UPLOADING":
                    msg = "Previous attempt interrupted in UPLOADING or failed final ledger commit; reconcile before resuming or re-uploading."
                    prom = existing.model_copy(
                        update={"status": "UNCERTAIN", "last_error": msg, "updated_at": utc_now_iso()}
                    )
                    state = make_or_update_record(state, destination_key=dest_key, record=prom)
                    save_upload_state(fresh.series_dir, state)
                    return (
                        ChapterUploadResult(
                            chapter_id=fresh.chapter_id,
                            chapter_number=fresh.chapter_number,
                            status="UNCERTAIN",
                            reason_code="interrupted_upload_uncertain",
                            message=msg,
                            archive_sha256=existing.archive_sha256,
                            upload_id=existing.upload_id,
                            destination_key=dest_key,
                            preserved_region_count=fresh.preserved_region_count,
                            needs_review_count=fresh.needs_review_count,
                            warnings=list(fresh.warnings),
                        ),
                        True,
                        EXIT_UNCERTAIN,
                    )

                # D. Resumable session states (SESSION_OPEN, SCAN_PENDING, FAILED_RETRYABLE with upload_id)
                elif existing.status in ("SESSION_OPEN", "SCAN_PENDING") or (
                    existing.status == "FAILED_RETRYABLE" and existing.upload_id
                ):
                    if not existing.upload_id:
                        msg = f"Ledger state '{existing.status}' has no upload_id; promoting to UNCERTAIN (no blind re-upload)."
                        prom = existing.model_copy(
                            update={"status": "UNCERTAIN", "last_error": msg, "updated_at": utc_now_iso()}
                        )
                        state = make_or_update_record(state, destination_key=dest_key, record=prom)
                        save_upload_state(fresh.series_dir, state)
                        return (
                            ChapterUploadResult(
                                chapter_id=fresh.chapter_id,
                                chapter_number=fresh.chapter_number,
                                status="UNCERTAIN",
                                reason_code="session_missing_upload_id",
                                message=msg,
                                archive_sha256=existing.archive_sha256,
                                destination_key=dest_key,
                                preserved_region_count=fresh.preserved_region_count,
                                needs_review_count=fresh.needs_review_count,
                                warnings=list(fresh.warnings),
                            ),
                            True,
                            EXIT_UNCERTAIN,
                        )
                    if bool(options.overwrite) != bool(existing.overwrite_requested):
                        return (
                            ChapterUploadResult(
                                chapter_id=fresh.chapter_id,
                                chapter_number=fresh.chapter_number,
                                status="FAILED",
                                reason_code="resume_overwrite_mismatch",
                                message="Cannot change --overwrite semantics while resuming an existing upload session.",
                                archive_sha256=existing.archive_sha256,
                                upload_id=existing.upload_id,
                                destination_key=dest_key,
                                preserved_region_count=fresh.preserved_region_count,
                                needs_review_count=fresh.needs_review_count,
                                warnings=list(fresh.warnings),
                            ),
                            True,
                            EXIT_INVALID,
                        )
                    cached = _resolve_cached_artifact(provider, fresh, existing, staging_dir)
                    if cached is None:
                        msg = f"Resumable state '{existing.status}' exists, but verified staged archive is missing or changed."
                        return (
                            ChapterUploadResult(
                                chapter_id=fresh.chapter_id,
                                chapter_number=fresh.chapter_number,
                                status="UNCERTAIN",
                                reason_code="session_archive_missing",
                                message=msg,
                                archive_sha256=existing.archive_sha256,
                                upload_id=existing.upload_id,
                                destination_key=dest_key,
                                preserved_region_count=fresh.preserved_region_count,
                                needs_review_count=fresh.needs_review_count,
                                warnings=list(fresh.warnings),
                            ),
                            True,
                            EXIT_UNCERTAIN,
                        )
                    # Commit UPLOADING atomically before resuming remote session!
                    uploading_rec = existing.model_copy(
                        update={
                            "status": "UPLOADING",
                            "attempt_count": existing.attempt_count + 1,
                            "updated_at": utc_now_iso(),
                        }
                    )
                    state = make_or_update_record(state, destination_key=dest_key, record=uploading_rec)
                    save_upload_state(fresh.series_dir, state)
                    provider.verify_artifact(fresh, cached)
                    try:
                        outcome = provider.resume(uploading_rec, cached.artifact_path, destination, options)
                    except UncertainStateError as exc:
                        clear_uid = exc.reason_code in _CLEAR_SESSION_ID_REASONS
                        outcome = UploadResult(
                            status="UNCERTAIN",
                            upload_id=None if clear_uid else uploading_rec.upload_id,
                            archive_sha256=uploading_rec.archive_sha256,
                            reason_code=exc.reason_code,
                            message=_scrub_for_provider(provider, exc.message),
                            global_stop=True,
                            exit_code=EXIT_UNCERTAIN,
                        )
                    return _finalize_outcome(
                        provider=provider,
                        fresh=fresh,
                        state=state,
                        record=uploading_rec,
                        dest_key=dest_key,
                        staging_dir=staging_dir,
                        outcome=outcome,
                        options=options,
                    )

            if resume_only:
                return (
                    ChapterUploadResult(
                        chapter_id=fresh.chapter_id,
                        chapter_number=fresh.chapter_number,
                        status="FAILED",
                        reason_code="no_open_session",
                        message="No resumable session exists for this destination.",
                        destination_key=dest_key,
                        preserved_region_count=fresh.preserved_region_count,
                        needs_review_count=fresh.needs_review_count,
                        warnings=list(fresh.warnings),
                    ),
                    not options.continue_on_error,
                    EXIT_INVALID,
                )

            # Fresh upload path (reuse verified PACKED archive if fingerprint matches).
            artifact: PreparedArtifact | None = None
            if existing is not None:
                artifact = _resolve_cached_artifact(provider, fresh, existing, staging_dir)

            if artifact is None:
                artifact = provider.prepare(fresh, staging_dir, timeout_s=options.timeout_pack_s)
                provider.verify_artifact(fresh, artifact)

            now = utc_now_iso()
            base_rec = DestinationUploadRecord(
                destination_key=dest_key,
                provider_id=provider.provider_id,
                server=destination.server,
                profile=destination.profile,
                target_id=destination.target_id,
                series_slug=fresh.series_slug,
                chapter_id=fresh.chapter_id,
                chapter_number=fresh.chapter_number,
                output_ns=fresh.output_ns,
                source_artifact_sha256=fresh.artifact_sha256,
                handoff_revision_sha256=fresh.handoff_revision_sha256,
                input_fingerprint=fresh.input_fingerprint,
                archive_sha256=artifact.archive_sha256,
                archive_size_bytes=artifact.size_bytes,
                archive_relative_path=artifact.relative_path,
                archive_pruned=False,
                overwrite_requested=bool(options.overwrite),
                upload_id=None,
                status="PACKED",
                scan_status=None,
                remote_receipt=None,
                last_error=None,
                attempt_count=existing.attempt_count if existing is not None else 0,
                created_at=existing.created_at if existing is not None else now,
                updated_at=now,
            )
            state = make_or_update_record(state, destination_key=dest_key, record=base_rec)
            save_upload_state(fresh.series_dir, state)

            # Commit UPLOADING atomically BEFORE invoking remote mutation!
            uploading_rec = base_rec.model_copy(
                update={
                    "status": "UPLOADING",
                    "attempt_count": base_rec.attempt_count + 1,
                    "updated_at": utc_now_iso(),
                }
            )
            state = make_or_update_record(state, destination_key=dest_key, record=uploading_rec)
            save_upload_state(fresh.series_dir, state)

            provider.verify_artifact(fresh, artifact)
            try:
                outcome = provider.upload(artifact, destination, options)
            except UncertainStateError as exc:
                outcome = UploadResult(
                    status="UNCERTAIN",
                    archive_sha256=uploading_rec.archive_sha256,
                    reason_code=exc.reason_code,
                    message=redact_secrets(exc.message),
                    global_stop=True,
                    exit_code=EXIT_UNCERTAIN,
                )
            return _finalize_outcome(
                provider=provider,
                fresh=fresh,
                state=state,
                record=uploading_rec,
                dest_key=dest_key,
                staging_dir=staging_dir,
                outcome=outcome,
                options=options,
            )

    except UncertainStateError as exc:
        return (
            ChapterUploadResult(
                chapter_id=chapter.chapter_id,
                chapter_number=chapter.chapter_number,
                status="UNCERTAIN",
                reason_code=exc.reason_code,
                message=redact_secrets(exc.message),
                destination_key=dest_key,
                preserved_region_count=chapter.preserved_region_count,
                needs_review_count=chapter.needs_review_count,
                warnings=list(chapter.warnings),
            ),
            True,
            EXIT_UNCERTAIN,
        )
    except UploaderError as exc:
        stop_batch = exc.global_stop or (not options.continue_on_error)
        return (
            ChapterUploadResult(
                chapter_id=chapter.chapter_id,
                chapter_number=chapter.chapter_number,
                status="FAILED",
                reason_code=exc.reason_code,
                message=redact_secrets(exc.message),
                destination_key=dest_key,
                preserved_region_count=chapter.preserved_region_count,
                needs_review_count=chapter.needs_review_count,
                warnings=list(chapter.warnings),
            ),
            stop_batch,
            exc.exit_code,
        )


def _finalize_outcome(
    *,
    provider: UploadProvider,
    fresh: ValidatedChapter,
    state,
    record: DestinationUploadRecord,
    dest_key: str,
    staging_dir: Path,
    outcome: UploadResult,
    options: UploadOptions,
) -> tuple[ChapterUploadResult, bool, int | None]:
    safe_msg = str(_scrub_for_provider(provider, outcome.message)) if outcome.message else None
    safe_receipt = _scrub_for_provider(provider, outcome.remote_receipt) if outcome.remote_receipt is not None else None

    # Never call redact_secrets() to turn an unsafe/tainted upload_id into a fake resumable identifier!
    if outcome.reason_code in _CLEAR_SESSION_ID_REASONS:
        safe_uid: str | None = None
    elif outcome.upload_id is not None:
        if _session_id_unsafe_for_provider(provider, outcome.upload_id):
            outcome = outcome.model_copy(
                update={
                    "status": "UNCERTAIN",
                    "upload_id": None,
                    "reason_code": "tainted_session_id",
                    "message": "Upload session ID was malformed or contained sensitive secret material; cleared and halted.",
                    "global_stop": True,
                    "exit_code": EXIT_UNCERTAIN,
                }
            )
            safe_msg = outcome.message
            safe_uid = None
        else:
            safe_uid = outcome.upload_id
    else:
        safe_uid = (
            None
            if (record.upload_id is not None and _session_id_unsafe_for_provider(provider, record.upload_id))
            else record.upload_id
        )

    # Step 1: ALWAYS commit durable final ledger FIRST (keeping archive_relative_path intact!).
    final_rec = record.model_copy(
        update={
            "status": outcome.status,
            "upload_id": safe_uid,
            "archive_pruned": False,
            "scan_status": outcome.scan_status,
            "remote_receipt": safe_receipt,
            "last_error": safe_msg if outcome.status not in ("UPLOADED", "DUPLICATE") else None,
            "updated_at": utc_now_iso(),
        }
    )
    updated_state = make_or_update_record(state, destination_key=dest_key, record=final_rec)
    try:
        save_upload_state(fresh.series_dir, updated_state)
    except Exception as exc:
        # Archive stays untouched on disk; report UNCERTAIN so caller reconciles before retrying!
        return (
            ChapterUploadResult(
                chapter_id=fresh.chapter_id,
                chapter_number=fresh.chapter_number,
                status="UNCERTAIN",
                reason_code="ledger_commit_failed",
                message=redact_secrets(f"Remote call finished ({outcome.status}), but final ledger write failed: {exc}"),
                archive_sha256=record.archive_sha256,
                upload_id=safe_uid,
                destination_key=dest_key,
                scan_status=outcome.scan_status,
                preserved_region_count=fresh.preserved_region_count,
                needs_review_count=fresh.needs_review_count,
                warnings=list(fresh.warnings),
                remote_receipt=safe_receipt,
            ),
            True,
            EXIT_UNCERTAIN,
        )

    # Step 2: ONLY after durable commit succeeds, optionally prune archive and commit prune metadata separately!
    if not options.keep_pack and outcome.status in ("UPLOADED", "DUPLICATE"):
        if _safe_prune_archive(staging_dir, final_rec.archive_relative_path):
            pruned_rec = final_rec.model_copy(
                update={
                    "archive_relative_path": None,
                    "archive_pruned": True,
                    "updated_at": utc_now_iso(),
                }
            )
            try:
                pruned_state = make_or_update_record(updated_state, destination_key=dest_key, record=pruned_rec)
                save_upload_state(fresh.series_dir, pruned_state)
                final_rec = pruned_rec
            except Exception as exc:
                # Non-fatal to remote state, keep warning cleanly!
                fresh_warn = [*fresh.warnings, redact_secrets(f"PRUNE_LEDGER_UPDATE_FAILED: {exc}")]
                return (
                    ChapterUploadResult(
                        chapter_id=fresh.chapter_id,
                        chapter_number=fresh.chapter_number,
                        status=_result_to_chapter_status(outcome),  # type: ignore[arg-type]
                        reason_code=outcome.reason_code,
                        message=safe_msg,
                        archive_sha256=final_rec.archive_sha256,
                        upload_id=safe_uid,
                        destination_key=dest_key,
                        scan_status=final_rec.scan_status,
                        preserved_region_count=fresh.preserved_region_count,
                        needs_review_count=fresh.needs_review_count,
                        warnings=fresh_warn,
                        remote_receipt=safe_receipt,
                    ),
                    False,
                    None,
                )

    ch_status = _result_to_chapter_status(outcome)
    is_ok = ch_status in ("UPLOADED", "DUPLICATE")
    stop_batch = False
    err_exit: int | None = None
    if not is_ok:
        err_exit = outcome.exit_code or EXIT_RUNTIME
        if outcome.global_stop or outcome.status == "UNCERTAIN" or not options.continue_on_error:
            stop_batch = True

    return (
        ChapterUploadResult(
            chapter_id=fresh.chapter_id,
            chapter_number=fresh.chapter_number,
            status=ch_status,  # type: ignore[arg-type]
            reason_code=outcome.reason_code,
            message=safe_msg,
            archive_sha256=final_rec.archive_sha256,
            upload_id=safe_uid,
            destination_key=dest_key,
            scan_status=final_rec.scan_status,
            preserved_region_count=fresh.preserved_region_count,
            needs_review_count=fresh.needs_review_count,
            warnings=list(fresh.warnings),
            remote_receipt=safe_receipt,
        ),
        stop_batch,
        err_exit,
    )
