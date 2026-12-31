"""Atomic per-chapter-namespace upload ledger and exclusive lockfile."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import socket
from typing import Iterator

from kannimy_uploader.contracts import (
    DestinationUploadRecord,
    UploadDestination,
    UploadStateFile,
)
from kannimy_uploader.errors import IntegrityError, UploadLockError
from kannimy_uploader.integrity import SHA256_HEX_RE, load_json_no_duplicates
from kannimy_uploader.paths import (
    atomic_write_bytes,
    ensure_contained_path,
    is_symlink_or_reparse_point,
    resolve_output_subpath,
    validate_safe_single_segment,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def uploads_root(series_dir: Path, chapter_id: str, output_ns: str) -> Path:
    return resolve_output_subpath(series_dir, chapter_id, output_ns, "uploads", label="uploads/")


def ledger_path(series_dir: Path, chapter_id: str, output_ns: str, provider_id: str) -> Path:
    safe_pid = validate_safe_single_segment(provider_id.strip().lower(), label="provider_id")
    return resolve_output_subpath(
        series_dir, chapter_id, output_ns, "uploads", f"{safe_pid}_state.json", label="upload ledger"
    )


def staging_dir_for(
    series_dir: Path,
    chapter_id: str,
    output_ns: str,
    provider_id: str,
    destination_key: str,
) -> Path:
    safe_pid = validate_safe_single_segment(provider_id.strip().lower(), label="provider_id")
    safe_key = validate_safe_single_segment(destination_key, label="destination_key")
    return resolve_output_subpath(
        series_dir,
        chapter_id,
        output_ns,
        "uploads",
        "staging",
        safe_pid,
        safe_key,
        label="upload staging dir",
    )


@contextmanager
def chapter_upload_lock(series_dir: Path, chapter_id: str, output_ns: str) -> Iterator[Path]:
    """Acquire an exclusive lockfile with owner metadata; never auto-remove stale locks by age."""
    root = uploads_root(series_dir, chapter_id, output_ns)
    root.mkdir(parents=True, exist_ok=True)
    lock_file = ensure_contained_path(root, "upload.lock", label="upload.lock")
    if is_symlink_or_reparse_point(lock_file):
        raise UploadLockError(f"Refusing symlink/reparse upload.lock: {lock_file}")

    token = secrets.token_hex(12)
    owner = {
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "created_at": utc_now_iso(),
        "token": token,
    }
    try:
        fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        owner_hint = ""
        try:
            existing = json.loads(lock_file.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                owner_hint = f" (owner pid={existing.get('pid')}, created_at={existing.get('created_at')})"
        except Exception:
            pass
        raise UploadLockError(
            f"Upload lock already held for '{chapter_id}' ({output_ns}){owner_hint}. "
            "Verify no uploader process is active before removing upload.lock manually."
        ) from exc

    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write((json.dumps(owner, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        yield lock_file
    finally:
        try:
            if lock_file.is_file() and not is_symlink_or_reparse_point(lock_file):
                current = json.loads(lock_file.read_text(encoding="utf-8"))
                if isinstance(current, dict) and current.get("token") == token:
                    lock_file.unlink(missing_ok=True)
        except Exception:
            pass


def _validate_destination_record(state: UploadStateFile, dict_key: str, rec: DestinationUploadRecord, path: Path) -> None:
    if rec.destination_key != dict_key:
        raise IntegrityError(f"Ledger record key mismatch at {path}: '{dict_key}' != '{rec.destination_key}'.")
    if (
        rec.provider_id != state.provider_id
        or rec.series_slug != state.series_slug
        or rec.chapter_id != state.chapter_id
        or rec.output_ns != state.output_ns
    ):
        raise IntegrityError(f"Ledger destination record identity mismatch for '{dict_key}' at {path}.")
    expected_key = UploadDestination(
        provider_id=rec.provider_id,
        server=rec.server,
        profile=rec.profile,
        target_id=rec.target_id,
    ).destination_key()
    if rec.destination_key != expected_key:
        raise IntegrityError(
            f"Ledger destination_key mismatch for '{dict_key}' (expected canonical '{expected_key}')."
        )
    for label, val in (
        ("source_artifact_sha256", rec.source_artifact_sha256),
        ("handoff_revision_sha256", rec.handoff_revision_sha256),
        ("input_fingerprint", rec.input_fingerprint),
    ):
        if not SHA256_HEX_RE.match(val):
            raise IntegrityError(f"Ledger record '{dict_key}' has invalid {label}.")
    if rec.archive_sha256 is not None and not SHA256_HEX_RE.match(rec.archive_sha256):
        raise IntegrityError(f"Ledger record '{dict_key}' has invalid archive_sha256.")
    if rec.status in ("UPLOADED", "DUPLICATE") and not rec.archive_sha256:
        raise IntegrityError(f"Completed ledger record '{dict_key}' missing archive_sha256.")
    if rec.status == "SESSION_OPEN" and not rec.upload_id:
        raise IntegrityError(f"SESSION_OPEN ledger record '{dict_key}' missing upload_id.")
    if rec.archive_pruned and rec.status not in ("UPLOADED", "DUPLICATE"):
        raise IntegrityError(f"Ledger record '{dict_key}' marks archive_pruned=true on non-terminal status '{rec.status}'.")


def load_upload_state(
    series_dir: Path,
    chapter_id: str,
    output_ns: str,
    *,
    provider_id: str,
    series_slug: str,
) -> UploadStateFile:
    """Load and strictly validate an existing ledger file (rejecting duplicate JSON keys & mismatches)."""
    path = ledger_path(series_dir, chapter_id, output_ns, provider_id)
    if not path.exists() and not is_symlink_or_reparse_point(path):
        return UploadStateFile(
            provider_id=provider_id,
            series_slug=series_slug,
            chapter_id=chapter_id,
            output_ns=output_ns,
        )
    raw_obj = load_json_no_duplicates(path, label="upload ledger")
    try:
        state = UploadStateFile.model_validate(raw_obj)
    except Exception as exc:
        raise IntegrityError(f"Malformed upload ledger at {path}: {exc}") from exc
    if (
        state.provider_id != provider_id
        or state.series_slug != series_slug
        or state.chapter_id != chapter_id
        or state.output_ns != output_ns
    ):
        raise IntegrityError(f"Upload ledger identity mismatch at {path}.")
    for key, rec in state.destinations.items():
        _validate_destination_record(state, key, rec, path)
    return state


def save_upload_state(series_dir: Path, state: UploadStateFile) -> Path:
    """Persist upload ledger atomically inside `output/<chapter>/<ns>/uploads/`."""
    root = uploads_root(series_dir, state.chapter_id, state.output_ns)
    root.mkdir(parents=True, exist_ok=True)
    path = ledger_path(series_dir, state.chapter_id, state.output_ns, state.provider_id)
    raw = (json.dumps(state.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    return atomic_write_bytes(path, raw, allowed_parent=root, label="upload ledger")


def make_or_update_record(
    state: UploadStateFile,
    *,
    destination_key: str,
    record: DestinationUploadRecord,
) -> UploadStateFile:
    new_dest = dict(state.destinations)
    new_dest[destination_key] = record
    return state.model_copy(update={"destinations": new_dest})
