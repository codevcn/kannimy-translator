"""R4 regression tests covering all Round 3 findings (UPLOADER-R3-A01..A05)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from kannimy_uploader.backends.subprocess_runner import SubprocessOutcome
from kannimy_uploader.contracts import (
    ChapterSelection,
    DestinationUploadRecord,
    PreparedArtifact,
    ProviderCapabilities,
    UploadOptions,
    UploadResult,
)
from kannimy_uploader.errors import (
    EXIT_UNCERTAIN,
    IntegrityError,
    NeedsReviewError,
    UncertainStateError,
)
from kannimy_uploader.ledger import load_upload_state, save_upload_state, staging_dir_for
from kannimy_uploader.preflight import validate_chapter_for_upload
from kannimy_uploader.providers.comi_read.backend import ComiReadBackend
from kannimy_uploader.providers.comi_read.provider import ComiReadProvider
from kannimy_uploader.registry import UploadRegistry
from kannimy_uploader.runner import run_unified_upload

from conftest import add_complete_chapter, build_series_root, make_cbz, write_json


def _so(rc: int, payload: dict[str, Any]) -> SubprocessOutcome:
    return SubprocessOutcome(rc, json.dumps(payload), "", False, False, False, False, False, 0.05)


class _RecordingComiBackend(ComiReadBackend):
    """Records every subprocess invocation so tests can assert zero mutation calls and argv hygiene."""

    def __init__(self, outcomes: list[SubprocessOutcome], *, base_env: dict[str, str] | None = None) -> None:
        super().__init__(base_env=base_env)
        self._outcomes = list(outcomes)
        self.calls: list[tuple[list[str], bool]] = []

    def resolve_binary(self) -> Path:
        return Path("comiread-cli.exe")

    def _run(self, args: list[str], *, timeout_s: float, allow_ingest_key: bool) -> SubprocessOutcome:
        self.calls.append((list(args), allow_ingest_key))
        return self._outcomes.pop(0)


class _RealFlowComiProvider(ComiReadProvider):
    """Uses real ComiReadProvider + real ComiReadBackend logic, mocking only CBZ pack output on disk."""

    def __init__(self, backend: _RecordingComiBackend) -> None:
        super().__init__(backend=backend)
        self.capabilities = ProviderCapabilities(
            supports_dry_run=True,
            supports_resume=True,
            supports_wait_scan=True,
            supports_overwrite=True,
            supports_targets=True,
            supports_duplicate_detection=True,
            artifact_format="cbz",
            auth_modes=["windows_credential_manager", "comi_ingest_key_env"],
        )

    def prepare(self, chapter, staging_dir: Path, *, timeout_s: float = 300.0) -> PreparedArtifact:
        staging_dir.mkdir(parents=True, exist_ok=True)
        out = staging_dir / f"{chapter.chapter_id}.cbz"
        sha = make_cbz(out, chapter)
        final = staging_dir / f"{sha}.cbz"
        if final != out:
            out.replace(final)
        return PreparedArtifact(
            provider_id=self.provider_id,
            artifact_path=final,
            relative_path=final.name,
            archive_sha256=sha,
            size_bytes=final.stat().st_size,
            page_count=chapter.page_count,
            has_cover=chapter.has_cover,
        )


def _seed_resumable_chapter(
    sdir: Path,
    prov: _RealFlowComiProvider,
    *,
    chapter_id: str,
    upload_id: str,
    server: str = "https://comi.example.com",
    target: str = "7",
    profile: str = "default",
) -> tuple[str, Path]:
    vc = validate_chapter_for_upload(sdir, chapter_id, "modal_v1")
    dest = prov.resolve_destination(server=server, profile=profile, target=target)
    dest_key = dest.destination_key()
    staging = staging_dir_for(sdir, chapter_id, "modal_v1", prov.provider_id, dest_key)
    art = prov.prepare(vc, staging)
    st = load_upload_state(sdir, chapter_id, "modal_v1", provider_id=prov.provider_id, series_slug=vc.series_slug)
    rec = DestinationUploadRecord(
        destination_key=dest_key,
        provider_id=prov.provider_id,
        server=dest.server,
        profile=dest.profile,
        target_id=dest.target_id,
        series_slug=vc.series_slug,
        chapter_id=vc.chapter_id,
        chapter_number=vc.chapter_number,
        output_ns=vc.output_ns,
        source_artifact_sha256=vc.artifact_sha256,
        handoff_revision_sha256=vc.handoff_revision_sha256,
        input_fingerprint=vc.input_fingerprint,
        archive_sha256=art.archive_sha256,
        archive_size_bytes=art.size_bytes,
        archive_relative_path=art.relative_path,
        archive_pruned=False,
        overwrite_requested=False,
        upload_id=upload_id,
        status="SESSION_OPEN",
        attempt_count=1,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    st = st.model_copy(update={"destinations": {dest_key: rec}})
    save_upload_state(sdir, st)
    return dest_key, art.artifact_path


# --- UPLOADER-R3-A01: malformed checkpoint provenance must fail closed ---
@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("artifact_sha256", ""),
        ("artifact_sha256", "not-a-digest"),
        ("artifact_sha256", "a" * 63),
        ("artifact_sha256", "g" * 64),
        ("artifact_sha256", 123),
        ("handoff_revision_sha256", ""),
        ("handoff_revision_sha256", "not-a-digest"),
        ("handoff_revision_sha256", "b" * 65),
        ("handoff_revision_sha256", "z" * 64),
        ("handoff_revision_sha256", True),
    ],
)
def test_r3_a01_malformed_checkpoint_provenance_fails_closed(
    tmp_path: Path, field: str, bad_value: Any
) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1", output_ns="modal_v1")
    ckpt = sdir / "output/chapter_01/batchctl_r3/checkpoint.json"
    write_json(
        ckpt,
        {
            "schema_version": "kannimy-batch-checkpoint/1.0",
            "output_ns": "modal_v1",
            "ordered_chapters": [{"chapter_id": "chapter_01", "status": "NEEDS_REVIEW", field: bad_value}],
        },
    )
    with pytest.raises(IntegrityError):
        validate_chapter_for_upload(sdir, "chapter_01", "modal_v1", allow_needs_review=True)


def test_r3_a01_valid_stale_digest_still_skipped_and_null_provenance_blocked(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1", output_ns="modal_v1")
    ckpt = sdir / "output/chapter_01/batchctl_r3/checkpoint.json"

    # Valid 64-hex stale artifact_sha256 -> legitimately skipped.
    write_json(
        ckpt,
        {
            "schema_version": "kannimy-batch-checkpoint/1.0",
            "output_ns": "modal_v1",
            "ordered_chapters": [
                {"chapter_id": "chapter_01", "status": "NEEDS_REVIEW", "artifact_sha256": "0" * 64}
            ],
        },
    )
    assert validate_chapter_for_upload(sdir, "chapter_01", "modal_v1").needs_review_count == 0

    # Valid 64-hex stale handoff_revision_sha256 -> legitimately skipped.
    write_json(
        ckpt,
        {
            "schema_version": "kannimy-batch-checkpoint/1.0",
            "output_ns": "modal_v1",
            "ordered_chapters": [
                {"chapter_id": "chapter_01", "status": "NEEDS_REVIEW", "handoff_revision_sha256": "1" * 64}
            ],
        },
    )
    assert validate_chapter_for_upload(sdir, "chapter_01", "modal_v1").needs_review_count == 0

    # Absent/null provenance with NEEDS_REVIEW -> blocked fail-closed!
    write_json(
        ckpt,
        {
            "schema_version": "kannimy-batch-checkpoint/1.0",
            "output_ns": "modal_v1",
            "ordered_chapters": [{"chapter_id": "chapter_01", "status": "NEEDS_REVIEW", "artifact_sha256": None}],
        },
    )
    with pytest.raises(NeedsReviewError) as ei:
        validate_chapter_for_upload(sdir, "chapter_01", "modal_v1")
    assert any("no_provenance" in r for r in ei.value.details["needs_review_reasons"])


# --- UPLOADER-R3-A02 & A05: contradictory receipts stay UNCERTAIN/exit 6 end-to-end ---
@pytest.mark.parametrize(
    "case",
    [
        "upload_wrong_sha_with_upload_id",
        "upload_bool_exit_code",
        "resume_wrong_upload_id",
        "resume_missing_upload_id",
        "resume_error_mismatched_upload_id",
    ],
)
def test_r3_a02_a05_contradictory_receipt_end_to_end_halts_batch_exit6(tmp_path: Path, case: str) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1")
    add_complete_chapter(sdir, chapter_id="chapter_02", chapter_number="2")

    is_resume = case.startswith("resume_")
    if case == "upload_wrong_sha_with_upload_id":
        outcome = _so(0, {"ok": True, "exitCode": 0, "libraryId": 7, "uploadId": "sess-1", "jobStatus": "completed", "sha256": "f" * 64})
    elif case == "upload_bool_exit_code":
        outcome = _so(0, {"ok": True, "exitCode": False, "libraryId": 7, "uploadId": "sess-1", "jobStatus": "completed"})
    elif case == "resume_wrong_upload_id":
        outcome = _so(0, {"ok": True, "exitCode": 0, "libraryId": 7, "uploadId": "wrong-sess", "jobStatus": "completed"})
    elif case == "resume_missing_upload_id":
        outcome = _so(0, {"ok": True, "exitCode": 0, "libraryId": 7, "jobStatus": "completed"})
    else:
        outcome = _so(1, {"ok": False, "exitCode": 1, "uploadId": "wrong-sess", "error": "drop"})

    backend = _RecordingComiBackend([outcome])
    prov = _RealFlowComiProvider(backend)
    reg = UploadRegistry()
    reg.register(prov)

    arc_path: Path | None = None
    if is_resume:
        _, arc_path = _seed_resumable_chapter(sdir, prov, chapter_id="chapter_01", upload_id="expected-sess")

    sel = ChapterSelection(series_dir=sdir, output_ns="modal_v1", select_all=True)
    res1 = run_unified_upload(
        reg,
        service="comi_read",
        selection=sel,
        server="https://comi.example.com",
        profile="default",
        target="7",
        options=UploadOptions(wait_scan=True, keep_pack=False, continue_on_error=True),
    )
    assert res1.status == "UNCERTAIN" and res1.exit_code == EXIT_UNCERTAIN
    assert [r.status for r in res1.results] == ["UNCERTAIN", "NOT_ATTEMPTED"]
    assert len(backend.calls) == 1

    st = load_upload_state(sdir, "chapter_01", "modal_v1", provider_id="comi_read", series_slug="demo-series")
    rec = st.destinations[res1.destination_key]
    assert rec.status == "UNCERTAIN"
    assert rec.archive_pruned is False
    staged = list((sdir / "output/chapter_01/modal_v1/uploads/staging").rglob("*.cbz"))
    assert len(staged) == 1
    if arc_path is not None:
        assert arc_path.is_file()

    # Re-running MUST dispatch zero remote upload/resume calls!
    res2 = run_unified_upload(
        reg,
        service="comi_read",
        selection=sel,
        server="https://comi.example.com",
        profile="default",
        target="7",
        options=UploadOptions(wait_scan=True, keep_pack=False, continue_on_error=True),
    )
    assert res2.status == "UNCERTAIN" and res2.exit_code == EXIT_UNCERTAIN
    assert len(backend.calls) == 1


# --- UPLOADER-R3-A03 & A05: malformed duplicate jobStatus & strict exitCode ---
@pytest.mark.parametrize("bad_job_status", [{}, [], "", "   ", None, 123, True])
def test_r3_a03_a05_malformed_duplicate_job_status_uncertain_end_to_end(
    tmp_path: Path, bad_job_status: Any
) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1")
    add_complete_chapter(sdir, chapter_id="chapter_02", chapter_number="2")

    backend = _RecordingComiBackend([
        _so(5, {"ok": True, "duplicate": True, "exitCode": 5, "libraryId": 7, "finalPath": "/lib/1.cbz", "jobStatus": bad_job_status})
    ])
    prov = _RealFlowComiProvider(backend)
    reg = UploadRegistry()
    reg.register(prov)
    sel = ChapterSelection(series_dir=sdir, output_ns="modal_v1", select_all=True)

    res1 = run_unified_upload(
        reg,
        service="comi_read",
        selection=sel,
        server="https://comi.example.com",
        profile="default",
        target="7",
        options=UploadOptions(wait_scan=True, keep_pack=False, continue_on_error=True),
    )
    assert res1.status == "UNCERTAIN" and res1.exit_code == EXIT_UNCERTAIN
    assert [r.status for r in res1.results] == ["UNCERTAIN", "NOT_ATTEMPTED"]
    assert len(list((sdir / "output/chapter_01/modal_v1/uploads/staging").rglob("*.cbz"))) == 1
    st = load_upload_state(sdir, "chapter_01", "modal_v1", provider_id="comi_read", series_slug="demo-series")
    assert st.destinations[res1.destination_key].status == "UNCERTAIN"

    # Second run must not auto-retry.
    res2 = run_unified_upload(
        reg,
        service="comi_read",
        selection=sel,
        server="https://comi.example.com",
        profile="default",
        target="7",
        options=UploadOptions(wait_scan=True, keep_pack=False, continue_on_error=True),
    )
    assert res2.status == "UNCERTAIN" and res2.exit_code == EXIT_UNCERTAIN
    assert len(backend.calls) == 1


def test_r3_a03_duplicate_absent_job_status_accepted_and_provider_direct_defense() -> None:
    backend = _RecordingComiBackend([
        _so(5, {"ok": True, "duplicate": True, "exitCode": 5, "libraryId": 7, "finalPath": "/lib/1.cbz"}),
    ])
    prov = ComiReadProvider(backend=backend)
    dest = prov.resolve_destination(server="https://comi.example.com", profile="default", target="7")
    art = PreparedArtifact(provider_id="comi_read", artifact_path=Path("x.cbz"), relative_path="x.cbz", archive_sha256="a" * 64, size_bytes=10, page_count=1)
    ok_dup = prov.upload(art, dest, UploadOptions(wait_scan=True))
    assert ok_dup.status == "DUPLICATE" and ok_dup.exit_code == 0

    # Defense-in-depth directly on _convert_payload_to_result with malformed dict jobStatus
    bad_dup = prov._convert_payload_to_result(
        5,
        {"ok": True, "duplicate": True, "exitCode": 5, "libraryId": 7, "finalPath": "/lib/1.cbz", "jobStatus": {}},
        archive_sha256="a" * 64,
        wait_scan=True,
    )
    assert bad_dup.status == "UNCERTAIN" and bad_dup.exit_code == EXIT_UNCERTAIN and bad_dup.global_stop is True


# --- UPLOADER-R3-A04 & A05: tainted session ID blocked BEFORE dispatch & never redacted into resumable ID ---
def test_r3_a04_a05_tainted_session_id_zero_dispatch_and_wiped_from_ledger(tmp_path: Path) -> None:
    secret = "SYNTH_INGEST_KEY_7733"
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1")
    add_complete_chapter(sdir, chapter_id="chapter_02", chapter_number="2")

    backend = _RecordingComiBackend(
        [],
        base_env={"COMI_INGEST_KEY": secret, "KANNIMY_COMIREAD_KEY_SERVER": "https://comi.example.com"},
    )
    prov = _RealFlowComiProvider(backend)
    dest_key, arc_path = _seed_resumable_chapter(sdir, prov, chapter_id="chapter_01", upload_id=f"sess-{secret}")
    reg = UploadRegistry()
    reg.register(prov)
    sel = ChapterSelection(series_dir=sdir, output_ns="modal_v1", select_all=True)

    res1 = run_unified_upload(
        reg,
        service="comi_read",
        selection=sel,
        server="https://comi.example.com",
        profile="default",
        target="7",
        options=UploadOptions(wait_scan=True, keep_pack=False, continue_on_error=True),
    )
    assert res1.status == "UNCERTAIN" and res1.exit_code == EXIT_UNCERTAIN
    assert [r.status for r in res1.results] == ["UNCERTAIN", "NOT_ATTEMPTED"]
    assert res1.results[0].upload_id is None
    assert len(backend.calls) == 0  # ZERO remote mutation calls!
    assert arc_path.is_file()

    # Check secret and "[REDACTED]" NEVER leak into result JSON or ledger upload_id!
    res_json = res1.model_dump_json()
    assert secret not in res_json
    st = load_upload_state(sdir, "chapter_01", "modal_v1", provider_id="comi_read", series_slug="demo-series")
    rec = st.destinations[dest_key]
    assert rec.status == "UNCERTAIN"
    assert rec.upload_id is None
    assert secret not in st.model_dump_json()

    # Subsequent run stays UNCERTAIN with zero remote calls.
    res2 = run_unified_upload(
        reg,
        service="comi_read",
        selection=sel,
        server="https://comi.example.com",
        profile="default",
        target="7",
        options=UploadOptions(wait_scan=True, keep_pack=False, continue_on_error=True),
    )
    assert res2.status == "UNCERTAIN" and res2.exit_code == EXIT_UNCERTAIN
    assert len(backend.calls) == 0


@pytest.mark.parametrize("bad_uid", ["", "   ", "--flag", "sess\nnewline", " lead", "api_key=abc123"])
def test_r3_a04_backend_rejects_malformed_or_pattern_tainted_session_id_pre_dispatch(bad_uid: str) -> None:
    backend = _RecordingComiBackend([])
    with pytest.raises(UncertainStateError) as ei:
        backend.resume_archive(
            upload_id=bad_uid,
            archive_path=Path("dummy.cbz"),
            library_id="7",
            profile="default",
            server="https://comi.example.com",
            wait_scan=True,
            overwrite=False,
        )
    assert len(backend.calls) == 0
    assert "upload_id" not in ei.value.details
    assert ei.value.reason_code in ("invalid_session_id", "tainted_session_id")


def test_r3_a04_runner_pre_dispatch_clears_pattern_tainted_ledger_session_id(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1")
    backend = _RecordingComiBackend([])
    prov = _RealFlowComiProvider(backend)
    dest_key, _ = _seed_resumable_chapter(sdir, prov, chapter_id="chapter_01", upload_id="token=xyz999")
    reg = UploadRegistry()
    reg.register(prov)

    res = run_unified_upload(
        reg,
        service="comi_read",
        selection=ChapterSelection(series_dir=sdir, output_ns="modal_v1", chapter_id="chapter_01"),
        server="https://comi.example.com",
        profile="default",
        target="7",
        options=UploadOptions(wait_scan=True, keep_pack=False),
    )
    assert res.status == "UNCERTAIN" and res.exit_code == EXIT_UNCERTAIN
    assert len(backend.calls) == 0
    st = load_upload_state(sdir, "chapter_01", "modal_v1", provider_id="comi_read", series_slug="demo-series")
    assert st.destinations[dest_key].status == "UNCERTAIN"
    assert st.destinations[dest_key].upload_id is None
    assert "xyz999" not in st.model_dump_json()
