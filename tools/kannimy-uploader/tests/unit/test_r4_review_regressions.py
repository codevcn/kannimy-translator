"""R5 regression tests covering all Round 4 findings (UPLOADER-R4-A01..A04)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from kannimy_uploader.backends.subprocess_runner import SubprocessOutcome
from kannimy_uploader.cli import main as cli_main
from kannimy_uploader.contracts import (
    ChapterSelection,
    DestinationUploadRecord,
    PreparedArtifact,
    ProviderCapabilities,
    UploadOptions,
)
from kannimy_uploader.errors import EXIT_UNCERTAIN, IntegrityError, NeedsReviewError
from kannimy_uploader.integrity import SHA256_HEX_RE
from kannimy_uploader.ledger import load_upload_state, save_upload_state, staging_dir_for
from kannimy_uploader.preflight import validate_chapter_for_upload
from kannimy_uploader.providers.comi_read.backend import ComiReadBackend
from kannimy_uploader.providers.comi_read.provider import ComiReadProvider
from kannimy_uploader.registry import UploadRegistry
from kannimy_uploader.runner import run_unified_upload

from conftest import add_complete_chapter, build_series_root, make_cbz, write_json


def _so(rc: int, payload: dict[str, Any]) -> SubprocessOutcome:
    return SubprocessOutcome(rc, json.dumps(payload), "", False, False, False, False, False, 0.05)


class _RecordingBackend(ComiReadBackend):
    def __init__(self, outcomes: list[SubprocessOutcome], *, base_env: dict[str, str] | None = None) -> None:
        super().__init__(base_env=base_env)
        self._outcomes = list(outcomes)
        self.calls: list[tuple[list[str], bool]] = []

    def resolve_binary(self) -> Path:
        return Path("comiread-cli.exe")

    def _run(self, args: list[str], *, timeout_s: float, allow_ingest_key: bool) -> SubprocessOutcome:
        self.calls.append((list(args), allow_ingest_key))
        return self._outcomes.pop(0)


class _RealFlowProvider(ComiReadProvider):
    def __init__(self, backend: _RecordingBackend) -> None:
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
        tmp = staging_dir / f"{chapter.chapter_id}.cbz"
        sha = make_cbz(tmp, chapter)
        final = staging_dir / f"{sha}.cbz"
        if final != tmp:
            tmp.replace(final)
        return PreparedArtifact(
            provider_id=self.provider_id,
            artifact_path=final,
            relative_path=final.name,
            archive_sha256=sha,
            size_bytes=final.stat().st_size,
            page_count=chapter.page_count,
            has_cover=chapter.has_cover,
        )


def _seed_record(
    sdir: Path,
    prov: _RealFlowProvider,
    *,
    chapter_id: str,
    status: str,
    upload_id: str,
    overwrite_requested: bool = False,
    create_archive: bool = True,
) -> tuple[str, Path]:
    vc = validate_chapter_for_upload(sdir, chapter_id, "modal_v1")
    dest = prov.resolve_destination(server="https://comi.example.com", profile="default", target="7")
    dest_key = dest.destination_key()
    staging = staging_dir_for(sdir, chapter_id, "modal_v1", prov.provider_id, dest_key)
    art = prov.prepare(vc, staging)
    if not create_archive:
        art.artifact_path.unlink()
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
        overwrite_requested=overwrite_requested,
        upload_id=upload_id,
        status=status,  # type: ignore[arg-type]
        attempt_count=1,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    save_upload_state(sdir, st.model_copy(update={"destinations": {dest_key: rec}}))
    return dest_key, art.artifact_path


# --- UPLOADER-R4-A01: reject trailing newline on 64-hex checkpoint digests ---
@pytest.mark.parametrize("field", ["artifact_sha256", "handoff_revision_sha256"])
def test_r4_a01_trailing_newline_digest_rejected(tmp_path: Path, field: str) -> None:
    assert SHA256_HEX_RE.match(("a" * 64) + "\n") is None
    assert SHA256_HEX_RE.fullmatch(("A" * 64)) is not None

    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1", output_ns="modal_v1")
    ckpt = sdir / "output/chapter_01/batchctl_r4/checkpoint.json"
    write_json(
        ckpt,
        {
            "schema_version": "kannimy-batch-checkpoint/1.0",
            "output_ns": "modal_v1",
            "ordered_chapters": [
                {"chapter_id": "chapter_01", "status": "NEEDS_REVIEW", field: ("0" * 64) + "\n"}
            ],
        },
    )
    with pytest.raises(IntegrityError):
        validate_chapter_for_upload(sdir, "chapter_01", "modal_v1", allow_needs_review=True)

    # Positive control: valid uppercase stale 64-hex digest is still skipped cleanly.
    write_json(
        ckpt,
        {
            "schema_version": "kannimy-batch-checkpoint/1.0",
            "output_ns": "modal_v1",
            "ordered_chapters": [
                {"chapter_id": "chapter_01", "status": "NEEDS_REVIEW", field: "F" * 64}
            ],
        },
    )
    assert validate_chapter_for_upload(sdir, "chapter_01", "modal_v1").needs_review_count == 0

    # Absent provenance with NEEDS_REVIEW still blocked.
    write_json(
        ckpt,
        {
            "schema_version": "kannimy-batch-checkpoint/1.0",
            "output_ns": "modal_v1",
            "ordered_chapters": [{"chapter_id": "chapter_01", "status": "NEEDS_REVIEW"}],
        },
    )
    with pytest.raises(NeedsReviewError):
        validate_chapter_for_upload(sdir, "chapter_01", "modal_v1")


# --- UPLOADER-R4-A02: contradictory error receipts & undocumented exits stay UNCERTAIN/exit 6 ---
@pytest.mark.parametrize(
    ("rc", "payload"),
    [
        (1, {"ok": False, "exitCode": 1, "uploadId": "sess-1", "libraryId": 8, "error": "drop"}),
        (1, {"ok": False, "exitCode": 1, "uploadId": "sess-1", "sha256": "f" * 64, "error": "drop"}),
        (1, {"ok": True, "exitCode": 1, "uploadId": "sess-1", "error": "contradictory ok"}),
        (1, {"ok": False, "exitCode": 1, "uploadId": "sess-1", "duplicate": True, "error": "dup"}),
        (1, {"ok": False, "exitCode": 1, "uploadId": "sess-1", "jobStatus": "completed", "error": "done?"}),
        (1, {"ok": False, "exitCode": 1, "uploadId": "sess-1", "jobStatus": {}, "error": "bad js"}),
        (137, {"ok": False, "uploadId": "sess-1", "error": "killed"}),
    ],
)
def test_r4_a02_contradictory_error_receipt_and_undocumented_exit_halt_batch(
    tmp_path: Path, rc: int, payload: dict[str, Any]
) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1")
    add_complete_chapter(sdir, chapter_id="chapter_02", chapter_number="2")

    backend = _RecordingBackend([_so(rc, payload)])
    prov = _RealFlowProvider(backend)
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
    assert len(backend.calls) == 1
    assert len(list((sdir / "output/chapter_01/modal_v1/uploads/staging").rglob("*.cbz"))) == 1
    st = load_upload_state(sdir, "chapter_01", "modal_v1", provider_id="comi_read", series_slug="demo-series")
    assert st.destinations[res1.destination_key].status == "UNCERTAIN"

    # Second run must NOT auto-resume or re-upload.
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


def test_r4_a02_positive_control_documented_exit1_resumes_cleanly(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1")
    backend = _RecordingBackend([
        _so(1, {"ok": False, "exitCode": 1, "uploadId": "sess-good", "error": "network drop"}),
        _so(0, {"ok": True, "exitCode": 0, "uploadId": "sess-good", "libraryId": 7, "jobStatus": "completed"}),
    ])
    prov = _RealFlowProvider(backend)
    reg = UploadRegistry()
    reg.register(prov)
    sel = ChapterSelection(series_dir=sdir, output_ns="modal_v1", chapter_id="chapter_01")

    r1 = run_unified_upload(
        reg, service="comi_read", selection=sel, server="https://comi.example.com", profile="default", target="7",
        options=UploadOptions(wait_scan=True, keep_pack=False),
    )
    assert r1.results[0].status == "FAILED" and r1.results[0].reason_code == "session_open"
    r2 = run_unified_upload(
        reg, service="comi_read", selection=sel, server="https://comi.example.com", profile="default", target="7",
        options=UploadOptions(wait_scan=True, keep_pack=False),
    )
    assert r2.status == "OK" and r2.summary.uploaded == 1
    assert backend.calls[1][0][0] == "resume" and "sess-good" in backend.calls[1][0]


# --- UPLOADER-R4-A03: active provider secret taint blocked before ALL early-return & status surfaces ---
@pytest.mark.parametrize("case", ["missing_archive", "overwrite_mismatch", "existing_uncertain"])
def test_r4_a03_tainted_active_secret_blocked_on_all_early_returns(tmp_path: Path, case: str) -> None:
    secret = "SYNTH_ACTIVE_KEY_R4_9921"
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1")
    add_complete_chapter(sdir, chapter_id="chapter_02", chapter_number="2")

    backend = _RecordingBackend(
        [],
        base_env={"COMI_INGEST_KEY": secret, "KANNIMY_COMIREAD_KEY_SERVER": "https://comi.example.com"},
    )
    prov = _RealFlowProvider(backend)
    dest_key, _ = _seed_record(
        sdir,
        prov,
        chapter_id="chapter_01",
        status="UNCERTAIN" if case == "existing_uncertain" else "SESSION_OPEN",
        upload_id=f"sess-{secret}",
        overwrite_requested=False,
        create_archive=(case != "missing_archive"),
    )
    reg = UploadRegistry()
    reg.register(prov)
    sel = ChapterSelection(series_dir=sdir, output_ns="modal_v1", select_all=True)

    res = run_unified_upload(
        reg,
        service="comi_read",
        selection=sel,
        server="https://comi.example.com",
        profile="default",
        target="7",
        options=UploadOptions(wait_scan=True, overwrite=(case == "overwrite_mismatch"), keep_pack=False, continue_on_error=True),
    )
    assert res.status == "UNCERTAIN" and res.exit_code == EXIT_UNCERTAIN
    assert [r.status for r in res.results] == ["UNCERTAIN", "NOT_ATTEMPTED"]
    assert res.results[0].upload_id is None
    assert len(backend.calls) == 0
    assert secret not in res.model_dump_json()

    st = load_upload_state(sdir, "chapter_01", "modal_v1", provider_id="comi_read", series_slug="demo-series")
    assert st.destinations[dest_key].status == "UNCERTAIN"
    assert st.destinations[dest_key].upload_id is None
    assert secret not in st.model_dump_json()


def test_r4_a03_cli_status_scrubs_active_secret_without_mutating_ledger(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "SYNTH_STATUS_KEY_R4_4410"
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1")
    backend = _RecordingBackend(
        [],
        base_env={"COMI_INGEST_KEY": secret, "KANNIMY_COMIREAD_KEY_SERVER": "https://comi.example.com"},
    )
    prov = _RealFlowProvider(backend)
    _seed_record(sdir, prov, chapter_id="chapter_01", status="UNCERTAIN", upload_id=f"sess-{secret}")
    reg = UploadRegistry()
    reg.register(prov)

    rc = cli_main(
        ["status", str(sdir), "--service", "comi_read", "--chapter", "chapter_01", "--output-ns", "modal_v1", "--json"],
        registry=reg,
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert secret not in captured.out
    parsed = json.loads(captured.out)
    rec = next(iter(parsed["destinations"].values()))
    assert rec["upload_id"] is None
    assert len(backend.calls) == 0
    # Confirm read-only status did not mutate the ledger file on disk.
    on_disk = load_upload_state(sdir, "chapter_01", "modal_v1", provider_id="comi_read", series_slug="demo-series")
    assert next(iter(on_disk.destinations.values())).upload_id == f"sess-{secret}"
