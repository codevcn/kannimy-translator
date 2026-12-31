"""Tests for atomic ledger, lock, unified upload flow, Decimal ordering, and CLI (C4, C5)."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from kannimy_uploader.cli import main as cli_main
from kannimy_uploader.contracts import ChapterSelection, UploadOptions, UploadResult
from kannimy_uploader.errors import EXIT_AUTH, EXIT_INVALID, EXIT_OK, EXIT_REJECTED, EXIT_RUNTIME, EXIT_UNCERTAIN, PreUploadGateError
from kannimy_uploader.ledger import chapter_upload_lock, ledger_path, load_upload_state, save_upload_state
from kannimy_uploader.preflight import resolve_selected_chapters
from kannimy_uploader.registry import UploadRegistry
from kannimy_uploader.runner import run_unified_upload

from conftest import FakeUploadProvider, add_complete_chapter, build_series_root


def _make_reg(provider: FakeUploadProvider) -> UploadRegistry:
    reg = UploadRegistry()
    reg.register(provider)
    return reg


def test_decimal_ordering_gap_warning_and_duplicate_rejection(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_15", chapter_number="15")
    add_complete_chapter(sdir, chapter_id="chapter_12_5", chapter_number="12.5")
    add_complete_chapter(sdir, chapter_id="chapter_12", chapter_number="12")

    entries, warnings = resolve_selected_chapters(
        ChapterSelection(series_dir=sdir, output_ns="modal_v1", select_all=True)
    )
    assert [cid for cid, _ in entries] == ["chapter_12", "chapter_12_5", "chapter_15"]
    assert any("GAP_DETECTED" in w and "13, 14" in w for w in warnings)

    # Duplicate Decimal number rejected
    add_complete_chapter(sdir, chapter_id="chapter_12_dup", chapter_number="12.0")
    with pytest.raises(PreUploadGateError, match="Duplicate|duplicate"):
        resolve_selected_chapters(ChapterSelection(series_dir=sdir, output_ns="modal_v1", select_all=True))


def test_upfront_fail_closed_gate_stops_all_chapters(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1")
    add_complete_chapter(sdir, chapter_id="chapter_02", chapter_number="2", empty_ocr=True)
    fake = FakeUploadProvider()
    res = run_unified_upload(
        _make_reg(fake),
        service="fake_svc",
        selection=ChapterSelection(series_dir=sdir, output_ns="modal_v1", select_all=True),
        server="https://example.test",
        profile="default",
        target="lib-1",
        options=UploadOptions(),
    )
    assert res.status == "GATE_FAILED"
    assert res.exit_code == EXIT_INVALID
    assert fake.calls == []
    assert [r.chapter_id for r in res.results] == ["chapter_01", "chapter_02"]
    assert res.results[0].status == "PLANNED"
    assert res.results[1].status == "FAILED"
    assert res.results[1].reason_code == "needs_review"


def test_dry_run_is_read_only(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1")
    fake = FakeUploadProvider()
    res = run_unified_upload(
        _make_reg(fake),
        service="fake_svc",
        selection=ChapterSelection(series_dir=sdir, output_ns="modal_v1", chapter_id="chapter_01"),
        server="https://example.test",
        profile="default",
        target="lib-1",
        options=UploadOptions(dry_run=True),
    )
    assert res.status == "DRY_RUN"
    assert res.exit_code == EXIT_OK
    assert res.summary.planned == 1
    assert fake.calls == []
    assert not (sdir / "output/chapter_01/modal_v1/uploads").exists()


def test_idempotent_skip_and_multi_destination_isolation(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1")
    fake = FakeUploadProvider()
    reg = _make_reg(fake)
    sel = ChapterSelection(series_dir=sdir, output_ns="modal_v1", chapter_id="chapter_01")

    r1 = run_unified_upload(reg, service="fake_svc", selection=sel, server="https://example.test", profile="default", target="lib-A", options=UploadOptions())
    assert r1.status == "OK" and r1.summary.uploaded == 1

    # Re-run to lib-A -> SKIPPED
    r2 = run_unified_upload(reg, service="fake_svc", selection=sel, server="https://example.test", profile="default", target="lib-A", options=UploadOptions())
    assert r2.status == "OK" and r2.summary.skipped == 1
    assert r2.results[0].reason_code == "already_uploaded"

    # Run to lib-B -> uploads cleanly without skipping!
    r3 = run_unified_upload(reg, service="fake_svc", selection=sel, server="https://example.test", profile="default", target="lib-B", options=UploadOptions())
    assert r3.status == "OK" and r3.summary.uploaded == 1
    assert len(load_upload_state(sdir, "chapter_01", "modal_v1", provider_id="fake_svc", series_slug="demo-series").destinations) == 2

    # Missing cached archive on lib-A (not pruned) -> must NOT skip and must block without --overwrite!
    st = load_upload_state(sdir, "chapter_01", "modal_v1", provider_id="fake_svc", series_slug="demo-series")
    rec_a = st.destinations[r1.destination_key]
    arc_a = sdir / "output/chapter_01/modal_v1/uploads/staging/fake_svc" / r1.destination_key / rec_a.archive_relative_path
    arc_a.unlink()
    r4 = run_unified_upload(reg, service="fake_svc", selection=sel, server="https://example.test", profile="default", target="lib-A", options=UploadOptions())
    assert r4.results[0].reason_code == "completed_record_mismatch" and r4.exit_code == EXIT_REJECTED
    # Explicit --overwrite allows replacing mismatched completed record
    r5 = run_unified_upload(reg, service="fake_svc", selection=sel, server="https://example.test", profile="default", target="lib-A", options=UploadOptions(overwrite=True))
    assert r5.summary.uploaded == 1


def test_session_open_resume_uncertain_and_keep_pack(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1")
    fake = FakeUploadProvider(
        upload_outcomes={"chapter_01": UploadResult(status="SESSION_OPEN", upload_id="sess-123", reason_code="session_open", message="mid-way fail", exit_code=1)}
    )
    reg = _make_reg(fake)
    sel = ChapterSelection(series_dir=sdir, output_ns="modal_v1", chapter_id="chapter_01")

    r1 = run_unified_upload(reg, service="fake_svc", selection=sel, server="https://example.test", profile="default", target="lib-1", options=UploadOptions(keep_pack=False))
    assert r1.status == "FAILED" and r1.results[0].upload_id == "sess-123"
    # Even with --no-keep-pack, SESSION_OPEN archive MUST NOT be deleted!
    st = load_upload_state(sdir, "chapter_01", "modal_v1", provider_id="fake_svc", series_slug="demo-series")
    rec = st.destinations[r1.destination_key]
    arc = sdir / "output/chapter_01/modal_v1/uploads/staging/fake_svc" / r1.destination_key / rec.archive_relative_path
    assert arc.is_file()

    # Resume finishes via exact same unified runner, and now --no-keep-pack prunes archive
    r2 = run_unified_upload(reg, service="fake_svc", selection=sel, server="https://example.test", profile="default", target="lib-1", options=UploadOptions(keep_pack=False), resume_only=True)
    assert r2.status == "OK" and r2.summary.uploaded == 1
    assert ("resume", "chapter_01") in fake.calls
    assert not arc.exists()

    # UNCERTAIN blocks auto-retry (exit 6)
    sdir2 = tmp_path / "series2"
    build_series_root(sdir2)
    add_complete_chapter(sdir2, chapter_id="chapter_01", chapter_number="1")
    fake2 = FakeUploadProvider(upload_outcomes={"chapter_01": UploadResult(status="UNCERTAIN", reason_code="uncertain_state", message="timeout", global_stop=True, exit_code=EXIT_UNCERTAIN)})
    sel2 = ChapterSelection(series_dir=sdir2, output_ns="modal_v1", chapter_id="chapter_01")
    ru1 = run_unified_upload(_make_reg(fake2), service="fake_svc", selection=sel2, server="https://example.test", profile="default", target="lib-1", options=UploadOptions())
    assert ru1.status == "UNCERTAIN" and ru1.exit_code == EXIT_UNCERTAIN
    calls_before = len(fake2.calls)
    ru2 = run_unified_upload(_make_reg(fake2), service="fake_svc", selection=sel2, server="https://example.test", profile="default", target="lib-1", options=UploadOptions())
    assert ru2.status == "UNCERTAIN" and ru2.exit_code == EXIT_UNCERTAIN
    assert len(fake2.calls) == calls_before


def test_global_stop_vs_continue_on_error(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1")
    add_complete_chapter(sdir, chapter_id="chapter_02", chapter_number="2")
    add_complete_chapter(sdir, chapter_id="chapter_03", chapter_number="3")

    # Local 409 conflict with --continue-on-error continues to chapter_03
    fake_local = FakeUploadProvider(
        upload_outcomes={
            "chapter_02": UploadResult(status="CONFLICT", reason_code="remote_conflict", message="409", global_stop=False, exit_code=EXIT_REJECTED)
        }
    )
    sel = ChapterSelection(series_dir=sdir, output_ns="modal_v1", select_all=True)
    rl = run_unified_upload(_make_reg(fake_local), service="fake_svc", selection=sel, server="https://example.test", profile="default", target="lib-1", options=UploadOptions(continue_on_error=True))
    assert rl.status == "PARTIAL_FAILURE" and rl.exit_code == EXIT_REJECTED
    assert [r.status for r in rl.results] == ["UPLOADED", "FAILED", "UPLOADED"]

    # Global auth error stops immediately even WITH --continue-on-error
    sdir2 = tmp_path / "series2"
    build_series_root(sdir2)
    add_complete_chapter(sdir2, chapter_id="chapter_01", chapter_number="1")
    add_complete_chapter(sdir2, chapter_id="chapter_02", chapter_number="2")
    fake_auth = FakeUploadProvider(
        upload_outcomes={
            "chapter_01": UploadResult(status="FAILED_RETRYABLE", reason_code="auth_required", message="401", global_stop=True, exit_code=EXIT_AUTH)
        }
    )
    ra = run_unified_upload(
        _make_reg(fake_auth),
        service="fake_svc",
        selection=ChapterSelection(series_dir=sdir2, output_ns="modal_v1", select_all=True),
        server="https://example.test",
        profile="default",
        target="lib-1",
        options=UploadOptions(continue_on_error=True),
    )
    assert ra.status == "FAILED" and ra.exit_code == EXIT_AUTH
    assert [r.status for r in ra.results] == ["FAILED", "NOT_ATTEMPTED"]


def test_lock_blocks_concurrent_run_and_never_deletes_other_lock(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1")
    fake = FakeUploadProvider()
    with chapter_upload_lock(sdir, "chapter_01", "modal_v1") as lock_file:
        res = run_unified_upload(
            _make_reg(fake),
            service="fake_svc",
            selection=ChapterSelection(series_dir=sdir, output_ns="modal_v1", chapter_id="chapter_01"),
            server="https://example.test",
            profile="default",
            target="lib-1",
            options=UploadOptions(),
        )
        assert res.results[0].status == "FAILED"
        assert res.results[0].reason_code == "chapter_locked"
        assert lock_file.is_file()
    assert not lock_file.exists()


def test_interrupted_uploading_without_session_becomes_uncertain(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1")
    fake = FakeUploadProvider()
    dest = fake.resolve_destination(server="https://example.test", profile="default", target="lib-1")
    dkey = dest.destination_key()
    from kannimy_uploader.contracts import DestinationUploadRecord, UploadStateFile
    from kannimy_uploader.preflight import validate_chapter_for_upload
    vc = validate_chapter_for_upload(sdir, "chapter_01", "modal_v1")
    st = UploadStateFile(
        provider_id="fake_svc",
        series_slug=vc.series_slug,
        chapter_id="chapter_01",
        output_ns="modal_v1",
        destinations={
            dkey: DestinationUploadRecord(
                destination_key=dkey,
                provider_id="fake_svc",
                server=dest.server,
                profile=dest.profile,
                target_id=dest.target_id,
                series_slug=vc.series_slug,
                chapter_id="chapter_01",
                chapter_number=vc.chapter_number,
                output_ns="modal_v1",
                source_artifact_sha256=vc.artifact_sha256,
                handoff_revision_sha256=vc.handoff_revision_sha256,
                input_fingerprint=vc.input_fingerprint,
                status="UPLOADING",
                attempt_count=1,
                created_at="2026-01-01T00:00:00+00:00",
                updated_at="2026-01-01T00:00:00+00:00",
            )
        },
    )
    save_upload_state(sdir, st)
    res = run_unified_upload(
        _make_reg(fake),
        service="fake_svc",
        selection=ChapterSelection(series_dir=sdir, output_ns="modal_v1", chapter_id="chapter_01"),
        server="https://example.test",
        profile="default",
        target="lib-1",
        options=UploadOptions(),
    )
    assert res.status == "UNCERTAIN" and res.exit_code == EXIT_UNCERTAIN
    assert fake.calls == []
    assert ledger_path(sdir, "chapter_01", "modal_v1", "fake_svc").is_file()


def test_cli_json_smoke_with_vietnamese_title(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir, title="Mèo Đen Báo Thù")
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1")
    fake = FakeUploadProvider()
    reg = _make_reg(fake)

    rc = cli_main(
        ["upload", str(sdir), "--chapter", "chapter_01", "--output-ns", "modal_v1", "--service", "fake_svc", "--dry-run", "--json"],
        registry=reg,
    )
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["status"] == "DRY_RUN"

    rc2 = cli_main(
        ["status", str(sdir), "--chapter", "chapter_01", "--output-ns", "modal_v1", "--service", "fake_svc", "--json"],
        registry=reg,
    )
    out2 = json.loads(capsys.readouterr().out)
    assert rc2 == 0 and out2["schema_version"] == "kannimy-upload-state/1.0"
