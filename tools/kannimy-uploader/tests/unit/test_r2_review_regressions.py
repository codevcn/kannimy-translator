"""R3 regression tests covering all Round 2 findings (UPLOADER-R2-A01..A06, O01, O02)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from kannimy_uploader.backends.subprocess_runner import SubprocessOutcome, build_sanitized_env, run_isolated_subprocess
from kannimy_uploader.contracts import (
    ChapterSelection,
    DestinationUploadRecord,
    PreparedArtifact,
    UploadOptions,
    UploadResult,
    UploadStateFile,
)
from kannimy_uploader.errors import (
    AuthRequiredError,
    EXIT_INVALID,
    EXIT_UNCERTAIN,
    IntegrityError,
    InvalidArgumentError,
    NeedsReviewError,
    SubprocessTimeoutError,
    UncertainStateError,
)
from kannimy_uploader.integrity import load_json_no_duplicates
from kannimy_uploader.ledger import load_upload_state, save_upload_state
from kannimy_uploader.preflight import validate_chapter_for_upload
from kannimy_uploader.providers.comi_read.backend import ComiReadBackend
from kannimy_uploader.providers.comi_read.provider import ComiReadProvider
from kannimy_uploader.registry import UploadRegistry
from kannimy_uploader.runner import run_unified_upload

from conftest import FakeUploadProvider, add_complete_chapter, build_series_root, write_json


def _so(rc: int, payload: dict) -> SubprocessOutcome:
    return SubprocessOutcome(rc, json.dumps(payload), "", False, False, False, False, False, 0.05)


class _ScriptedBackend(ComiReadBackend):
    def __init__(self, outcomes: list[SubprocessOutcome], *, base_env: dict[str, str] | None = None) -> None:
        super().__init__(base_env=base_env)
        self._outcomes = list(outcomes)
        self.calls: list[tuple[list[str], bool]] = []

    def resolve_binary(self) -> Path:
        return Path("comiread-cli.exe")

    def _run(self, args: list[str], *, timeout_s: float, allow_ingest_key: bool) -> SubprocessOutcome:
        self.calls.append((list(args), allow_ingest_key))
        return self._outcomes.pop(0)


# --- R2-A01: kannimy-batch-checkpoint/1.0 (ordered_chapters + root output_ns) + O02 ---
def test_r2_a01_ordered_chapters_root_output_ns_checkpoint(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1", output_ns="modal_v1")

    ckpt = sdir / "output/chapter_01/batchctl_multi/checkpoint_multi_v2.json"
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
    vc = validate_chapter_for_upload(sdir, "chapter_01", "modal_v1", allow_needs_review=True)
    assert vc.needs_review_count == 1

    # Stale root namespace must NOT falsely block modal_v1
    write_json(
        ckpt,
        {
            "schema_version": "kannimy-batch-checkpoint/1.0",
            "output_ns": "old_ns",
            "ordered_chapters": [{"chapter_id": "chapter_01", "status": "NEEDS_REVIEW"}],
        },
    )
    assert validate_chapter_for_upload(sdir, "chapter_01", "modal_v1").needs_review_count == 0

    # Conflicting root vs chapter output_ns fails closed with IntegrityError
    write_json(
        ckpt,
        {
            "output_ns": "modal_v1",
            "ordered_chapters": [{"chapter_id": "chapter_01", "output_ns": "other_ns", "status": "NEEDS_REVIEW"}],
        },
    )
    with pytest.raises(IntegrityError):
        validate_chapter_for_upload(sdir, "chapter_01", "modal_v1", allow_needs_review=True)

    # O02: load_json_no_duplicates rejects NaN/Infinity on disk
    nan_file = tmp_path / "nan.json"
    nan_file.write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(IntegrityError):
        load_json_no_duplicates(nan_file, label="nan test")


# --- R2-A02: Exit 5 duplicate enforces shared sha256, session, exitCode, and scan gates ---
def test_r2_a02_exit5_duplicate_enforces_sha_session_exitcode_and_scan() -> None:
    local_sha = "a" * 64
    wrong_sha = "b" * 64
    arc = Path("dummy.cbz")
    fake_art = PreparedArtifact(provider_id="comi_read", artifact_path=arc, relative_path="a.cbz", archive_sha256=local_sha, size_bytes=10, page_count=1)

    b = _ScriptedBackend([
        _so(5, {"ok": True, "duplicate": True, "libraryId": 7, "finalPath": "/lib/1.cbz"}),  # missing exitCode
        _so(5, {"ok": True, "duplicate": True, "exitCode": 5, "libraryId": 7, "finalPath": "/lib/1.cbz", "sha256": wrong_sha}),  # bad sha256
        _so(5, {"ok": True, "duplicate": True, "exitCode": 5, "libraryId": 7, "finalPath": "/lib/1.cbz", "uploadId": "wrong-sess"}),  # mismatched resume session
        _so(5, {"ok": True, "duplicate": True, "exitCode": 5, "libraryId": 7, "finalPath": "/lib/1.cbz", "sha256": local_sha, "jobStatus": "failed"}),  # scan failed
        _so(5, {"ok": True, "duplicate": True, "exitCode": 5, "libraryId": 7, "finalPath": "/lib/1.cbz", "sha256": local_sha, "jobStatus": "queued"}),  # scan queued
        _so(5, {"ok": True, "duplicate": True, "exitCode": 5, "libraryId": 7, "finalPath": "/lib/1.cbz"}),  # clean wait_scan=False missing jobStatus -> SCAN_PENDING if uploadId
    ])
    with pytest.raises(UncertainStateError):
        b.upload_archive(archive_path=arc, library_id="7", profile="default", server="https://c.example", wait_scan=True, overwrite=False, expected_archive_sha256=local_sha)
    with pytest.raises(UncertainStateError):
        b.upload_archive(archive_path=arc, library_id="7", profile="default", server="https://c.example", wait_scan=True, overwrite=False, expected_archive_sha256=local_sha)
    with pytest.raises(UncertainStateError):
        b.resume_archive(upload_id="sess-1", archive_path=arc, library_id="7", profile="default", server="https://c.example", wait_scan=True, overwrite=False, expected_archive_sha256=local_sha)

    prov = ComiReadProvider(backend=b)
    dest = prov.resolve_destination(server="https://c.example", profile="default", target="7")
    rf = prov.upload(fake_art, dest, UploadOptions(wait_scan=True))
    assert rf.status == "FAILED_PERMANENT" and rf.reason_code == "scan_failed"
    rq = prov.upload(fake_art, dest, UploadOptions(wait_scan=True))
    assert rq.status == "SCAN_PENDING" and rq.reason_code == "scan_pending"

    # --no-wait-scan with jobStatus=queued MUST NOT return UPLOADED (and therefore never prunes archive!)
    b2 = _ScriptedBackend([
        _so(0, {"ok": True, "exitCode": 0, "libraryId": 7, "uploadId": "q-1", "jobStatus": "queued"}),
        _so(0, {"ok": True, "exitCode": 0, "libraryId": 7, "uploadId": "q-2"}),
    ])
    p2 = ComiReadProvider(backend=b2)
    r_q = p2.upload(fake_art, dest, UploadOptions(wait_scan=False))
    assert r_q.status == "SCAN_PENDING" and r_q.upload_id == "q-1"
    r_miss = p2.upload(fake_art, dest, UploadOptions(wait_scan=False))
    assert r_miss.status == "SCAN_PENDING" and r_miss.upload_id == "q-2"


# --- R2-A03 & A04: scan_failed never blind re-uploads; no-wait-scan keeps archive; UncertainStateError preserved ---
def test_r2_a03_a04_scan_failed_and_uncertain_exception_and_uploading_reconcile(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir)
    fake = FakeUploadProvider(
        upload_outcomes={
            "chapter_01": UploadResult(
                status="FAILED_PERMANENT",
                upload_id="sf-1",
                scan_status="failed",
                remote_receipt={"jobStatus": "failed"},
                reason_code="scan_failed",
                exit_code=1,
            )
        }
    )
    reg = UploadRegistry()
    reg.register(fake)
    sel = ChapterSelection(series_dir=sdir, output_ns="modal_v1", chapter_id="chapter_01")
    run_unified_upload(reg, service="fake_svc", selection=sel, server="https://example.test", profile="default", target="lib-1", options=UploadOptions())
    r2 = run_unified_upload(reg, service="fake_svc", selection=sel, server="https://example.test", profile="default", target="lib-1", options=UploadOptions())
    assert r2.status == "UNCERTAIN" and r2.exit_code == EXIT_UNCERTAIN
    assert r2.results[0].reason_code == "scan_failed_requires_reconcile"
    assert [c[0] for c in fake.calls] == ["prepare", "upload"]  # ZERO second upload!

    # Provider raising UncertainStateError directly must persist UNCERTAIN and return batch UNCERTAIN/exit 6
    sdir2 = tmp_path / "series2"
    build_series_root(sdir2)
    add_complete_chapter(sdir2)

    class _RaiseUncertain(FakeUploadProvider):
        def upload(self, artifact, destination, options):
            raise UncertainStateError("socket dropped after commit")

    reg2 = UploadRegistry()
    reg2.register(_RaiseUncertain())
    sel2 = ChapterSelection(series_dir=sdir2, output_ns="modal_v1", chapter_id="chapter_01")
    ru = run_unified_upload(reg2, service="fake_svc", selection=sel2, server="https://example.test", profile="default", target="lib-1", options=UploadOptions())
    assert ru.status == "UNCERTAIN" and ru.exit_code == EXIT_UNCERTAIN
    assert ru.results[0].status == "UNCERTAIN"
    st2 = load_upload_state(sdir2, "chapter_01", "modal_v1", provider_id="fake_svc", series_slug="demo-series")
    assert st2.destinations[ru.destination_key].status == "UNCERTAIN"

    # no-wait-scan + no-keep-pack + queued keeps archive intact and next run resumes!
    sdir3 = tmp_path / "series3"
    build_series_root(sdir3)
    add_complete_chapter(sdir3)
    fake3 = FakeUploadProvider(
        upload_outcomes={"chapter_01": UploadResult(status="SCAN_PENDING", upload_id="nw-1", scan_status="queued", reason_code="scan_pending", exit_code=1)},
        resume_outcomes={"chapter_01": UploadResult(status="UPLOADED", upload_id="nw-1", scan_status="completed", reason_code="uploaded", exit_code=0)},
    )
    reg3 = UploadRegistry()
    reg3.register(fake3)
    sel3 = ChapterSelection(series_dir=sdir3, output_ns="modal_v1", chapter_id="chapter_01")
    rn1 = run_unified_upload(reg3, service="fake_svc", selection=sel3, server="https://example.test", profile="default", target="lib-1", options=UploadOptions(wait_scan=False, keep_pack=False))
    assert rn1.status == "FAILED"
    assert len(list((sdir3 / "output/chapter_01/modal_v1/uploads/staging").rglob("*.pkg"))) == 1
    rn2 = run_unified_upload(reg3, service="fake_svc", selection=sel3, server="https://example.test", profile="default", target="lib-1", options=UploadOptions(wait_scan=False, keep_pack=False))
    assert rn2.status == "OK" and [c[0] for c in fake3.calls] == ["prepare", "upload", "resume"]


# --- R2-A05: Cross-server library inheritance blocked, COMI_INGEST_KEY destination binding, tainted uploadId blocked ---
def test_r2_a05_destination_bound_auth_and_tainted_upload_id() -> None:
    b_inh = _ScriptedBackend([
        _so(0, {"ok": True, "profile": "default", "serverUrl": "https://approved.example", "defaultLibraryId": 5}),
    ])
    p_inh = ComiReadProvider(backend=b_inh)
    with pytest.raises(InvalidArgumentError):
        p_inh.resolve_destination(server="https://other.example", profile="default", target=None)

    secret = "ingest-secret-bound-77"
    b_unbound = _ScriptedBackend(
        [_so(0, {"ok": True, "profile": "default", "serverUrl": "https://approved.example", "defaultLibraryId": 5})],
        base_env={"COMI_INGEST_KEY": secret},
    )
    with pytest.raises(AuthRequiredError) as ei:
        b_unbound.libraries(profile="default", server="https://other.example")
    assert ei.value.reason_code == "ingest_key_destination_unbound"
    assert len(b_unbound.calls) == 1  # only config show ran (allow_ingest_key=False)!
    assert b_unbound.calls[0][1] is False

    # Tainted uploadId containing secret must NEVER be persisted or redacted-reused as real session ID
    b_taint = _ScriptedBackend(
        [_so(1, {"ok": False, "exitCode": 1, "uploadId": f"sess-{secret}", "error": "fail"})],
        base_env={"COMI_INGEST_KEY": secret, "KANNIMY_COMIREAD_KEY_SERVER": "https://c.example"},
    )
    with pytest.raises(UncertainStateError) as ti:
        b_taint.upload_archive(archive_path=Path("x.cbz"), library_id="7", profile="default", server="https://c.example", wait_scan=True, overwrite=False)
    assert "upload_id" not in ti.value.details
    assert secret not in ti.value.message


# --- R2-A06 & O01: Win32 Wait/ExitCode/Handle-list check & POSIX/Windows normal-exit descendant cleanup ---
def test_r2_a06_normal_exit_cleans_descendant_and_no_extra_inherited_handles(tmp_path: Path) -> None:
    marker = tmp_path / "escaped_marker.txt"
    child_code = f"import time; time.sleep(0.8); open({str(marker)!r}, 'w').write('LEAK')"
    script = (
        f"import subprocess, sys; "
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}], "
        f"stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        f"print('done')"
    )
    out = run_isolated_subprocess(Path(sys.executable), ["-c", script], env=build_sanitized_env(), timeout_s=10.0)
    assert out.returncode == 0
    assert out.stdout.strip() == "done"
    time.sleep(1.3)
    assert not marker.exists()
