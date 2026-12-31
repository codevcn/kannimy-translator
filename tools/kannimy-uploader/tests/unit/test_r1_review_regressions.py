"""R2 regression tests covering all Round 1 findings (UPLOADER-R1-A01..A09)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import pytest

from kannimy_uploader.backends.subprocess_runner import (
    SubprocessOutcome,
    build_sanitized_env,
    parse_strict_json_object,
    redact_secrets,
    redact_value,
    run_isolated_subprocess,
    validate_timeout_s,
)
from kannimy_uploader.contracts import (
    ChapterSelection,
    DestinationUploadRecord,
    UploadDestination,
    UploadOptions,
    UploadResult,
    UploadStateFile,
)
from kannimy_uploader.errors import (
    ArchiveValidationError,
    BackendParseError,
    EXIT_AUTH,
    EXIT_INVALID,
    EXIT_REJECTED,
    EXIT_UNCERTAIN,
    IntegrityError,
    InvalidArgumentError,
    NeedsReviewError,
    RemoteRejectedError,
    SubprocessTimeoutError,
    UncertainStateError,
)
from kannimy_uploader.ledger import load_upload_state, save_upload_state
from kannimy_uploader.preflight import validate_chapter_for_upload
from kannimy_uploader.providers.comi_read.backend import (
    ComiReadBackend,
    validate_server_url,
    verify_cbz_archive,
)
from kannimy_uploader.providers.comi_read.provider import ComiReadProvider
from kannimy_uploader.registry import UploadRegistry
from kannimy_uploader.runner import run_unified_upload

from conftest import FakeUploadProvider, add_complete_chapter, build_series_root, make_cbz, write_json


def _ok_out(payload: dict, rc: int = 0) -> SubprocessOutcome:
    return SubprocessOutcome(rc, json.dumps(payload), "", False, False, False, False, False, 0.05)


class _ScriptedBackend(ComiReadBackend):
    def __init__(self, outcomes: list[SubprocessOutcome], *, base_env: dict[str, str] | None = None) -> None:
        super().__init__(base_env=base_env)
        self._outcomes = list(outcomes)

    def resolve_binary(self) -> Path:
        return Path("comiread-cli.exe")

    def _run(self, args: list[str], *, timeout_s: float, allow_ingest_key: bool) -> SubprocessOutcome:
        return self._outcomes.pop(0)


# --- A01: never unlink untrusted outputPath outside staging ---
def test_a01_prepare_never_deletes_external_sentinel(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir)
    vc = validate_chapter_for_upload(sdir, "chapter_01", "modal_v1")

    sentinel = tmp_path / "sentinel.cbz"
    sentinel.write_bytes(b"DO-NOT-DELETE-ME")
    staging = tmp_path / "staging"

    b = _ScriptedBackend([
        SubprocessOutcome(0, "comiread-cli 0.4.2\n", "", False, False, False, False, False, 0.01),
        _ok_out({"ok": True, "packed": [{"outputPath": str(sentinel), "sha256": "0" * 64}]}),
    ])
    prov = ComiReadProvider(backend=b)
    with pytest.raises(ArchiveValidationError):
        prov.prepare(vc, staging)
    assert sentinel.is_file()
    assert sentinel.read_bytes() == b"DO-NOT-DELETE-ME"


# --- A02: strict CBZ allowlist & ComicInfo.xml checks ---
def test_a02_cbz_verifier_rejects_extra_files_and_bad_comicinfo(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir, title="Exact Title")
    add_complete_chapter(sdir, chapter_id="chapter_12_5", chapter_number="12.5")
    vc = validate_chapter_for_upload(sdir, "chapter_12_5", "modal_v1")
    staging = tmp_path / "staging"

    extra = staging / "extra.cbz"
    make_cbz(extra, vc, extra_entries={"unrelated.txt": b"sneaky"})
    with pytest.raises(ArchiveValidationError):
        verify_cbz_archive(extra, staging_dir=staging, chapter=vc)

    subdir = staging / "subdir.cbz"
    make_cbz(subdir, vc, extra_entries={"sub/note.txt": b"x"})
    with pytest.raises(ArchiveValidationError):
        verify_cbz_archive(subdir, staging_dir=staging, chapter=vc)

    bad_series = staging / "badseries.cbz"
    make_cbz(bad_series, vc, comic_series="Wrong Series")
    with pytest.raises(ArchiveValidationError):
        verify_cbz_archive(bad_series, staging_dir=staging, chapter=vc)

    bad_pc = staging / "badpc.cbz"
    make_cbz(bad_pc, vc, comic_page_count=99)
    with pytest.raises(ArchiveValidationError):
        verify_cbz_archive(bad_pc, staging_dir=staging, chapter=vc)

    bad_root = staging / "badroot.cbz"
    make_cbz(bad_root, vc, raw_xml="<WrongRoot><Series>Exact Title</Series><Number>12.5</Number></WrongRoot>")
    with pytest.raises(ArchiveValidationError):
        verify_cbz_archive(bad_root, staging_dir=staging, chapter=vc)


# --- A03: snapshot selected_pages, provenance, per-page mapping, handoff total_chunks, series fingerprint ---
@pytest.mark.parametrize("tamper", [
    "selected_pages_partial",
    "missing_snapshot_provenance",
    "bad_logical_job_key",
    "artifact_source_sha_mismatch",
    "handoff_total_chunks_bool",
    "missing_request_file",
    "vision_meta_provider_mismatch",
])
def test_a03_preflight_blocks_all_r1_bypasses(tmp_path: Path, tamper: str) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    info = add_complete_chapter(sdir)
    ns_dir = info["ns_dir"]

    if tamper == "selected_pages_partial":
        snap = json.loads((ns_dir / "input_snapshot.json").read_text(encoding="utf-8"))
        snap["selected_pages"] = [1]
        snap.pop("provider", None)
        write_json(ns_dir / "input_snapshot.json", snap)
    elif tamper == "missing_snapshot_provenance":
        snap = json.loads((ns_dir / "input_snapshot.json").read_text(encoding="utf-8"))
        snap.pop("provider", None)
        snap.pop("logical_job_key", None)
        write_json(ns_dir / "input_snapshot.json", snap)
    elif tamper == "bad_logical_job_key":
        snap = json.loads((ns_dir / "input_snapshot.json").read_text(encoding="utf-8"))
        snap["logical_job_key"] = "demo-series/chapter_01/other_ns"
        write_json(ns_dir / "input_snapshot.json", snap)
    elif tamper == "artifact_source_sha_mismatch":
        art = dict(info["artifact"])
        art["pages"] = [dict(p) for p in art["pages"]]
        art["pages"][0]["source_sha256"] = "f" * 64
        from kannimy_uploader.integrity import compute_artifact_sha256
        art["artifact_sha256"] = compute_artifact_sha256(art)
        write_json(ns_dir / "regions.json", art)
        snap = json.loads((ns_dir / "input_snapshot.json").read_text(encoding="utf-8"))
        snap["artifact_sha256"] = art["artifact_sha256"]
        write_json(ns_dir / "input_snapshot.json", snap)
    elif tamper == "handoff_total_chunks_bool":
        st = json.loads((ns_dir / "handoff/state.json").read_text(encoding="utf-8"))
        st["total_chunks"] = True
        write_json(ns_dir / "handoff/state.json", st)
    elif tamper == "missing_request_file":
        (ns_dir / "handoff/requests/chunk_01.json").unlink()
    elif tamper == "vision_meta_provider_mismatch":
        write_json(ns_dir / "vision_meta.json", {
            "schema_version": "kannimy-vision-meta/1.0",
            "job_id": info["artifact"]["job_id"],
            "artifact_sha256": info["artifact"]["artifact_sha256"],
            "provider": "kaggle",
        })

    with pytest.raises(IntegrityError):
        validate_chapter_for_upload(sdir, "chapter_01", "modal_v1", allow_needs_review=True)


def test_a03_series_metadata_changes_fingerprint_and_malformed_checkpoint_fails(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir, title="Title A")
    add_complete_chapter(sdir)
    fp1 = validate_chapter_for_upload(sdir, "chapter_01", "modal_v1").input_fingerprint

    smeta = json.loads((sdir / "series.json").read_text(encoding="utf-8"))
    smeta["title"] = "Title B"
    write_json(sdir / "series.json", smeta)
    fp2 = validate_chapter_for_upload(sdir, "chapter_01", "modal_v1").input_fingerprint
    assert fp1 != fp2

    bad_ckpt = sdir / "output/chapter_01/batchctl_bad/checkpoint.json"
    bad_ckpt.parent.mkdir(parents=True, exist_ok=True)
    bad_ckpt.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(IntegrityError):
        validate_chapter_for_upload(sdir, "chapter_01", "modal_v1")

    bad_ckpt.write_text(json.dumps({"chapters": [{"chapter_id": "chapter_01", "status": "NEEDS_REVIEW"}]}), encoding="utf-8")
    with pytest.raises(NeedsReviewError):
        validate_chapter_for_upload(sdir, "chapter_01", "modal_v1")


# --- A04: strict backend response contract ---
def test_a04_strict_exit_library_scan_and_resume_contract() -> None:
    b = _ScriptedBackend([
        _ok_out({"ok": True, "duplicate": True, "exitCode": 5, "finalPath": "/x"}, rc=5),  # missing libraryId
        _ok_out({"ok": True, "duplicate": True, "exitCode": 5, "libraryId": 7}, rc=5),  # missing finalPath
        _ok_out({"ok": True, "duplicate": True, "exitCode": 5, "libraryId": 99, "finalPath": "/x"}, rc=5),  # wrong lib
        _ok_out({"ok": True, "exitCode": 0, "libraryId": 99, "jobStatus": "completed"}, rc=0),  # exit 0 wrong lib
        _ok_out({"ok": True, "exitCode": 0, "duplicate": True, "libraryId": 7, "jobStatus": "completed"}, rc=0),  # contradictory dup on 0
        _ok_out({"ok": True, "exitCode": 0, "libraryId": 7, "uploadId": "other-session", "jobStatus": "completed"}, rc=0),  # resume mismatch
        _ok_out({"ok": True, "exitCode": 0, "libraryId": 7}, rc=0),  # missing jobStatus under wait_scan
        _ok_out({"ok": True, "exitCode": 0, "libraryId": 7, "jobStatus": "mystery_state"}, rc=0),  # unknown jobStatus
    ])
    arc = Path("dummy.cbz")
    with pytest.raises(UncertainStateError):
        b.upload_archive(archive_path=arc, library_id="7", profile="default", server="https://c.example", wait_scan=True, overwrite=False)
    with pytest.raises(UncertainStateError):
        b.upload_archive(archive_path=arc, library_id="7", profile="default", server="https://c.example", wait_scan=True, overwrite=False)
    with pytest.raises(RemoteRejectedError):
        b.upload_archive(archive_path=arc, library_id="7", profile="default", server="https://c.example", wait_scan=True, overwrite=False)
    with pytest.raises(UncertainStateError):
        b.upload_archive(archive_path=arc, library_id="7", profile="default", server="https://c.example", wait_scan=True, overwrite=False)
    with pytest.raises(UncertainStateError):
        b.upload_archive(archive_path=arc, library_id="7", profile="default", server="https://c.example", wait_scan=True, overwrite=False)
    with pytest.raises(UncertainStateError):
        b.resume_archive(upload_id="sess-1", archive_path=arc, library_id="7", profile="default", server="https://c.example", wait_scan=True, overwrite=False)

    prov = ComiReadProvider(backend=b)
    dest = prov.resolve_destination(server="https://c.example", profile="default", target="7")
    from kannimy_uploader.contracts import PreparedArtifact
    fake_art = PreparedArtifact(provider_id="comi_read", artifact_path=arc, relative_path="a.cbz", archive_sha256="a" * 64, size_bytes=10, page_count=1)
    r_miss = prov.upload(fake_art, dest, UploadOptions(wait_scan=True))
    assert r_miss.status == "UNCERTAIN" and r_miss.exit_code == 6
    assert r_miss.remote_receipt["serverSha256"] is None  # never copies local archive_sha256!
    r_unk = prov.upload(fake_art, dest, UploadOptions(wait_scan=True))
    assert r_unk.status == "UNCERTAIN" and r_unk.exit_code == 6


# --- A05 & A06: SCAN_PENDING resume, CONFLICT guard, durable commit before prune, URL case preservation ---
def test_a05_scan_pending_and_failed_retryable_with_session_resume(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir)
    fake = FakeUploadProvider(
        upload_outcomes={"chapter_01": UploadResult(status="SCAN_PENDING", upload_id="sp-1", scan_status="running", reason_code="scan_pending", exit_code=1)},
        resume_outcomes={"chapter_01": UploadResult(status="UPLOADED", upload_id="sp-1", scan_status="completed", reason_code="uploaded", exit_code=0)},
    )
    reg = UploadRegistry()
    reg.register(fake)
    sel = ChapterSelection(series_dir=sdir, output_ns="modal_v1", chapter_id="chapter_01")

    r1 = run_unified_upload(reg, service="fake_svc", selection=sel, server="https://example.test", profile="default", target="lib-1", options=UploadOptions())
    assert r1.results[0].status == "FAILED" and r1.results[0].reason_code == "scan_pending"
    # Second run MUST call resume, NOT upload!
    r2 = run_unified_upload(reg, service="fake_svc", selection=sel, server="https://example.test", profile="default", target="lib-1", options=UploadOptions())
    assert r2.status == "OK" and r2.summary.uploaded == 1
    assert [c[0] for c in fake.calls] == ["prepare", "upload", "resume"]

    # Overwrite mismatch on resume blocked!
    sdir2 = tmp_path / "series2"
    build_series_root(sdir2)
    add_complete_chapter(sdir2)
    fake2 = FakeUploadProvider(
        upload_outcomes={"chapter_01": UploadResult(status="SESSION_OPEN", upload_id="so-1", reason_code="session_open", exit_code=1)}
    )
    reg2 = UploadRegistry()
    reg2.register(fake2)
    sel2 = ChapterSelection(series_dir=sdir2, output_ns="modal_v1", chapter_id="chapter_01")
    run_unified_upload(reg2, service="fake_svc", selection=sel2, server="https://example.test", profile="default", target="lib-1", options=UploadOptions(overwrite=False))
    rm = run_unified_upload(reg2, service="fake_svc", selection=sel2, server="https://example.test", profile="default", target="lib-1", options=UploadOptions(overwrite=True))
    assert rm.results[0].reason_code == "resume_overwrite_mismatch" and rm.exit_code == EXIT_INVALID


def test_a05_conflict_completed_mismatch_and_pruned_flag(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir)
    fake = FakeUploadProvider()
    reg = UploadRegistry()
    reg.register(fake)
    sel = ChapterSelection(series_dir=sdir, output_ns="modal_v1", chapter_id="chapter_01")

    r1 = run_unified_upload(reg, service="fake_svc", selection=sel, server="https://example.test", profile="default", target="lib-1", options=UploadOptions(keep_pack=False))
    assert r1.status == "OK"
    st = load_upload_state(sdir, "chapter_01", "modal_v1", provider_id="fake_svc", series_slug="demo-series")
    rec = st.destinations[r1.destination_key]
    assert rec.archive_pruned is True and rec.archive_relative_path is None
    # Explicit archive_pruned=True allows idempotent skip!
    r2 = run_unified_upload(reg, service="fake_svc", selection=sel, server="https://example.test", profile="default", target="lib-1", options=UploadOptions())
    assert r2.summary.skipped == 1

    # Clearing archive_pruned while archive_relative_path=None MUST NOT skip or blind upload without --overwrite!
    bad_rec = rec.model_copy(update={"archive_pruned": False})
    save_upload_state(sdir, st.model_copy(update={"destinations": {r1.destination_key: bad_rec}}))
    r3 = run_unified_upload(reg, service="fake_svc", selection=sel, server="https://example.test", profile="default", target="lib-1", options=UploadOptions(overwrite=False))
    assert r3.results[0].reason_code == "completed_record_mismatch" and r3.exit_code == EXIT_REJECTED

    # CONFLICT blocks blind re-upload without --overwrite!
    conf_rec = rec.model_copy(update={"status": "CONFLICT", "archive_pruned": False})
    save_upload_state(sdir, st.model_copy(update={"destinations": {r1.destination_key: conf_rec}}))
    r4 = run_unified_upload(reg, service="fake_svc", selection=sel, server="https://example.test", profile="default", target="lib-1", options=UploadOptions(overwrite=False))
    assert r4.results[0].reason_code == "remote_conflict" and r4.exit_code == EXIT_REJECTED


def test_a05_ledger_rejects_dup_keys_and_url_case_sensitive_dest_key(tmp_path: Path) -> None:
    d1 = UploadDestination(provider_id="comi_read", server="https://COMI.Example.com:443/TeamA/", profile="default", target_id="1")
    d2 = UploadDestination(provider_id="comi_read", server="https://comi.example.com/teama", profile="default", target_id="1")
    assert d1.destination_key() != d2.destination_key()
    assert validate_server_url("https://COMI.Example.com:443/TeamA/") == "https://comi.example.com/TeamA"
    with pytest.raises(InvalidArgumentError):
        validate_server_url("https://comi.example.com?token=1")
    with pytest.raises(InvalidArgumentError):
        validate_server_url("https://comi.example.com#frag")

    dup_ledger = tmp_path / "output/chapter_01/modal_v1/uploads/fake_svc_state.json"
    dup_ledger.parent.mkdir(parents=True, exist_ok=True)
    dup_ledger.write_text('{"schema_version":"kannimy-upload-state/1.0","schema_version":"kannimy-upload-state/1.0"}', encoding="utf-8")
    with pytest.raises(IntegrityError):
        load_upload_state(tmp_path, "chapter_01", "modal_v1", provider_id="fake_svc", series_slug="demo")


# --- A06: failure injection on final ledger write keeps archive & returns UNCERTAIN ---
def test_a06_final_ledger_write_failure_preserves_archive_and_uncertain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import kannimy_uploader.runner as runner_mod

    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir)
    fake = FakeUploadProvider()
    reg = UploadRegistry()
    reg.register(fake)
    orig_save = runner_mod.save_upload_state
    calls = {"n": 0}

    def flaky_save(series_dir: Path, state: UploadStateFile):
        calls["n"] += 1
        if calls["n"] == 3:  # 1=PACKED, 2=UPLOADING, 3=final ledger commit
            raise OSError("simulated disk full")
        return orig_save(series_dir, state)

    monkeypatch.setattr(runner_mod, "save_upload_state", flaky_save)
    res = run_unified_upload(
        reg,
        service="fake_svc",
        selection=ChapterSelection(series_dir=sdir, output_ns="modal_v1", chapter_id="chapter_01"),
        server="https://example.test",
        profile="default",
        target="lib-1",
        options=UploadOptions(keep_pack=False),
    )
    assert res.status == "UNCERTAIN" and res.exit_code == EXIT_UNCERTAIN
    staged = list((sdir / "output/chapter_01/modal_v1/uploads/staging").rglob("*.pkg"))
    assert len(staged) == 1  # archive was NOT pruned!


# --- A07: timeout validation & real Windows suspended Job tree cleanup ---
def test_a07_timeout_validation_and_real_grandchild_cleanup(tmp_path: Path) -> None:
    for bad in (True, False, 0, -1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            validate_timeout_s(bad)  # type: ignore[arg-type]

    pid_file = tmp_path / "grandchild.pid"
    script = (
        f"import subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], "
        f"stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        f"open(r'{pid_file}', 'w').write(str(p.pid)); "
        f"time.sleep(30)"
    )
    with pytest.raises(SubprocessTimeoutError):
        run_isolated_subprocess(Path(sys.executable), ["-c", script], env=build_sanitized_env(), timeout_s=1.0)
    assert pid_file.is_file()
    gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
    time.sleep(0.3)
    # Confirm grandchild process no longer exists!
    if sys.platform == "win32":
        chk = subprocess.run(["tasklist", "/FI", f"PID eq {gc_pid}", "/NH"], capture_output=True, text=True)
        assert str(gc_pid) not in chk.stdout


# --- A08: NaN/Infinity JSON rejection, truncated stdout rejection, short secret redaction ---
def test_a08_strict_json_truncation_and_short_secret_redaction() -> None:
    with pytest.raises(BackendParseError):
        parse_strict_json_object('{"a": NaN}')
    with pytest.raises(BackendParseError):
        parse_strict_json_object('{"a": Infinity}')

    short_secret = "z9!"
    assert short_secret not in redact_secrets(f"err {short_secret} ok", extra_secrets=(short_secret,))
    sanitized = redact_value({"receipt": {"note": f"leaked {short_secret}"}, "list": [short_secret]}, extra_secrets=(short_secret,))
    assert short_secret not in json.dumps(sanitized)

    b = _ScriptedBackend([
        SubprocessOutcome(0, '{"ok":true,"exitCode":0,"libraryId":7,"jobStatus":"completed"}', "", True, False, False, False, False, 0.01),
        SubprocessOutcome(0, '{"ok":true,"exitCode":0,"libraryId":7,"jobStatus":"completed"}', "", False, False, True, False, False, 0.01),
    ])
    with pytest.raises(UncertainStateError):
        b.upload_archive(archive_path=Path("x.cbz"), library_id="7", profile="default", server="https://c.example", wait_scan=True, overwrite=False)
    with pytest.raises(UncertainStateError):
        b.upload_archive(archive_path=Path("x.cbz"), library_id="7", profile="default", server="https://c.example", wait_scan=True, overwrite=False)

    # Secret straddling the 500-char truncation boundary must still be fully redacted!
    boundary_secret = "S3CR3T_BOUNDARY_KEY_99999"
    long_err = ("x" * 490) + boundary_secret + ("y" * 20)
    b_trunc = _ScriptedBackend([
        SubprocessOutcome(1, json.dumps({"ok": False, "error": long_err}), "", False, False, False, False, False, 0.01),
    ], base_env={"COMI_INGEST_KEY": boundary_secret, "KANNIMY_COMIREAD_KEY_SERVER": "https://c.example"})
    with pytest.raises(UncertainStateError) as ei:
        b_trunc.upload_archive(archive_path=Path("x.cbz"), library_id="7", profile="default", server="https://c.example", wait_scan=True, overwrite=False)
    assert "S3CR3T" not in ei.value.message


# --- A09: preserve exit codes 3/10 on PARTIAL_FAILURE, unexpected exception isolation, dry-run unresolved ---
def test_a09_batch_exit_code_preservation_exception_isolation_and_dry_run_unresolved(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1")
    add_complete_chapter(sdir, chapter_id="chapter_02", chapter_number="2")
    add_complete_chapter(sdir, chapter_id="chapter_03", chapter_number="3")

    fake = FakeUploadProvider(
        upload_outcomes={
            "chapter_02": UploadResult(status="FAILED_RETRYABLE", reason_code="auth_required", message="401", global_stop=True, exit_code=EXIT_AUTH)
        }
    )
    reg = UploadRegistry()
    reg.register(fake)
    res = run_unified_upload(
        reg,
        service="fake_svc",
        selection=ChapterSelection(series_dir=sdir, output_ns="modal_v1", select_all=True),
        server="https://example.test",
        profile="default",
        target="lib-1",
        options=UploadOptions(continue_on_error=True),
    )
    assert res.status == "PARTIAL_FAILURE" and res.exit_code == EXIT_AUTH
    assert [r.status for r in res.results] == ["UPLOADED", "FAILED", "NOT_ATTEMPTED"]

    # Unexpected exception in chapter 2 keeps chapter 1 UPLOADED and marks chapter 3 NOT_ATTEMPTED
    class _BoomProvider(FakeUploadProvider):
        def upload(self, artifact, destination, options):
            ch_id = json.loads(artifact.artifact_path.read_text(encoding="utf-8"))["ch"]
            if ch_id == "chapter_02":
                raise RuntimeError("boom!")
            return super().upload(artifact, destination, options)

    sdir2 = tmp_path / "series2"
    build_series_root(sdir2)
    add_complete_chapter(sdir2, chapter_id="chapter_01", chapter_number="1")
    add_complete_chapter(sdir2, chapter_id="chapter_02", chapter_number="2")
    add_complete_chapter(sdir2, chapter_id="chapter_03", chapter_number="3")
    reg2 = UploadRegistry()
    reg2.register(_BoomProvider())
    rb = run_unified_upload(
        reg2,
        service="fake_svc",
        selection=ChapterSelection(series_dir=sdir2, output_ns="modal_v1", select_all=True),
        server="https://example.test",
        profile="default",
        target="lib-1",
        options=UploadOptions(),
    )
    assert rb.status == "UNCERTAIN" and rb.exit_code == EXIT_UNCERTAIN
    assert [r.status for r in rb.results] == ["UPLOADED", "UNCERTAIN", "NOT_ATTEMPTED"]

    # dry-run with unresolved destination MUST fail (not approval-ready exit 0!)
    class _NoDestProvider(FakeUploadProvider):
        def resolve_destination(self, *, server, profile, target, require_target=True):
            raise InvalidArgumentError("missing target")

    reg3 = UploadRegistry()
    reg3.register(_NoDestProvider())
    rd = run_unified_upload(
        reg3,
        service="fake_svc",
        selection=ChapterSelection(series_dir=sdir2, output_ns="modal_v1", chapter_id="chapter_01"),
        server=None,
        profile="default",
        target=None,
        options=UploadOptions(dry_run=True),
    )
    assert rd.status == "GATE_FAILED" and rd.exit_code == EXIT_INVALID
