"""Unit tests for Comi Read backend: URL policy, COMI_INGEST_KEY scoping, exit codes, CBZ verifier (C6, C7)."""

from __future__ import annotations

import json
from pathlib import Path
import stat
import zipfile

import pytest

from kannimy_uploader.backends.subprocess_runner import SubprocessOutcome
from kannimy_uploader.contracts import UploadOptions
from kannimy_uploader.errors import (
    ArchiveValidationError,
    AuthRequiredError,
    BinaryIncompatibleError,
    InsufficientStorageError,
    InvalidArgumentError,
    RemoteConflictError,
    RemoteRejectedError,
    ServiceUnavailableError,
    UncertainStateError,
)
from kannimy_uploader.preflight import validate_chapter_for_upload
from kannimy_uploader.providers.comi_read.backend import (
    ComiReadBackend,
    validate_server_url,
    verify_cbz_archive,
)
from kannimy_uploader.providers.comi_read.provider import ComiReadProvider

from conftest import add_complete_chapter, build_series_root, make_cbz


class _RecordingBackend(ComiReadBackend):
    def __init__(self, *, outcomes: list[SubprocessOutcome], base_env: dict[str, str] | None = None) -> None:
        super().__init__(base_env=base_env)
        self._outcomes = list(outcomes)
        self.recorded: list[tuple[list[str], bool]] = []

    def resolve_binary(self) -> Path:
        return Path("comiread-cli.exe")

    def _run(self, args: list[str], *, timeout_s: float, allow_ingest_key: bool) -> SubprocessOutcome:
        self.recorded.append((list(args), allow_ingest_key))
        return self._outcomes.pop(0)


def test_validate_server_url_policy() -> None:
    assert validate_server_url("https://comi.example.com/") == "https://comi.example.com"
    assert validate_server_url("http://127.0.0.1:8080/") == "http://127.0.0.1:8080"
    assert validate_server_url("http://localhost:3000") == "http://localhost:3000"
    for bad in ("http://remote.example.com", "https://user:pass@remote.example.com", "ftp://remote.example.com", "--evil", "https://ok.com\\bad"):
        with pytest.raises(InvalidArgumentError):
            validate_server_url(bad)


def _so(rc: int, stdout: str, stderr: str = "", out_trunc: bool = False, err_trunc: bool = False) -> SubprocessOutcome:
    return SubprocessOutcome(rc, stdout, stderr, out_trunc, err_trunc, False, False, False, 0.1)


def test_version_compatibility_and_ingest_key_scoping(tmp_path: Path) -> None:
    b_old = _RecordingBackend(outcomes=[_so(0, "comiread-cli 0.4.1\n")])
    with pytest.raises(BinaryIncompatibleError):
        b_old.ensure_compatible()

    b_ok = _RecordingBackend(
        outcomes=[
            _so(0, "comiread-cli 0.4.2\n"),
            _so(0, '{"ok":true,"packed":[]}'),
            _so(0, '{"ok":true,"authenticated":true}'),
        ],
        base_env={"COMI_INGEST_KEY": "super-secret-ingest-key-99", "KANNIMY_COMIREAD_KEY_SERVER": "https://comi.example.com"},
    )
    b_ok.ensure_compatible()
    b_ok.pack_chapter(series_dir=tmp_path, chapter_id="chapter_01", output_ns="modal_v1", out_dir=tmp_path)
    b_ok.auth_status(profile="default", server="https://comi.example.com")
    # Offline commands MUST NOT allow COMI_INGEST_KEY; remote commands MAY!
    assert b_ok.recorded[0][1] is False
    assert b_ok.recorded[1][1] is False
    assert b_ok.recorded[2][1] is True


def test_exit_code_mapping_and_secret_redaction() -> None:
    secret = "ingest-leak-test-token-42"
    b = _RecordingBackend(
        outcomes=[
            _so(5, json.dumps({"ok": True, "duplicate": True, "exitCode": 5, "libraryId": 7, "finalPath": "/lib/ch1.cbz"})),
            _so(5, json.dumps({"ok": True, "duplicate": True, "exitCode": 5, "libraryId": 99, "finalPath": "/lib/ch1.cbz"})),
            _so(3, json.dumps({"ok": False, "exitCode": 3, "error": f"401 bad key {secret}"})),
            _so(4, json.dumps({"ok": False, "exitCode": 4, "error": "409 conflict"})),
            _so(4, json.dumps({"ok": False, "exitCode": 4, "error": "507 insufficient storage"})),
            _so(4, json.dumps({"ok": False, "exitCode": 4, "error": "503 service unavailable"})),
            _so(1, json.dumps({"ok": False, "exitCode": 1, "uploadId": "up-abc", "error": "network drop"})),
            _so(1, "not json at all"),
        ],
        base_env={"COMI_INGEST_KEY": secret, "KANNIMY_COMIREAD_KEY_SERVER": "https://comi.example.com"},
    )
    arc = Path("dummy.cbz")
    rc, pay = b.upload_archive(archive_path=arc, library_id="7", profile="default", server="https://comi.example.com", wait_scan=True, overwrite=False)
    assert rc == 5 and pay["duplicate"] is True

    with pytest.raises(RemoteRejectedError):
        b.upload_archive(archive_path=arc, library_id="7", profile="default", server="https://comi.example.com", wait_scan=True, overwrite=False)
    with pytest.raises(AuthRequiredError) as ei:
        b.upload_archive(archive_path=arc, library_id="7", profile="default", server="https://comi.example.com", wait_scan=True, overwrite=False)
    assert secret not in ei.value.message
    with pytest.raises(RemoteConflictError):
        b.upload_archive(archive_path=arc, library_id="7", profile="default", server="https://comi.example.com", wait_scan=True, overwrite=False)
    with pytest.raises(InsufficientStorageError) as si:
        b.upload_archive(archive_path=arc, library_id="7", profile="default", server="https://comi.example.com", wait_scan=True, overwrite=False)
    assert si.value.global_stop is True
    with pytest.raises(ServiceUnavailableError) as svi:
        b.upload_archive(archive_path=arc, library_id="7", profile="default", server="https://comi.example.com", wait_scan=True, overwrite=False)
    assert svi.value.global_stop is True
    with pytest.raises(UncertainStateError) as ui:
        b.upload_archive(archive_path=arc, library_id="7", profile="default", server="https://comi.example.com", wait_scan=True, overwrite=False)
    assert ui.value.details.get("upload_id") == "up-abc"
    with pytest.raises(UncertainStateError):
        b.upload_archive(archive_path=arc, library_id="7", profile="default", server="https://comi.example.com", wait_scan=True, overwrite=False)

    # Check provider converts upload_id on exit 1 into SESSION_OPEN (resumable!)
    b2 = _RecordingBackend(
        outcomes=[_so(1, json.dumps({"ok": False, "uploadId": "up-res", "error": "drop"}))],
    )
    prov = ComiReadProvider(backend=b2)
    dest = prov.resolve_destination(server="https://comi.example.com", profile="default", target="7")
    from kannimy_uploader.contracts import PreparedArtifact
    fake_art = PreparedArtifact(provider_id="comi_read", artifact_path=arc, relative_path="a.cbz", archive_sha256="a" * 64, size_bytes=10, page_count=1)
    ur = prov.upload(fake_art, dest, UploadOptions())
    assert ur.status == "SESSION_OPEN" and ur.upload_id == "up-res"


def test_comiread_provider_auth_targets_resume_and_scan_states(tmp_path: Path) -> None:
    from kannimy_uploader.contracts import DestinationUploadRecord

    b = _RecordingBackend(
        outcomes=[
            _so(0, "comiread-cli 0.4.2\n"),
            _so(0, json.dumps({"ok": True, "profile": "default", "serverUrl": "https://saved.example", "defaultLibraryId": 5})),
            _so(0, "comiread-cli 0.4.2\n"),
            _so(0, json.dumps({"ok": True, "authenticated": True, "username": "alice", "authType": "oidc"})),
            _so(0, "comiread-cli 0.4.2\n"),
            _so(0, json.dumps({"ok": True, "libraries": [{"id": 5, "name": "Manga", "type": 0, "folderCount": 1}]})),
            _so(0, json.dumps({"ok": True, "exitCode": 0, "status": "accepted", "uploadId": "u1", "jobId": 9, "jobStatus": "running", "libraryId": 5})),
            _so(0, json.dumps({"ok": True, "exitCode": 0, "status": "accepted", "uploadId": "u1", "jobId": 9, "jobStatus": "failed", "libraryId": 5})),
            _so(0, json.dumps({"ok": True, "exitCode": 0, "status": "accepted", "uploadId": "u1", "jobId": 9, "jobStatus": "completed", "libraryId": 5})),
        ]
    )
    prov = ComiReadProvider(backend=b)
    assert prov.availability().compatible is True
    dest = prov.resolve_destination(server=None, profile="default", target=None)
    assert dest.server == "https://saved.example" and dest.target_id == "5"
    auth = prov.auth_status(dest)
    assert auth.authenticated is True and auth.username == "alice"
    tgts = prov.list_targets(dest)
    assert len(tgts) == 1 and tgts[0].target_id == "5"

    rec = DestinationUploadRecord(
        destination_key=dest.destination_key(),
        provider_id="comi_read",
        server=dest.server,
        profile=dest.profile,
        target_id=dest.target_id,
        series_slug="demo",
        chapter_id="chapter_01",
        chapter_number="1",
        output_ns="modal_v1",
        source_artifact_sha256="1" * 64,
        handoff_revision_sha256="2" * 64,
        input_fingerprint="3" * 64,
        archive_sha256="4" * 64,
        upload_id="u1",
        status="SESSION_OPEN",
        attempt_count=1,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    arc = tmp_path / "a.cbz"
    arc.write_bytes(b"zip")
    r_pend = prov.resume(rec, arc, dest, UploadOptions(wait_scan=True))
    assert r_pend.status == "SCAN_PENDING"
    r_fail = prov.resume(rec, arc, dest, UploadOptions(wait_scan=True))
    assert r_fail.status == "FAILED_PERMANENT" and r_fail.reason_code == "scan_failed"
    r_ok = prov.resume(rec, arc, dest, UploadOptions(wait_scan=True))
    assert r_ok.status == "UPLOADED" and r_ok.scan_status == "completed"


def test_verify_cbz_archive_valid_and_negative_cases(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, chapter_id="chapter_12_5", chapter_number="12.5")
    vc = validate_chapter_for_upload(sdir, "chapter_12_5", "modal_v1")
    staging = tmp_path / "staging"

    good = staging / "good.cbz"
    sha = make_cbz(good, vc)
    assert verify_cbz_archive(good, staging_dir=staging, chapter=vc) == sha

    # Traversal entry
    trav = staging / "trav.cbz"
    make_cbz(trav, vc, extra_entries={"../evil.txt": b"x"})
    with pytest.raises(ArchiveValidationError):
        verify_cbz_archive(trav, staging_dir=staging, chapter=vc)

    # Wrong chapter number in ComicInfo.xml
    bad_num = staging / "badnum.cbz"
    make_cbz(bad_num, vc, comic_number="12")
    with pytest.raises(ArchiveValidationError):
        verify_cbz_archive(bad_num, staging_dir=staging, chapter=vc)

    # DTD entity injection blocked
    dtd = staging / "dtd.cbz"
    make_cbz(dtd, vc, raw_xml='<!DOCTYPE ComicInfo [<!ENTITY x "y">]><ComicInfo><Number>12.5</Number></ComicInfo>')
    with pytest.raises(ArchiveValidationError):
        verify_cbz_archive(dtd, staging_dir=staging, chapter=vc)

    # Symlink entry inside zip blocked
    sym = staging / "sym.cbz"
    make_cbz(sym, vc)
    with zipfile.ZipFile(sym, "a") as zf:
        zi = zipfile.ZipInfo("link")
        zi.create_system = 3
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, b"/etc/passwd")
    with pytest.raises(ArchiveValidationError):
        verify_cbz_archive(sym, staging_dir=staging, chapter=vc)
