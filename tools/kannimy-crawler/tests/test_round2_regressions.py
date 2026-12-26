"""Round-2 regression tests addressing all CRAWLER-R1-A01..A09 findings."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from PIL import Image
import pytest

from kannimy_crawler import cli
from kannimy_crawler.backends.manga_downloader import (
    ENV_BIN_VAR,
    MangaDownloaderBackend,
    _parse_listing_json,
    _terminate_process_tree,
)
from kannimy_crawler.contracts import (
    ACQUISITION_SCHEMA_VERSION,
    AcquisitionManifest,
    AssetDescriptor,
    ChapterDescriptor,
    CrawlOptions,
    DownloadPageTask,
    DownloadPlan,
    ProvenanceDescriptor,
    SeriesDescriptor,
)
from kannimy_crawler.download import ImageDownloader
from kannimy_crawler.errors import (
    EXIT_OK,
    ChapterCollisionError,
    InvalidArgumentError,
    StagingValidationError,
    SubprocessTimeoutError,
    UnsupportedCapabilityError,
)
from kannimy_crawler.importer import KannimyFolderImporter
from kannimy_crawler.providers.comix.provider import ComixProvider
from kannimy_crawler.providers.webtoons.provider import WebtoonsProvider
from kannimy_crawler.registry import ProviderRegistry, validate_url_strict
from kannimy_crawler.staging import (
    compute_options_fingerprint,
    load_verified_staging_manifest,
    normalize_staging_directory,
)


def _save_img(path: Path, fmt: str = "PNG", size: tuple[int, int] = (80, 120), color=(25, 55, 85)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format=fmt)
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok) and code.value == 259
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


# --- A01: Strict URL & Webtoons series->chapter CLI flow ---

def test_a01_strict_url_rejects_invalid_port_nondefault_port_ctrl_and_dotdot():
    for bad in (
        "https://comix.li:invalid/title/abc/123-chapter-1",
        "https://comix.li:8443/title/abc/123-chapter-1",
        "https://comix.li./title/abc/123-chapter-1",
        "https://comix.li/title/../secret/123-chapter-1",
        "https://comix.li/title\\abc/123-chapter-1",
        "https://comix.li/title/abc\x07/123-chapter-1",
    ):
        assert validate_url_strict(bad, allowed_hosts=("comix.li",), require_https=True) is None, bad

    assert validate_url_strict("https://comix.li:443/title/abc/123-chapter-1", allowed_hosts=("comix.li",), require_https=True) is not None

    wt = WebtoonsProvider()
    assert wt.match("https://www.webtoons.com/en/action/s/list?title_no=1&title_no=2") is None
    assert wt.match("https://www.webtoons.com/en/action/s/ep/viewer?title_no=1&episode_no=1&episode_no=2") is None
    assert wt.match("https://www.webtoons.com/en/action/s/ep/viewer?title_no=1&title_no=1&episode_no=2&episode_no=2") is not None


def test_a01_webtoons_series_url_to_acquire_via_cli(tmp_path: Path, capsys):
    series_url = "https://www.webtoons.com/en/action/sample/list?title_no=11765"
    listing = _parse_listing_json(
        json.dumps({
            "title": "Sample WT",
            "grabber": "Webtoons",
            "chapters": [
                {"id": "1", "number": 1, "title": "Episode 1"},
                {"id": "2", "number": 2, "title": "Episode 2"},
            ],
            "languages": None,
            "scanlators": None,
            "volumes": "",
        }),
        provider="webtoons",
    )
    backend = MangaDownloaderBackend()
    wt = WebtoonsProvider(backend=backend)
    reg = ProviderRegistry()
    reg.register(wt)

    async def _fake_dl(url, selector, raw_out_dir, **_kwargs):
        assert selector == "2"
        assert "#" not in url  # Never emit fake #episode-N fragment
        _save_img(Path(raw_out_dir) / "Sample WT 2" / "000.jpg", fmt="JPEG")
        return []

    with (
        patch("kannimy_crawler.cli.get_crawler_registry", return_value=reg),
        patch.object(backend, "probe_version", new=AsyncMock(return_value="v30.0.1")),
        patch.object(backend, "list_chapters", new=AsyncMock(return_value=(listing, []))),
        patch.object(backend, "download_chapter", new=AsyncMock(side_effect=_fake_dl)),
    ):
        assert cli.main(["list-chapters", series_url, "--json"]) == EXIT_OK
        listed = json.loads(capsys.readouterr().out)
        assert listed["total_matching"] == 2
        assert all("#episode-" not in c["source_url"] for c in listed["chapters"])

        assert cli.main([
            "acquire", series_url,
            "--chapter", "2",
            "--out-root", str(tmp_path / "out"),
            "--json",
        ]) == EXIT_OK
        acq = json.loads(capsys.readouterr().out)
        assert acq["chapter_number"] == "2"
        assert acq["import"]["chapter_name"] == "chapter_02"
        assert acq["downloaded_pages"] == 1


# --- A02 & O02: Binary config fail-closed + full-lifecycle timeout + child cleanup ---

def test_o02_invalid_configured_binary_does_not_fallback_to_path(tmp_path: Path, monkeypatch):
    bad_path = tmp_path / "does_not_exist.exe"
    monkeypatch.setenv(ENV_BIN_VAR, str(bad_path))
    with patch("kannimy_crawler.backends.manga_downloader.shutil.which", return_value=sys.executable):
        backend = MangaDownloaderBackend()
        assert backend.find_binary() is None
        with pytest.raises(Exception, match="Configured 'manga-downloader' binary path"):
            backend.require_binary(provider="comix")


def test_a02_posix_terminate_uses_process_group():
    with (
        patch.object(sys, "platform", "linux"),
        patch("kannimy_crawler.backends.manga_downloader.os.killpg", create=True) as mock_killpg,
    ):
        _terminate_process_tree(12345, None)
        assert mock_killpg.call_count == 1
        assert mock_killpg.call_args.args[0] == 12345


@pytest.mark.asyncio
async def test_a02_parent_exits_early_while_child_holds_pipe_timeout_kills_child(tmp_path: Path):
    """Parent spawns a sleeping child inheriting stdout/stderr pipe, then parent exits immediately."""
    pid_file = tmp_path / "orphan_child.pid"
    parent_script = tmp_path / "orphan_parent.py"
    parent_script.write_text(
        (
            "import subprocess, sys\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"open(r'{pid_file}', 'w').write(str(child.pid))\n"
            "sys.exit(0)\n"
        ),
        encoding="utf-8",
    )
    backend = MangaDownloaderBackend(binary_path=sys.executable)
    with pytest.raises(SubprocessTimeoutError):
        await backend._run_command([str(parent_script)], cwd=tmp_path, timeout_s=1.5, provider="test")

    # Confirm child actually launched before timeout fired, and is now dead.
    assert pid_file.is_file(), "Child PID file was not written before timeout"
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and _pid_alive(child_pid):
        time.sleep(0.1)
    assert not _pid_alive(child_pid), f"Child PID {child_pid} still alive after pipe-drain timeout!"


# --- A03 & A04: Exact identity, group enforcement, identity-bound cache ---

@pytest.mark.asyncio
async def test_a03_webtoons_no_id_fallback_and_rejects_group_filter(tmp_path: Path):
    backend = MangaDownloaderBackend()
    wt = WebtoonsProvider(backend=backend)
    entries = _parse_listing_json(
        json.dumps({
            "title": "Mismatch",
            "chapters": [{"id": "99", "number": 2, "title": "Wrong ID"}],
        }),
        provider="webtoons",
    ).chapters
    with pytest.raises(FileNotFoundError, match="Exact episode ID '2'"):
        wt._resolve_episode_entry(entries, "2")

    with pytest.raises(UnsupportedCapabilityError):
        await wt.acquire_chapter(
            "https://www.webtoons.com/en/action/s/ep-2/viewer?title_no=1&episode_no=2",
            CrawlOptions(group_filter="Official"),
            tmp_path / "st",
        )


@pytest.mark.asyncio
async def test_a03_comix_reuse_checks_group_filter_and_rejects_lang(tmp_path: Path):
    url = "https://comix.li/title/em2de/5080490-chapter-58"
    backend = MangaDownloaderBackend()
    cx = ComixProvider(backend=backend)

    with pytest.raises(UnsupportedCapabilityError):
        await cx.list_chapters(url, language="en")

    staging = tmp_path / "st"
    raw = staging / "raw"
    _save_img(raw / "ch58" / "001.webp", fmt="WEBP")
    s = SeriesDescriptor(title="S", provider_series_id="em2de", series_url="https://comix.li/title/em2de")
    c = ChapterDescriptor(
        provider_id="comix",
        provider_chapter_id="/title/em2de/5080490-chapter-58",
        chapter_number="58",
        scanlation_groups=["Official"],
        source_url=url,
        series=s,
    )
    opts_official = CrawlOptions(group_filter="Official")
    normalize_staging_directory(
        raw,
        staging / "normalized",
        series=s,
        chapter=c,
        provider_id="comix",
        source_url=url,
        options=opts_official,
        options_fingerprint=compute_options_fingerprint(opts_official),
    )

    # Matching group reuses cleanly; mismatched group must NOT reuse!
    reused = load_verified_staging_manifest(
        staging / "normalized",
        expected_provider="comix",
        expected_series_id="em2de",
        expected_chapter_id="/title/em2de/5080490-chapter-58",
        expected_group="Official",
        expected_options_fingerprint=compute_options_fingerprint(opts_official),
        options=opts_official,
    )
    assert reused is not None

    opts_other = CrawlOptions(group_filter="OtherGroup")
    assert load_verified_staging_manifest(
        staging / "normalized",
        expected_provider="comix",
        expected_series_id="em2de",
        expected_chapter_id="/title/em2de/5080490-chapter-58",
        expected_group="OtherGroup",
        expected_options_fingerprint=compute_options_fingerprint(opts_other),
        options=opts_other,
    ) is None


@pytest.mark.asyncio
async def test_a04_downloader_does_not_reuse_stale_file_from_other_url_or_chapter(tmp_path: Path, monkeypatch):
    staging = tmp_path / "staging"
    old_img = _save_img(staging / "001.jpg", fmt="JPEG", color=(1, 2, 3))
    old_sha = _sha256(old_img)

    buf = io.BytesIO()
    Image.new("RGB", (80, 120), color=(200, 100, 50)).save(buf, format="JPEG")
    fresh_bytes = buf.getvalue()
    fresh_sha = hashlib.sha256(fresh_bytes).hexdigest()
    assert old_sha != fresh_sha

    class OkResp:
        status_code = 200
        headers = {"content-type": "image/jpeg"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def aiter_bytes(self, chunk_size=65536):
            yield fresh_bytes

    called: list[str] = []

    def mock_stream(self, method, url, **kwargs):
        called.append(url)
        return OkResp()

    monkeypatch.setattr(httpx.AsyncClient, "stream", mock_stream)

    # Seed cache for chapter c_old; request chapter c_new with same filename 001.jpg
    (staging / ".url_plan_cache.json").write_text(
        json.dumps({
            "identity": {"provider": "mangadex", "series_id": "s1", "chapter_id": "c_old", "data_saver": False},
            "entries": {"001.jpg": {"remote_url": "https://cdn.example/old.jpg", "sha256": old_sha}},
        }),
        encoding="utf-8",
    )
    plan = DownloadPlan(
        chapter=ChapterDescriptor(
            provider_id="mangadex",
            provider_chapter_id="c_new",
            chapter_number="2",
            source_url="https://mangadex.org/chapter/c_new",
            series=SeriesDescriptor(title="T", provider_series_id="s1"),
        ),
        pages=[DownloadPageTask(index=0, filename="001.jpg", remote_url="https://cdn.example/new.jpg")],
        options=CrawlOptions(),
    )
    res = await ImageDownloader(options=plan.options).execute(plan, staging)
    assert called == ["https://cdn.example/new.jpg"]
    assert res.manifest.assets[0].sha256 == fresh_sha


def test_a04_staging_reuse_rejects_non_image_with_matching_sha(tmp_path: Path):
    norm = tmp_path / "normalized"
    norm.mkdir()
    fake = norm / "001.png"
    fake.write_bytes(b"definitely not a png image")
    digest = _sha256(fake)
    manifest = AcquisitionManifest(
        schema_version=ACQUISITION_SCHEMA_VERSION,
        provider="webtoons",
        source_url="https://www.webtoons.com/en/a/b/ep/viewer?title_no=1&episode_no=1",
        series=SeriesDescriptor(title="T", provider_series_id="1"),
        chapter=ChapterDescriptor(provider_id="webtoons", provider_chapter_id="1:1", chapter_number="1", source_url="x", page_count=1),
        assets=[AssetDescriptor(index=0, filename="001.png", sha256=digest, width=10, height=10, size_bytes=fake.stat().st_size, mime_type="image/png")],
        provenance=ProvenanceDescriptor(),
    )
    (norm / "acquisition_manifest.json").write_text(manifest.to_json(), encoding="utf-8")
    assert load_verified_staging_manifest(norm, expected_provider="webtoons", expected_chapter_id="1:1") is None


# --- A05 & A06 & O04: Symlink rmtree safety, traversal rejection, atomic import/rollback ---

def test_a05_normalized_dir_symlink_does_not_delete_outside_sentinel(tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "KEEP.txt"
    sentinel.write_text("DO_NOT_DELETE", encoding="utf-8")

    raw = tmp_path / "raw"
    _save_img(raw / "001.png")
    norm_link = tmp_path / "normalized_link"
    try:
        os.symlink(outside, norm_link, target_is_directory=True)
    except OSError:
        pytest.skip("OS policy does not allow creating directory symlinks in this test environment.")

    s = SeriesDescriptor(title="S", provider_series_id="1")
    c = ChapterDescriptor(provider_id="webtoons", provider_chapter_id="1:1", chapter_number="1", source_url="https://www.webtoons.com/x")
    with pytest.raises(StagingValidationError, match="symlink|reparse"):
        normalize_staging_directory(raw, norm_link, series=s, chapter=c, provider_id="webtoons", source_url=c.source_url)
    assert sentinel.is_file() and sentinel.read_text(encoding="utf-8") == "DO_NOT_DELETE"


def test_o04_natural_sort_tie_rejected(tmp_path: Path):
    raw = tmp_path / "raw"
    _save_img(raw / "1.png")
    _save_img(raw / "01.png")
    s = SeriesDescriptor(title="S", provider_series_id="1")
    c = ChapterDescriptor(provider_id="webtoons", provider_chapter_id="1:1", chapter_number="1", source_url="https://www.webtoons.com/x")
    with pytest.raises(StagingValidationError, match="tie"):
        normalize_staging_directory(raw, tmp_path / "norm", series=s, chapter=c, provider_id="webtoons", source_url=c.source_url)


def test_a05_a06_importer_traversal_series_collision_duplicate_hash_and_atomic_rollback(tmp_path: Path):
    def _make_res(name: str, *, ch_id: str = "c1", sid: str = "s1", colors=((10, 20, 30), (40, 50, 60)), prov: str = "comix"):
        raw = tmp_path / name / "raw"
        for i, col in enumerate(colors):
            _save_img(raw / f"{i + 1:03d}.png", color=col)
        s = SeriesDescriptor(title="Series", provider_series_id=sid)
        c = ChapterDescriptor(provider_id=prov, provider_chapter_id=ch_id, chapter_number="1", source_url=f"https://comix.li/title/{sid}/{ch_id}")
        return normalize_staging_directory(raw, tmp_path / name / "norm", series=s, chapter=c, provider_id=prov, source_url=c.source_url)

    sdir = tmp_path / "series_main"
    res1 = _make_res("r1", colors=((10, 20, 30), (40, 50, 60), (70, 80, 90)))

    # 1. Traversal & reserved names rejected without writing outside
    for bad_ch in ("../outside", "a/b", "CON", "NUL"):
        with pytest.raises(InvalidArgumentError):
            KannimyFolderImporter.import_acquisition(res1, sdir, chapter_folder_name=bad_ch)
    for bad_slug in ("../escape", "Bad Slug", "PRN"):
        with pytest.raises(InvalidArgumentError):
            KannimyFolderImporter.import_acquisition(res1, sdir, slug=bad_slug)
    assert not (tmp_path / "outside").exists()

    # 2. Initial clean import (3 pages)
    imp1 = KannimyFolderImporter.import_acquisition(res1, sdir)
    assert imp1.imported_pages == 3

    # 3. Series identity collision rejected BEFORE touching cover/metadata
    res_other_series = _make_res("r_other_s", sid="s_other", ch_id="c2")
    with pytest.raises(ChapterCollisionError, match="different series"):
        KannimyFolderImporter.import_acquisition(res_other_series, sdir, chapter_folder_name="chapter_02")
    assert not (sdir / "chapters" / "chapter_02").exists()

    # 4. Same chapter ID with DIFFERENT incoming image bytes must NOT report duplicate_detected=True
    res_diff_bytes = _make_res("r_diff", ch_id="c1", colors=((1, 1, 1), (2, 2, 2), (3, 3, 3)))
    with pytest.raises(ChapterCollisionError, match="incoming assets differ"):
        KannimyFolderImporter.import_acquisition(res_diff_bytes, sdir)

    # 5. Atomic failure on 2nd asset leaves NO partial chapter_05 dir
    res_bad = _make_res("r_bad", ch_id="c5", colors=((5, 5, 5), (6, 6, 6)))
    (Path(res_bad.staging_dir) / "002.png").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        KannimyFolderImporter.import_acquisition(res_bad, sdir, chapter_folder_name="chapter_05")
    assert not (sdir / "chapters" / "chapter_05").exists()

    # 6. Atomic failure during overwrite keeps old 3-page chapter intact
    res_bad_ow = _make_res("r_bad_ow", ch_id="c1", colors=((9, 9, 9), (8, 8, 8)))
    (Path(res_bad_ow.staging_dir) / "002.png").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        KannimyFolderImporter.import_acquisition(res_bad_ow, sdir, overwrite_chapter=True)
    assert len(list((sdir / "chapters" / "chapter_01").glob("*.png"))) == 3
    old_ch = json.loads((sdir / "chapters" / "chapter_01" / "chapter.json").read_text(encoding="utf-8"))
    assert old_ch["page_count"] == 3

    # 7. Valid overwrite (2 pages) leaves ZERO stale 003.png behind
    res_ow_ok = _make_res("r_ow_ok", ch_id="c1", colors=((11, 22, 33), (44, 55, 66)))
    KannimyFolderImporter.import_acquisition(res_ow_ok, sdir, overwrite_chapter=True)
    assert sorted(p.name for p in (sdir / "chapters" / "chapter_01").glob("*.png")) == ["001.png", "002.png"]
    new_ch = json.loads((sdir / "chapters" / "chapter_01" / "chapter.json").read_text(encoding="utf-8"))
    assert new_ch["page_count"] == 2
