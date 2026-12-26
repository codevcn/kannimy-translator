"""Unit tests for MangaDownloaderBackend, WebtoonsProvider, and ComixProvider (M2)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import AsyncMock, patch

from PIL import Image
import pytest

from kannimy_crawler.backends.manga_downloader import (
    ENV_BIN_VAR,
    MangaDownloaderBackend,
    _classify_failure,
    _parse_listing_json,
    build_sanitized_env,
    format_selector_number,
)
from kannimy_crawler.contracts import CrawlOptions
from kannimy_crawler.errors import (
    EXIT_AMBIGUOUS,
    EXIT_BLOCKED,
    EXIT_ERROR,
    AmbiguousTargetError,
    AuthRequiredError,
    BackendParseError,
    BinaryNotFoundError,
    ChallengeBlockedError,
    InteractionRequiredError,
    InvalidArgumentError,
    SubprocessTimeoutError,
    UnsupportedUrlError,
)
from kannimy_crawler.importer import KannimyFolderImporter
from kannimy_crawler.providers.comix.provider import ComixProvider
from kannimy_crawler.providers.webtoons.provider import WebtoonsProvider


def _save_img(path: Path, fmt: str = "JPEG", size: tuple[int, int] = (120, 180), color=(40, 80, 120)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format=fmt)


_WT_M0_LIST_JSON = json.dumps({
    "title": "Raising Hell from Day One",
    "grabber": "Webtoons",
    "chapters": [
        {"id": "1", "number": 1, "title": "Episode 1"},
        {"id": "2", "number": 2, "title": "Episode 2"},
        {"id": "3", "number": 3, "title": "Episode 3"},
    ],
    "languages": None,
    "scanlators": None,
    "volumes": "",
})

_CX_M0_LIST_JSON = json.dumps({
    "title": "It Would Be Great if You Didn't Exist",
    "grabber": "Comix",
    "chapters": [
        {
            "id": "/title/em2de-it-would-be-great-if-you-didnt-exist/5080490-chapter-58",
            "number": 58,
            "title": "Chapter 58",
            "group": "Official",
            "groups": ["Official"],
        },
        {
            "id": "/title/em2de-it-would-be-great-if-you-didnt-exist/3810033-chapter-58",
            "number": 58,
            "title": "Chapter 58",
        },
    ],
    "languages": None,
    "scanlators": {"values": ["Official"], "all": True},
    "volumes": "",
})


def test_sanitized_env_strips_secrets_and_keeps_runtime_vars():
    raw_env = {
        "PATH": "C:\\Windows\\System32",
        "SYSTEMROOT": "C:\\Windows",
        "LOCALAPPDATA": "C:\\Users\\demo\\AppData\\Local",
        "MANGADEX_CLIENT_SECRET": "secret-1",
        "MODAL_TOKEN_SECRET": "secret-2",
        "KAGGLE_KEY": "secret-3",
        "OPENAI_API_KEY": "secret-4",
    }
    clean = build_sanitized_env(raw_env)
    assert "PATH" in clean and "SYSTEMROOT" in clean and "LOCALAPPDATA" in clean
    for bad in ("MANGADEX_CLIENT_SECRET", "MODAL_TOKEN_SECRET", "KAGGLE_KEY", "OPENAI_API_KEY"):
        assert bad not in clean


def test_binary_resolution_and_missing_error(tmp_path: Path, monkeypatch):
    fake_exe = tmp_path / "manga-downloader.exe"
    fake_exe.write_bytes(b"stub")

    monkeypatch.setenv(ENV_BIN_VAR, str(fake_exe))
    backend = MangaDownloaderBackend()
    assert backend.find_binary() == fake_exe.resolve()

    monkeypatch.delenv(ENV_BIN_VAR, raising=False)
    with patch("kannimy_crawler.backends.manga_downloader.shutil.which", return_value=None):
        backend2 = MangaDownloaderBackend()
        assert backend2.find_binary() is None
        with pytest.raises(BinaryNotFoundError) as exc_info:
            backend2.require_binary(provider="webtoons")
        assert exc_info.value.exit_code == EXIT_ERROR
        assert exc_info.value.retryable is False


def test_parse_real_m0_listing_json_shapes():
    wt = _parse_listing_json(_WT_M0_LIST_JSON, provider="webtoons")
    assert wt.title == "Raising Hell from Day One"
    assert wt.grabber == "Webtoons"
    assert len(wt.chapters) == 3
    assert wt.languages == [] and wt.scanlators == []

    cx = _parse_listing_json(_CX_M0_LIST_JSON, provider="comix")
    assert cx.title == "It Would Be Great if You Didn't Exist"
    assert cx.scanlators == ["Official"]
    assert cx.chapters[0].effective_groups == ["Official"]
    assert cx.chapters[1].effective_groups == []

    with pytest.raises(BackendParseError):
        _parse_listing_json("not-json", provider="comix")


def test_failure_classification_exit_codes():
    c1 = _classify_failure("There may be a captcha or puzzle to solve there", "", provider="comix", timed_out=True)
    assert isinstance(c1, ChallengeBlockedError) and c1.exit_code == EXIT_BLOCKED and c1.retryable is False

    c2 = _classify_failure("Please open a browser manually", "", provider="comix", exit_code=1)
    assert isinstance(c2, InteractionRequiredError) and c2.exit_code == EXIT_BLOCKED

    c3 = _classify_failure("HTTP 403 login required", "", provider="comix", exit_code=1)
    assert isinstance(c3, AuthRequiredError) and c3.exit_code == EXIT_BLOCKED

    c4 = _classify_failure("unsupported site", "", provider="comix", exit_code=1)
    assert isinstance(c4, UnsupportedUrlError) and c4.exit_code == EXIT_AMBIGUOUS

    c5 = _classify_failure("network stall", "", provider="webtoons", timed_out=True)
    assert isinstance(c5, SubprocessTimeoutError) and c5.exit_code == EXIT_ERROR and c5.retryable is True


def test_format_selector_number():
    assert format_selector_number(1) == "1"
    assert format_selector_number(58.0) == "58"
    assert format_selector_number("58.50") == "58.5"
    with pytest.raises(InvalidArgumentError):
        format_selector_number(True)


@pytest.mark.asyncio
async def test_download_chapter_rejects_non_numeric_selector_and_http_url(tmp_path: Path):
    backend = MangaDownloaderBackend()
    for bad_sel in ("all", "1-5", "-f", "1,2", ""):
        with pytest.raises(InvalidArgumentError):
            await backend.download_chapter("https://comix.li/title/a/1-chapter-1", bad_sel, tmp_path / "out")
    with pytest.raises(InvalidArgumentError):
        await backend.download_chapter("http://comix.li/title/a/1-chapter-1", "1", tmp_path / "out")


@pytest.mark.asyncio
async def test_subprocess_timeout_cleans_up_child_process_tree(tmp_path: Path):
    """Spawn a parent Python process that spawns a sleeping child, then verify timeout kills both."""
    pid_file = tmp_path / "child.pid"
    parent_script = tmp_path / "parent.py"
    parent_script.write_text(
        (
            "import subprocess, sys, time\n"
            f"child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"open(r'{pid_file}', 'w').write(str(child.pid))\n"
            "time.sleep(60)\n"
        ),
        encoding="utf-8",
    )

    def _pid_alive(pid: int) -> bool:
        if sys.platform == "win32":
            import ctypes
            process_query_limited = 0x1000
            handle = ctypes.windll.kernel32.OpenProcess(process_query_limited, False, pid)
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
                # STILL_ACTIVE == 259
                return bool(ok) and exit_code.value == 259
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    backend = MangaDownloaderBackend(binary_path=sys.executable)
    with pytest.raises(SubprocessTimeoutError):
        await backend._run_command([str(parent_script)], cwd=tmp_path, timeout_s=1.2, provider="test")

    if pid_file.is_file():
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and _pid_alive(child_pid):
            time.sleep(0.1)
        assert not _pid_alive(child_pid), f"Child PID {child_pid} leaked after timeout!"


@pytest.mark.asyncio
async def test_webtoons_provider_match_and_acquire_mocked(tmp_path: Path):
    wt_url = "https://www.webtoons.com/en/action/raising-hell-from-day-one/episode-1/viewer?title_no=11765&episode_no=1"
    backend = MangaDownloaderBackend()
    provider = WebtoonsProvider(backend=backend)

    m = provider.match(wt_url)
    assert m is not None
    assert m.kind == "chapter"
    assert m.series_id == "11765"
    assert m.chapter_id == "11765:1"
    assert m.chapter_number == "1"
    assert m.language == "en"
    assert m.series_url == "https://www.webtoons.com/en/action/raising-hell-from-day-one/list?title_no=11765"

    assert provider.match("https://evil.example/en/action/x/ep-1/viewer?title_no=1&episode_no=1") is None
    assert provider.match("https://www.webtoons.com/en/action/x/list?title_no=11765").kind == "series"  # type: ignore[union-attr]

    async def _fake_dl(url, selector, raw_out_dir, **_kwargs):
        assert selector == "1"
        sub = Path(raw_out_dir) / "Raising Hell from Day One 1 - Episode 1"
        _save_img(sub / "000.jpg", fmt="JPEG", color=(10, 20, 30))
        _save_img(sub / "001.jpg", fmt="JPEG", color=(40, 50, 60))
        return []

    listing = _parse_listing_json(_WT_M0_LIST_JSON, provider="webtoons")
    with (
        patch.object(backend, "probe_version", new=AsyncMock(return_value="94beee4 (v30.0.1)")),
        patch.object(backend, "list_chapters", new=AsyncMock(return_value=(listing, []))),
        patch.object(backend, "download_chapter", new=AsyncMock(side_effect=_fake_dl)),
    ):
        res = await provider.acquire_chapter(m, CrawlOptions(), tmp_path / "staging")

    assert res.success is True
    assert res.manifest.series.reading_direction == "ttb"
    assert res.manifest.provenance.backend_name == "manga-downloader"
    assert res.manifest.provenance.backend_version == "94beee4 (v30.0.1)"
    assert [a.filename for a in res.manifest.assets] == ["001.jpg", "002.jpg"]
    assert any("cover" in w.lower() for w in res.warnings)
    assert any("author" in w.lower() for w in res.warnings)

    imp = KannimyFolderImporter.import_acquisition(res, tmp_path / "out_wt")
    assert imp.chapter_name == "chapter_01"
    sdoc = json.loads((tmp_path / "out_wt" / "series.json").read_text(encoding="utf-8"))
    assert sdoc["reading_direction"] == "ttb"
    assert sdoc["provider"] == "webtoons"


@pytest.mark.asyncio
async def test_comix_provider_disambiguation_and_acquire_mocked(tmp_path: Path):
    url_official = "https://comix.li/title/em2de-it-would-be-great-if-you-didnt-exist/5080490-chapter-58"
    url_ungrouped = "https://comix.li/title/em2de-it-would-be-great-if-you-didnt-exist/3810033-chapter-58"
    backend = MangaDownloaderBackend()
    provider = ComixProvider(backend=backend)

    m_off = provider.match(url_official)
    assert m_off is not None and m_off.chapter_id == "/title/em2de-it-would-be-great-if-you-didnt-exist/5080490-chapter-58"
    assert m_off.series_url == "https://comix.li/title/em2de-it-would-be-great-if-you-didnt-exist"
    assert provider.match("https://comix.li.evil.example/title/em2de/5080490-chapter-58") is None

    listing = _parse_listing_json(_CX_M0_LIST_JSON, provider="comix")

    # 1. Ungrouped duplicate sharing chapter number 58 MUST fail with AmbiguousTargetError
    with (
        patch.object(backend, "probe_version", new=AsyncMock(return_value="94beee4 (v30.0.1)")),
        patch.object(backend, "list_chapters", new=AsyncMock(return_value=(listing, []))),
    ):
        with pytest.raises(AmbiguousTargetError):
            await provider.acquire_chapter(url_ungrouped, CrawlOptions(), tmp_path / "st_amb")

    # 2. Official release uniquely resolves `--scanlator=Official` and preserves browser notice as warning on exit 0
    captured_scanlator: list[str | None] = []

    async def _fake_dl(url, selector, raw_out_dir, *, scanlator=None, **_kwargs):
        assert selector == "58"
        captured_scanlator.append(scanlator)
        sub = Path(raw_out_dir) / "It Would Be Great if You Didn't Exist 58 - Chapter 58 [Official]"
        _save_img(sub / "000.webp", fmt="WEBP", color=(15, 25, 35))
        _save_img(sub / "001.webp", fmt="WEBP", color=(45, 55, 65))
        return ["Browser check notice from manga-downloader: Chrome opened a window..."]

    with (
        patch.object(backend, "probe_version", new=AsyncMock(return_value="94beee4 (v30.0.1)")),
        patch.object(backend, "list_chapters", new=AsyncMock(return_value=(listing, []))),
        patch.object(backend, "download_chapter", new=AsyncMock(side_effect=_fake_dl)),
    ):
        res = await provider.acquire_chapter(m_off, CrawlOptions(), tmp_path / "st_ok")

    assert captured_scanlator == ["Official"]
    assert res.success is True
    assert [a.filename for a in res.manifest.assets] == ["001.webp", "002.webp"]
    assert any("Browser check notice" in w for w in res.warnings)
    imp = KannimyFolderImporter.import_acquisition(res, tmp_path / "out_cx")
    assert imp.chapter_name == "chapter_58"
    chdoc = json.loads((tmp_path / "out_cx" / "chapters" / "chapter_58" / "chapter.json").read_text(encoding="utf-8"))
    assert chdoc["provider"] == "comix"
    assert chdoc["provider_chapter_id"] == "/title/em2de-it-would-be-great-if-you-didnt-exist/5080490-chapter-58"
    assert chdoc["scanlation_groups"] == ["Official"]
