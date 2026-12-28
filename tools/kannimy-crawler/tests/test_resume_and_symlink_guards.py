"""Round-3 regression tests addressing all CRAWLER-R2-A01..A07 and O01 findings."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import sys
from unittest.mock import AsyncMock, patch

import httpx
from PIL import Image
import pytest

from kannimy_crawler import cli
from kannimy_crawler.backends.manga_downloader import MangaDownloaderBackend, _parse_listing_json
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
    EXIT_BLOCKED,
    EXIT_ERROR,
    AmbiguousTargetError,
    ChallengeBlockedError,
    ChapterCollisionError,
    InvalidArgumentError,
    StagingValidationError,
    SubprocessTimeoutError,
)
from kannimy_crawler.importer import KannimyFolderImporter
from kannimy_crawler.providers.comix.provider import ComixProvider
from kannimy_crawler.providers.mangadex.provider import MangaDexProvider
from kannimy_crawler.providers.webtoons.provider import WebtoonsProvider
from kannimy_crawler.staging import load_verified_staging_manifest, normalize_staging_directory


def _jpeg_bytes(color=(30, 60, 90), size=(80, 120)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="JPEG")
    return buf.getvalue()


def _save_png(path: Path, color=(40, 80, 120), size=(80, 120)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="PNG")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- A01: Encoded/literal dot-segments rejected ---

def test_r2_a01_comix_rejects_encoded_and_literal_dot_segments():
    cx = ComixProvider()
    for bad in (
        "https://comix.li/title/%2e%2e/123-chapter-1",
        "https://comix.li/title/./123-chapter-1",
        "https://comix.li/title/%2e/123-chapter-1",
        "https://comix.li/title/%252e%252e/123-chapter-1",
        "https://comix.li/title/a%2fb/123-chapter-1",
        "https://comix.li/title/a%5cb/123-chapter-1",
    ):
        assert cx.match(bad) is None, f"Should reject {bad}"


# --- A02: Interrupted url_plan incremental per-page cache resume ---

@pytest.mark.asyncio
async def test_r2_a02_interrupted_url_plan_resumes_only_failed_page(tmp_path: Path, monkeypatch):
    staging = tmp_path / "staging"
    p1_bytes = _jpeg_bytes((10, 20, 30))
    p2_bytes = _jpeg_bytes((200, 100, 50))
    p1_sha = hashlib.sha256(p1_bytes).hexdigest()
    p2_sha = hashlib.sha256(p2_bytes).hexdigest()

    requested_run1: list[str] = []
    requested_run2: list[str] = []

    class _Resp:
        def __init__(self, status: int, body: bytes = b""):
            self.status_code = status
            self.headers = {"content-type": "image/jpeg"}
            self._body = body

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def aiter_bytes(self, chunk_size=65536):
            yield self._body

    def mock_stream_run1(self, method, url, **kwargs):
        requested_run1.append(url)
        if url.endswith("p1.jpg"):
            return _Resp(200, p1_bytes)
        return _Resp(404)

    plan = DownloadPlan(
        chapter=ChapterDescriptor(
            provider_id="mangadex",
            provider_chapter_id="ch-resume-1",
            chapter_number="1",
            source_url="https://mangadex.org/chapter/ch-resume-1",
            series=SeriesDescriptor(title="S", provider_series_id="s-resume-1"),
        ),
        pages=[
            DownloadPageTask(index=0, filename="001.jpg", remote_url="https://cdn.example/p1.jpg"),
            DownloadPageTask(index=1, filename="002.jpg", remote_url="https://cdn.example/p2.jpg"),
        ],
        options=CrawlOptions(max_retries=0, image_concurrency=1),
    )

    with patch.object(httpx.AsyncClient, "stream", mock_stream_run1):
        with pytest.raises(RuntimeError, match="HTTP 404"):
            await ImageDownloader(options=plan.options).execute(plan, staging)

    assert (staging / "001.jpg").is_file()
    assert (staging / ".url_plan_cache.json").is_file()
    assert requested_run1 == ["https://cdn.example/p1.jpg", "https://cdn.example/p2.jpg"]

    def mock_stream_run2(self, method, url, **kwargs):
        requested_run2.append(url)
        return _Resp(200, p2_bytes if url.endswith("p2.jpg") else p1_bytes)

    with patch.object(httpx.AsyncClient, "stream", mock_stream_run2):
        res = await ImageDownloader(options=plan.options).execute(plan, staging)

    # Page 1 MUST be reused from incremental cache; ONLY page 2 requested!
    assert requested_run2 == ["https://cdn.example/p2.jpg"]
    assert res.manifest.assets[0].sha256 == p1_sha
    assert res.manifest.assets[1].sha256 == p2_sha


# --- A03: Challenge notice preserved across timeout ---

@pytest.mark.asyncio
async def test_r2_a03_timeout_preserves_challenge_stderr_as_blocked(tmp_path: Path):
    script = tmp_path / "captcha_hang.py"
    script.write_text(
        "import sys, time\nsys.stderr.write('CAPTCHA verification required\\n')\nsys.stderr.flush()\ntime.sleep(30)\n",
        encoding="utf-8",
    )
    backend = MangaDownloaderBackend(binary_path=sys.executable)
    with pytest.raises(ChallengeBlockedError) as exc_info:
        await backend._run_command([str(script)], cwd=tmp_path, timeout_s=1.0, provider="comix")
    assert exc_info.value.exit_code == EXIT_BLOCKED
    assert exc_info.value.retryable is False
    assert "CAPTCHA" in exc_info.value.message

    plain_script = tmp_path / "plain_hang.py"
    plain_script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    with pytest.raises(SubprocessTimeoutError) as exc2:
        await backend._run_command([str(plain_script)], cwd=tmp_path, timeout_s=0.8, provider="webtoons")
    assert exc2.value.exit_code == EXIT_ERROR
    assert exc2.value.retryable is True


# --- A04: Fail-closed on existing chapter_dir without valid chapter.json ---

def test_r2_a04_importer_fail_closed_when_chapter_json_missing_corrupt_or_incomplete(tmp_path: Path):
    raw = tmp_path / "raw"
    _save_png(raw / "001.png")
    s = SeriesDescriptor(title="S", provider_series_id="s1")
    c = ChapterDescriptor(provider_id="comix", provider_chapter_id="c1", chapter_number="1", source_url="https://comix.li/title/s1/c1")
    res = normalize_staging_directory(raw, tmp_path / "norm", series=s, chapter=c, provider_id="comix", source_url=c.source_url)

    for case_name, content in (
        ("missing_json", None),
        ("corrupt_json", "{broken-json"),
        ("incomplete_identity", json.dumps({"schema_version": "kannimy-chapter/1.0", "chapter_number": "1", "assets": []})),
    ):
        sdir = tmp_path / f"series_{case_name}"
        ch_dir = sdir / "chapters" / "chapter_01"
        ch_dir.mkdir(parents=True)
        keep = ch_dir / "KEEP.txt"
        keep.write_text("PRESERVE_ME", encoding="utf-8")
        if content is not None:
            (ch_dir / "chapter.json").write_text(content, encoding="utf-8")

        with pytest.raises(ChapterCollisionError):
            KannimyFolderImporter.import_acquisition(res, sdir, overwrite_chapter=False)
        assert keep.is_file() and keep.read_text(encoding="utf-8") == "PRESERVE_ME"


# --- A05: Webtoons selector uniqueness & MangaDex group_filter enforcement ---

@pytest.mark.asyncio
async def test_r2_a05_webtoons_duplicate_selector_and_mangadex_group_mismatch(tmp_path: Path):
    wt = WebtoonsProvider()
    entries = _parse_listing_json(
        json.dumps({
            "title": "DupNum",
            "chapters": [
                {"id": "1", "number": 5, "title": "Ep A"},
                {"id": "2", "number": 5, "title": "Ep B"},
            ],
        }),
        provider="webtoons",
    ).chapters
    with pytest.raises(AmbiguousTargetError, match="selector '5'"):
        wt._resolve_episode_entry(entries, "1")

    md = MangaDexProvider()
    ch = ChapterDescriptor(
        provider_id="mangadex",
        provider_chapter_id="c1",
        chapter_number="1",
        scanlation_groups=["GroupA"],
        source_url="https://mangadex.org/chapter/11111111-1111-1111-1111-111111111111",
        series=SeriesDescriptor(title="M", provider_series_id="m1"),
    )
    with patch.object(md, "inspect", new=AsyncMock(return_value=ch)):
        with pytest.raises(InvalidArgumentError, match="GroupB"):
            await md.acquire_chapter(
                ch.source_url,
                CrawlOptions(group_filter="GroupB"),
                tmp_path / "md_st",
            )


# --- A06 & O01: Symlink protections on .part, target, cache, manifest, CLI dest, cover reuse ---

@pytest.mark.asyncio
async def test_r2_a06_symlink_part_target_cache_and_cli_dest_sentinels(tmp_path: Path):
    sentinel = tmp_path / "SENTINEL.txt"
    sentinel.write_text("UNTOUCHED", encoding="utf-8")
    staging = tmp_path / "staging"
    staging.mkdir()

    # 1. Fixed .part symlink does NOT get opened/overwritten when downloading via exclusive temp file
    part_link = staging / "001.jpg.part"
    try:
        os.symlink(sentinel, part_link)
    except OSError:
        pytest.skip("OS policy does not allow creating symlinks in this test environment.")

    p1_bytes = _jpeg_bytes()

    class _Ok:
        status_code = 200
        headers = {"content-type": "image/jpeg"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def aiter_bytes(self, chunk_size=65536):
            yield p1_bytes

    plan = DownloadPlan(
        chapter=ChapterDescriptor(
            provider_id="mangadex",
            provider_chapter_id="c1",
            chapter_number="1",
            source_url="https://mangadex.org/chapter/c1",
            series=SeriesDescriptor(title="S", provider_series_id="s1"),
        ),
        pages=[DownloadPageTask(index=0, filename="001.jpg", remote_url="https://cdn.example/p1.jpg")],
        options=CrawlOptions(max_retries=0),
    )
    with patch.object(httpx.AsyncClient, "stream", return_value=_Ok()):
        await ImageDownloader(options=plan.options).execute(plan, staging)
    assert sentinel.read_text(encoding="utf-8") == "UNTOUCHED"
    assert (staging / "001.jpg").is_file() and not (staging / "001.jpg").is_symlink()

    # 2. Target file symlink is blocked cleanly
    st2 = tmp_path / "staging_tgt"
    st2.mkdir()
    os.symlink(sentinel, st2 / "001.jpg")
    with patch.object(httpx.AsyncClient, "stream", return_value=_Ok()):
        with pytest.raises(StagingValidationError, match="symlink|reparse"):
            await ImageDownloader(options=plan.options).execute(plan, st2)
    assert sentinel.read_text(encoding="utf-8") == "UNTOUCHED"

    # 3. Cache file symlink is blocked cleanly
    st3 = tmp_path / "staging_cache"
    st3.mkdir()
    os.symlink(sentinel, st3 / ".url_plan_cache.json")
    with patch.object(httpx.AsyncClient, "stream", return_value=_Ok()):
        with pytest.raises(StagingValidationError, match="symlink|reparse"):
            await ImageDownloader(options=plan.options).execute(plan, st3)
    assert sentinel.read_text(encoding="utf-8") == "UNTOUCHED"

    # 4. download_single_url rejects symlink target before resolve()
    dl_link = tmp_path / "cover_link.jpg"
    os.symlink(sentinel, dl_link)
    with patch.object(httpx.AsyncClient, "stream", return_value=_Ok()):
        with pytest.raises(StagingValidationError, match="symlink|reparse"):
            await ImageDownloader().download_single_url("https://cdn.example/c.jpg", dl_link)
    assert sentinel.read_text(encoding="utf-8") == "UNTOUCHED"


def test_r2_a06_cli_series_dir_and_out_root_symlink_blocked(tmp_path: Path, capsys):
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    dir_keep = outside_dir / "KEEP.txt"
    dir_keep.write_text("KEEP", encoding="utf-8")
    dest_link = tmp_path / "series_link"
    try:
        os.symlink(outside_dir, dest_link, target_is_directory=True)
    except OSError:
        pytest.skip("OS policy does not allow creating directory symlinks in this test environment.")

    wt = WebtoonsProvider()
    from kannimy_crawler.registry import ProviderRegistry

    reg = ProviderRegistry()
    reg.register(wt)
    fake_raw = tmp_path / "fake_raw"
    _save_png(fake_raw / "001.png")
    fake_res = normalize_staging_directory(
        fake_raw,
        tmp_path / "fake_norm",
        series=SeriesDescriptor(title="WT", provider_series_id="1"),
        chapter=ChapterDescriptor(provider_id="webtoons", provider_chapter_id="1:1", chapter_number="1", source_url="x"),
        provider_id="webtoons",
        source_url="x",
    )
    with (
        patch("kannimy_crawler.cli.get_crawler_registry", return_value=reg),
        patch.object(wt, "acquire_chapter", new=AsyncMock(return_value=fake_res)),
    ):
        rc1 = cli.main([
            "acquire",
            "https://www.webtoons.com/en/action/s/ep-1/viewer?title_no=1&episode_no=1",
            "--series-dir",
            str(dest_link),
            "--json",
        ])
        out1 = json.loads(capsys.readouterr().out)
        assert rc1 == EXIT_ERROR
        assert out1["error_type"] == "StagingValidationError"

        rc2 = cli.main([
            "acquire",
            "https://www.webtoons.com/en/action/s/ep-1/viewer?title_no=1&episode_no=1",
            "--out-root",
            str(dest_link),
            "--json",
        ])
        out2 = json.loads(capsys.readouterr().out)
        assert rc2 == EXIT_ERROR
        assert out2["error_type"] == "StagingValidationError"
    assert dir_keep.read_text(encoding="utf-8") == "KEEP"


def test_r2_o01_staging_reuse_requires_complete_cover_metadata(tmp_path: Path):
    norm = tmp_path / "normalized"
    p1 = _save_png(norm / "001.png")
    cov = _save_png(norm / "cover.png", color=(90, 90, 90))
    manifest = AcquisitionManifest(
        schema_version=ACQUISITION_SCHEMA_VERSION,
        provider="webtoons",
        source_url="https://www.webtoons.com/en/a/b/ep/viewer?title_no=1&episode_no=1",
        series=SeriesDescriptor(title="T", provider_series_id="1"),
        chapter=ChapterDescriptor(provider_id="webtoons", provider_chapter_id="1:1", chapter_number="1", source_url="x", page_count=1),
        assets=[AssetDescriptor(index=0, filename="001.png", sha256=_sha256(p1), width=80, height=120, size_bytes=p1.stat().st_size, mime_type="image/png")],
        cover_asset=AssetDescriptor(index=0, filename="cover.png", sha256=_sha256(cov), width=None, height=None, size_bytes=None, mime_type="image/png"),
        provenance=ProvenanceDescriptor(),
    )
    (norm / "acquisition_manifest.json").write_text(manifest.to_json(), encoding="utf-8")
    assert load_verified_staging_manifest(norm, expected_provider="webtoons", expected_chapter_id="1:1") is None
