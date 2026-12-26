"""Tests for kannimy_crawler ImageDownloader and SSRF redirect validation."""

import io
from pathlib import Path

import httpx
from PIL import Image
import pytest

from kannimy_crawler.contracts import (
    ChapterDescriptor,
    CrawlOptions,
    DownloadPageTask,
    DownloadPlan,
    SeriesDescriptor,
)
from kannimy_crawler.download import (
    ImageDownloader,
    is_safe_image_url,
    verify_image_file,
)


def _jpeg_bytes(width: int = 120, height: int = 180) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(100, 150, 200)).save(buf, format="JPEG")
    return buf.getvalue()


def test_ssrf_safety_filter():
    assert is_safe_image_url("https://uploads.mangadex.org/data/123.jpg")
    assert is_safe_image_url("https://node.mangadex.network/data/123.jpg")
    assert is_safe_image_url("http://cdn.example.com/page.png")

    for bad in (
        "http://localhost/page.jpg",
        "http://127.0.0.1/secret.png",
        "http://10.0.0.1/admin.jpg",
        "http://192.168.1.1/router.jpg",
        "http://169.254.169.254/metadata",
        "file:///etc/passwd",
        "ftp://ftp.example.com/pic.jpg",
    ):
        assert not is_safe_image_url(bad), f"Should block {bad}"


def test_verify_image_file(tmp_path: Path):
    valid_bytes = _jpeg_bytes(100, 150)
    valid_file = tmp_path / "valid.jpg"
    valid_file.write_bytes(valid_bytes)
    ok, digest, w, h, sz = verify_image_file(valid_file)
    assert (ok, w, h, sz) == (True, 100, 150, len(valid_bytes))
    assert digest and len(digest) == 64

    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"garbage")
    assert verify_image_file(bad)[0] is False

    trunc = tmp_path / "trunc.jpg"
    trunc.write_bytes(valid_bytes[: len(valid_bytes) // 2])
    assert verify_image_file(trunc)[0] is False

    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    assert verify_image_file(empty)[0] is False


@pytest.mark.asyncio
async def test_downloader_blocks_unsafe_redirect(tmp_path: Path, monkeypatch):
    class RedirectResp:
        status_code = 302
        headers = {"location": "http://127.0.0.1/internal.png"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    def mock_stream(self, method, url, **kwargs):
        return RedirectResp()

    monkeypatch.setattr(httpx.AsyncClient, "stream", mock_stream)

    plan = DownloadPlan(
        chapter=ChapterDescriptor(
            provider_id="mangadex",
            provider_chapter_id="c1",
            chapter_number="1",
            source_url="https://mangadex.org/chapter/c1",
            series=SeriesDescriptor(title="Test", provider_series_id="s1"),
        ),
        pages=[DownloadPageTask(index=0, filename="001.jpg", remote_url="https://cdn.example.com/p1.jpg")],
        options=CrawlOptions(max_retries=1),
    )

    with pytest.raises(ValueError, match="Blocked unsafe redirect"):
        await ImageDownloader(options=plan.options).execute(plan, tmp_path / "staging")


@pytest.mark.asyncio
async def test_downloader_resume_and_atomic_finalize(tmp_path: Path, monkeypatch):
    staging = tmp_path / "staging"
    staging.mkdir()
    p1 = staging / "001.jpg"
    p1.write_bytes(_jpeg_bytes(120, 180))
    _, p1_sha, w1, h1, s1 = verify_image_file(p1)
    p2_bytes = _jpeg_bytes(200, 300)

    # Seed matching identity-bound cache for page 1 (CRAWLER-R1-A04)
    import json
    (staging / ".url_plan_cache.json").write_text(
        json.dumps({
            "identity": {
                "provider": "mangadex",
                "series_id": "s1",
                "chapter_id": "c1",
                "data_saver": False,
            },
            "entries": {
                "001.jpg": {
                    "remote_url": "https://cdn.example.com/p1.jpg",
                    "sha256": p1_sha,
                    "width": w1,
                    "height": h1,
                    "size_bytes": s1,
                }
            },
        }),
        encoding="utf-8",
    )

    class OkResp:
        status_code = 200
        headers = {"content-type": "image/jpeg"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def aiter_bytes(self, chunk_size=65536):
            yield p2_bytes

    called_urls: list[str] = []

    def mock_stream(self, method, url, **kwargs):
        called_urls.append(url)
        return OkResp()

    monkeypatch.setattr(httpx.AsyncClient, "stream", mock_stream)

    plan = DownloadPlan(
        chapter=ChapterDescriptor(
            provider_id="mangadex",
            provider_chapter_id="c1",
            chapter_number="1",
            source_url="https://mangadex.org/chapter/c1",
            series=SeriesDescriptor(title="Test", provider_series_id="s1"),
        ),
        pages=[
            DownloadPageTask(index=0, filename="001.jpg", remote_url="https://cdn.example.com/p1.jpg"),
            DownloadPageTask(index=1, filename="002.jpg", remote_url="https://cdn.example.com/p2.jpg"),
        ],
        options=CrawlOptions(image_concurrency=2),
    )
    res = await ImageDownloader(options=plan.options).execute(plan, staging)
    assert res.success is True
    assert res.downloaded_pages == 2
    assert called_urls == ["https://cdn.example.com/p2.jpg"]
    assert res.manifest.assets[0].sha256 == p1_sha
    assert not (staging / "002.jpg.part").exists()
