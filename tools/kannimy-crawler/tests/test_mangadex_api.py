"""Tests for kannimy_crawler MangaDex API client & provider."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kannimy_crawler.contracts import CrawlOptions
from kannimy_crawler.providers.mangadex.client import (
    MangaDexClient,
    extract_chapter_id_from_url,
    extract_manga_id_from_url,
)
from kannimy_crawler.providers.mangadex.provider import MangaDexProvider
from kannimy_crawler.providers.mangadex.rate_limiter import MangaDexRateLimiter


def test_url_parsing():
    uid = "522ee604-bb70-4f53-b26a-93979ea23ac4"
    assert extract_chapter_id_from_url(f"https://mangadex.org/chapter/{uid}") == uid
    assert extract_chapter_id_from_url(f"https://mangadex.org/chapter/{uid}/2?foo=1") == uid
    assert extract_chapter_id_from_url(f"https://mangadex.org/title/{uid}/slug") is None
    assert extract_chapter_id_from_url(uid) == uid

    assert extract_manga_id_from_url(f"https://mangadex.org/title/{uid}/some-slug") == uid
    assert extract_manga_id_from_url(f"https://mangadex.org/chapter/{uid}") is None
    assert extract_manga_id_from_url(uid) == uid


@pytest.mark.asyncio
async def test_rate_limiter_cooldown_and_200_ignore():
    limiter = MangaDexRateLimiter(requests_per_second=10.0, burst_limit=5)
    await limiter.acquire()

    limiter.update_from_headers(
        {"X-RateLimit-Remaining": "34", "X-RateLimit-Retry-After": "1793615674"},
        status_code=200,
    )
    assert limiter._retry_after_until == 0.0

    limiter.update_from_headers(
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Retry-After": "0.1"},
        status_code=200,
    )
    t0 = asyncio.get_event_loop().time()
    await limiter.acquire()
    assert (asyncio.get_event_loop().time() - t0) >= 0.05


@pytest.mark.asyncio
async def test_mangadex_inspect_list_and_plan():
    ch_id = "522ee604-bb70-4f53-b26a-93979ea23ac4"
    m_id = "f0e7d5cf-7952-4752-b816-52f9b8c628e9"
    client = MangaDexClient()

    manga_payload = {
        "result": "ok",
        "data": {
            "id": m_id,
            "type": "manga",
            "attributes": {
                "title": {"ja-ro": "Dakaretai Hito"},
                "altTitles": [{"ja": "抱かれたい女"}],
                "originalLanguage": "ja",
                "description": {"en": "Desc"},
                "status": "completed",
                "tags": [{"attributes": {"name": {"en": "Romance"}}}],
            },
            "relationships": [
                {"type": "author", "attributes": {"name": "Author A"}},
                {"type": "artist", "attributes": {"name": "Artist A"}},
                {"type": "cover_art", "attributes": {"fileName": "cover-abc.png"}},
            ],
        },
    }
    ch_payload = {
        "result": "ok",
        "data": {
            "id": ch_id,
            "type": "chapter",
            "attributes": {
                "volume": "1",
                "chapter": "1",
                "title": "Start",
                "translatedLanguage": "en",
                "publishAt": "2026-01-01T00:00:00Z",
                "pages": 2,
            },
            "relationships": [
                {"id": m_id, "type": "manga"},
                {"type": "scanlation_group", "attributes": {"name": "GroupX"}},
            ],
        },
    }
    feed_payload = {"result": "ok", "total": 1, "data": [ch_payload["data"]]}
    athome_payload = {
        "result": "ok",
        "baseUrl": "https://node.mangadex.network",
        "chapter": {"hash": "abc", "data": ["1.png", "2.png"], "dataSaver": ["1.jpg", "2.jpg"]},
    }

    with patch.object(client, "_request_with_retry") as mock_req:
        mock_req.side_effect = [ch_payload, manga_payload, athome_payload, manga_payload, feed_payload]
        provider = MangaDexProvider(client=client)
        ch = await provider.inspect(f"https://mangadex.org/chapter/{ch_id}")
        assert ch.series is not None
        assert ch.series.title == "Dakaretai Hito"
        assert ch.series.original_title == "抱かれたい女"
        assert ch.series.original_language == "ja"
        assert ch.series.reading_direction == "rtl"
        assert ch.series.cover_filename == "cover-abc.png"
        assert ch.series.cover_url == f"https://uploads.mangadex.org/covers/{m_id}/cover-abc.png"

        from kannimy_crawler.providers.mangadex.provider import build_cover_download_target
        assert build_cover_download_target(ch.series, "original") == (
            f"https://uploads.mangadex.org/covers/{m_id}/cover-abc.png",
            "cover.png",
        )
        assert build_cover_download_target(ch.series, "512") == (
            f"https://uploads.mangadex.org/covers/{m_id}/cover-abc.png.512.jpg",
            "cover.jpg",
        )

        plan = await provider.create_download_plan(ch, CrawlOptions(data_saver=False))
        assert [p.filename for p in plan.pages] == ["001.png", "002.png"]

        _, listed = await provider.list_chapters(f"https://mangadex.org/title/{m_id}", language="en", chapter_number="1")
        assert len(listed) == 1
        assert listed[0].provider_chapter_id == ch_id

    await client.close()


@pytest.mark.asyncio
async def test_mangadex_404_and_external_url():
    client = MangaDexClient(max_retries=1, use_auth=False)
    mock_client = AsyncMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 404
    mock_client.request.return_value = mock_resp
    client._client = mock_client

    with pytest.raises(FileNotFoundError, match="HTTP 404"):
        await client.get_chapter_metadata("00000000-0000-0000-0000-000000000000")
    await client.close()

    provider = MangaDexProvider()
    from kannimy_crawler.contracts import ChapterDescriptor

    ext_ch = ChapterDescriptor(
        provider_id="mangadex",
        provider_chapter_id="c1",
        chapter_number="1",
        source_url="https://mangadex.org/chapter/c1",
        external_url="https://external.example/ch1",
    )
    with pytest.raises(ValueError, match="hosted externally"):
        await provider.create_download_plan(ext_ch, CrawlOptions())
