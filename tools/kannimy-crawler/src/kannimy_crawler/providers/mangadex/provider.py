"""MangaDex Acquisition Provider for kannimy-crawler.

Uses official MangaDex REST API v5 and MangaDex@Home network.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from kannimy_crawler.contracts import (
    ChapterDescriptor,
    CrawlOptions,
    CrawlResult,
    CrawlerProvider,
    DownloadPageTask,
    DownloadPlan,
    ProviderAvailability,
    ProviderCapabilities,
    SeriesDescriptor,
    UrlMatch,
)
from kannimy_crawler.download import ImageDownloader
from kannimy_crawler.providers.mangadex.client import (
    UUID_PATTERN,
    MangaDexClient,
    extract_chapter_id_from_url,
    extract_manga_id_from_url,
)
from kannimy_crawler.registry import validate_url_strict

_MANGADEX_HOSTS = ("mangadex.org", "www.mangadex.org")

logger = logging.getLogger(__name__)


def _extract_localized_title(title_dict: dict[str, str] | None, fallback: str = "Unknown Title") -> str:
    """Extract preferred series title with fallback priority (en > ja-ro > ja > vi > any)."""
    if not isinstance(title_dict, dict):
        return fallback
    for lang in ("en", "ja-ro", "ja", "vi"):
        if lang in title_dict and title_dict[lang]:
            return title_dict[lang]
    for val in title_dict.values():
        if val:
            return val
    return fallback


def _normalize_chapter_number(raw: str | None) -> str:
    if raw is None:
        return ""
    s = str(raw).strip()
    try:
        num = float(s)
        if num.is_integer():
            return str(int(num))
        return str(num)
    except ValueError:
        return s.lower()


def _infer_reading_direction(original_language: str | None) -> str:
    return "rtl" if (original_language or "").lower() == "ja" else "ltr"


def build_cover_download_target(
    series: SeriesDescriptor,
    cover_size: str = "original",
) -> tuple[str | None, str | None]:
    """Build (remote_url, local_filename) for a series cover image."""
    if not series.cover_url:
        return None, None
    size_key = (cover_size or "original").strip().lower()
    if size_key == "original":
        ext = Path(series.cover_filename or series.cover_url).suffix.lower()
        if ext not in (".jpg", ".jpeg", ".png", ".webp"):
            ext = ".jpg"
        return series.cover_url, f"cover{ext}"
    if size_key in ("512", "256"):
        return f"{series.cover_url}.{size_key}.jpg", "cover.jpg"
    raise ValueError(f"Unsupported cover_size '{cover_size}'. Expected 'original', '512', or '256'.")


class MangaDexProvider(CrawlerProvider):
    """Acquisition provider for MangaDex using official API v5."""

    def __init__(self, client: MangaDexClient | None = None):
        self.client = client or MangaDexClient()

    @property
    def provider_id(self) -> str:
        return "mangadex"

    @property
    def priority(self) -> int:
        return 100

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            execution_mode="api_native",
            download_mode="url_plan",
            supports_series_url=True,
            supports_chapter_url=True,
            supports_list_chapters=True,
            supports_inspect_series=True,
            supports_cover=True,
            supports_language_filter=True,
            supports_group_filter=True,
            supports_data_saver=True,
            supports_auth=True,
            requires_browser=False,
            default_reading_direction="rtl",
        )

    def availability(self) -> ProviderAvailability:
        return ProviderAvailability(
            available=True,
            backend_name="mangadex-api",
            backend_version="v5",
        )

    def set_anonymous(self, anonymous: bool) -> None:
        self.client.use_auth = not anonymous

    def match(self, url: str) -> UrlMatch | None:
        clean = url.strip()
        if not clean or clean.startswith("-"):
            return None
        if validate_url_strict(clean, allowed_hosts=_MANGADEX_HOSTS, require_https=True) is not None:
            chapter_id = extract_chapter_id_from_url(clean)
            if chapter_id is not None:
                return UrlMatch(
                    kind="chapter",
                    provider_id=self.provider_id,
                    canonical_url=f"https://mangadex.org/chapter/{chapter_id}",
                    chapter_id=chapter_id,
                    confidence=100,
                )
            manga_id = extract_manga_id_from_url(clean)
            if manga_id is not None:
                series_url = f"https://mangadex.org/title/{manga_id}"
                return UrlMatch(
                    kind="series",
                    provider_id=self.provider_id,
                    canonical_url=series_url,
                    series_url=series_url,
                    series_id=manga_id,
                    confidence=100,
                )
            return None
        if UUID_PATTERN.match(clean):
            normalized = clean.lower()
            return UrlMatch(
                kind="chapter",
                provider_id=self.provider_id,
                canonical_url=normalized,
                series_url=normalized,
                chapter_id=normalized,
                confidence=50,
            )
        return None

    def can_handle(self, url: str) -> bool:
        m = self.match(url)
        return m is not None and m.kind == "chapter"

    def can_handle_title(self, url: str) -> bool:
        m = self.match(url)
        return m is not None and (m.kind == "series" or UUID_PATTERN.match(url.strip()) is not None)

    async def aclose(self) -> None:
        await self.client.close()

    def _parse_series(self, m_data: dict[str, Any], manga_id: str) -> SeriesDescriptor:
        m_attr = m_data.get("attributes") or {}
        m_rels = m_data.get("relationships") or []

        series_title = _extract_localized_title(m_attr.get("title"))
        alt_titles = m_attr.get("altTitles") or []
        orig_lang = m_attr.get("originalLanguage")
        orig_title = None
        preferred_orig_langs = [orig_lang] if orig_lang else []
        preferred_orig_langs.extend(lang for lang in ("ja", "ko", "zh", "zh-hk") if lang not in preferred_orig_langs)
        for lang in preferred_orig_langs:
            for at in alt_titles:
                if isinstance(at, dict) and at.get(lang):
                    orig_title = at[lang]
                    break
            if orig_title:
                break

        authors = [
            (r.get("attributes") or {}).get("name")
            for r in m_rels
            if r.get("type") == "author" and (r.get("attributes") or {}).get("name")
        ]
        artists = [
            (r.get("attributes") or {}).get("name")
            for r in m_rels
            if r.get("type") == "artist" and (r.get("attributes") or {}).get("name")
        ]
        tags = [
            ((t.get("attributes") or {}).get("name") or {}).get("en")
            for t in (m_attr.get("tags") or [])
            if ((t.get("attributes") or {}).get("name") or {}).get("en")
        ]
        desc_dict = m_attr.get("description") or {}
        description = desc_dict.get("en") or (next(iter(desc_dict.values())) if desc_dict else None)

        cover_filename = None
        cover_url = None
        for rel in m_rels:
            if rel.get("type") == "cover_art":
                raw_fn = (rel.get("attributes") or {}).get("fileName")
                if raw_fn and isinstance(raw_fn, str):
                    safe_fn = Path(raw_fn).name
                    if safe_fn and safe_fn not in (".", ".."):
                        cover_filename = safe_fn
                        cover_url = f"https://uploads.mangadex.org/covers/{manga_id}/{safe_fn}"
                        break

        return SeriesDescriptor(
            title=series_title,
            original_title=orig_title,
            authors=authors,
            artists=artists,
            provider_series_id=manga_id,
            series_url=f"https://mangadex.org/title/{manga_id}",
            description=description,
            status=m_attr.get("status"),
            tags=tags,
            original_language=orig_lang,
            reading_direction=_infer_reading_direction(orig_lang),  # type: ignore[arg-type]
            cover_filename=cover_filename,
            cover_url=cover_url,
        )

    async def inspect(self, url: str) -> ChapterDescriptor:
        """Inspect MangaDex chapter and series metadata."""
        chapter_id = extract_chapter_id_from_url(url)
        if not chapter_id:
            raise ValueError(f"URL is not a valid MangaDex chapter URL: '{url}'")

        chapter_data = await self.client.get_chapter_metadata(chapter_id)
        data = chapter_data.get("data") or {}
        attr = data.get("attributes") or {}
        rels = data.get("relationships") or []

        scanlation_groups: list[str] = []
        manga_id: str | None = None
        for rel in rels:
            if rel.get("type") == "scanlation_group":
                name = (rel.get("attributes") or {}).get("name")
                if name:
                    scanlation_groups.append(name)
            elif rel.get("type") == "manga":
                manga_id = rel.get("id")

        series_desc: SeriesDescriptor | None = None
        if manga_id:
            try:
                manga_resp = await self.client.get_manga_metadata(manga_id)
                series_desc = self._parse_series(manga_resp.get("data") or {}, manga_id)
            except Exception as exc:
                logger.warning("Could not fetch manga metadata for %s: %s", manga_id, exc)

        if series_desc is None:
            series_desc = SeriesDescriptor(
                title="Unknown MangaDex Series",
                provider_series_id=manga_id or "unknown",
            )

        return ChapterDescriptor(
            provider_id=self.provider_id,
            provider_chapter_id=chapter_id,
            chapter_number=attr.get("chapter") or "1",
            volume=attr.get("volume"),
            title=attr.get("title"),
            language=attr.get("translatedLanguage") or "en",
            scanlation_groups=scanlation_groups,
            release_date=attr.get("publishAt"),
            source_url=f"https://mangadex.org/chapter/{chapter_id}",
            page_count=attr.get("pages", 0),
            external_url=attr.get("externalUrl"),
            series=series_desc,
        )

    async def list_chapters(
        self,
        title_url_or_id: str,
        *,
        language: str | None = None,
        chapter_number: str | None = None,
        group: str | None = None,
    ) -> tuple[SeriesDescriptor, list[ChapterDescriptor]]:
        """List chapters for a MangaDex title URL or UUID, optionally filtered by lang, chapter number, and group."""
        manga_id = extract_manga_id_from_url(title_url_or_id)
        if not manga_id:
            raise ValueError(f"URL is not a valid MangaDex title URL or UUID: '{title_url_or_id}'")

        manga_resp = await self.client.get_manga_metadata(manga_id)
        series_desc = self._parse_series(manga_resp.get("data") or {}, manga_id)
        languages = [language] if language else None
        raw_chapters = await self.client.list_all_chapters(manga_id, languages=languages)

        target_norm = _normalize_chapter_number(chapter_number) if chapter_number is not None else None
        group_norm = group.strip().lower() if group and group.strip() else None
        results: list[ChapterDescriptor] = []
        for ch in raw_chapters:
            attr = ch.get("attributes") or {}
            ch_num = attr.get("chapter") or ""
            if target_norm is not None and _normalize_chapter_number(ch_num) != target_norm:
                continue
            groups = [
                (r.get("attributes") or {}).get("name")
                for r in (ch.get("relationships") or [])
                if r.get("type") == "scanlation_group" and (r.get("attributes") or {}).get("name")
            ]
            if group_norm is not None and not any(group_norm == g.strip().lower() for g in groups):
                continue
            cid = ch["id"]
            results.append(
                ChapterDescriptor(
                    provider_id=self.provider_id,
                    provider_chapter_id=cid,
                    chapter_number=ch_num or "1",
                    volume=attr.get("volume"),
                    title=attr.get("title"),
                    language=attr.get("translatedLanguage") or "en",
                    scanlation_groups=groups,
                    release_date=attr.get("publishAt"),
                    source_url=f"https://mangadex.org/chapter/{cid}",
                    page_count=attr.get("pages", 0),
                    external_url=attr.get("externalUrl"),
                    series=series_desc,
                )
            )
        return series_desc, results

    async def create_download_plan(
        self,
        chapter: ChapterDescriptor,
        options: CrawlOptions,
    ) -> DownloadPlan:
        """Create download plan using MangaDex@Home node server information."""
        if chapter.external_url:
            raise ValueError(
                f"Chapter {chapter.provider_chapter_id} is hosted externally ({chapter.external_url}) and cannot be fetched via MangaDex@Home."
            )

        at_home = await self.client.get_at_home_server(chapter.provider_chapter_id)
        base_url = at_home.get("baseUrl", "").rstrip("/")
        if not base_url:
            raise ValueError("MangaDex@Home response missing baseUrl.")

        ch_data = at_home.get("chapter", {})
        ch_hash = ch_data.get("hash")
        if not ch_hash:
            raise ValueError("MangaDex@Home response missing chapter hash.")

        if options.data_saver:
            filenames = ch_data.get("dataSaver", [])
            mode_path = "data-saver"
        else:
            filenames = ch_data.get("data", [])
            mode_path = "data"

        if not filenames:
            raise ValueError("MangaDex chapter returned 0 pages to acquire.")

        pages: list[DownloadPageTask] = []
        for idx, orig_fn in enumerate(filenames):
            remote_url = f"{base_url}/{mode_path}/{ch_hash}/{orig_fn}"
            ext = Path(orig_fn).suffix.lower() or ".jpg"
            if ext not in (".jpg", ".jpeg", ".png", ".webp"):
                ext = ".jpg"
            pages.append(
                DownloadPageTask(
                    index=idx,
                    filename=f"{idx + 1:03d}{ext}",
                    remote_url=remote_url,
                    fallback_urls=[],
                )
            )

        return DownloadPlan(chapter=chapter, pages=pages, options=options)

    async def download(self, plan: DownloadPlan, staging_dir: Path) -> CrawlResult:
        """Execute image downloads using the bounded concurrent image downloader."""
        downloader = ImageDownloader(options=plan.options)
        return await downloader.execute(
            plan,
            staging_dir,
            provider_api_version="v5",
            backend_name="mangadex-api",
            backend_version="v5",
        )

    async def inspect_series(self, title_url_or_id: str) -> SeriesDescriptor:
        """Inspect MangaDex series metadata (including cover_art URL)."""
        manga_id = extract_manga_id_from_url(title_url_or_id)
        if not manga_id:
            raise ValueError(f"URL is not a valid MangaDex title URL or UUID: '{title_url_or_id}'")
        manga_resp = await self.client.get_manga_metadata(manga_id)
        return self._parse_series(manga_resp.get("data") or {}, manga_id)

    async def download_cover(
        self,
        series: SeriesDescriptor,
        staging_dir: Path,
        *,
        options: CrawlOptions | None = None,
        cover_size: str = "original",
    ):
        """Download series cover image into staging_dir/cover.<ext> with SSRF & Pillow checks."""
        remote_url, local_name = build_cover_download_target(series, cover_size=cover_size)
        if not remote_url or not local_name:
            return None
        downloader = ImageDownloader(options=options or CrawlOptions())
        return await downloader.download_single_url(remote_url, Path(staging_dir) / local_name)
