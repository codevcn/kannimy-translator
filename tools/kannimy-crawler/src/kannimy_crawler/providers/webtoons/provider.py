"""Webtoons (webtoons.com) Provider backed by external `manga-downloader` CLI."""

from __future__ import annotations

from pathlib import Path
import re
import time
from urllib.parse import parse_qs, urlencode

from kannimy_crawler.backends.manga_downloader import (
    BACKEND_NAME,
    MangaDownloaderBackend,
    MangaDownloaderChapter,
    format_selector_number,
)
from kannimy_crawler.contracts import (
    ChapterDescriptor,
    CrawlOptions,
    CrawlResult,
    CrawlerProvider,
    ProviderAvailability,
    ProviderCapabilities,
    SeriesDescriptor,
    UrlMatch,
)
from kannimy_crawler.errors import AmbiguousTargetError, InvalidArgumentError, UnsupportedCapabilityError
from kannimy_crawler.paths import ensure_no_reparse_ancestors, safe_rmtree
from kannimy_crawler.registry import validate_url_strict
from kannimy_crawler.staging import (
    compute_options_fingerprint,
    load_verified_staging_manifest,
    normalize_staging_directory,
)

_WEBTOONS_HOSTS = ("webtoons.com", "www.webtoons.com", "m.webtoons.com")
_LIST_PATH_RE = re.compile(r"^/([a-zA-Z-]+)/([^/]+)/([^/]+)/list/?$")
_VIEWER_PATH_RE = re.compile(r"^/([a-zA-Z-]+)/([^/]+)/([^/]+)/[^/]+/viewer/?$")
_NUMERIC_ID_RE = re.compile(r"^\d+$")


def _normalize_lang(raw: str | None) -> str:
    return (raw or "en").strip().lower() or "en"


class WebtoonsProvider(CrawlerProvider):
    """Acquisition provider for `webtoons.com` (`reading_direction='ttb'`)."""

    def __init__(self, backend: MangaDownloaderBackend | None = None) -> None:
        self.backend = backend or MangaDownloaderBackend()

    @property
    def provider_id(self) -> str:
        return "webtoons"

    @property
    def priority(self) -> int:
        return 80

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            execution_mode="subprocess_cli",
            download_mode="staging_fetch",
            supports_series_url=True,
            supports_chapter_url=True,
            supports_list_chapters=True,
            supports_inspect_series=True,
            supports_cover=False,
            supports_language_filter=False,
            supports_group_filter=False,
            supports_data_saver=False,
            supports_auth=False,
            requires_browser=False,
            default_reading_direction="ttb",
        )

    def availability(self) -> ProviderAvailability:
        exe = self.backend.find_binary()
        if exe is None:
            return ProviderAvailability(
                available=False,
                reason="External 'manga-downloader' binary not found (set KANNIMY_MANGA_DOWNLOADER_BIN or add to PATH).",
                backend_name=BACKEND_NAME,
            )
        return ProviderAvailability(
            available=True,
            backend_name=BACKEND_NAME,
            backend_version=self.backend.cached_version,
            binary_path=str(exe),
        )

    def match(self, url: str) -> UrlMatch | None:
        parsed = validate_url_strict(url, allowed_hosts=_WEBTOONS_HOSTS, require_https=True)
        if parsed is None:
            return None
        qs = parse_qs(parsed.query, keep_blank_values=True)
        title_vals = [v.strip() for v in (qs.get("title_no") or [])]
        if not title_vals or len(set(title_vals)) != 1 or not _NUMERIC_ID_RE.match(title_vals[0]):
            return None
        title_no = title_vals[0]

        m_viewer = _VIEWER_PATH_RE.match(parsed.path)
        if m_viewer:
            lang, genre, slug = m_viewer.group(1).lower(), m_viewer.group(2), m_viewer.group(3)
            ep_vals = [v.strip() for v in (qs.get("episode_no") or [])]
            if not ep_vals or len(set(ep_vals)) != 1 or not _NUMERIC_ID_RE.match(ep_vals[0]):
                return None
            episode_no = ep_vals[0]
            series_url = f"https://www.webtoons.com/{lang}/{genre}/{slug}/list?{urlencode({'title_no': title_no})}"
            canonical_url = (
                f"https://www.webtoons.com{parsed.path}"
                f"?{urlencode({'title_no': title_no, 'episode_no': episode_no})}"
            )
            return UrlMatch(
                kind="chapter",
                provider_id=self.provider_id,
                canonical_url=canonical_url,
                series_url=series_url,
                series_id=title_no,
                chapter_id=f"{title_no}:{episode_no}",
                chapter_number=episode_no,
                language=lang,
                confidence=100,
            )

        m_list = _LIST_PATH_RE.match(parsed.path)
        if m_list:
            lang, genre, slug = m_list.group(1).lower(), m_list.group(2), m_list.group(3)
            series_url = f"https://www.webtoons.com/{lang}/{genre}/{slug}/list?{urlencode({'title_no': title_no})}"
            return UrlMatch(
                kind="series",
                provider_id=self.provider_id,
                canonical_url=series_url,
                series_url=series_url,
                series_id=title_no,
                language=lang,
                confidence=100,
            )
        return None

    def can_handle(self, url: str) -> bool:
        return self.match(url) is not None

    def _build_series(self, title: str, match: UrlMatch) -> SeriesDescriptor:
        series_id = match.series_id or "unknown"
        lang = _normalize_lang(match.language)
        return SeriesDescriptor(
            title=title,
            provider_series_id=series_id,
            series_url=match.series_url or match.canonical_url,
            original_language=lang,
            reading_direction="ttb",
        )

    def _build_chapter(
        self,
        item: MangaDownloaderChapter,
        match: UrlMatch,
        series: SeriesDescriptor,
    ) -> ChapterDescriptor:
        series_id = match.series_id or series.provider_series_id
        lang = _normalize_lang(match.language)
        ep_num = item.id.strip() if _NUMERIC_ID_RE.match(item.id.strip()) else item.normalized_number
        ep_url = (
            match.canonical_url
            if (match.kind == "chapter" and match.chapter_number == ep_num)
            else (series.series_url or match.canonical_url)
        )
        return ChapterDescriptor(
            provider_id=self.provider_id,
            provider_chapter_id=f"{series_id}:{ep_num}",
            chapter_number=ep_num,
            title=item.title,
            language=lang,
            scanlation_groups=[],
            source_url=ep_url,
            page_count=0,
            series=series,
        )

    def _resolve_episode_entry(
        self,
        entries: list[MangaDownloaderChapter],
        target_episode: str,
    ) -> MangaDownloaderChapter:
        """Require exact episode ID match AND verify selector number uniquely targets that ID."""
        target_id = target_episode.strip()
        by_id = [c for c in entries if c.id.strip() == target_id]
        if len(by_id) > 1:
            raise AmbiguousTargetError(
                f"Multiple Webtoons entries match episode_no '{target_id}'.",
                provider=self.provider_id,
                details={"candidates": [c.model_dump() for c in by_id]},
            )
        if not by_id:
            raise FileNotFoundError(
                f"Exact episode ID '{target_id}' was not found in Webtoons listing ({len(entries)} entries returned)."
            )
        selected = by_id[0]
        same_selector = [c for c in entries if c.normalized_number == selected.normalized_number]
        if len(same_selector) > 1:
            raise AmbiguousTargetError(
                f"Webtoons selector '{selected.normalized_number}' matches {len(same_selector)} entries; "
                f"cannot uniquely fetch episode ID '{target_id}'.",
                provider=self.provider_id,
                details={"candidates": [c.model_dump() for c in same_selector]},
            )
        return selected

    async def inspect_series(self, url: str) -> SeriesDescriptor:
        matched = self.match(url)
        if matched is None:
            raise InvalidArgumentError(f"Invalid Webtoons URL: '{url}'", provider=self.provider_id)
        listing, _ = await self.backend.list_chapters(matched.series_url or matched.canonical_url, provider=self.provider_id)
        return self._build_series(listing.title, matched)

    async def inspect(self, url: str) -> ChapterDescriptor:
        matched = self.match(url)
        if matched is None or matched.kind != "chapter" or not matched.chapter_number:
            raise InvalidArgumentError(f"Expected a Webtoons viewer/episode URL: '{url}'", provider=self.provider_id)
        listing, _ = await self.backend.list_chapters(matched.canonical_url, provider=self.provider_id)
        series = self._build_series(listing.title, matched)
        entry = self._resolve_episode_entry(listing.chapters, matched.chapter_number)
        return self._build_chapter(entry, matched, series)

    async def list_chapters(
        self,
        series_url: str,
        *,
        language: str | None = None,
        chapter_number: str | None = None,
        group: str | None = None,
    ) -> tuple[SeriesDescriptor, list[ChapterDescriptor]]:
        if group:
            raise UnsupportedCapabilityError(
                f"Provider '{self.provider_id}' does not support --group filtering.",
                provider=self.provider_id,
            )
        matched = self.match(series_url)
        if matched is None:
            raise InvalidArgumentError(f"Invalid Webtoons URL: '{series_url}'", provider=self.provider_id)
        listing, _ = await self.backend.list_chapters(
            matched.series_url or matched.canonical_url,
            provider=self.provider_id,
        )
        series = self._build_series(listing.title, matched)
        norm_filter = format_selector_number(chapter_number) if chapter_number is not None else None
        chapters: list[ChapterDescriptor] = []
        for item in listing.chapters:
            ch = self._build_chapter(item, matched, series)
            if norm_filter is not None and format_selector_number(ch.chapter_number) != norm_filter:
                continue
            if language and _normalize_lang(language) != ch.language:
                continue
            chapters.append(ch)
        return series, chapters

    async def acquire_chapter(
        self,
        target: UrlMatch | str,
        options: CrawlOptions,
        staging_dir: Path,
        *,
        include_cover: bool = True,
        cover_size: str = "original",
    ) -> CrawlResult:
        if options.group_filter:
            raise UnsupportedCapabilityError(
                f"Provider '{self.provider_id}' does not support --group filtering.",
                provider=self.provider_id,
            )
        t0 = time.perf_counter()
        matched = target if isinstance(target, UrlMatch) else self.match(target)
        if matched is None or matched.kind != "chapter" or not matched.chapter_number:
            raise InvalidArgumentError(
                f"Expected a Webtoons episode URL for acquire_chapter, got '{target}'.",
                provider=self.provider_id,
            )

        raw_staging_dir = Path(staging_dir)
        ensure_no_reparse_ancestors(raw_staging_dir, label="staging directory")
        staging_root = raw_staging_dir.expanduser().resolve()
        raw_dir = staging_root / "raw"
        normalized_dir = staging_root / "normalized"
        expected_ch_id = matched.chapter_id or f"{matched.series_id}:{matched.chapter_number}"
        opts_fp = compute_options_fingerprint(options, include_cover=include_cover, cover_size=cover_size)

        # Complete-fetch reuse only (identity + options + full image re-verification)
        reused = load_verified_staging_manifest(
            normalized_dir,
            expected_provider=self.provider_id,
            expected_series_id=matched.series_id,
            expected_chapter_id=expected_ch_id,
            expected_options_fingerprint=opts_fp,
            options=options,
        )
        if reused is not None:
            return reused

        version = await self.backend.probe_version(provider=self.provider_id)
        listing, list_warnings = await self.backend.list_chapters(matched.canonical_url, provider=self.provider_id)
        series = self._build_series(listing.title, matched)
        entry = self._resolve_episode_entry(listing.chapters, matched.chapter_number)
        chapter = self._build_chapter(entry, matched, series)
        selector = entry.normalized_number

        # Clean any stale partial raw dir safely before fetching
        if raw_dir.exists() or raw_dir.is_symlink():
            safe_rmtree(raw_dir, allowed_parent=staging_root, label="raw staging directory")
        raw_dir.mkdir(parents=True, exist_ok=True)

        dl_warnings = await self.backend.download_chapter(
            matched.canonical_url,
            selector,
            raw_dir,
            max_retries=options.max_retries,
            page_concurrency=options.image_concurrency,
            provider=self.provider_id,
        )
        elapsed = round(time.perf_counter() - t0, 3)
        return normalize_staging_directory(
            raw_dir,
            normalized_dir,
            series=series,
            chapter=chapter,
            provider_id=self.provider_id,
            source_url=matched.canonical_url,
            provider_api_version="unknown",
            backend_name=BACKEND_NAME,
            backend_version=version,
            options=options,
            options_fingerprint=opts_fp,
            warnings=[*list_warnings, *dl_warnings],
            elapsed_time_s=elapsed,
        )
