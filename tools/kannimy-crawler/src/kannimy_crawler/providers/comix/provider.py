"""Comix (comix.li) Provider backed by external `manga-downloader` CLI.

Notes:
- `comix.li` may require Chrome/Chromium for anti-bot verification.
- Never bypasses CAPTCHAs or puzzles; timeouts/failures during checks surface as
  ChallengeBlockedError / InteractionRequiredError (exit code 3).
- Multiple scanlation releases often share the same `chapter_number` on Comix.
  This provider enforces exact `chapter_id` identity and refuses silent fallback
  when the CLI cannot uniquely select a release via `--scanlator`.
"""

from __future__ import annotations

from pathlib import Path
import re
import time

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

_COMIX_HOSTS = ("comix.li", "www.comix.li")
_SERIES_PATH_RE = re.compile(r"^/title/([^/]+)/?$")
_CHAPTER_PATH_RE = re.compile(r"^/title/([^/]+)/(\d+)-chapter-([0-9]+(?:\.[0-9]+)?)/?$")


def _chapter_source_url(entry_id: str, fallback: str) -> str:
    clean = entry_id.strip()
    if clean.startswith("/title/"):
        return f"https://comix.li{clean}"
    if clean.startswith("https://comix.li/"):
        return clean
    return fallback


class ComixProvider(CrawlerProvider):
    """Acquisition provider for `comix.li` backed by `manga-downloader`."""

    def __init__(self, backend: MangaDownloaderBackend | None = None) -> None:
        self.backend = backend or MangaDownloaderBackend()

    @property
    def provider_id(self) -> str:
        return "comix"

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
            supports_group_filter=True,
            supports_data_saver=False,
            supports_auth=False,
            requires_browser=True,
            default_reading_direction="ltr",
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
        parsed = validate_url_strict(url, allowed_hosts=_COMIX_HOSTS, require_https=True)
        if parsed is None:
            return None

        m_ch = _CHAPTER_PATH_RE.match(parsed.path)
        if m_ch:
            series_key, _, ch_num = m_ch.group(1), m_ch.group(2), m_ch.group(3)
            clean_path = parsed.path.rstrip("/")
            return UrlMatch(
                kind="chapter",
                provider_id=self.provider_id,
                canonical_url=f"https://comix.li{clean_path}",
                series_url=f"https://comix.li/title/{series_key}",
                series_id=series_key,
                chapter_id=clean_path,
                chapter_number=ch_num,
                confidence=100,
            )

        m_ser = _SERIES_PATH_RE.match(parsed.path)
        if m_ser:
            series_key = m_ser.group(1)
            series_url = f"https://comix.li/title/{series_key}"
            return UrlMatch(
                kind="series",
                provider_id=self.provider_id,
                canonical_url=series_url,
                series_url=series_url,
                series_id=series_key,
                confidence=100,
            )
        return None

    def can_handle(self, url: str) -> bool:
        return self.match(url) is not None

    def _build_series(self, title: str, match: UrlMatch) -> SeriesDescriptor:
        return SeriesDescriptor(
            title=title,
            provider_series_id=match.series_id or "unknown",
            series_url=match.series_url or match.canonical_url,
            reading_direction="ltr",
        )

    def _build_chapter(
        self,
        item: MangaDownloaderChapter,
        match: UrlMatch,
        series: SeriesDescriptor,
    ) -> ChapterDescriptor:
        return ChapterDescriptor(
            provider_id=self.provider_id,
            provider_chapter_id=item.id.strip(),
            chapter_number=item.normalized_number,
            volume=item.volume,
            title=item.title,
            language=item.language or "en",
            scanlation_groups=item.effective_groups,
            source_url=_chapter_source_url(item.id, match.canonical_url),
            page_count=0,
            series=series,
        )

    def _resolve_exact_release(
        self,
        entries: list[MangaDownloaderChapter],
        matched: UrlMatch,
        *,
        group_filter: str | None = None,
    ) -> tuple[MangaDownloaderChapter, str | None]:
        """Match exact chapter_id and determine a safe `--scanlator` filter.

        Returns `(selected_entry, scanlator_flag_or_none)`.
        Raises AmbiguousTargetError if multiple releases share the same chapter
        number and `--scanlator` cannot uniquely isolate the target release.
        """
        target_id = (matched.chapter_id or "").rstrip("/")
        exact = [c for c in entries if c.id.rstrip("/") == target_id]
        if not exact:
            raise FileNotFoundError(
                f"Exact chapter ID '{target_id}' not found in Comix listing ({len(entries)} entries returned)."
            )
        selected = exact[0]
        sel_groups = selected.effective_groups
        sel_num = selected.normalized_number

        if group_filter and group_filter.strip():
            gf = group_filter.strip()
            if not any(g.lower() == gf.lower() for g in sel_groups):
                raise InvalidArgumentError(
                    f"Chapter '{target_id}' does not belong to scanlation group '{gf}' (found: {sel_groups}).",
                    provider=self.provider_id,
                )
            same_group_and_num = [
                c for c in entries
                if c.normalized_number == sel_num
                and any(g.lower() == gf.lower() for g in c.effective_groups)
            ]
            if len(same_group_and_num) > 1:
                raise AmbiguousTargetError(
                    f"Multiple Comix releases share chapter {sel_num} and group '{gf}'.",
                    provider=self.provider_id,
                    details={"candidates": [c.model_dump() for c in same_group_and_num]},
                )
            return selected, gf

        same_num = [c for c in entries if c.normalized_number == sel_num]
        if len(same_num) == 1:
            return selected, None

        # Multiple releases share the same chapter number -> require a unique scanlator flag
        for cand_group in sel_groups:
            matching_group = [
                c for c in same_num
                if any(g.lower() == cand_group.lower() for g in c.effective_groups)
            ]
            if len(matching_group) == 1 and matching_group[0].id.rstrip("/") == target_id:
                return selected, cand_group

        raise AmbiguousTargetError(
            f"Comix has {len(same_num)} releases for chapter {sel_num}, and '{BACKEND_NAME}' cannot uniquely "
            f"select '{target_id}' via --scanlator. Specify a uniquely named release/group.",
            provider=self.provider_id,
            details={
                "chapter_number": sel_num,
                "target_chapter_id": target_id,
                "candidates": [
                    {"id": c.id, "number": c.normalized_number, "groups": c.effective_groups}
                    for c in same_num
                ],
            },
        )

    async def inspect_series(self, url: str) -> SeriesDescriptor:
        matched = self.match(url)
        if matched is None:
            raise InvalidArgumentError(f"Invalid Comix URL: '{url}'", provider=self.provider_id)
        listing, _ = await self.backend.list_chapters(matched.series_url or matched.canonical_url, provider=self.provider_id)
        return self._build_series(listing.title, matched)

    async def inspect(self, url: str) -> ChapterDescriptor:
        matched = self.match(url)
        if matched is None or matched.kind != "chapter":
            raise InvalidArgumentError(f"Expected a Comix chapter URL: '{url}'", provider=self.provider_id)
        listing, _ = await self.backend.list_chapters(matched.canonical_url, provider=self.provider_id)
        series = self._build_series(listing.title, matched)
        entry, _ = self._resolve_exact_release(listing.chapters, matched)
        return self._build_chapter(entry, matched, series)

    async def list_chapters(
        self,
        series_url: str,
        *,
        language: str | None = None,
        chapter_number: str | None = None,
        group: str | None = None,
    ) -> tuple[SeriesDescriptor, list[ChapterDescriptor]]:
        if language:
            raise UnsupportedCapabilityError(
                f"Provider '{self.provider_id}' does not support --lang filtering.",
                provider=self.provider_id,
            )
        matched = self.match(series_url)
        if matched is None:
            raise InvalidArgumentError(f"Invalid Comix URL: '{series_url}'", provider=self.provider_id)
        listing, _ = await self.backend.list_chapters(
            matched.series_url or matched.canonical_url,
            scanlator=group,
            provider=self.provider_id,
        )
        series = self._build_series(listing.title, matched)
        norm_filter = format_selector_number(chapter_number) if chapter_number is not None else None
        group_norm = group.strip().lower() if group and group.strip() else None
        chapters: list[ChapterDescriptor] = []
        for item in listing.chapters:
            ch = self._build_chapter(item, matched, series)
            if norm_filter is not None and format_selector_number(ch.chapter_number) != norm_filter:
                continue
            if group_norm is not None and not any(g.lower() == group_norm for g in ch.scanlation_groups):
                continue
            if language and language.strip().lower() != ch.language.lower():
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
        t0 = time.perf_counter()
        matched = target if isinstance(target, UrlMatch) else self.match(target)
        if matched is None or matched.kind != "chapter":
            raise InvalidArgumentError(
                f"Expected a Comix chapter URL for acquire_chapter, got '{target}'.",
                provider=self.provider_id,
            )

        raw_staging_dir = Path(staging_dir)
        ensure_no_reparse_ancestors(raw_staging_dir, label="staging directory")
        staging_root = raw_staging_dir.expanduser().resolve()
        raw_dir = staging_root / "raw"
        normalized_dir = staging_root / "normalized"
        expected_ch_id = (matched.chapter_id or "").rstrip("/")
        opts_fp = compute_options_fingerprint(options, include_cover=include_cover, cover_size=cover_size)

        # Complete-fetch reuse requires matching series, chapter ID, requested group, options, and full image verification.
        reused = load_verified_staging_manifest(
            normalized_dir,
            expected_provider=self.provider_id,
            expected_series_id=matched.series_id,
            expected_chapter_id=expected_ch_id,
            expected_group=options.group_filter,
            expected_options_fingerprint=opts_fp,
            options=options,
        )
        if reused is not None:
            return reused

        version = await self.backend.probe_version(provider=self.provider_id)
        listing, list_warnings = await self.backend.list_chapters(matched.canonical_url, provider=self.provider_id)
        series = self._build_series(listing.title, matched)
        entry, scanlator_flag = self._resolve_exact_release(
            listing.chapters,
            matched,
            group_filter=options.group_filter,
        )
        chapter = self._build_chapter(entry, matched, series)

        if raw_dir.exists() or raw_dir.is_symlink():
            safe_rmtree(raw_dir, allowed_parent=staging_root, label="raw staging directory")
        raw_dir.mkdir(parents=True, exist_ok=True)

        dl_warnings = await self.backend.download_chapter(
            matched.canonical_url,
            entry.normalized_number,
            raw_dir,
            scanlator=scanlator_flag,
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
