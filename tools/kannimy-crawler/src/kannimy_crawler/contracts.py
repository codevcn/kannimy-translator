"""Acquisition Contracts for Kannimy Crawler Subsystem.

Defines standard types, descriptors, capabilities, manifests, and the unified
CrawlerProvider interface. Zero dependencies on kannimy core pipeline or legacy
kannan modules.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from kannimy_crawler.errors import InvalidArgumentError, UnsupportedCapabilityError

ACQUISITION_SCHEMA_VERSION: str = "kannimy-acquisition/1.0"
KANNIMY_SERIES_SCHEMA_VERSION: str = "kannimy-series/1.0"
KANNIMY_CHAPTER_SCHEMA_VERSION: str = "kannimy-chapter/1.0"

ReadingDirection = Literal["rtl", "ltr", "ttb"]
UrlTargetKind = Literal["series", "chapter"]
ExecutionMode = Literal["api_native", "subprocess_cli", "external_server"]
DownloadMode = Literal["url_plan", "staging_fetch"]


class UrlMatch(BaseModel):
    """Pure URL classification result returned by CrawlerProvider.match()."""

    kind: UrlTargetKind
    provider_id: str
    canonical_url: str
    series_url: str | None = None
    series_id: str | None = None
    chapter_id: str | None = None
    chapter_number: str | None = None
    language: str | None = None
    confidence: int = 100


class ProviderCapabilities(BaseModel):
    """Declarative feature flags for a crawler provider."""

    execution_mode: ExecutionMode = "api_native"
    download_mode: DownloadMode = "url_plan"
    supports_series_url: bool = True
    supports_chapter_url: bool = True
    supports_list_chapters: bool = False
    supports_inspect_series: bool = False
    supports_cover: bool = False
    supports_language_filter: bool = False
    supports_group_filter: bool = False
    supports_data_saver: bool = False
    supports_auth: bool = False
    requires_browser: bool = False
    default_reading_direction: ReadingDirection = "ltr"


class ProviderAvailability(BaseModel):
    """Runtime availability report (independent of pure URL matching)."""

    available: bool = True
    reason: str | None = None
    backend_name: str | None = None
    backend_version: str | None = None
    binary_path: str | None = None


class SeriesDescriptor(BaseModel):
    """Metadata describing the parent manga/comic series."""

    title: str
    original_title: str | None = None
    authors: list[str] = Field(default_factory=list)
    artists: list[str] = Field(default_factory=list)
    provider_series_id: str
    series_url: str | None = None
    description: str | None = None
    status: str | None = None
    tags: list[str] = Field(default_factory=list)
    original_language: str | None = None
    reading_direction: ReadingDirection = "rtl"
    cover_filename: str | None = None
    cover_url: str | None = None


class ChapterDescriptor(BaseModel):
    """Metadata describing a specific chapter to be acquired."""

    provider_id: str
    provider_chapter_id: str
    chapter_number: str
    volume: str | None = None
    title: str | None = None
    language: str = "en"
    scanlation_groups: list[str] = Field(default_factory=list)
    release_date: str | None = None
    source_url: str
    page_count: int = 0
    external_url: str | None = None
    series: SeriesDescriptor | None = None


class AssetDescriptor(BaseModel):
    """Metadata for an acquired single image page."""

    index: int
    filename: str
    url: str | None = None
    sha256: str | None = None
    width: int | None = None
    height: int | None = None
    size_bytes: int | None = None
    mime_type: str = "image/jpeg"


class ProvenanceDescriptor(BaseModel):
    """Provenance and attribution record for acquired material."""

    retrieved_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    provider_api_version: str = "unknown"
    backend_name: str | None = None
    backend_version: str | None = None
    options_fingerprint: str | None = None
    policy_checked_at: str | None = None
    scanlation_groups: list[str] = Field(default_factory=list)
    attribution: str = ""


class AcquisitionManifest(BaseModel):
    """Staging acquisition manifest (kannimy-acquisition/1.0)."""

    schema_version: str = ACQUISITION_SCHEMA_VERSION
    provider: str
    source_url: str
    series: SeriesDescriptor
    chapter: ChapterDescriptor
    assets: list[AssetDescriptor] = Field(default_factory=list)
    cover_asset: AssetDescriptor | None = None
    provenance: ProvenanceDescriptor = Field(default_factory=ProvenanceDescriptor)

    def to_json(self, indent: int = 2) -> str:
        return self.model_dump_json(indent=indent)

    @classmethod
    def from_json(cls, data: str | bytes) -> "AcquisitionManifest":
        return cls.model_validate_json(data)


class CrawlOptions(BaseModel):
    """Options controlling crawl, download, and image-validation behavior."""

    data_saver: bool = False
    max_retries: int = 4
    request_timeout: float = 30.0
    api_concurrency: int = 2
    image_concurrency: int = 4
    custom_headers: dict[str, str] = Field(default_factory=dict)
    anonymous: bool = False
    group_filter: str | None = None
    max_image_pixels: int | None = Field(default=None, gt=0)
    max_image_dimension: int | None = Field(default=None, gt=0)
    max_image_bytes: int | None = Field(default=None, gt=0)


class DownloadPageTask(BaseModel):
    """Individual page download unit (for url_plan providers)."""

    index: int
    filename: str
    remote_url: str
    fallback_urls: list[str] = Field(default_factory=list)
    expected_sha256: str | None = None


class DownloadPlan(BaseModel):
    """Execution plan for acquiring chapter image assets (url_plan providers)."""

    chapter: ChapterDescriptor
    pages: list[DownloadPageTask] = Field(default_factory=list)
    options: CrawlOptions = Field(default_factory=CrawlOptions)


class CrawlResult(BaseModel):
    """Outcome of chapter acquisition."""

    success: bool
    manifest: AcquisitionManifest
    staging_dir: str
    downloaded_pages: int
    total_pages: int
    new_assets_downloaded: int = 0
    elapsed_time_s: float
    duplicate_detected: bool = False
    timing: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class CrawlerProvider(ABC):
    """Unified abstract base class for all comic/manga acquisition providers.

    Subclasses MUST implement `provider_id` and `can_handle`. Override `match()`
    for pure URL parsing (no network or subprocess), `capabilities` for feature
    discovery, `availability()` for runtime readiness, and `acquire_chapter()`
    as the unified acquisition entrypoint.
    """

    @property
    @abstractmethod
    def provider_id(self) -> str:
        """Unique lowercase identifier of the provider (e.g. 'mangadex', 'webtoons')."""
        ...

    @property
    def priority(self) -> int:
        """Routing priority when multiple providers match the same URL (higher wins)."""
        return 50

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Declarative feature flags for this provider."""
        return ProviderCapabilities()

    @abstractmethod
    def can_handle(self, url: str) -> bool:
        """Return True if this provider handles the given URL (pure check, no I/O)."""
        ...

    def match(self, url: str) -> UrlMatch | None:
        """Classify URL purely (no network/subprocess). Returns UrlMatch or None."""
        clean = url.strip()
        if not clean or clean.startswith("-"):
            return None
        if self.can_handle(clean):
            return UrlMatch(kind="chapter", provider_id=self.provider_id, canonical_url=clean)
        return None

    def availability(self) -> ProviderAvailability:
        """Report runtime availability independently of URL matching."""
        return ProviderAvailability(available=True)

    def set_anonymous(self, anonymous: bool) -> None:
        """Toggle anonymous mode for providers that support authentication."""
        _ = anonymous

    async def inspect(self, url: str) -> ChapterDescriptor:
        """Inspect remote chapter & series metadata without downloading images."""
        raise UnsupportedCapabilityError(
            f"Provider '{self.provider_id}' does not support chapter inspect.",
            provider=self.provider_id,
        )

    async def inspect_series(self, url: str) -> SeriesDescriptor:
        """Inspect remote series metadata without downloading chapter images."""
        raise UnsupportedCapabilityError(
            f"Provider '{self.provider_id}' does not support series inspect.",
            provider=self.provider_id,
        )

    async def list_chapters(
        self,
        series_url: str,
        *,
        language: str | None = None,
        chapter_number: str | None = None,
        group: str | None = None,
    ) -> tuple[SeriesDescriptor, list[ChapterDescriptor]]:
        """List chapters for a series URL without downloading images."""
        _ = (series_url, language, chapter_number, group)
        raise UnsupportedCapabilityError(
            f"Provider '{self.provider_id}' does not support list-chapters.",
            provider=self.provider_id,
        )

    async def create_download_plan(self, chapter: ChapterDescriptor, options: CrawlOptions) -> DownloadPlan:
        """Prepare ordered download plan with remote image URLs (url_plan providers only)."""
        _ = (chapter, options)
        raise UnsupportedCapabilityError(
            f"Provider '{self.provider_id}' does not expose direct URL download plans.",
            provider=self.provider_id,
        )

    async def download(self, plan: DownloadPlan, staging_dir: Path) -> CrawlResult:
        """Execute a DownloadPlan into staging_dir (url_plan providers only)."""
        _ = (plan, staging_dir)
        raise UnsupportedCapabilityError(
            f"Provider '{self.provider_id}' does not support DownloadPlan execution.",
            provider=self.provider_id,
        )

    async def download_cover(
        self,
        series: SeriesDescriptor,
        staging_dir: Path,
        *,
        options: CrawlOptions | None = None,
        cover_size: str = "original",
    ) -> AssetDescriptor | None:
        """Download series cover image into staging_dir/cover.<ext>."""
        _ = (series, staging_dir, options, cover_size)
        raise UnsupportedCapabilityError(
            f"Provider '{self.provider_id}' does not support standalone cover download.",
            provider=self.provider_id,
        )

    async def acquire_chapter(
        self,
        target: UrlMatch | str,
        options: CrawlOptions,
        staging_dir: Path,
        *,
        include_cover: bool = True,
        cover_size: str = "original",
    ) -> CrawlResult:
        """Unified chapter acquisition entry point for all providers."""
        chapter_url = target.canonical_url if isinstance(target, UrlMatch) else target
        chapter_desc = await self.inspect(chapter_url)
        if options.group_filter and options.group_filter.strip():
            if not self.capabilities.supports_group_filter:
                raise UnsupportedCapabilityError(
                    f"Provider '{self.provider_id}' does not support --group filtering.",
                    provider=self.provider_id,
                )
            gf = options.group_filter.strip().lower()
            if not any(g.strip().lower() == gf for g in chapter_desc.scanlation_groups):
                raise InvalidArgumentError(
                    f"Chapter '{chapter_desc.provider_chapter_id}' does not match requested group "
                    f"'{options.group_filter.strip()}' (found: {chapter_desc.scanlation_groups}).",
                    provider=self.provider_id,
                )
        plan = await self.create_download_plan(chapter_desc, options)
        result = await self.download(plan, staging_dir)
        if include_cover and self.capabilities.supports_cover and chapter_desc.series and chapter_desc.series.cover_url:
            try:
                cover_asset = await self.download_cover(
                    chapter_desc.series,
                    staging_dir,
                    options=options,
                    cover_size=cover_size,
                )
                result.manifest.cover_asset = cover_asset
            except Exception as exc:
                result.warnings.append(f"Could not download series cover: {exc}")
        elif include_cover and (not chapter_desc.series or not chapter_desc.series.cover_url):
            result.warnings.append("Series metadata did not include a cover URL.")
        return result

    async def aclose(self) -> None:
        """Release underlying HTTP/client resources."""

    async def __aenter__(self) -> "CrawlerProvider":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()
