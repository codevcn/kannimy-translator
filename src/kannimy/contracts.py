"""Core Pydantic v2 data contracts for kannimy-translator."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SUPPORTED_SOURCE_LANGS = ("JPN", "CHS", "CHT", "ENG", "KOR")
TARGET_LANG_VIN = "VIN"

InpaintMethod = Literal["opencv_flat", "lama_large", "skipped_empty_ocr", "skipped_page_number", "none"]
ReadingDirection = Literal["rtl", "ltr", "ttb"]
ReadingLayout = Literal["standard", "four_koma", "auto"]


class SeriesMeta(BaseModel):
    """Schema for <series_dir>/series.json (schema_version required)."""

    model_config = ConfigDict(extra="allow")

    schema_version: Literal["kannimy-series/1.0"]
    title: str = Field(min_length=1)
    original_title: str | None = None
    slug: str = Field(min_length=1)
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    authors: list[str] = Field(default_factory=list)
    artists: list[str] = Field(default_factory=list)
    status: str = "unknown"
    original_language: str | None = None
    source_language: str | None = None
    target_language: str = "vi"
    reading_direction: ReadingDirection = "rtl"
    provider: str | None = None
    provider_series_id: str | None = None
    series_url: str | None = None
    attribution: str | None = None


class ChapterAsset(BaseModel):
    """Single image entry inside chapter.json."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    filename: str = Field(min_length=1)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")


class ChapterMeta(BaseModel):
    """Schema for <series_dir>/chapters/chapter_<num>/chapter.json (schema_version required)."""

    model_config = ConfigDict(extra="allow")

    schema_version: Literal["kannimy-chapter/1.0"]
    chapter_number: str = Field(min_length=1)
    chapter_title: str | None = None
    volume: str | None = None
    language: str = Field(min_length=2)
    scanlation_groups: list[str] = Field(default_factory=list)
    release_date: str | None = None
    provider: str | None = None
    provider_chapter_id: str | None = None
    source_url: str | None = None
    retrieved_at: str | None = None
    page_count: int = Field(ge=0)
    assets: list[ChapterAsset] = Field(default_factory=list)


class RegionRecord(BaseModel):
    """Single detected text region with deterministic ID and vision metadata."""

    model_config = ConfigDict(extra="allow")

    region_id: str = Field(pattern=r"^p\d{3,}-r\d{3,}$")
    page_id: str = Field(min_length=1)
    page_index: int = Field(ge=0)
    reading_order: int = Field(ge=0)
    bbox_xyxy: tuple[int, int, int, int]
    polygons: list[list[list[int]]] = Field(default_factory=list)
    angle: float = 0.0
    source_text: str = ""
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    ocr_empty: bool = False
    needs_review: bool = False
    direction: Literal["h", "v", "auto"] = "auto"
    font_size_hint: int | None = Field(default=None, gt=0)
    fg_color_rgb: tuple[int, int, int] = (0, 0, 0)
    bg_color_rgb: tuple[int, int, int] = (255, 255, 255)
    inpaint_method: InpaintMethod = "lama_large"
    inpaint_reason: str = ""
    semantic_role: str | None = None
    speaker_hint: str | None = None
    translation_required: bool = True


class PageVisionResult(BaseModel):
    """Vision output metadata for one page/slice."""

    page_id: str
    page_index: int = Field(ge=0)
    source_filename: str
    source_sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    clean_filename: str | None = None
    clean_sha256: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{64}$")
    mask_filename: str | None = None
    mask_sha256: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{64}$")
    region_count: int = Field(ge=0)
    flat_bg_regions: int = Field(default=0, ge=0)
    lama_regions: int = Field(default=0, ge=0)
    empty_ocr_regions: int = Field(default=0, ge=0)
    timing_ms: dict[str, float] = Field(default_factory=dict)


class RegionsArtifact(BaseModel):
    """Combined regions.json artifact bound tightly to job/provenance/config/hashes (T1-B03)."""

    schema_version: Literal["kannimy-regions/1.0"] = "kannimy-regions/1.0"
    job_id: str = ""
    upstream_commit: str = ""
    effective_config: dict[str, Any] = Field(default_factory=dict)
    series_slug: str
    chapter_id: str
    source_language: str
    reading_direction: ReadingDirection
    provider: str
    detector: str
    ocr: str
    inpainter: str
    precision: dict[str, str] = Field(default_factory=dict)
    artifact_sha256: str | None = None
    pages: list[PageVisionResult] = Field(default_factory=list)
    regions: list[RegionRecord] = Field(default_factory=list)

    @property
    def region_ids(self) -> list[str]:
        return [r.region_id for r in self.regions]


class NeighborContextItem(BaseModel):
    region_id: str
    source_text: str
    known_translation: str | None = None
    speaker: str | None = None


class TranslationRequestItem(BaseModel):
    region_id: str = Field(pattern=r"^p\d{3,}-r\d{3,}$")
    page_id: str
    reading_order: int = Field(ge=0)
    source_text: str
    direction: Literal["h", "v", "auto"] = "h"
    bbox_xyxy: tuple[int, int, int, int]
    font_size_hint: int | None = None
    semantic_role: str | None = None
    speaker_hint: str | None = None
    translation_required: bool = True
    needs_review: bool = False


class TranslationRequest(BaseModel):
    """Request packet handed off to a LocalAgentAdapter."""

    schema_version: Literal["kannimy-translation-request/1.0"] = "kannimy-translation-request/1.0"
    request_id: str = Field(min_length=1)
    chapter_id: str = Field(min_length=1)
    chunk_index: int = Field(default=1, ge=1)
    total_chunks: int = Field(default=1, ge=1)
    artifact_sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    source_language: str
    target_language: str = "VIN"
    master_rules_version: str
    master_rules_sha256: str
    knowledge_status: str
    knowledge_revision_sha256: str | None = None
    retrieved_knowledge_ids: list[str] = Field(default_factory=list)
    series_reference: dict[str, Any] = Field(default_factory=dict)
    lore_reference_text: str = ""
    glossary: dict[str, str] = Field(default_factory=dict)
    pronoun_state: dict[str, str] = Field(default_factory=dict)
    previous_chunk_tail: list[NeighborContextItem] = Field(default_factory=list)
    following_chunk_preview: list[NeighborContextItem] = Field(default_factory=list)
    translation_knowledge: list[dict[str, Any]] = Field(default_factory=list)
    regions: list[TranslationRequestItem] = Field(default_factory=list)

    @property
    def region_ids(self) -> list[str]:
        return [r.region_id for r in self.regions]


class PronounUpdateProposal(BaseModel):
    """Optional guarded pronoun transition proposed alongside a chunk response (T1-B06)."""

    model_config = ConfigDict(extra="forbid")

    speaker: str = Field(min_length=1)
    listener: str = Field(min_length=1)
    pronoun_pair: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    at_region_id: str = Field(min_length=1)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence: str | None = None
    symmetric: bool = False


class TranslationResponseItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    region_id: str = Field(min_length=1)
    translation: str
    speaker: str | None = None
    semantic_role: str | None = None
    continues_from: str | None = None


class TranslationResponse(BaseModel):
    """Validated response bound strictly to schema_version, request_id, and artifact_sha256."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["kannimy-translation-response/1.0"]
    request_id: str = Field(min_length=1)
    artifact_sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    translations: list[TranslationResponseItem] = Field(default_factory=list)
    pronoun_updates: list[PronounUpdateProposal] = Field(default_factory=list)

    def by_region_id(self) -> dict[str, TranslationResponseItem]:
        """Return region_id map after enforcing strict uniqueness (no silent overwrite)."""
        mapping: dict[str, TranslationResponseItem] = {}
        for item in self.translations:
            if item.region_id in mapping:
                raise ValueError(f"Duplicate region_id in TranslationResponse: '{item.region_id}'")
            mapping[item.region_id] = item
        return mapping


class TestReport(BaseModel):
    """Structured output/test_report.json summary for Tier 1–3 verification."""

    schema_version: Literal["kannimy-test-report/1.0"] = "kannimy-test-report/1.0"
    series_slug: str
    chapter_id: str
    output_namespace: str = ""
    job_id: str = ""
    upstream_commit: str
    provider: str
    mode: str
    source_language: str
    target_language: str = "VIN"
    page_count: int = Field(ge=0)
    region_count: int = Field(ge=0)
    flat_bg_regions: int = Field(default=0, ge=0)
    lama_regions: int = Field(default=0, ge=0)
    empty_ocr_regions: int = Field(default=0, ge=0)
    precision: dict[str, str] = Field(default_factory=dict)
    timing_s: dict[str, float] = Field(default_factory=dict)
    gpu_time_s: float | None = None
    estimated_cost_usd: float | None = None
    source_integrity_verified: bool = False
    artifact_integrity_verified: bool = False
    ocr_live_coverage_note: str = ""
    errors: list[str] = Field(default_factory=list)
    comparisons: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
