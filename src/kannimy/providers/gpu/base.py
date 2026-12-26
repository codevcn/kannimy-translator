"""Abstract base contract for cloud/mock GPU vision providers (C9, T1-B05)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Literal

from PIL import Image

from ...contracts import ReadingDirection, ReadingLayout, RegionsArtifact
from ...vision.regions import ArtifactIntegrityError

VisionMode = Literal["one_pass", "two_pass"]


class GpuProviderError(RuntimeError):
    """Base exception for GPU provider failures."""


class GpuUnavailableError(GpuProviderError):
    """Raised when provider cannot be reached/authenticated/provisioned (eligible for bounded retry/fallback)."""


class GpuUncertainStateError(GpuProviderError):
    """Raised on timeout or ambiguous remote status — MUST reconcile, NEVER blindly retry or fallback."""


class GpuJobFailedError(GpuProviderError):
    """Raised when a submitted job failed or returned invalid/stale artifacts."""


class GpuDuplicateJobError(GpuProviderError):
    """Raised when attempting to submit a duplicate job ID already running or recorded."""


@dataclass(frozen=True)
class ProviderCapabilities:
    name: str
    gpu_label: str
    supports_native_bf16: bool
    default_lama_precision: str
    supports_batch_cli: bool
    supports_two_pass: bool = True
    is_mock: bool = False


@dataclass(frozen=True)
class VisionJobRequest:
    job_id: str
    series_dir: Path
    series_slug: str
    chapter_id: str
    source_language: str
    reading_direction: ReadingDirection
    image_paths: list[Path]
    source_hashes: dict[str, str]
    output_dir: Path
    output_namespace: str = ""
    detector: str = "default"
    ocr: str = "48px"
    inpainter: str = "lama_large"
    mode: VisionMode = "one_pass"
    detection_size: int = 2048
    inpainting_size: int = 2048
    selected_pages: list[str] | None = None
    logical_job_key: str = ""
    reading_layout: ReadingLayout = "standard"
    series_tags: list[str] = field(default_factory=list)
    text_threshold: float | None = None
    box_threshold: float | None = None


@dataclass(frozen=True)
class VisionJobResult:
    job_id: str
    provider: str
    mode: VisionMode
    artifact: RegionsArtifact
    regions_path: Path
    clean_dir: Path | None
    gpu_time_s: float = 0.0
    estimated_cost_usd: float | None = None
    metadata: dict[str, str] = field(default_factory=dict)


def compute_request_fingerprint(request: VisionJobRequest) -> str:
    """Deterministic SHA-256 fingerprint binding a job to exact selected pages, hashes & config (R2-B03)."""
    selected = set(request.selected_pages) if request.selected_pages else None
    pages = sorted(
        [
            {"filename": p.name, "sha256": request.source_hashes[p.name].lower()}
            for p in request.image_paths
            if selected is None or p.name in selected
        ],
        key=lambda item: item["filename"],
    )
    payload = {
        "series_slug": request.series_slug,
        "chapter_id": request.chapter_id,
        "source_language": request.source_language,
        "reading_direction": request.reading_direction,
        "detector": request.detector,
        "ocr": request.ocr,
        "inpainter": request.inpainter,
        "mode": request.mode,
        "detection_size": int(request.detection_size),
        "inpainting_size": int(request.inpainting_size),
        "pages": pages,
    }
    if request.reading_layout != "standard":
        payload["reading_layout"] = request.reading_layout
    if request.text_threshold is not None:
        payload["text_threshold"] = float(request.text_threshold)
    if request.box_threshold is not None:
        payload["box_threshold"] = float(request.box_threshold)
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_artifact_matches_request(
    artifact: RegionsArtifact,
    request: VisionJobRequest,
    *,
    expected_provider: str | None = None,
) -> None:
    """Strictly reconcile returned RegionsArtifact against exact order, dimensions, provider & config (R2-B03, R3-B04)."""
    if artifact.job_id != request.job_id:
        raise GpuJobFailedError(
            f"Returned stale/wrong job_id: expected '{request.job_id}', got '{artifact.job_id}'."
        )
    if expected_provider and artifact.provider != expected_provider:
        raise GpuJobFailedError(
            f"Returned artifact provider mismatch for job '{request.job_id}': "
            f"expected '{expected_provider}', got '{artifact.provider}'."
        )
    expected_fp = compute_request_fingerprint(request)
    eff = artifact.effective_config or {}
    actual_fp = str(eff.get("request_fingerprint", "")).lower()
    if actual_fp != expected_fp.lower():
        raise GpuJobFailedError(
            f"Returned artifact request_fingerprint mismatch for job '{request.job_id}': "
            f"expected '{expected_fp}', got '{actual_fp or '<missing>'}'."
        )
    if (
        eff.get("detector") not in (None, request.detector)
        or eff.get("ocr") not in (None, request.ocr)
        or eff.get("inpainter") not in (None, request.inpainter)
        or (eff.get("detection_size") is not None and int(eff["detection_size"]) != int(request.detection_size))
        or (eff.get("inpainting_size") is not None and int(eff["inpainting_size"]) != int(request.inpainting_size))
        or (eff.get("mode") is not None and eff["mode"] != request.mode)
    ):
        raise GpuJobFailedError(
            f"Returned artifact effective_config disagrees with request '{request.job_id}'."
        )

    selected = set(request.selected_pages) if request.selected_pages else None
    req_paths = [p for p in request.image_paths if selected is None or p.name in selected]
    # Exact order preserved (NO sorting!)
    expected_pages = [(p.name, request.source_hashes[p.name].lower()) for p in req_paths]
    actual_pages = [(p.source_filename, p.source_sha256.lower()) for p in artifact.pages]
    if actual_pages != expected_pages:
        raise GpuJobFailedError(
            f"Returned artifact pages/order/source hashes mismatch for job '{request.job_id}': "
            f"expected {expected_pages}, got {actual_pages}."
        )
    # Verify exact pixel dimensions match actual source images on disk.
    for req_path, page in zip(req_paths, artifact.pages):
        with Image.open(req_path) as im:
            w, h = im.size
        if (page.width, page.height) != (w, h):
            raise GpuJobFailedError(
                f"Returned artifact dimension mismatch for {page.source_filename}: "
                f"expected {w}x{h}, got {page.width}x{page.height}."
            )
    if (
        artifact.series_slug != request.series_slug
        or artifact.chapter_id != request.chapter_id
        or artifact.source_language != request.source_language
        or artifact.reading_direction != request.reading_direction
        or artifact.detector != request.detector
        or artifact.ocr != request.ocr
        or artifact.inpainter != request.inpainter
    ):
        raise GpuJobFailedError(
            f"Returned artifact metadata disagrees with request '{request.job_id}'."
        )
    if not artifact.artifact_sha256:
        raise ArtifactIntegrityError("RegionsArtifact missing artifact_sha256.")


class GpuVisionProvider(ABC):
    @property
    @abstractmethod
    def capabilities(self) -> ProviderCapabilities:
        """Describe runtime capability and precision guarantees."""

    @abstractmethod
    def run_vision_job(self, request: VisionJobRequest) -> VisionJobResult:
        """Execute vision job and write clean/ + regions.json strictly under safe output dir."""
