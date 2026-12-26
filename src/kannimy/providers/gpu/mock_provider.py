"""Deterministic offline Mock GPU vision provider (C9, C16, T1-B01, T1-B03, T1-B05)."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Mapping

from PIL import Image, ImageDraw

from ... import UPSTREAM_COMMIT
from ...contracts import PageVisionResult, RegionRecord, RegionsArtifact
from ...vision.regions import RawRegionCandidate, assign_page_region_ids, stamp_artifact_sha256
from ...workspace import atomic_write_bytes, atomic_write_json, resolve_output_path
from .base import (
    GpuVisionProvider,
    ProviderCapabilities,
    VisionJobRequest,
    VisionJobResult,
    compute_request_fingerprint,
)


def _out_parts(request: VisionJobRequest, *tail: str) -> tuple[str, ...]:
    if request.output_namespace:
        return (request.chapter_id, request.output_namespace, *tail)
    return (request.chapter_id, *tail)


class MockGpuProvider(GpuVisionProvider):
    """Offline deterministic provider writing ALL artifacts exclusively via safe atomic_write_*."""

    def __init__(
        self,
        *,
        scripted_texts: Mapping[str, list[str]] | None = None,
        emit_empty_ocr: bool = False,
    ) -> None:
        self._scripted = dict(scripted_texts) if scripted_texts else {}
        self._emit_empty_ocr = emit_empty_ocr

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            name="mock",
            gpu_label="CPU-Mock",
            supports_native_bf16=False,
            default_lama_precision="fp32",
            supports_batch_cli=True,
            supports_two_pass=True,
            is_mock=True,
        )

    def run_vision_job(self, request: VisionJobRequest) -> VisionJobResult:
        clean_dir = (
            resolve_output_path(request.series_dir, *_out_parts(request, "clean"))
            if request.mode == "one_pass"
            else None
        )

        selected = set(request.selected_pages) if request.selected_pages else None
        paths = [p for p in request.image_paths if selected is None or p.name in selected]

        all_pages: list[PageVisionResult] = []
        all_regions: list[RegionRecord] = []
        reading_offset = 0

        for idx, img_path in enumerate(paths):
            page_id = f"p{idx + 1:03d}"
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                width, height = rgb.size
                clean_im = rgb.copy()

            lines = self._scripted.get(
                img_path.name,
                [f"Hello from {page_id} right!", f"Reply on {page_id} left."],
            )
            candidates: list[RawRegionCandidate] = []
            for j, txt in enumerate(lines):
                if j == 0:
                    x1, y1 = max(8, int(width * 0.55)), max(8, int(height * 0.12))
                    x2, y2 = min(width - 8, int(width * 0.90)), min(height - 8, int(height * 0.34))
                else:
                    y_top = int(height * (0.12 + 0.24 * (j % 3)))
                    x1, y1 = max(8, int(width * 0.10)), max(8, y_top)
                    x2, y2 = min(width - 8, int(width * 0.45)), min(height - 8, y_top + int(height * 0.20))
                poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                candidates.append(
                    RawRegionCandidate(
                        bbox_xyxy=(x1, y1, x2, y2),
                        polygons=[poly],
                        source_text=txt,
                        ocr_confidence=0.98 if txt else None,
                        direction="h",
                        font_size_hint=max(14, min(28, width // 36)),
                        inpaint_method="opencv_flat" if j == 0 else "lama_large",
                        inpaint_reason="uniform_flat_background" if j == 0 else "mock_complex_region",
                    )
                )

            if self._emit_empty_ocr and idx == 0:
                candidates.append(
                    RawRegionCandidate(
                        bbox_xyxy=(8, max(8, height - 60), 120, height - 8),
                        polygons=[[[8, max(8, height - 60)], [120, max(8, height - 60)], [120, height - 8], [8, height - 8]]],
                        source_text="",
                        direction="h",
                    )
                )

            recs = assign_page_region_ids(
                idx,
                candidates,
                direction=request.reading_direction,
                reading_order_offset=reading_offset,
            )
            reading_offset += len(recs)
            all_regions.extend(recs)

            clean_name: str | None = None
            clean_sha: str | None = None
            if clean_dir is not None:
                draw = ImageDraw.Draw(clean_im)
                for r in recs:
                    if not r.ocr_empty:
                        draw.rectangle(r.bbox_xyxy, fill=(255, 255, 255))
                buf = io.BytesIO()
                clean_im.save(buf, format="PNG")
                raw_png = buf.getvalue()
                clean_name = f"{page_id}.png"
                dest_png = resolve_output_path(request.series_dir, *_out_parts(request, "clean", clean_name))
                # T1-B01: MUST use safe atomic_write_bytes (blocks symlink/junction targeting source images!).
                atomic_write_bytes(request.series_dir, dest_png, raw_png)
                clean_sha = hashlib.sha256(raw_png).hexdigest()

            all_pages.append(
                PageVisionResult(
                    page_id=page_id,
                    page_index=idx,
                    source_filename=img_path.name,
                    source_sha256=request.source_hashes[img_path.name],
                    width=width,
                    height=height,
                    clean_filename=clean_name,
                    clean_sha256=clean_sha,
                    region_count=len(recs),
                    flat_bg_regions=sum(1 for r in recs if r.inpaint_method == "opencv_flat"),
                    lama_regions=sum(1 for r in recs if r.inpaint_method == "lama_large"),
                    empty_ocr_regions=sum(1 for r in recs if r.ocr_empty),
                    timing_ms={"detect_ms": 1.0, "ocr_ms": 1.0, "inpaint_ms": 1.0 if clean_name else 0.0, "total_ms": 3.0},
                )
            )

        artifact = stamp_artifact_sha256(
            RegionsArtifact(
                job_id=request.job_id,
                upstream_commit=UPSTREAM_COMMIT,
                effective_config={
                    "detector": request.detector,
                    "ocr": request.ocr,
                    "inpainter": request.inpainter,
                    "mode": request.mode,
                    "detection_size": request.detection_size,
                    "inpainting_size": request.inpainting_size,
                    "request_fingerprint": compute_request_fingerprint(request),
                },
                series_slug=request.series_slug,
                chapter_id=request.chapter_id,
                source_language=request.source_language,
                reading_direction=request.reading_direction,
                provider="mock",
                detector=request.detector,
                ocr=request.ocr,
                inpainter=request.inpainter,
                precision={
                    "lama": "fp32",
                    "detector": "fp32",
                    "ocr": "fp32",
                    "fallback": "fp32",
                    "detector_runtime_dtype": "mock",
                    "ocr_runtime_dtype": "mock",
                    "lama_runtime_dtype": "mock" if clean_dir else "skipped_two_pass",
                    "reason": "mock",
                },
                pages=all_pages,
                regions=all_regions,
            )
        )
        regions_path = resolve_output_path(request.series_dir, *_out_parts(request, "regions.json"))
        atomic_write_json(request.series_dir, regions_path, artifact.model_dump())

        return VisionJobResult(
            job_id=request.job_id,
            provider="mock",
            mode=request.mode,
            artifact=artifact,
            regions_path=regions_path,
            clean_dir=clean_dir,
            gpu_time_s=0.0,
            estimated_cost_usd=0.0,
        )
