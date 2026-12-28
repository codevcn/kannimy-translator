"""Shared helpers for split unit test modules."""

from __future__ import annotations
import asyncio
import json
import os
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image, ImageDraw
from kannimy.config import load_default_render_min_font_size
from kannimy.contracts import (
    PageVisionResult,
    PronounUpdateProposal,
    RegionRecord,
    RegionsArtifact,
)
from kannimy.local_agent.adapters.antigravity_handoff import AntigravityHandoffAdapter
from kannimy.providers.gpu.base import (
    GpuDuplicateJobError,
    GpuJobFailedError,
    GpuUncertainStateError,
    VisionJobRequest,
    compute_request_fingerprint,
)
from kannimy.providers.gpu.modal_provider import ModalGpuProvider, plan_modal_batches
from kannimy.providers.gpu.registry import GpuProviderRegistry
from kannimy.rendering.font_registry import FontRegistry
from kannimy.rendering.layout import LayoutOverflowError
from kannimy.rendering.renderer import RenderConfig, _pick_colors, render_page_regions
from kannimy.vision.ocr import is_valid_ocr_text_for_language, recover_empty_ocr_regions
from kannimy.vision.reading_layout import is_margin_page_number
from kannimy.vision.regions import stamp_artifact_sha256
from kannimy.workspace import compute_sha256


def _make_handoff_fixture(tmp_path: Path, n_regions: int = 60):
    series_dir = tmp_path / "series"
    series_dir.mkdir(parents=True, exist_ok=True)
    regs = [
        _reg(f"p001-r{i + 1:03d}", (10, 10 + i * 2, 100, 30 + i * 2), reading_order=i, source_text=f"Line {i + 1}")
        for i in range(n_regions)
    ]
    art = stamp_artifact_sha256(
        RegionsArtifact(
            job_id="job-c4",
            upstream_commit="35bb0de1effe55e795188c072655808dad1b14c7",
            series_slug="demo",
            chapter_id="chapter_01",
            source_language="ENG",
            reading_direction="rtl",
            provider="mock",
            detector="default",
            ocr="48px",
            inpainter="lama_large",
            pages=[PageVisionResult(page_id="p001", page_index=0, source_filename="001.png", source_sha256="a" * 64, width=200, height=400, region_count=n_regions)],
            regions=regs,
        )
    )
    adapter = AntigravityHandoffAdapter()
    reqs = adapter.prepare_handoff(art, series_dir=series_dir, chapter_id="chapter_01", series_reference={"title": "Demo", "tags": []}, output_ns="ns")
    return series_dir, art, adapter, reqs


def _reg(
    rid: str,
    bbox: tuple[int, int, int, int],
    *,
    page_id: str = "p001",
    page_index: int = 0,
    reading_order: int = 0,
    polys: list[list[list[int]]] | None = None,
    angle: float = 0.0,
    direction: str = "h",
    source_text: str = "Hello",
    font_size_hint: int | None = None,
    inpaint_method: str = "opencv_flat",
) -> RegionRecord:
    x1, y1, x2, y2 = bbox
    default_polys = polys if polys is not None else [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]
    return RegionRecord(
        region_id=rid,
        page_id=page_id,
        page_index=page_index,
        reading_order=reading_order,
        bbox_xyxy=bbox,
        polygons=default_polys,
        angle=angle,
        direction=direction,  # type: ignore[arg-type]
        source_text=source_text,
        font_size_hint=font_size_hint,
        inpaint_method=inpaint_method,  # type: ignore[arg-type]
    )


def _resp_payload(req, mapping_override: dict[str, str] | None = None, *, pronoun_updates=None, continues_map=None):
    mapping_override = mapping_override or {}
    continues_map = continues_map or {}
    return json.dumps({
        "schema_version": "kannimy-translation-response/1.0",
        "request_id": req.request_id,
        "artifact_sha256": req.artifact_sha256,
        "translations": [
            {
                "region_id": r.region_id,
                "translation": mapping_override.get(r.region_id, f"Dịch {r.region_id}"),
                **({"continues_from": continues_map[r.region_id]} if r.region_id in continues_map else {}),
            }
            for r in req.regions
        ],
        "pronoun_updates": pronoun_updates or [],
    }, ensure_ascii=False)


def _write_dummy_png(path: Path, w: int = 80, h: int = 80, color=(240, 240, 240)) -> str:
    Image.new("RGB", (w, h), color).save(path, format="PNG")
    return compute_sha256(path)
