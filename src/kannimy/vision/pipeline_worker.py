"""Shared page-by-page GPU vision pipeline used by both Modal L4 and Kaggle T4 workers (C5-C9, T1-B03..B05)."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

import numpy as np
from PIL import Image

from .. import UPSTREAM_COMMIT
from ..config import load_toml_config
from ..resources import resolve_resource_path
from ..contracts import PageVisionResult, ReadingDirection, RegionRecord, RegionsArtifact
from ..workspace import _is_reparse_point, compute_sha256, ensure_within_dir
from .detection import run_detection
from .flat_background import FlatBgConfig
from .inpainting import inpaint_page_routed, run_lama_inpainting
from .ocr import run_ocr_and_merge
from .precision import GpuCapability, ResolvedPrecision, detect_gpu_capability, resolve_vision_precision
from .regions import (
    ArtifactIntegrityError,
    RawRegionCandidate,
    assign_page_region_ids,
    stamp_artifact_sha256,
    verify_artifact_integrity,
)
from .upstream_bridge import build_upstream_vision_config, validate_vision_model_selection, verify_required_checkpoints

DetectFn = Callable[[np.ndarray, Any, str], Awaitable[tuple[list[Any], np.ndarray | None, np.ndarray | None]]]
OcrFn = Callable[[np.ndarray, list[Any], Any, str], Awaitable[list[Any]]]
LamaFn = Callable[[np.ndarray, np.ndarray, Any, str], Awaitable[np.ndarray]]


def load_flat_bg_config_from_toml(config_path: str | Path | None = None) -> FlatBgConfig:
    """Load actual [flat_background] thresholds from configs/default.toml (T1-B04)."""
    path = Path(config_path) if config_path else resolve_resource_path("configs", "default.toml")
    if not path.is_file():
        return FlatBgConfig()
    raw = load_toml_config(path).get("flat_background", {})
    return FlatBgConfig(
        enabled=bool(raw.get("enabled", True)),
        color_std_max=float(raw.get("color_std_max", 8.0)),
        gradient_p95_max=float(raw.get("gradient_p95_max", 12.0)),
        ring_flat_ratio_min=float(raw.get("ring_flat_ratio_min", 0.96)),
        inside_bg_ratio_min=float(raw.get("inside_bg_ratio_min", 0.80)),
        edge_density_max=float(raw.get("edge_density_max", 0.03)),
        ring_width_px=int(raw.get("ring_width_px", 4)),
        residue_cleanup_enabled=bool(raw.get("residue_cleanup_enabled", True)),
        residue_color_min=int(raw.get("residue_color_min", 245)),
        residue_tolerance=int(raw.get("residue_tolerance", 8)),
    )


@dataclass(frozen=True)
class WorkerJobSpec:
    series_slug: str
    chapter_id: str
    source_language: str
    reading_direction: ReadingDirection
    provider_name: str
    image_paths: list[Path]
    source_hashes: dict[str, str]
    output_dir: Path
    model_dir: Path
    job_id: str = ""
    detector: str = "default"
    ocr: str = "48px"
    inpainter: str = "lama_large"
    mode: str = "one_pass"  # "one_pass" | "two_pass" | "detect_ocr_only" | "inpaint_only"
    detection_size: int = 2048
    inpainting_size: int = 2048
    requested_lama_precision: str = "bf16"
    requested_detector_precision: str = "fp16"
    requested_ocr_precision: str = "fp16"
    upstream_path: Path | None = None
    lock_path: Path | None = None
    request_fingerprint: str = ""
    flat_cfg: FlatBgConfig | None = None
    reading_layout: str = "standard"
    series_tags: list[str] | None = None
    text_threshold: float | None = None
    box_threshold: float | None = None


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _free_memory(torch_module: Any | None) -> None:
    gc.collect()
    if torch_module is not None and getattr(torch_module, "cuda", None) and torch_module.cuda.is_available():
        torch_module.cuda.empty_cache()


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _assert_no_reparse_ancestors(path: Path) -> None:
    """Inspect EVERY ancestor of the UNRESOLVED path BEFORE calling .resolve() (R3-B03)."""
    if ".." in path.parts:
        raise ValueError(f"Parent traversal ('..') blocked in worker path: {path}")
    raw_abs = Path(os.path.abspath(str(path)))
    for node in (raw_abs, *raw_abs.parents):
        if (node.exists() or _is_reparse_point(node)) and _is_reparse_point(node):
            raise ValueError(f"Refusing to traverse or write through symlink/junction: {node}")


def _safe_atomic_write_bytes(output_root: Path, dest: Path, data: bytes) -> None:
    """Atomically write bytes strictly inside output_root, blocking symlink/junction ancestors BEFORE resolve (R3-B03)."""
    _assert_no_reparse_ancestors(output_root)
    _assert_no_reparse_ancestors(dest)
    resolved_root = output_root.resolve()
    resolved_dest = ensure_within_dir(dest, resolved_root, label=f"worker artifact {dest.name}")
    resolved_dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".kannimy_w_", suffix=".tmp", dir=str(resolved_dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, resolved_dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _verify_input_image_hashes(image_paths: list[Path], expected_hashes: dict[str, str]) -> dict[str, str]:
    """Compute actual disk SHA-256 of every input image and reject mismatches BEFORE vision runs (R2-B03)."""
    verified: dict[str, str] = {}
    for p in image_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Input image missing: {p}")
        if p.name not in expected_hashes:
            raise ValueError(f"Missing expected source SHA-256 for input image: {p.name}")
        expected = expected_hashes[p.name].lower()
        actual = compute_sha256(p).lower()
        if actual != expected:
            raise ValueError(
                f"Input image SHA-256 mismatch for {p.name}: expected {expected}, got {actual}."
            )
        verified[p.name] = actual
    return verified


def _line_covered_by_region(
    tl_pts: np.ndarray,
    covered_polys: list[np.ndarray],
) -> bool:
    """True polygon membership check against actual OCR line polygons (R3-B05).
    NEVER relies on merged region bounding-box containment, preventing missed lines
    sitting inside a merged bubble's bbox from being dropped out of ocr_empty.
    """
    import cv2

    tl_x1, tl_y1 = int(tl_pts[:, 0].min()), int(tl_pts[:, 1].min())
    tl_x2, tl_y2 = int(tl_pts[:, 0].max()), int(tl_pts[:, 1].max())
    for cp in covered_polys:
        if cp.shape == tl_pts.shape and np.array_equal(cp, tl_pts):
            return True
        cx1, cy1 = int(cp[:, 0].min()), int(cp[:, 1].min())
        cx2, cy2 = int(cp[:, 0].max()), int(cp[:, 1].max())
        if max(tl_x1, cx1) >= min(tl_x2, cx2) or max(tl_y1, cy1) >= min(tl_y2, cy2):
            continue
        x1, y1 = min(tl_x1, cx1), min(tl_y1, cy1)
        x2, y2 = max(tl_x2, cx2), max(tl_y2, cy2)
        w, h = x2 - x1 + 1, y2 - y1 + 1
        if w <= 0 or h <= 0 or w * h > 4_000_000:
            continue
        m_tl = np.zeros((h, w), dtype=np.uint8)
        m_cp = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m_tl, [tl_pts - np.array([x1, y1], dtype=np.int32)], 1)
        cv2.fillPoly(m_cp, [cp - np.array([x1, y1], dtype=np.int32)], 1)
        a_tl = int(m_tl.sum())
        a_cp = int(m_cp.sum())
        if a_tl == 0 or a_cp == 0:
            continue
        inter = int(np.logical_and(m_tl, m_cp).sum())
        if inter / float(a_tl) >= 0.70 and inter / float(a_cp) >= 0.50:
            return True
    return False


def _clamp_bbox_xyxy(bbox: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    return (
        max(0, min(width, bbox[0])),
        max(0, min(height, bbox[1])),
        max(0, min(width, bbox[2])),
        max(0, min(height, bbox[3])),
    )


def _extract_candidates(
    text_regions: list[Any],
    raw_textlines: list[Any] | None = None,
    *,
    image_shape: tuple[int, int] | None = None,
) -> list[RawRegionCandidate]:
    """Convert upstream merged regions AND preserve any detections OCR silently dropped (T1-B04, R2-B04, R3-B05)."""
    candidates: list[RawRegionCandidate] = []
    covered_polys: list[np.ndarray] = []
    bounds_hw = image_shape

    for reg in text_regions:
        x1, y1, x2, y2 = [int(v) for v in reg.xyxy]
        if bounds_hw is not None:
            bh, bw = bounds_hw
            x1, y1, x2, y2 = _clamp_bbox_xyxy((x1, y1, x2, y2), bw, bh)
            if x2 <= x1 or y2 <= y1:
                continue
        polys: list[list[list[int]]] = []
        for line in reg.lines:
            arr_line = np.asarray(line, dtype=np.int32)
            if arr_line.ndim == 2 and arr_line.shape[0] >= 3:
                covered_polys.append(arr_line)
            if bounds_hw is not None:
                bh, bw = bounds_hw
                polys.append([[max(0, min(bw, int(pt[0]))), max(0, min(bh, int(pt[1])))] for pt in line])
            else:
                polys.append([[int(pt[0]), int(pt[1])] for pt in line])
        fg_rgb, bg_rgb = reg.get_font_colors()
        candidates.append(
            RawRegionCandidate(
                bbox_xyxy=(x1, y1, x2, y2),
                polygons=polys,
                angle=float(getattr(reg, "angle", 0.0)),
                source_text=str(getattr(reg, "text", "") or ""),
                ocr_confidence=float(getattr(reg, "prob")) if getattr(reg, "prob", None) is not None else None,
                direction="v" if getattr(reg, "vertical", False) else "h",
                font_size_hint=int(reg.font_size) if getattr(reg, "font_size", 0) > 0 else None,
                fg_color_rgb=(int(fg_rgb[0]), int(fg_rgb[1]), int(fg_rgb[2])),
                bg_color_rgb=(int(bg_rgb[0]), int(bg_rgb[1]), int(bg_rgb[2])),
            )
        )

    # Preserve any detected textline that OCR returned empty/dropped so we never silently lose or erase it.
    if raw_textlines:
        for tl in raw_textlines:
            pts = np.asarray(getattr(tl, "pts", []), dtype=np.int32)
            if pts.ndim != 2 or pts.shape[0] < 3:
                continue
            bx = (int(pts[:, 0].min()), int(pts[:, 1].min()), int(pts[:, 0].max()), int(pts[:, 1].max()))
            if _line_covered_by_region(pts, covered_polys):
                continue
            if bounds_hw is not None:
                bh, bw = bounds_hw
                bx = _clamp_bbox_xyxy(bx, bw, bh)
                if bx[2] <= bx[0] or bx[3] <= bx[1]:
                    continue
                tl_poly = [[max(0, min(bw, int(p[0]))), max(0, min(bh, int(p[1])))] for p in pts]
            else:
                tl_poly = [[int(p[0]), int(p[1])] for p in pts]
            candidates.append(
                RawRegionCandidate(
                    bbox_xyxy=bx,
                    polygons=[tl_poly],
                    source_text="",
                    direction="auto",
                )
            )
    return candidates


def _save_png_and_hash(output_root: Path, arr: np.ndarray, dest: Path, *, mode: str | None = None) -> str:
    import io

    im = Image.fromarray(arr)
    if mode and im.mode != mode:
        im = im.convert(mode)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    raw = buf.getvalue()
    _safe_atomic_write_bytes(output_root, dest, raw)
    return _sha256_bytes(raw)


async def execute_shared_vision_pipeline(
    job: WorkerJobSpec,
    *,
    torch_module: Any | None = None,
    capability_override: GpuCapability | None = None,
    skip_checkpoint_verify: bool = False,
    detect_fn: DetectFn | None = None,
    ocr_fn: OcrFn | None = None,
    lama_fn: LamaFn | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> RegionsArtifact:
    """
    Single shared vision implementation invoked by both Modal L4 and Kaggle T4 workers.
    Supports:
    - 'one_pass': detect + OCR + mask + OpenCV/LaMa inpaint in one call.
    - 'detect_ocr_only': Pass 1 of two-pass — saves intermediate regions.json + masks/*.png.
    - 'inpaint_only': Pass 2 of two-pass — loads saved regions.json + masks/*.png WITHOUT re-running detect/OCR.
    - 'two_pass': executes Pass 1 then Pass 2 cleanly via persisted intermediates.
    """
    if job.mode not in ("one_pass", "two_pass", "detect_ocr_only", "inpaint_only"):
        raise ValueError(f"Invalid vision pipeline mode: {job.mode!r}")

    validate_vision_model_selection(job.detector, job.ocr, job.inpainter)
    flat_cfg = job.flat_cfg or load_flat_bg_config_from_toml()

    if job.mode == "two_pass":
        # Execute real 2-pass sequence via intermediate saved regions.json & masks.
        p1_job = WorkerJobSpec(**{**job.__dict__, "mode": "detect_ocr_only", "flat_cfg": flat_cfg})
        await execute_shared_vision_pipeline(
            p1_job,
            torch_module=torch_module,
            capability_override=capability_override,
            skip_checkpoint_verify=skip_checkpoint_verify,
            detect_fn=detect_fn,
            ocr_fn=ocr_fn,
            lama_fn=lama_fn,
            progress_cb=progress_cb,
        )
        p2_job = WorkerJobSpec(**{**job.__dict__, "mode": "inpaint_only", "flat_cfg": flat_cfg})
        return await execute_shared_vision_pipeline(
            p2_job,
            torch_module=torch_module,
            capability_override=capability_override,
            skip_checkpoint_verify=skip_checkpoint_verify,
            detect_fn=detect_fn,
            ocr_fn=ocr_fn,
            lama_fn=lama_fn,
            progress_cb=progress_cb,
        )

    if torch_module is None and (detect_fn is None or ocr_fn is None or lama_fn is None):
        import torch as torch_module  # type: ignore[no-redef]

    # R2-B03: Always verify actual disk SHA-256 of every input image before processing.
    verified_input_hashes = _verify_input_image_hashes(job.image_paths, job.source_hashes)
    effective_job_id = job.job_id or f"{job.series_slug}-{job.chapter_id}-{job.provider_name}"

    if not skip_checkpoint_verify:
        verify_required_checkpoints(
            job.model_dir,
            detector=job.detector,
            ocr=job.ocr,
            inpainter=job.inpainter,
            lock_path=job.lock_path,
        )

    capability = capability_override or detect_gpu_capability(torch_module)
    resolved: ResolvedPrecision = resolve_vision_precision(
        capability,
        requested_lama=job.requested_lama_precision,  # type: ignore[arg-type]
        requested_detector=job.requested_detector_precision,  # type: ignore[arg-type]
        requested_ocr=job.requested_ocr_precision,  # type: ignore[arg-type]
    )
    device = "cuda" if capability.cuda_available else "cpu"

    up_path_str = str(job.upstream_path) if job.upstream_path else None
    up_cfg = None
    if detect_fn is None or ocr_fn is None or lama_fn is None:
        up_kwargs: dict[str, Any] = {
            "detector": job.detector,
            "ocr": job.ocr,
            "inpainter": job.inpainter,
            "detection_size": job.detection_size,
            "inpainting_size": job.inpainting_size,
            "inpainting_precision": resolved.lama,
            "rtl": (job.reading_direction == "rtl"),
            "upstream_path": job.upstream_path,
        }
        if job.text_threshold is not None:
            up_kwargs["text_threshold"] = float(job.text_threshold)
        if job.box_threshold is not None:
            up_kwargs["box_threshold"] = float(job.box_threshold)
        up_cfg = build_upstream_vision_config(**up_kwargs)
        from manga_translator.utils import ModelWrapper
        ModelWrapper._MODEL_DIR = str(job.model_dir)

    debug_vision_enabled = os.environ.get("KANNIMY_DEBUG_VISION", "").strip().lower() in ("1", "true", "yes")
    debug_vision_dir = (job.output_dir / "debug_vision") if debug_vision_enabled else None

    _detect: DetectFn = detect_fn or (
        lambda img, cfg, dev: run_detection(img, cfg, device=dev, upstream_path=up_path_str)
    )
    import inspect

    _ocr_sig_params = inspect.signature(run_ocr_and_merge).parameters
    _ocr_accepts_lang = "source_language" in _ocr_sig_params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in _ocr_sig_params.values()
    )
    _ocr_cur_page_id: list[str] = [""]
    _ocr: OcrFn = ocr_fn or (
        lambda img, tls, cfg, dev: run_ocr_and_merge(
            img,
            tls,
            cfg,
            device=dev,
            upstream_path=up_path_str,
            **({"debug_ocr_dir": debug_vision_dir, "debug_page_id": _ocr_cur_page_id[0]} if debug_vision_dir is not None else {}),
            **({"source_language": job.source_language} if _ocr_accepts_lang else {}),
        )
    )
    _lama: LamaFn = lama_fn or (
        lambda img, msk, cfg, dev: run_lama_inpainting(img, msk, cfg, device=dev, upstream_path=up_path_str)
    )

    clean_dir = job.output_dir / "clean"
    mask_dir = job.output_dir / "masks"
    if (job.output_dir.exists() or _is_reparse_point(job.output_dir)) and _is_reparse_point(job.output_dir):
        raise ValueError(f"Refusing to use symlink/junction output_dir: {job.output_dir}")
    job.output_dir.mkdir(parents=True, exist_ok=True)
    effective_cfg: dict[str, Any] = {
        "detector": job.detector,
        "ocr": job.ocr,
        "inpainter": job.inpainter,
        "detection_size": job.detection_size,
        "inpainting_size": job.inpainting_size,
        "flat_bg": flat_cfg.__dict__,
    }
    if job.request_fingerprint:
        effective_cfg["request_fingerprint"] = job.request_fingerprint
    if job.reading_layout != "standard":
        effective_cfg["reading_layout"] = job.reading_layout
    if job.text_threshold is not None:
        effective_cfg["text_threshold"] = float(job.text_threshold)
    if job.box_threshold is not None:
        effective_cfg["box_threshold"] = float(job.box_threshold)

    # --- Pass 2 standalone: inpaint_only from verified intermediate regions.json + masks/*.png (R2-B06) ---
    if job.mode == "inpaint_only":
        inter_path = job.output_dir / "regions.json"
        if not inter_path.is_file():
            raise FileNotFoundError(f"Intermediate regions.json required for inpaint_only mode: {inter_path}")
        if _is_reparse_point(inter_path):
            raise ValueError(f"Refusing to read symlink/junction intermediate regions.json: {inter_path}")
        inter = RegionsArtifact.model_validate_json(inter_path.read_text(encoding="utf-8"))
        verify_artifact_integrity(inter, verify_clean_files=False)
        if inter.job_id != effective_job_id:
            raise ArtifactIntegrityError(
                f"Intermediate regions.json job_id mismatch: expected '{effective_job_id}', got '{inter.job_id}'."
            )
        # R3-B04: Verify full provenance, config, request_fingerprint, exact page order & image dimensions.
        if (
            inter.provider != job.provider_name
            or inter.series_slug != job.series_slug
            or inter.chapter_id != job.chapter_id
            or inter.source_language != job.source_language
            or inter.reading_direction != job.reading_direction
            or inter.detector != job.detector
            or inter.ocr != job.ocr
            or inter.inpainter != job.inpainter
        ):
            raise ArtifactIntegrityError(
                f"Intermediate regions.json provenance mismatch for job '{effective_job_id}'."
            )
        inter_cfg = inter.effective_config or {}
        if (
            str(inter_cfg.get("request_fingerprint", "")).lower() != job.request_fingerprint.lower()
            or inter_cfg.get("detector") != job.detector
            or inter_cfg.get("ocr") != job.ocr
            or inter_cfg.get("inpainter") != job.inpainter
            or int(inter_cfg.get("detection_size", -1)) != int(job.detection_size)
            or int(inter_cfg.get("inpainting_size", -1)) != int(job.inpainting_size)
        ):
            raise ArtifactIntegrityError(
                f"Intermediate regions.json config/request_fingerprint mismatch for job '{effective_job_id}'."
            )
        # Exact page order (NO sorting!)
        expected_pages = [(p.name, verified_input_hashes[p.name]) for p in job.image_paths]
        inter_pages = [(p.source_filename, p.source_sha256.lower()) for p in inter.pages]
        if inter_pages != expected_pages:
            raise ArtifactIntegrityError(
                f"Intermediate regions.json source pages/order/hashes mismatch: expected {expected_pages}, got {inter_pages}."
            )

        regions_by_page: dict[str, list[RegionRecord]] = {}
        for r in inter.regions:
            regions_by_page.setdefault(r.page_id, []).append(r)

        new_pages: list[PageVisionResult] = []
        new_regions: list[RegionRecord] = []
        img_by_name = {p.name: p for p in job.image_paths}

        for page in inter.pages:
            t_inp = time.perf_counter()
            img_path = img_by_name[page.source_filename]
            with Image.open(img_path) as im:
                rgb_img = np.asarray(im.convert("RGB"), dtype=np.uint8)
            ph, pw = rgb_img.shape[:2]
            if (pw, ph) != (page.width, page.height):
                raise ArtifactIntegrityError(
                    f"Intermediate page dimensions mismatch for {page.source_filename}: "
                    f"artifact={page.width}x{page.height}, actual={pw}x{ph}."
                )
            base_mask = None
            if page.mask_filename or page.mask_sha256:
                if not page.mask_filename or not page.mask_sha256:
                    raise ArtifactIntegrityError(
                        f"Incomplete mask metadata for page '{page.page_id}' in intermediate regions.json."
                    )
                mp_raw = mask_dir / page.mask_filename
                if _is_reparse_point(mp_raw):
                    raise ArtifactIntegrityError(f"Mask file must not be a symlink/junction: {mp_raw}")
                if not mp_raw.is_file():
                    raise ArtifactIntegrityError(f"Required intermediate mask missing for Pass 2: {mp_raw}")
                mp = ensure_within_dir(mp_raw, mask_dir, label=f"mask {page.mask_filename}")
                actual_mask_sha = compute_sha256(mp).lower()
                if actual_mask_sha != page.mask_sha256.lower():
                    raise ArtifactIntegrityError(
                        f"Intermediate mask SHA-256 mismatch for {page.mask_filename}: "
                        f"expected {page.mask_sha256}, got {actual_mask_sha}."
                    )
                with Image.open(mp) as mim:
                    base_mask = np.asarray(mim.convert("L"), dtype=np.uint8)

            page_recs = regions_by_page.get(page.page_id, [])
            entries = [
                {
                    "bbox_xyxy": r.bbox_xyxy,
                    "polygons": r.polygons,
                    "source_text": r.source_text,
                    "ocr_empty": r.ocr_empty,
                    "inpaint_method": r.inpaint_method,
                    "semantic_role": r.semantic_role,
                    "translation_required": r.translation_required,
                }
                for r in page_recs
            ]

            async def _run_l(im_in: np.ndarray, m_in: np.ndarray) -> np.ndarray:
                return await _lama(im_in, m_in, up_cfg, device)

            clean_img, decisions = await inpaint_page_routed(
                rgb_img,
                base_mask,
                entries,
                flat_cfg=flat_cfg,
                lama_runner=_run_l,
                debug_mask_dir=debug_vision_dir,
                debug_page_id=page.page_id,
            )
            flat_count = 0
            lama_count = 0
            for rec, dec in zip(page_recs, decisions):
                if dec.method == "opencv_flat":
                    flat_count += 1
                elif dec.method == "lama_large":
                    lama_count += 1
                new_regions.append(rec.model_copy(update={"inpaint_method": dec.method, "inpaint_reason": dec.reason}))

            clean_name = f"{page.page_id}.png"
            clean_sha = _save_png_and_hash(job.output_dir, clean_img, clean_dir / clean_name)
            inp_ms = round((time.perf_counter() - t_inp) * 1000.0, 2)
            new_pages.append(
                page.model_copy(
                    update={
                        "clean_filename": clean_name,
                        "clean_sha256": clean_sha,
                        "flat_bg_regions": flat_count,
                        "lama_regions": lama_count,
                        "timing_ms": {**page.timing_ms, "inpaint_ms": inp_ms},
                    }
                )
            )
            _free_memory(torch_module)

        artifact = stamp_artifact_sha256(
            inter.model_copy(
                update={
                    "pages": new_pages,
                    "regions": new_regions,
                    "effective_config": effective_cfg,
                    "precision": {
                        **resolved.as_dict(),
                        "detector_runtime_dtype": "skipped_inpaint_only",
                        "ocr_runtime_dtype": "skipped_inpaint_only",
                        "lama_runtime_dtype": resolved.lama,
                        "gpu_name": capability.device_name,
                        "cc": capability.notes,
                    },
                }
            )
        )
        _safe_atomic_write_bytes(
            job.output_dir,
            job.output_dir / "regions.json",
            json.dumps(artifact.model_dump(), ensure_ascii=False, indent=2).encode("utf-8"),
        )
        return artifact

    # --- one_pass OR detect_ocr_only ---
    all_pages: list[PageVisionResult] = []
    all_regions: list[RegionRecord] = []
    reading_offset = 0

    for page_idx, img_path in enumerate(job.image_paths):
        t_page = time.perf_counter()
        page_id = f"p{page_idx + 1:03d}"
        if progress_cb:
            progress_cb(f"{job.provider_name}:{page_id} ({page_idx + 1}/{len(job.image_paths)})")

        with Image.open(img_path) as im:
            rgb_img = np.asarray(im.convert("RGB"), dtype=np.uint8)
        height, width = rgb_img.shape[:2]

        t_det = time.perf_counter()
        textlines, mask_raw, det_mask = await _detect(rgb_img, up_cfg, device)
        det_ms = (time.perf_counter() - t_det) * 1000.0

        t_ocr = time.perf_counter()
        _ocr_cur_page_id[0] = page_id
        merged_regions = await _ocr(rgb_img, textlines, up_cfg, device) if textlines else []
        ocr_ms = (time.perf_counter() - t_ocr) * 1000.0

        candidates = _extract_candidates(merged_regions, raw_textlines=textlines, image_shape=(height, width))
        # Preserve low-confidence / unresolved retry review flags through production pipeline (A05/C6)
        # without altering contracts.py or regions.py.
        flagged_bboxes = {
            _clamp_bbox_xyxy(tuple(int(v) for v in reg.xyxy), width, height)
            for reg in (merged_regions or [])
            if getattr(reg, "needs_review", False) or getattr(reg, "_kannimy_needs_review", False)
        }
        is_kor_lang = str(job.source_language or "").strip().upper() == "KOR"
        records = assign_page_region_ids(
            page_idx,
            candidates,
            direction=job.reading_direction,
            reading_order_offset=reading_offset,
            reading_layout=job.reading_layout,
            series_tags=job.series_tags,
            rgb_image=rgb_img,
        )
        records = [
            (
                r.model_copy(update={"needs_review": True})
                if (
                    not r.needs_review
                    and r.semantic_role != "page_number"
                    and (
                        tuple(r.bbox_xyxy) in flagged_bboxes
                        or (not is_kor_lang and r.ocr_confidence is not None and r.ocr_confidence < 0.2)
                    )
                )
                else r
            )
            for r in records
        ]
        reading_offset += len(records)

        base_mask = det_mask if det_mask is not None else mask_raw
        if det_mask is None and mask_raw is not None and up_cfg is not None:
            if merged_regions:
                from manga_translator.mask_refinement import dispatch as dispatch_mask_refinement

                base_mask = await dispatch_mask_refinement(
                    merged_regions,
                    rgb_img,
                    mask_raw,
                    "fit_text",
                    up_cfg.mask_dilation_offset,
                    up_cfg.ocr.ignore_bubble,
                    False,
                    up_cfg.kernel_size,
                )
            elif mask_raw.shape[:2] != (height, width):
                import cv2

                base_mask = cv2.resize(mask_raw.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        mask_name: str | None = None
        mask_sha: str | None = None
        if base_mask is not None:
            mask_name = f"{page_id}_mask.png"
            mask_sha = _save_png_and_hash(job.output_dir, base_mask.astype(np.uint8), mask_dir / mask_name, mode="L")

        inpaint_ms = 0.0
        clean_name: str | None = None
        clean_sha: str | None = None
        flat_count = 0
        lama_count = 0
        empty_count = sum(1 for r in records if r.ocr_empty)

        if job.mode == "one_pass":
            t_inp = time.perf_counter()
            entries = [
                {
                    "bbox_xyxy": r.bbox_xyxy,
                    "polygons": r.polygons,
                    "source_text": r.source_text,
                    "ocr_empty": r.ocr_empty,
                    "inpaint_method": r.inpaint_method,
                    "semantic_role": r.semantic_role,
                    "translation_required": r.translation_required,
                }
                for r in records
            ]

            async def _run_l1(im_in: np.ndarray, m_in: np.ndarray) -> np.ndarray:
                return await _lama(im_in, m_in, up_cfg, device)

            clean_img, decisions = await inpaint_page_routed(
                rgb_img,
                base_mask,
                entries,
                flat_cfg=flat_cfg,
                lama_runner=_run_l1,
                debug_mask_dir=debug_vision_dir,
                debug_page_id=page_id,
            )
            updated: list[RegionRecord] = []
            for rec, dec in zip(records, decisions):
                if dec.method == "opencv_flat":
                    flat_count += 1
                elif dec.method == "lama_large":
                    lama_count += 1
                updated.append(rec.model_copy(update={"inpaint_method": dec.method, "inpaint_reason": dec.reason}))
            records = updated
            clean_name = f"{page_id}.png"
            clean_sha = _save_png_and_hash(job.output_dir, clean_img, clean_dir / clean_name)
            inpaint_ms = (time.perf_counter() - t_inp) * 1000.0

        all_regions.extend(records)
        all_pages.append(
            PageVisionResult(
                page_id=page_id,
                page_index=page_idx,
                source_filename=img_path.name,
                source_sha256=verified_input_hashes[img_path.name],
                width=width,
                height=height,
                clean_filename=clean_name,
                clean_sha256=clean_sha,
                mask_filename=mask_name,
                mask_sha256=mask_sha,
                region_count=len(records),
                flat_bg_regions=flat_count,
                lama_regions=lama_count,
                empty_ocr_regions=empty_count,
                timing_ms={
                    "detect_ms": round(det_ms, 2),
                    "ocr_ms": round(ocr_ms, 2),
                    "inpaint_ms": round(inpaint_ms, 2),
                    "total_ms": round((time.perf_counter() - t_page) * 1000.0, 2),
                },
            )
        )
        _free_memory(torch_module)

    artifact = stamp_artifact_sha256(
        RegionsArtifact(
            job_id=effective_job_id,
            upstream_commit=UPSTREAM_COMMIT,
            effective_config=effective_cfg,
            series_slug=job.series_slug,
            chapter_id=job.chapter_id,
            source_language=job.source_language,
            reading_direction=job.reading_direction,
            provider=job.provider_name,
            detector=job.detector,
            ocr=job.ocr,
            inpainter=job.inpainter,
            precision={
                **resolved.as_dict(),
                "detector_runtime_dtype": resolved.detector,
                "ocr_runtime_dtype": resolved.ocr,
                "lama_runtime_dtype": resolved.lama if job.mode == "one_pass" else "skipped_detect_ocr_only",
                "gpu_name": capability.device_name,
                "cc": capability.notes,
            },
            pages=all_pages,
            regions=all_regions,
        )
    )
    _safe_atomic_write_bytes(
        job.output_dir,
        job.output_dir / "regions.json",
        json.dumps(artifact.model_dump(), ensure_ascii=False, indent=2).encode("utf-8"),
    )
    return artifact
