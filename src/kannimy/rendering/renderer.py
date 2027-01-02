"""Pillow Vietnamese comic page renderer with geometry-aware layout, contrast & collision checks (C1, C2, C15, T1-B07)."""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..config import load_default_render_min_font_size
from ..contracts import RegionRecord, TranslationResponseItem
from .font_registry import FontRegistry
from .layout import (
    FittedLayout,
    LayoutOverflowError,
    bbox_text_runs,
    draw_text_runs,
    fit_text_to_box,
    load_fonts_for_overrides,
    render_compact_ink_aware_layer,
)
from .overrides import RenderOverrideEntry, apply_source_preservations

_ALPHA_INK_THRESHOLD = 0


@dataclass(frozen=True)
class RenderConfig:
    font_id: str | None = None
    weight: str = "regular"
    min_font_size: int | None = None
    max_font_size: int = 64
    line_spacing_ratio: float = 1.18
    padding_px: int = 4
    alignment: str = "center"  # "center" | "left" | "right"
    overflow_policy: str = "error"
    verify_sha256: bool = True
    obb_angle_threshold_deg: float = 5.0
    collision_margin_px: int = 1


def _resolve_min_font_size(config_val: int | None) -> int:
    val = load_default_render_min_font_size() if config_val is None else config_val
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"Invalid min_font_size: {val!r} (expected positive integer).")
    return val


def _luminance(rgb: tuple[int, int, int]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _pick_colors(
    region: RegionRecord,
    clean_image: Image.Image | None = None,
) -> tuple[tuple[int, int, int], tuple[int, int, int] | None, int]:
    """
    Pick high-contrast fill/stroke colors for Vietnamese text.
    - Strictly uniform dark backgrounds skip redundant stroke (C2), freeing 4px for thin credits.
    - Textured/mixed dark backgrounds retain crisp contrast stroke (preserving TASK-KANNIMY-002).
    """
    if clean_image is not None:
        img_w, img_h = clean_image.size
        x1, y1, x2, y2 = region.bbox_xyxy
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(img_w, x2), min(img_h, y2)
        if cx2 > cx1 and cy2 > cy1:
            patch = np.asarray(clean_image.crop((cx1, cy1, cx2, cy2)).convert("RGB"), dtype=np.float32)
            lum = 0.299 * patch[..., 0] + 0.587 * patch[..., 1] + 0.114 * patch[..., 2]
            p10 = float(np.percentile(lum, 10))
            p50 = float(np.percentile(lum, 50))
            p90 = float(np.percentile(lum, 90))
            std = float(lum.std())

            # Pure uniform light speech bubble -> crisp dark ink, no halo stroke.
            if p50 >= 175.0 and p10 >= 145.0:
                return (15, 15, 15), None, 0
            # Strictly uniform dark panel/background -> crisp light ink, NO redundant dark stroke (C2).
            if p50 <= 95.0 and p90 <= 125.0 and (p90 - p10) <= 25.0 and std <= 12.0:
                return (248, 248, 248), None, 0
            # Textured/varying dark panel/background -> retain dark contrast stroke (TASK-KANNIMY-002).
            if p50 <= 95.0 and p90 <= 125.0:
                return (248, 248, 248), (15, 15, 15), 2
            # Mixed / artwork / screentone background -> high-contrast stroke matched to dominant tone.
            if std >= 30.0 or (p10 < 145.0 and p90 >= 175.0):
                if p50 >= 140.0:
                    return (15, 15, 15), (255, 255, 255), 2
                return (250, 250, 250), (15, 15, 15), 2
            # Mid-tone uniform background -> pick higher-contrast ink + opposite stroke.
            if p50 >= 128.0:
                return (15, 15, 15), (255, 255, 255), 2
            return (248, 248, 248), (15, 15, 15), 2

    fg = region.fg_color_rgb
    bg = region.bg_color_rgb
    diff = abs(_luminance(fg) - _luminance(bg))
    if diff < 60:
        fg = (20, 20, 20) if _luminance(bg) >= 128 else (245, 245, 245)
        stroke_color = (255, 255, 255) if _luminance(fg) < 128 else (0, 0, 0)
        return fg, stroke_color, 2
    if _luminance(fg) > 200:
        return fg, (0, 0, 0), 2
    return fg, None, 0


def _effective_padding(box_w: int, box_h: int, padding_px: int) -> int:
    if box_h <= 24:
        return 1 if min(box_w, box_h) >= 4 else 0
    return min(padding_px, max(1, min(box_w, box_h) // 10))


def _valid_polygons(region: RegionRecord) -> list[np.ndarray]:
    polys: list[np.ndarray] = []
    for raw in getattr(region, "polygons", None) or []:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] != 2:
            continue
        if not np.all(np.isfinite(arr)):
            continue
        if abs(cv2.contourArea(arr)) < 1.0:
            continue
        polys.append(arr)
    return polys


def _rasterize_polys(polys: list[np.ndarray], img_h: int, img_w: int) -> np.ndarray:
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    for arr in polys:
        pts = np.round(arr).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def _bboxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def _normalize_angle_deg(angle_deg: float) -> float:
    """Normalize an angle in degrees to (-90, 90] matching upright text reading direction."""
    if not math.isfinite(angle_deg):
        return 0.0
    a = float(angle_deg) % 360.0
    if a > 180.0:
        a -= 360.0
    if a > 90.0:
        a -= 180.0
    elif a <= -90.0:
        a += 180.0
    return a


def _compute_obb_from_polygons(polys: list[np.ndarray], angle_deg: float) -> tuple[float, float, int, int, float] | None:
    """
    Compute an oriented bounding box (center_x, center_y, obb_w, obb_h, norm_angle_deg)
    strictly in the region's local coordinate frame defined by `angle_deg` (atan2(dy, dx) in y-down image coords).
    Avoids ambiguous raw cv2.minAreaRect() angle/width-height swaps.
    """
    if not polys:
        return None
    pts = np.vstack(polys).astype(np.float64)
    if pts.shape[0] < 3 or not np.all(np.isfinite(pts)):
        return None
    norm_angle = _normalize_angle_deg(angle_deg)
    theta = math.radians(norm_angle)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    cx0 = float(pts[:, 0].mean())
    cy0 = float(pts[:, 1].mean())
    dx = pts[:, 0] - cx0
    dy = pts[:, 1] - cy0
    u = cos_t * dx + sin_t * dy
    v = -sin_t * dx + cos_t * dy
    u_min, u_max = float(u.min()), float(u.max())
    v_min, v_max = float(v.min()), float(v.max())
    obb_w = int(math.ceil(u_max - u_min))
    obb_h = int(math.ceil(v_max - v_min))
    if obb_w < 4 or obb_h < 4:
        return None
    u_mid = 0.5 * (u_min + u_max)
    v_mid = 0.5 * (v_min + v_max)
    center_x = cx0 + cos_t * u_mid - sin_t * v_mid
    center_y = cy0 + sin_t * u_mid + cos_t * v_mid
    return center_x, center_y, obb_w, obb_h, norm_angle


def _render_text_layer(
    text_nfc: str,
    box_w: int,
    box_h: int,
    layout: FittedLayout,
    font: object,
    *,
    primary_font_id: str = "",
    fonts_by_id: dict[str, Any] | None = None,
    char_font_overrides: dict[str, str] | None = None,
    fg_rgb: tuple[int, int, int],
    stroke_rgb: tuple[int, int, int] | None,
    stroke_w: int,
    eff_pad: int,
    alignment: str,
    overflow_policy: str,
    region_id: str,
) -> tuple[Image.Image, bool]:
    """
    Render wrapped text onto a transparent RGBA layer of size (box_w, box_h).
    Returns (layer, fits_strictly_inside_box).
    """
    layer = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    cur_y = (box_h - layout.total_height) // 2
    planned_lines: list[tuple[str, int, int]] = []
    min_gy0: int | None = None
    max_gy1: int | None = None
    active_pid = primary_font_id or "__primary__"
    active_fonts = fonts_by_id if fonts_by_id is not None else {active_pid: font}

    for line, line_w in zip(layout.lines, layout.line_widths):
        if alignment == "left":
            cur_x = eff_pad + stroke_w
        elif alignment == "right":
            cur_x = box_w - eff_pad - stroke_w - line_w
        else:
            cur_x = (box_w - line_w) // 2
        planned_lines.append((line, cur_x, cur_y))
        if line:
            lbox = bbox_text_runs(
                draw,
                (cur_x, cur_y),
                line,
                active_pid,
                active_fonts,
                char_font_overrides,
                stroke_width=stroke_w,
            )
            if lbox is not None:
                _, gy0, _, gy1 = lbox
                min_gy0 = gy0 if min_gy0 is None else min(min_gy0, gy0)
                max_gy1 = gy1 if max_gy1 is None else max(max_gy1, gy1)
        cur_y += layout.line_height

    dy = 0
    if min_gy0 is not None and max_gy1 is not None and (max_gy1 - min_gy0) <= box_h:
        if min_gy0 < 0 or max_gy1 > box_h:
            dy = (box_h - (min_gy0 + max_gy1)) // 2

    fits_box = True
    fill_rgba = (fg_rgb[0], fg_rgb[1], fg_rgb[2], 255)
    stroke_rgba = (stroke_rgb[0], stroke_rgb[1], stroke_rgb[2], 255) if (stroke_rgb and stroke_w) else None
    for line, cur_x, line_y in planned_lines:
        draw_y = line_y + dy
        if line:
            gbox = bbox_text_runs(
                draw,
                (cur_x, draw_y),
                line,
                active_pid,
                active_fonts,
                char_font_overrides,
                stroke_width=stroke_w,
            )
            if gbox is not None:
                gx0, gy0, gx1, gy1 = gbox
                if gx0 < 0 or gy0 < 0 or gx1 > box_w or gy1 > box_h:
                    fits_box = False
                    if overflow_policy == "error":
                        raise LayoutOverflowError(
                            f"Actual ink bounds ({gx0},{gy0},{gx1},{gy1}) for '{region_id}' "
                            f"overflow local box {box_w}x{box_h}."
                        )
        draw_text_runs(
            draw,
            (cur_x, draw_y),
            line,
            active_pid,
            active_fonts,
            char_font_overrides,
            fill=fill_rgba,
            stroke_width=stroke_w,
            stroke_fill=stroke_rgba,
        )
    return layer, fits_box


def _place_layer_on_canvas(
    img_w: int,
    img_h: int,
    layer: Image.Image,
    center_x: float,
    center_y: float,
    *,
    region_id: str,
    overflow_policy: str,
) -> tuple[Image.Image, int, int, np.ndarray]:
    """
    Compute top-left placement of `layer` centered at (center_x, center_y),
    returning (layer, paste_x, paste_y, ink_alpha_bool_mask_in_layer_coords).
    Validates that every opaque/AA ink pixel stays strictly inside image bounds.
    """
    lw, lh = layer.size
    px = int(round(center_x - lw / 2.0))
    py = int(round(center_y - lh / 2.0))
    alpha = np.asarray(layer.getchannel("A"), dtype=np.uint8)
    ink = alpha > _ALPHA_INK_THRESHOLD
    ys, xs = np.where(ink)
    if xs.size == 0:
        raise LayoutOverflowError(f"Region '{region_id}' rendered zero visible pixels.")
    gx0 = px + int(xs.min())
    gy0 = py + int(ys.min())
    gx1 = px + int(xs.max()) + 1
    gy1 = py + int(ys.max()) + 1
    if gx0 < 0 or gy0 < 0 or gx1 > img_w or gy1 > img_h:
        if overflow_policy == "error":
            raise LayoutOverflowError(
                f"Actual ink bounds ({gx0},{gy0},{gx1},{gy1}) for '{region_id}' "
                f"clip outside image {img_w}x{img_h}."
            )
    return layer, px, py, ink


def _check_alpha_collisions(
    img_w: int,
    img_h: int,
    px: int,
    py: int,
    ink_mask: np.ndarray,
    *,
    excl_mask: np.ndarray | None,
    rendered_ink_canvas: np.ndarray | None,
) -> str | None:
    """Return collision description if any inked pixel overlaps excluded neighbor polygons or prior text."""
    lh, lw = ink_mask.shape
    ix1, iy1 = max(0, px), max(0, py)
    ix2, iy2 = min(img_w, px + lw), min(img_h, py + lh)
    if ix2 <= ix1 or iy2 <= iy1:
        return "outside_image"
    sub_ink = ink_mask[iy1 - py : iy2 - py, ix1 - px : ix2 - px]
    if excl_mask is not None and np.any(sub_ink & excl_mask[iy1:iy2, ix1:ix2]):
        return "neighbor_polygon"
    if rendered_ink_canvas is not None and np.any(sub_ink & rendered_ink_canvas[iy1:iy2, ix1:ix2]):
        return "prior_rendered_text"
    return None


def _build_safe_rect_candidates(
    bbox: tuple[int, int, int, int],
    excl_mask: np.ndarray,
) -> list[tuple[int, int, int, int]]:
    """
    Generate shrinking axis-aligned candidate rectangles avoiding neighbor exclusion mask inside `bbox`.
    Prioritizes full bbox, then >=60% area edge-trimmed candidates, then smaller feasible candidates.
    """
    x1, y1, x2, y2 = bbox
    orig_area = max(1, (x2 - x1) * (y2 - y1))
    sub = excl_mask[y1:y2, x1:x2]
    ys, xs = np.where(sub)
    if xs.size == 0:
        return [bbox]

    cands: list[tuple[int, int, int, int]] = [bbox]
    h_sub, w_sub = sub.shape
    # Single-edge trims from the closest clear side of excluded pixels.
    # For pixels in the left/right/top/bottom half of the box, propose trimming past them.
    left_half_xs = xs[xs < w_sub * 0.5]
    right_half_xs = xs[xs >= w_sub * 0.5]
    top_half_ys = ys[ys < h_sub * 0.5]
    bot_half_ys = ys[ys >= h_sub * 0.5]

    cand_set = {bbox}
    t_x1 = x1 + int(left_half_xs.max()) + 1 if left_half_xs.size else x1
    t_x2 = x1 + int(right_half_xs.min()) if right_half_xs.size else x2
    t_y1 = y1 + int(top_half_ys.max()) + 1 if top_half_ys.size else y1
    t_y2 = y1 + int(bot_half_ys.min()) if bot_half_ys.size else y2

    proposals = [
        (t_x1, y1, x2, y2),
        (x1, y1, t_x2, y2),
        (x1, t_y1, x2, y2),
        (x1, y1, x2, t_y2),
        (t_x1, y1, t_x2, y2),
        (x1, t_y1, x2, t_y2),
        (t_x1, t_y1, x2, y2),
        (x1, t_y1, t_x2, y2),
        (t_x1, y1, x2, t_y2),
        (x1, y1, t_x2, t_y2),
        (t_x1, t_y1, t_x2, t_y2),
    ]
    # Also try progressive quantile trims on the most crowded side when a diagonal obstacle cuts across.
    for p in (0.15, 0.25, 0.35):
        proposals.extend([
            (x1 + int(round(w_sub * p)), y1, x2, y2),
            (x1, y1, x2 - int(round(w_sub * p)), y2),
            (x1, y1 + int(round(h_sub * p)), x2, y2),
            (x1, y1, x2, y2 - int(round(h_sub * p))),
        ])

    for cx1, cy1, cx2, cy2 in proposals:
        if cx2 - cx1 >= 8 and cy2 - cy1 >= 8 and (cx1, cy1, cx2, cy2) not in cand_set:
            cand_set.add((cx1, cy1, cx2, cy2))
            cands.append((cx1, cy1, cx2, cy2))

    # Prefer full bbox first, then candidates with area >= 60% sorted largest-first, then smaller ones largest-first.
    def _rank(r: tuple[int, int, int, int]) -> tuple[int, int, int]:
        area = (r[2] - r[0]) * (r[3] - r[1])
        clean_px = int(excl_mask[r[1] : r[3], r[0] : r[2]].sum())
        tier = 0 if r == bbox else (1 if area >= 0.6 * orig_area else 2)
        return (tier, 0 if clean_px == 0 else 1, -area)

    cands.sort(key=_rank)
    return cands


def _try_render_rect(
    text_nfc: str,
    rect: tuple[int, int, int, int],
    region: RegionRecord,
    selected_font_id: str,
    font_registry: FontRegistry,
    cfg: RenderConfig,
    min_font_size: int,
    fg_rgb: tuple[int, int, int],
    stroke_rgb: tuple[int, int, int] | None,
    stroke_w: int,
    img_w: int,
    img_h: int,
    *,
    char_font_overrides: dict[str, str] | None = None,
    excl_mask: np.ndarray | None,
    rendered_ink_canvas: np.ndarray | None,
) -> tuple[tuple[Image.Image, int, int, np.ndarray], FittedLayout]:
    rx1, ry1, rx2, ry2 = rect
    bw, bh = rx2 - rx1, ry2 - ry1
    eff_pad = _effective_padding(bw, bh, cfg.padding_px)
    layout, font = fit_text_to_box(
        text_nfc,
        bw,
        bh,
        font_registry,
        font_id=selected_font_id,
        weight=cfg.weight,
        preferred_size=region.font_size_hint or max(min_font_size, min(cfg.max_font_size, bh // 2)),
        min_font_size=min_font_size,
        max_font_size=cfg.max_font_size,
        line_spacing_ratio=cfg.line_spacing_ratio,
        padding_px=eff_pad,
        stroke_width=stroke_w,
        overflow_policy=cfg.overflow_policy,
        char_font_overrides=char_font_overrides,
        verify_sha256=cfg.verify_sha256,
    )
    fonts_by_id = load_fonts_for_overrides(
        font_registry,
        layout.font_size,
        selected_font_id,
        char_font_overrides,
        weight=cfg.weight,
        verify_sha256=cfg.verify_sha256,
        primary_font=font,
    )
    layer, _ = _render_text_layer(
        text_nfc,
        bw,
        bh,
        layout,
        font,
        primary_font_id=selected_font_id,
        fonts_by_id=fonts_by_id,
        char_font_overrides=char_font_overrides,
        fg_rgb=fg_rgb,
        stroke_rgb=stroke_rgb,
        stroke_w=stroke_w,
        eff_pad=eff_pad,
        alignment=cfg.alignment,
        overflow_policy=cfg.overflow_policy,
        region_id=region.region_id,
    )
    layer, px, py, ink = _place_layer_on_canvas(
        img_w,
        img_h,
        layer,
        (rx1 + rx2) / 2.0,
        (ry1 + ry2) / 2.0,
        region_id=region.region_id,
        overflow_policy=cfg.overflow_policy,
    )
    if excl_mask is not None or rendered_ink_canvas is not None:
        col = _check_alpha_collisions(img_w, img_h, px, py, ink, excl_mask=excl_mask, rendered_ink_canvas=rendered_ink_canvas)
        if col is not None and cfg.overflow_policy == "error":
            raise LayoutOverflowError(
                f"Actual ink collision ({col}) for '{region.region_id}' inside rect {rect}."
            )
    return (layer, px, py, ink), layout


def _is_uniform_bright_white(arr: np.ndarray, rect: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = rect
    patch = arr[y1:y2, x1:x2]
    if patch.size == 0:
        return False
    lum = 0.299 * patch[..., 0] + 0.587 * patch[..., 1] + 0.114 * patch[..., 2]
    return float(np.percentile(lum, 50)) >= 235.0 and float(np.percentile(lum, 10)) >= 220.0 and float(lum.std()) <= 10.0


def _strip_is_safe_white(
    src_arr: np.ndarray,
    clean_arr: np.ndarray,
    rect: tuple[int, int, int, int],
    orig: tuple[int, int, int, int],
    excl_dilated: np.ndarray,
    *,
    allow_source_fringe: bool = False,
) -> bool:
    x1, y1, x2, y2 = rect
    ox1, oy1, ox2, oy2 = orig
    if np.any(excl_dilated[y1:y2, x1:x2]):
        return False
    # Check ONLY the newly added margin outside `orig` on BOTH source and clean arrays
    mask_new = np.ones((y2 - y1, x2 - x1), dtype=bool)
    mask_new[oy1 - y1 : oy2 - y1, ox1 - x1 : ox2 - x1] = False
    if not np.any(mask_new):
        return False
    for index, arr in enumerate((src_arr, clean_arr)):
        orig_patch = arr[oy1:oy2, ox1:ox2]
        orig_lum = 0.299 * orig_patch[..., 0] + 0.587 * orig_patch[..., 1] + 0.114 * orig_patch[..., 2]
        ref_med = float(np.percentile(orig_lum, 50))
        patch = arr[y1:y2, x1:x2]
        lum = 0.299 * patch[..., 0] + 0.587 * patch[..., 1] + 0.114 * patch[..., 2]
        new_lum = lum[mask_new]
        if index == 0 and allow_source_fringe:
            fringe = new_lum < max(235.0, float(new_lum.max()) - 15.0)
            if fringe.any():
                # Allow sparse gray antialiasing up to two pixels beyond the OCR box
                # in the source only. The clean image still has to pass the strict check.
                yy, xx = np.nonzero(mask_new)
                near_box = (
                    (xx + x1 >= ox1 - 2) & (xx + x1 < ox2 + 2)
                    & (yy + y1 >= oy1 - 2) & (yy + y1 < oy2 + 2)
                )
                if (
                    new_lum.min() < 220
                    or fringe.mean() > 0.01
                    or not np.all(near_box[fringe])
                    or np.any(np.ptp(patch[mask_new][fringe], axis=1) > 12)
                ):
                    return False
                new_lum = new_lum[~fringe]
        if (
            float(new_lum.min()) < 235.0
            or float(abs(float(np.percentile(new_lum, 50)) - ref_med)) > 6.0
            or float(new_lum.std()) > 5.0
            or float(new_lum.max() - new_lum.min()) > 15.0
        ):
            return False
    return True


def _build_safe_whitespace_expansion_candidates(
    orig: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    src_arr: np.ndarray,
    clean_arr: np.ndarray,
    other_polys_mask: np.ndarray,
    *,
    step_px: int = 4,
    max_expand_per_side: int = 24,
    max_area_ratio: float = 3.0,
    neighbor_clearance_px: int = 2,
    for_font_size_recovery: bool = False,
) -> list[tuple[int, int, int, int]]:
    """
    TR-07 A2: Conservatively expand a horizontal box into verified flat white space on BOTH source
    and clean images (step 4px, <=24px/side, <=3x area, >=2px clearance from any other/protected polygon).
    """
    if not _is_uniform_bright_white(clean_arr, orig):
        return []
    ox1, oy1, ox2, oy2 = orig
    orig_area = max(1, (ox2 - ox1) * (oy2 - oy1))
    k = np.ones((2 * neighbor_clearance_px + 1, 2 * neighbor_clearance_px + 1), dtype=np.uint8)
    excl_dilated = cv2.dilate(other_polys_mask.astype(np.uint8), k).astype(bool) if np.any(other_polys_mask) else np.zeros((img_h, img_w), dtype=bool)
    # Exclude the interior of `orig` from neighbor check? Never exclude protected polygons!
    # So caller passes only non-self polygons in `other_polys_mask`.

    cands: list[tuple[int, int, int, int]] = []
    seen = {orig}
    for pad in range(step_px, max_expand_per_side + 1, step_px):
        # Prefer gentle vertical + symmetric expansion, then wider horizontal expansion
        proposals = [
            (max(0, ox1 - pad // 2), max(0, oy1 - pad), min(img_w, ox2 + pad // 2), min(img_h, oy2 + pad)),
            (max(0, ox1 - pad), max(0, oy1 - pad // 2), min(img_w, ox2 + pad), min(img_h, oy2 + pad // 2)),
            (max(0, ox1 - pad), max(0, oy1 - pad), min(img_w, ox2 + pad), min(img_h, oy2 + pad)),
        ]
        # Also allow one-sided extensions when one wall/border is close
        proposals.extend([
            (ox1, max(0, oy1 - pad), ox2, min(img_h, oy2 + pad)),
            (max(0, ox1 - pad), oy1, min(img_w, ox2 + pad), oy2),
        ])
        for rect in proposals:
            if rect in seen:
                continue
            seen.add(rect)
            rx1, ry1, rx2, ry2 = rect
            if for_font_size_recovery and (rx1 + rx2 != ox1 + ox2 or ry1 + ry2 != oy1 + oy2):
                continue
            area = (rx2 - rx1) * (ry2 - ry1)
            if area <= orig_area or area > orig_area * max_area_ratio:
                continue
            if _strip_is_safe_white(
                src_arr, clean_arr, rect, orig, excl_dilated, allow_source_fringe=for_font_size_recovery
            ):
                cands.append(rect)
    cands.sort(key=lambda r: ((r[2] - r[0]) * (r[3] - r[1]), r))
    return cands


def _expansion_exclusion_mask(
    region_id: str,
    regions: list[RegionRecord],
    polys_by_id: dict[str, list[np.ndarray]],
    img_h: int,
    img_w: int,
    restoration_mask: np.ndarray | None,
    rendered_ink: np.ndarray | None,
    *,
    protect_other_boxes: bool = False,
) -> np.ndarray:
    other_polys: list[np.ndarray] = []
    for other in regions:
        if other.region_id == region_id:
            continue
        polygons = polys_by_id.get(other.region_id, [])
        other_polys.extend(polygons)
        if protect_other_boxes or not polygons:
            x1, y1, x2, y2 = other.bbox_xyxy
            if x2 > x1 and y2 > y1:
                other_polys.append(np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32))
    mask = _rasterize_polys(other_polys, img_h, img_w)
    if restoration_mask is not None:
        mask |= restoration_mask
    if rendered_ink is not None:
        mask |= rendered_ink
    return mask


def _try_render_compact_rect(
    text_nfc: str,
    rect: tuple[int, int, int, int],
    region: RegionRecord,
    selected_font_id: str,
    font_registry: FontRegistry,
    cfg: RenderConfig,
    min_font_size: int,
    fg_rgb: tuple[int, int, int],
    stroke_rgb: tuple[int, int, int] | None,
    stroke_w: int,
    img_w: int,
    img_h: int,
    *,
    char_font_overrides: dict[str, str] | None = None,
    excl_mask: np.ndarray | None,
    rendered_ink_canvas: np.ndarray | None,
) -> tuple[Image.Image, int, int, np.ndarray] | None:
    rx1, ry1, rx2, ry2 = rect
    bw, bh = rx2 - rx1, ry2 - ry1
    eff_pad = _effective_padding(bw, bh, cfg.padding_px)
    compact = render_compact_ink_aware_layer(
        text_nfc,
        bw,
        bh,
        font_registry,
        font_id=selected_font_id,
        weight=cfg.weight,
        preferred_size=region.font_size_hint or max(min_font_size, min(cfg.max_font_size, bh // 2)),
        min_font_size=min_font_size,
        max_font_size=cfg.max_font_size,
        line_spacing_ratio=cfg.line_spacing_ratio,
        padding_px=eff_pad,
        stroke_width=stroke_w,
        fg_rgb=fg_rgb,
        stroke_rgb=stroke_rgb,
        alignment=cfg.alignment,
        char_font_overrides=char_font_overrides,
        verify_sha256=cfg.verify_sha256,
    )
    if compact is None:
        return None
    layer, _, _, _ = compact
    layer, px, py, ink = _place_layer_on_canvas(
        img_w,
        img_h,
        layer,
        (rx1 + rx2) / 2.0,
        (ry1 + ry2) / 2.0,
        region_id=region.region_id,
        overflow_policy=cfg.overflow_policy,
    )
    if excl_mask is not None or rendered_ink_canvas is not None:
        col = _check_alpha_collisions(img_w, img_h, px, py, ink, excl_mask=excl_mask, rendered_ink_canvas=rendered_ink_canvas)
        if col is not None:
            return None
    return layer, px, py, ink


def _composite_rgba(canvas: Image.Image, layer: Image.Image, px: int, py: int) -> None:
    """Composite RGBA `layer` onto RGB `canvas` at (px, py) clipping strictly outside image frame."""
    cw, ch = canvas.size
    lw, lh = layer.size
    ix1, iy1 = max(0, px), max(0, py)
    ix2, iy2 = min(cw, px + lw), min(ch, py + lh)
    if ix2 <= ix1 or iy2 <= iy1:
        return
    crop_layer = layer.crop((ix1 - px, iy1 - py, ix2 - px, iy2 - py))
    base_patch = canvas.crop((ix1, iy1, ix2, iy2)).convert("RGBA")
    merged = Image.alpha_composite(base_patch, crop_layer).convert("RGB")
    canvas.paste(merged, (ix1, iy1))


def _join_english_pronouns(
    clean_image: Image.Image,
    source_image: Image.Image,
    regions: list[RegionRecord],
    translations: dict[str, str],
    items: dict[str, TranslationResponseItem],
    preserved_overrides: dict[str, RenderOverrideEntry],
    angle_threshold: float,
) -> tuple[list[RegionRecord], dict[str, str], dict[str, str]]:
    """Join split English subjects for layout only, after validating both boxes."""
    ordered = sorted(regions, key=lambda region: region.reading_order)
    width, height = clean_image.size
    joined: dict[str, RegionRecord] = {}
    absorbed: dict[str, str] = {}
    combined = translations.copy()
    for index, prefix in enumerate(ordered):
        prefix_id = prefix.region_id
        prefix_item = items.get(prefix_id)
        pronoun = translations.get(prefix_id, "").strip()
        if (
            prefix.source_text.strip() not in {"I", "⌶"}
            or pronoun.casefold() != "tôi"
            or prefix_item is None
            or not prefix_item.speaker
            or prefix_item.continues_from
            or prefix_id in preserved_overrides
        ):
            continue

        linked = [
            region for region in ordered
            if (item := items.get(region.region_id)) is not None and item.continues_from == prefix_id
        ]
        if len(linked) > 1 or (not linked and index + 1 == len(ordered)):
            continue
        body = linked[0] if linked else ordered[index + 1]
        body_id = body.region_id
        body_item = items.get(body_id)
        text = translations.get(body_id, "").strip()
        if (
            body.page_id != prefix.page_id
            or body_id in preserved_overrides
            or body_id in joined
            or body_item is None
            or body_item.speaker != prefix_item.speaker
            or body_item.continues_from not in (None, prefix_id)
            or not text
            or not text[0].islower()
            or text.split(maxsplit=1)[0].rstrip(".,!?…:;").casefold() == "tôi"
            or body.direction != "h"
            or abs(_normalize_angle_deg(prefix.angle)) >= angle_threshold
            or abs(_normalize_angle_deg(body.angle)) >= angle_threshold
        ):
            continue

        x1, y1, x2, y2 = prefix.bbox_xyxy
        bx1, by1, bx2, by2 = body.bbox_xyxy
        if not (0 <= bx1 <= x1 < x2 <= bx2 <= width and 0 <= y1 < y2 < by1 < by2 <= height):
            continue
        if 2 * (by1 - y2) > y2 - y1 or 3 * (x2 - x1) > bx2 - bx1:
            continue
        if abs((bx1 + bx2) - (x1 + x2)) > x2 - x1:
            continue
        rect = (bx1, y1, bx2, by2)
        if any(
            _bboxes_overlap(rect, other.bbox_xyxy)
            for other in regions
            if other.region_id not in (prefix_id, body_id)
        ) or any(_bboxes_overlap(rect, other.bbox_xyxy) for other in joined.values()):
            continue

        # A dark line between the OCR boxes can be the rim separating two balloons.
        gap = (bx1, y2, bx2, by1)
        if any(image.crop(gap).convert("L").getextrema()[0] < 245 for image in (source_image, clean_image)):
            continue
        if np.mean(np.asarray(clean_image.crop(rect).convert("L")) >= 235) < 0.99:
            continue

        joined[body_id] = body.model_copy(update={"bbox_xyxy": rect, "polygons": prefix.polygons + body.polygons})
        absorbed[prefix_id] = body_id
        combined[body_id] = f"{pronoun} {text}"

    return [joined.get(r.region_id, r) for r in regions if r.region_id not in absorbed], combined, absorbed


def render_page_regions(
    clean_image: Image.Image,
    regions: list[RegionRecord],
    translations_by_id: dict[str, str],
    font_registry: FontRegistry,
    *,
    config: RenderConfig | None = None,
    source_image: Image.Image | None = None,
    preserved_overrides: dict[str, RenderOverrideEntry] | None = None,
    source_page_sha256: str = "",
    render_meta_out: dict[str, Any] | None = None,
    english_translation_items: dict[str, TranslationResponseItem] | None = None,
    _fixed_boxes: frozenset[str] = frozenset(),
) -> tuple[Image.Image, int]:
    """
    Render Vietnamese translations onto a clean comic page using strict region_id lookup.
    - Strategy A (tilted, |angle| >= obb_angle_threshold_deg with valid polygon): OBB + RGBA rotation.
    - Strategy B (overlapping bboxes): polygon-aware safe rectangle avoiding neighbor exclusion masks.
    - Strategy C (narrow vertical direction='v', w<36, h>=2*w, |angle|<threshold): 90-degree CW Vietnamese rotation.
    - TR-07 A1: Compact ink-aware fallback (keeping min_font_size unchanged, actual RGBA alpha>0 checks).
    - TR-07 A2: Conservative safe white-space expansion (when verified source_image is provided).
    - TR-07 C3: Explicit opt-in source preservation (keeps preserved regions in protected exclusion masks).
    - Verifies actual post-rotation alpha-pixel bounds and collisions; raises LayoutOverflowError on unsolvable layouts.
    """
    cfg = config or RenderConfig()
    if (
        english_translation_items
        and cfg.overflow_policy == "error"
        and source_image is not None
        and source_image.size == clean_image.size
    ):
        joined_regions, joined_translations, pairs = _join_english_pronouns(
            clean_image, source_image, regions, translations_by_id,
            english_translation_items, preserved_overrides or {}, cfg.obb_angle_threshold_deg,
        )
        if pairs:
            try:
                image, count = render_page_regions(
                    clean_image, joined_regions, joined_translations, font_registry,
                    config=cfg, source_image=source_image, preserved_overrides=preserved_overrides,
                    source_page_sha256=source_page_sha256, render_meta_out=render_meta_out,
                    _fixed_boxes=frozenset(pairs.values()),
                )
            except LayoutOverflowError:
                # Retry with the original layout when a joined sentence cannot fit.
                pass
            else:
                if render_meta_out is not None:
                    render_meta_out["rendered_region_count"] += len(pairs)
                    render_meta_out.setdefault("joined_pronoun_regions", []).extend(
                        {"prefix_region_id": prefix_id, "body_region_id": body_id}
                        for prefix_id, body_id in pairs.items()
                    )
                return image, count + len(pairs)

    min_font_size = _resolve_min_font_size(cfg.min_font_size)
    canvas = clean_image.convert("RGB").copy()
    clean_arr = np.asarray(canvas, dtype=np.uint8).copy()
    src_arr = np.asarray(source_image.convert("RGB"), dtype=np.uint8) if source_image is not None else None
    img_w, img_h = canvas.size

    preserved_ids: set[str] = set()
    preserved_audit: list[dict[str, Any]] = []
    restoration_union_mask: np.ndarray | None = None
    if preserved_overrides:
        page_preserve_keys = {r.region_id for r in regions if r.region_id in preserved_overrides}
        if page_preserve_keys:
            if source_image is None:
                raise ValueError("source_image is required when applying preserve_source overrides.")
            preserved_ids, preserved_audit, restoration_union_mask = apply_source_preservations(
                canvas,
                source_image,
                regions,
                preserved_overrides,
                source_page_sha256=source_page_sha256,
            )

    # Separate rendered vs protected/skipped regions, while protecting ALL skipped/empty/page-number/preserved polygons (A01).
    active_regions: list[RegionRecord] = []
    protected_regions: list[RegionRecord] = []
    for r in regions:
        if (
            r.region_id in preserved_ids
            or r.ocr_empty
            or not r.source_text.strip()
            or not getattr(r, "translation_required", True)
            or r.inpaint_method == "skipped_page_number"
        ):
            protected_regions.append(r)
        else:
            active_regions.append(r)

    # Precompute polygon masks (fallback to bbox rect for protected regions lacking polygons).
    protected_ids = {r.region_id for r in protected_regions}
    polys_by_id: dict[str, list[np.ndarray]] = {}
    for r in active_regions:
        polys_by_id[r.region_id] = _valid_polygons(r)
    for r in protected_regions:
        vp = _valid_polygons(r)
        if not vp:
            bx1, by1, bx2, by2 = r.bbox_xyxy
            if bx2 > bx1 and by2 > by1:
                vp = [np.array([[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]], dtype=np.float32)]
        polys_by_id[r.region_id] = vp

    has_overlap: dict[str, bool] = {r.region_id: False for r in active_regions}
    neighbors_by_id: dict[str, list[str]] = {r.region_id: [] for r in active_regions}
    for i in range(len(active_regions)):
        ra = active_regions[i]
        for j in range(i + 1, len(active_regions)):
            rb = active_regions[j]
            if _bboxes_overlap(ra.bbox_xyxy, rb.bbox_xyxy):
                has_overlap[ra.region_id] = True
                has_overlap[rb.region_id] = True
                neighbors_by_id[ra.region_id].append(rb.region_id)
                neighbors_by_id[rb.region_id].append(ra.region_id)
        for rp in protected_regions:
            if _bboxes_overlap(ra.bbox_xyxy, rp.bbox_xyxy):
                has_overlap[ra.region_id] = True
                neighbors_by_id[ra.region_id].append(rp.region_id)

    any_geometry_mode = any(has_overlap.values())
    rendered_ink_canvas: np.ndarray | None = (
        np.zeros((img_h, img_w), dtype=bool)
        if (any_geometry_mode or preserved_ids or src_arr is not None)
        else None
    )
    rendered = 0
    compact_fallback_regions: list[str] = []
    expanded_regions: list[dict[str, Any]] = []
    borrowed_chars_used: set[str] = set()
    margin_k = np.ones((2 * cfg.collision_margin_px + 1, 2 * cfg.collision_margin_px + 1), dtype=np.uint8) if cfg.collision_margin_px > 0 else None

    for region in active_regions:
        if region.region_id not in translations_by_id:
            raise KeyError(f"Missing translation for region_id '{region.region_id}'.")

        text_nfc = unicodedata.normalize("NFC", translations_by_id[region.region_id]).strip()
        if not text_nfc:
            raise ValueError(f"Empty/whitespace translation for region_id '{region.region_id}'.")

        x1, y1, x2, y2 = region.bbox_xyxy
        if x1 < 0 or y1 < 0 or x2 > img_w or y2 > img_h or x2 <= x1 or y2 <= y1:
            raise LayoutOverflowError(
                f"Region '{region.region_id}' bbox {region.bbox_xyxy} is outside image bounds {img_w}x{img_h}."
            )

        selected_font_id, char_font_overrides, region_borrowed = font_registry.resolve_text_font_plan(
            text_nfc, font_id=cfg.font_id, weight=cfg.weight, verify_sha256=cfg.verify_sha256
        )
        if region_borrowed:
            borrowed_chars_used.update(region_borrowed)
        fg_rgb, stroke_rgb, stroke_w = _pick_colors(region, clean_image=canvas)
        box_w, box_h = x2 - x1, y2 - y1
        self_polys = polys_by_id[region.region_id]
        norm_angle = _normalize_angle_deg(region.angle)

        # Build neighbor exclusion mask: active neighbors may subtract self_mask,
        # while protected polygons AND exact applied restoration_union_mask MUST remain excluded
        # even when nested inside self_mask (FIX004-R2-A01, TR07-R1-A03).
        excl_mask: np.ndarray | None = None
        if has_overlap[region.region_id] or (restoration_union_mask is not None and np.any(restoration_union_mask)):
            combined = np.zeros((img_h, img_w), dtype=bool)
            has_any_excl = False
            if has_overlap[region.region_id]:
                active_other_polys = [
                    p
                    for nid in neighbors_by_id[region.region_id]
                    if nid not in protected_ids
                    for p in polys_by_id.get(nid, [])
                ]
                protected_other_polys = [
                    p
                    for nid in neighbors_by_id[region.region_id]
                    if nid in protected_ids
                    for p in polys_by_id.get(nid, [])
                ]
                if active_other_polys:
                    raw_active = _rasterize_polys(active_other_polys, img_h, img_w)
                    if margin_k is not None:
                        raw_active = cv2.dilate(raw_active.astype(np.uint8), margin_k).astype(bool)
                    if self_polys:
                        self_mask = _rasterize_polys(self_polys, img_h, img_w)
                        raw_active = raw_active & (~self_mask)
                    combined |= raw_active
                    has_any_excl = True
                if protected_other_polys:
                    raw_prot = _rasterize_polys(protected_other_polys, img_h, img_w)
                    if margin_k is not None:
                        raw_prot = cv2.dilate(raw_prot.astype(np.uint8), margin_k).astype(bool)
                    combined |= raw_prot
                    has_any_excl = True
            if restoration_union_mask is not None and np.any(restoration_union_mask):
                combined |= restoration_union_mask
                has_any_excl = True
            if has_any_excl:
                excl_mask = combined
            if rendered_ink_canvas is None:
                rendered_ink_canvas = np.zeros((img_h, img_w), dtype=bool)

        before_crop = np.asarray(canvas.crop((x1, y1, x2, y2)), dtype=np.uint8).copy()
        use_obb = abs(norm_angle) >= cfg.obb_angle_threshold_deg and bool(self_polys)
        use_vertical_rot = (
            not use_obb
            and region.direction == "v"
            and box_w < 36
            and box_h >= 2 * box_w
            and len(text_nfc) > 1
        )

        if use_obb:
            obb = _compute_obb_from_polygons(self_polys, norm_angle)
            if obb is None:
                raise LayoutOverflowError(f"Degenerate polygon/OBB for tilted region '{region.region_id}'.")
            cx, cy, obb_w, obb_h, obb_angle = obb
            eff_pad = _effective_padding(obb_w, obb_h, cfg.padding_px)
            layout, font = fit_text_to_box(
                text_nfc,
                obb_w,
                obb_h,
                font_registry,
                font_id=selected_font_id,
                weight=cfg.weight,
                preferred_size=region.font_size_hint or max(min_font_size, min(cfg.max_font_size, obb_h // 2)),
                min_font_size=min_font_size,
                max_font_size=cfg.max_font_size,
                line_spacing_ratio=cfg.line_spacing_ratio,
                padding_px=eff_pad,
                stroke_width=stroke_w,
                overflow_policy=cfg.overflow_policy,
                char_font_overrides=char_font_overrides,
                verify_sha256=cfg.verify_sha256,
            )
            fonts_by_id = load_fonts_for_overrides(
                font_registry,
                layout.font_size,
                selected_font_id,
                char_font_overrides,
                weight=cfg.weight,
                verify_sha256=cfg.verify_sha256,
                primary_font=font,
            )
            local_layer, _ = _render_text_layer(
                text_nfc,
                obb_w,
                obb_h,
                layout,
                font,
                primary_font_id=selected_font_id,
                fonts_by_id=fonts_by_id,
                char_font_overrides=char_font_overrides,
                fg_rgb=fg_rgb,
                stroke_rgb=stroke_rgb,
                stroke_w=stroke_w,
                eff_pad=eff_pad,
                alignment=cfg.alignment,
                overflow_policy=cfg.overflow_policy,
                region_id=region.region_id,
            )
            rot_layer = local_layer.rotate(-obb_angle, expand=True, resample=Image.BICUBIC)
            rot_layer, px, py, ink_mask = _place_layer_on_canvas(
                img_w,
                img_h,
                rot_layer,
                cx,
                cy,
                region_id=region.region_id,
                overflow_policy=cfg.overflow_policy,
            )
            if excl_mask is not None or rendered_ink_canvas is not None:
                col = _check_alpha_collisions(
                    img_w, img_h, px, py, ink_mask, excl_mask=excl_mask, rendered_ink_canvas=rendered_ink_canvas
                )
                if col is not None and cfg.overflow_policy == "error":
                    # Fallback once to polygon-aware safe_rect before failing if neighbor polygon caused collision.
                    last_err: LayoutOverflowError = LayoutOverflowError(
                        f"Actual ink collision ({col}) for tilted region '{region.region_id}'."
                    )
                    placed = False
                    if excl_mask is not None:
                        for cand_rect in _build_safe_rect_candidates((x1, y1, x2, y2), excl_mask):
                            try:
                                (rot_layer, px, py, ink_mask), _ = _try_render_rect(
                                    text_nfc, cand_rect, region, selected_font_id, font_registry, cfg, min_font_size,
                                    fg_rgb, stroke_rgb, stroke_w, img_w, img_h,
                                    char_font_overrides=char_font_overrides,
                                    excl_mask=excl_mask, rendered_ink_canvas=rendered_ink_canvas,
                                )
                                placed = True
                                break
                            except LayoutOverflowError as exc:
                                last_err = exc
                    if not placed:
                        raise last_err
            layer_to_paste = rot_layer

        elif use_vertical_rot:
            # Swap (box_h, box_w) and rotate 90° CW so Vietnamese reads naturally top-to-bottom.
            swap_w, swap_h = box_h, box_w
            eff_pad = _effective_padding(swap_w, swap_h, cfg.padding_px)
            layout, font = fit_text_to_box(
                text_nfc,
                swap_w,
                swap_h,
                font_registry,
                font_id=selected_font_id,
                weight=cfg.weight,
                preferred_size=region.font_size_hint or max(min_font_size, min(cfg.max_font_size, swap_h // 2)),
                min_font_size=min_font_size,
                max_font_size=cfg.max_font_size,
                line_spacing_ratio=cfg.line_spacing_ratio,
                padding_px=eff_pad,
                stroke_width=stroke_w,
                overflow_policy=cfg.overflow_policy,
                char_font_overrides=char_font_overrides,
                verify_sha256=cfg.verify_sha256,
            )
            fonts_by_id = load_fonts_for_overrides(
                font_registry,
                layout.font_size,
                selected_font_id,
                char_font_overrides,
                weight=cfg.weight,
                verify_sha256=cfg.verify_sha256,
                primary_font=font,
            )
            local_layer, _ = _render_text_layer(
                text_nfc,
                swap_w,
                swap_h,
                layout,
                font,
                primary_font_id=selected_font_id,
                fonts_by_id=fonts_by_id,
                char_font_overrides=char_font_overrides,
                fg_rgb=fg_rgb,
                stroke_rgb=stroke_rgb,
                stroke_w=stroke_w,
                eff_pad=eff_pad,
                alignment=cfg.alignment,
                overflow_policy=cfg.overflow_policy,
                region_id=region.region_id,
            )
            rot_layer = local_layer.rotate(-90, expand=True)
            layer_to_paste, px, py, ink_mask = _place_layer_on_canvas(
                img_w,
                img_h,
                rot_layer,
                (x1 + x2) / 2.0,
                (y1 + y2) / 2.0,
                region_id=region.region_id,
                overflow_policy=cfg.overflow_policy,
            )
            if excl_mask is not None or rendered_ink_canvas is not None:
                col = _check_alpha_collisions(
                    img_w, img_h, px, py, ink_mask, excl_mask=excl_mask, rendered_ink_canvas=rendered_ink_canvas
                )
                if col is not None and cfg.overflow_policy == "error":
                    raise LayoutOverflowError(
                        f"Actual ink collision ({col}) for vertical region '{region.region_id}'."
                    )

        elif has_overlap[region.region_id] and excl_mask is not None:
            candidates = _build_safe_rect_candidates((x1, y1, x2, y2), excl_mask)
            last_exc: LayoutOverflowError | None = None
            placed_res = None
            used_compact = False
            for cand_rect in candidates:
                try:
                    placed_res, _ = _try_render_rect(
                        text_nfc, cand_rect, region, selected_font_id, font_registry, cfg, min_font_size,
                        fg_rgb, stroke_rgb, stroke_w, img_w, img_h,
                        char_font_overrides=char_font_overrides,
                        excl_mask=excl_mask, rendered_ink_canvas=rendered_ink_canvas,
                    )
                    break
                except LayoutOverflowError as exc:
                    last_exc = exc
            if placed_res is None:
                for cand_rect in candidates:
                    cres = _try_render_compact_rect(
                        text_nfc, cand_rect, region, selected_font_id, font_registry, cfg, min_font_size,
                        fg_rgb, stroke_rgb, stroke_w, img_w, img_h,
                        char_font_overrides=char_font_overrides,
                        excl_mask=excl_mask, rendered_ink_canvas=rendered_ink_canvas,
                    )
                    if cres is not None:
                        placed_res = cres
                        used_compact = True
                        break
            if placed_res is None:
                raise last_exc or LayoutOverflowError(
                    f"No collision-free safe rectangle fits region '{region.region_id}'."
                )
            if used_compact:
                compact_fallback_regions.append(region.region_id)
            layer_to_paste, px, py, ink_mask = placed_res

        else:
            orig_rect = (x1, y1, x2, y2)
            try:
                (layer_to_paste, px, py, ink_mask), layout = _try_render_rect(
                    text_nfc, orig_rect, region, selected_font_id, font_registry, cfg, min_font_size,
                    fg_rgb, stroke_rgb, stroke_w, img_w, img_h,
                    char_font_overrides=char_font_overrides,
                    excl_mask=excl_mask, rendered_ink_canvas=rendered_ink_canvas,
                )
            except LayoutOverflowError as std_exc:
                # TR-07 A1: Compact ink-aware fit inside original box (keeping min_font_size unchanged).
                cres = _try_render_compact_rect(
                    text_nfc, (x1, y1, x2, y2), region, selected_font_id, font_registry, cfg, min_font_size,
                    fg_rgb, stroke_rgb, stroke_w, img_w, img_h,
                    char_font_overrides=char_font_overrides,
                    excl_mask=excl_mask, rendered_ink_canvas=rendered_ink_canvas,
                )
                if cres is not None:
                    layer_to_paste, px, py, ink_mask = cres
                    compact_fallback_regions.append(region.region_id)
                elif src_arr is not None and region.direction != "v" and region.region_id not in _fixed_boxes:
                    # TR-07 A2: Safe white-space expansion verified on BOTH source and clean images.
                    other_mask = _expansion_exclusion_mask(
                        region.region_id, regions, polys_by_id, img_h, img_w,
                        restoration_union_mask, rendered_ink_canvas,
                    )
                    exp_cands = _build_safe_whitespace_expansion_candidates(
                        orig_rect, img_w, img_h, src_arr, clean_arr, other_mask
                    )
                    placed_exp = None
                    used_rect = None
                    used_compact_exp = False
                    for er in exp_cands:
                        try:
                            placed_exp, _ = _try_render_rect(
                                text_nfc, er, region, selected_font_id, font_registry, cfg, min_font_size,
                                fg_rgb, stroke_rgb, stroke_w, img_w, img_h,
                                char_font_overrides=char_font_overrides,
                                excl_mask=excl_mask, rendered_ink_canvas=rendered_ink_canvas,
                            )
                            used_rect = er
                            break
                        except LayoutOverflowError:
                            ecres = _try_render_compact_rect(
                                text_nfc, er, region, selected_font_id, font_registry, cfg, min_font_size,
                                fg_rgb, stroke_rgb, stroke_w, img_w, img_h,
                                char_font_overrides=char_font_overrides,
                                excl_mask=excl_mask, rendered_ink_canvas=rendered_ink_canvas,
                            )
                            if ecres is not None:
                                placed_exp = ecres
                                used_rect = er
                                used_compact_exp = True
                                break
                    if placed_exp is None or used_rect is None:
                        raise std_exc
                    layer_to_paste, px, py, ink_mask = placed_exp
                    expanded_regions.append({
                        "region_id": region.region_id,
                        "orig_bbox_xyxy": [x1, y1, x2, y2],
                        "expanded_rect_xyxy": list(used_rect),
                        "used_compact": used_compact_exp,
                    })
                    if used_compact_exp:
                        compact_fallback_regions.append(region.region_id)
                else:
                    raise std_exc
            else:
                preferred_size = min(cfg.max_font_size, region.font_size_hint or 0)
                min_recovery_size = math.ceil(0.8 * preferred_size)
                if (
                    src_arr is not None
                    and src_arr.shape == clean_arr.shape
                    and region.direction == "h"
                    and len(self_polys) == 1
                    and not has_overlap[region.region_id]
                    and region.region_id not in _fixed_boxes
                    and cfg.alignment == "center"
                    and cfg.overflow_policy == "error"
                    and len(layout.lines) == 1
                    and layout.font_size < min_recovery_size
                ):
                    other_mask = _expansion_exclusion_mask(
                        region.region_id, regions, polys_by_id, img_h, img_w,
                        restoration_union_mask, rendered_ink_canvas, protect_other_boxes=True,
                    )
                    exp_cands = _build_safe_whitespace_expansion_candidates(
                        orig_rect, img_w, img_h, src_arr, clean_arr, other_mask, for_font_size_recovery=True
                    )
                    font_sizes = range(preferred_size, min_recovery_size - 1, -1)
                    for font_size, rect in product(font_sizes, exp_cands):
                        try:
                            placed_larger, larger_layout = _try_render_rect(
                                text_nfc, rect, region, selected_font_id, font_registry,
                                replace(cfg, max_font_size=font_size), font_size,
                                fg_rgb, stroke_rgb, stroke_w, img_w, img_h,
                                char_font_overrides=char_font_overrides,
                                excl_mask=excl_mask, rendered_ink_canvas=rendered_ink_canvas,
                            )
                        except LayoutOverflowError:
                            continue
                        if len(larger_layout.lines) != 1:
                            continue
                        layer_to_paste, px, py, ink_mask = placed_larger
                        expanded_regions.append({
                            "region_id": region.region_id,
                            "orig_bbox_xyxy": list(orig_rect),
                            "expanded_rect_xyxy": list(rect),
                            "used_compact": False,
                            "font_size_before": layout.font_size,
                            "font_size_after": larger_layout.font_size,
                        })
                        break

        _composite_rgba(canvas, layer_to_paste, px, py)

        if rendered_ink_canvas is not None:
            lh, lw = ink_mask.shape
            ix1, iy1 = max(0, px), max(0, py)
            ix2, iy2 = min(img_w, px + lw), min(img_h, py + lh)
            if ix2 > ix1 and iy2 > iy1:
                rendered_ink_canvas[iy1:iy2, ix1:ix2] |= ink_mask[iy1 - py : iy2 - py, ix1 - px : ix2 - px]

        after_crop = np.asarray(canvas.crop((x1, y1, x2, y2)), dtype=np.uint8)
        if np.array_equal(before_crop, after_crop):
            raise LayoutOverflowError(
                f"Region '{region.region_id}' rendered zero visible pixels inside {region.bbox_xyxy}."
            )
        rendered += 1

    if render_meta_out is not None:
        render_meta_out["rendered_region_count"] = int(render_meta_out.get("rendered_region_count", 0)) + rendered
        render_meta_out["preserved_region_count"] = int(render_meta_out.get("preserved_region_count", 0)) + len(preserved_audit)
        render_meta_out.setdefault("preserved_source_regions", []).extend(preserved_audit)
        render_meta_out.setdefault("compact_fallback_regions", []).extend(compact_fallback_regions)
        render_meta_out.setdefault("expanded_regions", []).extend(expanded_regions)
        if borrowed_chars_used:
            merged_borrowed = set(render_meta_out.get("font_borrowed_chars", [])) | borrowed_chars_used
            render_meta_out["font_borrowed_chars"] = sorted(merged_borrowed)

    return canvas, rendered


def render_page_file(
    clean_path: str | Path,
    out_path: str | Path,
    regions: list[RegionRecord],
    translations_by_id: dict[str, str],
    font_registry: FontRegistry,
    *,
    config: RenderConfig | None = None,
) -> int:
    with Image.open(clean_path) as im:
        rendered_im, count = render_page_regions(im, regions, translations_by_id, font_registry, config=config)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    rendered_im.save(dest, format="PNG")
    return count
