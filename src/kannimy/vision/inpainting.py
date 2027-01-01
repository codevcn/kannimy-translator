"""Inpainting wrapper: conservative OpenCV flat-fill, protected empty-OCR masks, LaMa & residue cleanup (C7, T1-B04)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Awaitable, Callable

import cv2
import numpy as np

from .flat_background import (
    FlatBgConfig,
    FlatBgDecision,
    apply_flat_background_fill,
    classify_region_background,
    clean_balloon_residue_explicit,
)
from .upstream_bridge import add_upstream_to_syspath

LamaRunner = Callable[[np.ndarray, np.ndarray], Awaitable[np.ndarray]]


async def run_lama_inpainting(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    config: Any,
    *,
    device: str = "cuda",
    upstream_path: str | None = None,
    verbose: bool = False,
) -> np.ndarray:
    import json

    add_upstream_to_syspath(upstream_path)
    from manga_translator.inpainting import dispatch as dispatch_inpainting
    from manga_translator.inpainting import get_inpainter
    from manga_translator.inpainting.common import OfflineInpainter

    inpainter = get_inpainter(config.inpainter.inpainter)
    if isinstance(inpainter, OfflineInpainter):
        await inpainter.load(device)

    probe: dict[str, Any] = {}
    hook_handle = None
    model = getattr(inpainter, "model", None)
    # LamaFourier is a plain Python wrapper; the actual PyTorch nn.Module is model.generator.
    hook_target = getattr(model, "generator", model) if model is not None else None
    if hook_target is not None and hasattr(hook_target, "register_forward_hook"):
        def _dtype_hook(module: Any, inputs: tuple[Any, ...], output: Any) -> None:
            if probe:
                return
            try:
                import torch  # local import inside worker GPU runtime
                ac_enabled = bool(torch.is_autocast_enabled())
                ac_dtype = None
                if ac_enabled:
                    if hasattr(torch, "get_autocast_dtype"):
                        ac_dtype = str(torch.get_autocast_dtype("cuda" if device.startswith("cuda") else "cpu"))
                    elif hasattr(torch, "get_autocast_gpu_dtype"):
                        ac_dtype = str(torch.get_autocast_gpu_dtype())
                in_dtypes = [str(t.dtype) for t in inputs if hasattr(t, "dtype")]
                out_dtype = str(output.dtype) if hasattr(output, "dtype") else type(output).__name__
                w_dtypes = sorted({str(p.dtype) for p in module.parameters()}) if hasattr(module, "parameters") else []
                probe.update({
                    "hook_target": type(module).__name__,
                    "configured_precision": str(getattr(config.inpainter, "inpainting_precision", "")),
                    "device": device,
                    "autocast_enabled": ac_enabled,
                    "autocast_dtype": ac_dtype,
                    "input_dtypes": in_dtypes,
                    "output_dtype": out_dtype,
                    "weight_dtypes": w_dtypes,
                })
            except Exception as exc:  # pragma: no cover - diagnostic only
                probe["probe_error"] = type(exc).__name__

        hook_handle = hook_target.register_forward_hook(_dtype_hook)

    try:
        out = await dispatch_inpainting(
            config.inpainter.inpainter,
            image_rgb,
            mask,
            config.inpainter,
            config.inpainter.inpainting_size,
            device,
            verbose,
        )
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    if probe and not getattr(run_lama_inpainting, "_last_emitted_for", None) == (device, probe.get("configured_precision"), probe.get("output_dtype")):
        run_lama_inpainting._last_emitted_for = (device, probe.get("configured_precision"), probe.get("output_dtype"))  # type: ignore[attr-defined]
        print(f"KANNIMY_LAMA_DTYPE_PROBE: {json.dumps(probe, sort_keys=True)}", flush=True)
    return out


def _validate_base_mask(base_mask: np.ndarray | None, shape_hw: tuple[int, int]) -> np.ndarray | None:
    if base_mask is None:
        return None
    if base_mask.ndim != 2 or base_mask.shape != shape_hw:
        raise ValueError(
            f"Invalid page mask shape {getattr(base_mask, 'shape', None)}; expected 2D {shape_hw}."
        )
    if base_mask.dtype != np.uint8:
        raise ValueError(f"Invalid page mask dtype {base_mask.dtype}; expected uint8.")
    return np.where(base_mask >= 127, 255, 0).astype(np.uint8)


def _rasterize_region_mask(
    shape_hw: tuple[int, int],
    polygons: list[list[list[int]]],
    bbox_xyxy: tuple[int, int, int, int] | None,
    base_mask: np.ndarray | None,
) -> np.ndarray:
    poly_mask = np.zeros(shape_hw, dtype=np.uint8)
    drew = False
    for poly_raw in polygons:
        poly = np.asarray(poly_raw, dtype=np.int32)
        if poly.ndim == 2 and poly.shape[0] >= 3:
            cv2.fillConvexPoly(poly_mask, poly, 255)
            drew = True
    if not drew and bbox_xyxy is not None:
        x1, y1, x2, y2 = bbox_xyxy
        cv2.rectangle(poly_mask, (x1, y1), (x2, y2), 255, -1)
    if base_mask is not None:
        return cv2.bitwise_and(poly_mask, base_mask)
    return poly_mask


def _rgb_to_gray_u8(rgb: np.ndarray) -> np.ndarray:
    if rgb.ndim == 2:
        return rgb.astype(np.uint8)
    return (
        0.299 * rgb[..., 0].astype(np.float32)
        + 0.587 * rgb[..., 1].astype(np.float32)
        + 0.114 * rgb[..., 2].astype(np.float32)
    ).astype(np.uint8)


def _find_white_surrounded_orphan_mask(
    image_rgb: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    *,
    neighbors_mask: np.ndarray,
    own_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Detect detached orphan glyphs or ellipsis dots ('가', '!', '스', '...') sitting on pure-white
    speech-bubble interiors vertically aligned with a detected region (KOR-R3-A01 / KOR-R3-A03).

    Strictly rejects artwork/dark-background regions (outside-mask dark ratio >= 0.08 or bright < 0.70),
    any blob overlapping another region (+3px guard), any blob touching the search window edge,
    and any blob lacking a pure-white separating row from the region bbox.
    """
    h, w = image_rgb.shape[:2]
    gray = _rgb_to_gray_u8(image_rgb)
    out = np.zeros((h, w), dtype=np.uint8)
    bx1, by1, bx2, by2 = [int(v) for v in bbox_xyxy]
    bx1, by1 = max(0, bx1), max(0, by1)
    bx2, by2 = min(w, bx2), min(h, by2)
    bw, bh = bx2 - bx1, by2 - by1
    if bw < 10 or bh < 10:
        return out

    # Gate 1: region interior AND immediate outside ring must be clean bright white paper
    # (prevents touching eyes/face/hair on mixed artwork like p006-r016 or dark bursts like p008-r004).
    rx1, ry1, rx2, ry2 = max(0, bx1 - 6), max(0, by1 - 6), min(w, bx2 + 6), min(h, by2 + 6)
    sub_g = gray[ry1:ry2, rx1:rx2]
    if float((sub_g >= 235).mean()) < 0.55:
        return out
    ring_m = np.ones(sub_g.shape, dtype=bool)
    ring_m[by1 - ry1 : by2 - ry1, bx1 - rx1 : bx2 - rx1] = False
    if own_mask is not None:
        pm = own_mask[ry1:ry2, rx1:rx2] >= 127
        ring_m &= ~pm
    ring_px = sub_g[ring_m]
    if ring_px.size < 16 or float((ring_px < 95).mean()) >= 0.12 or float((ring_px >= 235).mean()) < 0.70:
        return out

    pad_x = max(12, min(28, bw // 4))
    pad_y = max(55, min(145, int(bh * 1.4)))
    wx1, wy1 = max(0, bx1 - pad_x), max(0, by1 - pad_y)
    wx2, wy2 = min(w, bx2 + pad_x), min(h, by2 + pad_y)
    wg = gray[wy1:wy2, wx1:wx2]
    dark = (wg < 140).astype(np.uint8)
    # Use a softer ink mask (< 195) to catch continuous anti-aliased oval borders (e.g. p002-r005)
    # and reject any dark blob belonging to a border touching the search-window edge or bbox.
    border_ink = (wg < 195).astype(np.uint8)
    nb_lbl, b_lbls, b_stats, _ = cv2.connectedComponentsWithStats(border_ink, connectivity=8)
    bad_border_ids: set[int] = set()
    for bid in range(1, nb_lbl):
        bx_s, by_s, bw_s, bh_s, _ = [int(v) for v in b_stats[bid]]
        touches_win = (bx_s <= 1 or by_s <= 1 or bx_s + bw_s >= wg.shape[1] - 1 or by_s + bh_s >= wg.shape[0] - 1)
        if touches_win or bw_s > min(110, bw) or bh_s > min(130, max(90, bh)):
            bad_border_ids.add(bid)

    excl = np.zeros_like(dark)
    excl[by1 - wy1 : by2 - wy1, bx1 - wx1 : bx2 - wx1] = 1
    oth_d = cv2.dilate((neighbors_mask[wy1:wy2, wx1:wx2] >= 127).astype(np.uint8), np.ones((7, 7), np.uint8))
    excl = np.maximum(excl, oth_d)
    if bad_border_ids:
        excl = np.maximum(excl, np.isin(b_lbls, list(bad_border_ids)).astype(np.uint8))

    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    kept_any = False
    for cid in range(1, n_lbl):
        cx, cy, cw, ch_b, carea = [int(v) for v in stats[cid]]
        if carea < 2:
            continue
        if cw > min(110, bw) or ch_b > min(130, max(90, bh)):
            continue
        if carea < 4 and max(cw, ch_b) > 4:
            continue
        if cx <= 1 or cy <= 1 or cx + cw >= wg.shape[1] - 1 or cy + ch_b >= wg.shape[0] - 1:
            continue
        comp = lbls == cid
        if excl[comp].any():
            continue
        gx1, gy1, gx2, gy2 = wx1 + cx, wy1 + cy, wx1 + cx + cw, wy1 + cy + ch_b
        ox = max(0, min(gx2, bx2) - max(gx1, bx1))
        if ox < min(cw, max(4, bw // 3)):
            gcx = (gx1 + gx2) / 2.0
            if not (bx1 <= gcx <= bx2 and cw <= 14 and ch_b <= 14):
                continue
        if gy2 <= by1:
            gap = gray[gy2 + 1 : by1, max(0, gx1 - 2) : min(w, gx2 + 2)]
            wide_gap = gray[gy2 + 1 : by1, max(0, bx1) : min(w, bx2)]
        elif gy1 >= by2:
            gap = gray[by2 : gy1 - 1, max(0, gx1 - 2) : min(w, gx2 + 2)]
            wide_gap = gray[by2 : gy1 - 1, max(0, bx1) : min(w, bx2)]
        else:
            continue
        if gap.size == 0 or not (gap.mean(axis=1) >= 248.0).any():
            continue
        # Reject jumping across a dashed/radial balloon border spanning the bbox width (e.g. p008-r004 -> SFX).
        if wide_gap.size > 0:
            row_ink = (wide_gap < 195)
            # Count horizontal 0->1 ink transitions per row; radial/dashed borders produce >= 4 dashes on one row.
            transitions = (row_ink[:, 1:] & ~row_ink[:, :-1]).sum(axis=1) if row_ink.shape[1] > 1 else np.zeros((row_ink.shape[0],), dtype=np.int32)
            if (transitions >= 4).any():
                continue
        px1, py1, px2, py2 = max(0, gx1 - 10), max(0, gy1 - 10), min(w, gx2 + 10), min(h, gy2 + 10)
        local_p = gray[py1:py2, px1:px2]
        bright_r = float((local_p >= 235).mean())
        dark_r = float((local_p < 140).mean())
        if bright_r < 0.55 or (bright_r + dark_r) < 0.90:
            continue
        fill = carea / float(max(1, cw * ch_b))
        if max(cw, ch_b) > 25 and fill < 0.14:
            continue
        out[wy1:wy2, wx1:wx2][comp] = 255
        kept_any = True

    if kept_any:
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
        out = cv2.bitwise_and(out, cv2.bitwise_not(neighbors_mask))
    return out


def _find_dark_flanked_white_bar_mask(
    image_rgb: np.ndarray,
    eff_mask: np.ndarray,
    poly_mask: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    *,
    inv_protected: np.ndarray,
) -> np.ndarray:
    """
    Detect white text-halo bars sandwiched vertically between dark artwork (e.g. white-stroked text
    over black hair like p006-r016) without hitting white speech bubbles or huge panel backgrounds (KOR-R3-A03).

    Gated strictly on outside-mask dark ratio >= 0.15; requires dark pixels OUTSIDE the text polygon
    within 1..28px both above AND below, connected to dilated eff_mask, clipped to bbox+4px and <= 25% bbox area.
    """
    h, w = image_rgb.shape[:2]
    out = np.zeros((h, w), dtype=np.uint8)
    bx1, by1, bx2, by2 = [int(v) for v in bbox_xyxy]
    bx1, by1 = max(0, bx1), max(0, by1)
    bx2, by2 = min(w, bx2), min(h, by2)
    bbox_area = max(1, (bx2 - bx1) * (by2 - by1))
    if bx2 <= bx1 or by2 <= by1:
        return out

    rx1, ry1, rx2, ry2 = max(0, bx1 - 8), max(0, by1 - 8), min(w, bx2 + 8), min(h, by2 + 8)
    roi_g = _rgb_to_gray_u8(image_rgb[ry1:ry2, rx1:rx2])
    pm = poly_mask[ry1:ry2, rx1:rx2] >= 127
    outside = cv2.dilate(pm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) == 0
    if int(outside.sum()) < 20:
        return out
    dark_out_ratio = float((roi_g[outside] < 95).mean())
    if dark_out_ratio < 0.15:
        return out

    roi_dark = ((roi_g < 95) & outside).astype(np.uint8)
    roi_white = (roi_g >= 210).astype(np.uint8)
    k_vert = np.ones((28, 1), dtype=np.uint8)
    dark_above = cv2.dilate(roi_dark, k_vert, anchor=(0, 27)) > 0
    dark_below = cv2.dilate(roi_dark, k_vert, anchor=(0, 0)) > 0
    cand = (roi_white > 0) & dark_above & dark_below
    if not cand.any():
        return out

    roi_seed = cv2.dilate((eff_mask[ry1:ry2, rx1:rx2] >= 127).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    _, lbls, _, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8))
    keep = np.zeros(cand.shape, dtype=np.uint8)
    touching = set(int(v) for v in np.unique(lbls[(roi_seed > 0) & cand]))
    for cid in touching:
        if cid != 0:
            keep[lbls == cid] = 255
    if not keep.any():
        return out

    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    clip_m = np.zeros_like(keep)
    cv2.rectangle(
        clip_m,
        (max(0, bx1 - 4) - rx1, max(0, by1 - 4) - ry1),
        (min(w, bx2 + 4) - rx1, min(h, by2 + 4) - ry1),
        255,
        -1,
    )
    keep = cv2.bitwise_and(keep, clip_m)
    keep = cv2.bitwise_and(keep, inv_protected[ry1:ry2, rx1:rx2])
    if int((keep > 0).sum()) > int(bbox_area * 0.25):
        return out
    out[ry1:ry2, rx1:rx2] = keep
    return out


def refine_dark_flanked_white_bar_post_lama(
    clean_rgb: np.ndarray,
    poly_mask: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    *,
    inv_protected: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """
    Post-LaMa CPU directional refinement for leftover white text-halo bars sitting inside solid
    very-dark uniform artwork (e.g. black hair like p006-r016) where LaMa interpolated white
    horizontally from an adjacent white panel background (KOR-R4-A03).

    Strict guards (avoids grey walls like p001-r002, thin borders, and outer hair outlines):
    - Requires a SOLID vertical run of >= 5 consecutive very-dark pixels (gray < 45) both above AND below.
    - Requires matching top/bottom anchor color (max per-channel diff <= 35).
    - Strictly bounded to bbox (+6px right / +4px bottom / +2px top-left), dilated text polygon (+6px),
      and inv_protected.
    """
    out = clean_rgb.copy()
    hh, ww = out.shape[:2]
    x1, y1, x2, y2 = [max(0, int(v)) for v in bbox_xyxy]
    x2, y2 = min(ww, x2), min(hh, y2)
    if x2 <= x1 or y2 <= y1:
        return out, 0
    rx1, ry1 = max(0, x1 - 6), max(0, y1 - 30)
    rx2, ry2 = min(ww, x2 + 8), min(hh, y2 + 30)
    roi = out[ry1:ry2, rx1:rx2]
    g = _rgb_to_gray_u8(roi)
    # Require pure black/ink-dark anchors (< 28) so mid-dark building/window ledges (e.g. p001-r002) are untouched.
    dark = (g < 28).astype(np.uint8)
    solid_dark = cv2.erode(dark, np.ones((5, 1), dtype=np.uint8)) > 0
    k_vert = np.ones((26, 1), dtype=np.uint8)
    sd_above = cv2.dilate(solid_dark.astype(np.uint8), k_vert, anchor=(0, 25)) > 0
    sd_below = cv2.dilate(solid_dark.astype(np.uint8), k_vert, anchor=(0, 0)) > 0
    pm_dil = cv2.dilate(poly_mask[ry1:ry2, rx1:rx2], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0
    in_box = np.zeros(g.shape, dtype=bool)
    in_box[max(0, y1 - 2) - ry1 : min(hh, y2 + 6) - ry1, max(0, x1 - 2) - rx1 : min(ww, x2 + 6) - rx1] = True
    prot_ok = (inv_protected[ry1:ry2, rx1:rx2] >= 127) if inv_protected is not None else np.ones(g.shape, dtype=bool)

    raw_cand = (g >= 140) & sd_above & sd_below & pm_dil & in_box & prot_ok
    if not raw_cand.any():
        return out, 0
    # Keep ONLY elongated leftover white halo bars (width >= 20px, height <= 22px) inside black ink.
    n_c, c_lbls, c_stats, _ = cv2.connectedComponentsWithStats(raw_cand.astype(np.uint8))
    cand = np.zeros(raw_cand.shape, dtype=bool)
    for cid in range(1, n_c):
        cw_c = int(c_stats[cid, cv2.CC_STAT_WIDTH])
        ch_c = int(c_stats[cid, cv2.CC_STAT_HEIGHT])
        if cw_c >= 20 and ch_c <= 22:
            cand |= c_lbls == cid
    if not cand.any():
        return out, 0
    cand_dil = (
        (cv2.dilate(cand.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0)
        & sd_above
        & sd_below
        & pm_dil
        & in_box
        & prot_ok
        & (g >= 50)
    )
    ys, xs = np.where(cand_dil)
    filled = 0
    for yy, xx in zip(ys, xs):
        ya = yy - 1
        while ya >= 0 and not solid_dark[ya, xx]:
            ya -= 1
        yb = yy + 1
        while yb < roi.shape[0] and not solid_dark[yb, xx]:
            yb += 1
        if ya >= 0 and yb < roi.shape[0] and (yb - ya) <= 34:
            ca = roi[ya, xx].astype(np.float32)
            cb = roi[yb, xx].astype(np.float32)
            if float(np.max(np.abs(ca - cb))) > 35.0:
                continue
            t = (yy - ya) / float(yb - ya)
            out[ry1 + yy, rx1 + xx] = np.clip(np.rint((1.0 - t) * ca + t * cb), 0, 255).astype(np.uint8)
            filled += 1
    return out, filled


def _recover_bubble_ink_mask(
    image_rgb: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    *,
    inv_protected: np.ndarray,
) -> np.ndarray:
    """Build tight ink mask inside a recovered speech-bubble bbox when DBNet base_mask missed it (KOR-R4-A01)."""
    h, w = image_rgb.shape[:2]
    out = np.zeros((h, w), dtype=np.uint8)
    x1, y1, x2, y2 = [max(0, int(v)) for v in bbox_xyxy]
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return out
    sub = image_rgb[y1:y2, x1:x2]
    gray = _rgb_to_gray_u8(sub)
    hsv = cv2.cvtColor(sub, cv2.COLOR_RGB2HSV)
    # Require bright white bubble paper so we NEVER blindly erase dark artwork!
    if float((gray >= 235).mean()) < 0.50:
        return out
    ink = ((gray < 185) | (hsv[..., 1] > 65)).astype(np.uint8) * 255
    ink = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    out[y1:y2, x1:x2] = ink
    return cv2.bitwise_and(out, inv_protected)


def _complete_clipped_ink_mask(
    image_rgb: np.ndarray,
    eff_mask: np.ndarray,
    raw_poly_mask: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    *,
    neighbors_mask: np.ndarray,
    protected_mask: np.ndarray,
    ink_thresh: int = 220,
    seed_thresh: int = 200,
    pad_px: int = 6,
    max_dist_px: float = 6.0,
) -> np.ndarray:
    """
    Complete dark text strokes clipped 1-6px outside tight OCR polygons on bright uniform paper
    (TASK-KANNIMY-003 / A1: e.g. p003-r005, p006-r010, p006-r012, p002-r002 flat + p005-r010 LaMa).

    Applies uniformly before flat/LaMa routing without changing routing decisions:
    - Requires a core-ink seed (gray < seed_thresh) inside eff_mask.
    - Requires an 8-connected ink component (gray < ink_thresh) extending outside raw_poly_mask.
    - Rejects any component touching the bbox+pad_px window edge (avoids bubble borders/hair/frames).
    - Rejects any component whose extension exceeds max_dist_px from raw_poly_mask.
    - Rejects any component touching neighbors_mask or protected_mask.
    - Requires a bright uniform local paper ring (2-4px outside the protruding ink:
      median >= 245, p10 >= 230, MAD <= 5) so dark artwork and halftone regions stay untouched.
    """
    h, w = image_rgb.shape[:2]
    out = np.zeros((h, w), dtype=np.uint8)
    bx1, by1, bx2, by2 = [int(v) for v in bbox_xyxy]
    bx1, by1 = max(0, bx1), max(0, by1)
    bx2, by2 = min(w, bx2), min(h, by2)
    if bx2 <= bx1 or by2 <= by1:
        return out

    wx1, wy1 = max(0, bx1 - pad_px), max(0, by1 - pad_px)
    wx2, wy2 = min(w, bx2 + pad_px), min(h, by2 + pad_px)
    win_h, win_w = wy2 - wy1, wx2 - wx1
    if win_h < 3 or win_w < 3:
        return out

    gray = _rgb_to_gray_u8(image_rgb[wy1:wy2, wx1:wx2])
    ink = (gray < ink_thresh).astype(np.uint8)
    core_ink = gray < seed_thresh
    eff_sub = eff_mask[wy1:wy2, wx1:wx2] >= 127
    poly_sub = raw_poly_mask[wy1:wy2, wx1:wx2] >= 127
    if not (eff_sub & core_ink).any() or not poly_sub.any():
        return out

    neigh_sub = neighbors_mask[wy1:wy2, wx1:wx2] >= 127
    prot_sub = protected_mask[wy1:wy2, wx1:wx2] >= 127
    dist_from_poly = cv2.distanceTransform((~poly_sub).astype(np.uint8), cv2.DIST_L2, 3)

    k_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    kept_any = False

    for cid in range(1, n_lbl):
        cx, cy, cw, ch_b, _ = [int(v) for v in stats[cid]]
        # Reject components touching the analysis window edge (bubble rims, frames, hair).
        if cx <= 0 or cy <= 0 or (cx + cw) >= win_w or (cy + ch_b) >= win_h:
            continue
        comp = lbls == cid
        if not (comp & eff_sub & core_ink).any():
            continue
        ext = comp & ~poly_sub
        if not ext.any():
            continue
        if float(dist_from_poly[ext].max()) > max_dist_px:
            continue
        if (comp & (neigh_sub | prot_sub)).any():
            continue

        # Evaluate texture/dark pixels on the raw background ring (2-4px outside ext_mask)
        # BEFORE excluding ink, so black-dot halftones and thin artwork lines are never hidden!
        ext_u8 = ext.astype(np.uint8)
        ring = (cv2.dilate(ext_u8, k_outer) > 0) & (cv2.dilate(ext_u8, k_inner) == 0)
        ring &= ~comp & ~poly_sub & ~eff_sub & ~neigh_sub & ~prot_sub
        ring_px = gray[ring].astype(np.float32)
        if ring_px.size < 8:
            continue
        dark_ratio = float((ring_px < 230.0).mean())
        med = float(np.median(ring_px))
        p10 = float(np.percentile(ring_px, 10))
        mad = float(np.median(np.abs(ring_px - med)))
        std = float(np.std(ring_px))
        if dark_ratio > 0.04 or med < 245.0 or p10 < 230.0 or mad > 5.0 or std > 12.0:
            continue

        # Absorb immediate 1px anti-aliased ink fringe (gray < 230) around the already-verified
        # clipped stroke without raising ink_thresh globally or touching neighbors/protected pixels.
        aa_fringe = (cv2.dilate(ext_u8, k_inner) > 0) & (gray < 230) & ~poly_sub & ~neigh_sub & ~prot_sub
        out[wy1:wy2, wx1:wx2][ext | aa_fringe] = 255
        kept_any = True

    if kept_any:
        out = cv2.bitwise_and(out, cv2.bitwise_not(protected_mask))
        out = cv2.bitwise_and(out, cv2.bitwise_not(neighbors_mask))
    return out


def _confirm_white_around_mask(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    polygon_mask: np.ndarray,
    neighbors_mask: np.ndarray,
) -> tuple[int, int, int] | None:
    """Confirm nearly white paper around the actual replacement area, including at page edges."""
    radius = 8
    x, y, w, h = cv2.boundingRect(cv2.bitwise_or(mask, polygon_mask))
    height, width = mask.shape
    crop = np.s_[max(0, y - radius) : min(height, y + h + radius),
                 max(0, x - radius) : min(width, x + w + radius)]
    local_mask = mask[crop]
    if not local_mask.any():
        return None

    wide_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    near_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    surround = (cv2.dilate(local_mask, wide_kernel) > 0) | (polygon_mask[crop] > 0)
    if np.any(surround & (neighbors_mask[crop] > 0)):
        return None

    tile = image_rgb[crop]
    outer_pixels = tile[surround & (cv2.dilate(local_mask, near_kernel) == 0)]
    if len(outer_pixels) < 16:
        return None
    color = np.median(outer_pixels, axis=0)
    if color.min() < 250 or np.max(np.abs(outer_pixels - color)) > 12:
        return None

    # Faint antialiasing may be present immediately beside the mask. Reject dark
    # ink there so a connected balloon rim or artwork cannot pass confirmation.
    ring_pixels = tile[surround & (local_mask == 0)]
    if np.max(np.abs(ring_pixels - color)) > 24:
        return None
    return tuple(int(round(channel)) for channel in color)  # type: ignore[return-value]


async def inpaint_page_routed(
    image_rgb: np.ndarray,
    page_mask: np.ndarray | None,
    region_entries: list[dict[str, Any]],
    *,
    flat_cfg: FlatBgConfig | None = None,
    lama_runner: LamaRunner | None = None,
    debug_mask_dir: Path | None = None,
    debug_page_id: str = "",
) -> tuple[np.ndarray, list[FlatBgDecision]]:
    """
    Route each non-empty-OCR region conservatively:
    - Builds protected_empty_mask across ALL empty-OCR regions and subtracts it from every
      effective fill mask and lama_mask so overlapping neighboring masks can NEVER erase
      an empty-OCR region (T1-B04).
    - Uniform flat background -> OpenCV mask-only fill.
    - Uncertain / gradient / textured / overlapping -> LaMa mask-only inpaint + residue cleanup.
    """
    cfg = flat_cfg or FlatBgConfig()
    h, w = image_rgb.shape[:2]
    validated_base = _validate_base_mask(page_mask, (h, w))
    clean_img = image_rgb.copy()

    region_masks: list[np.ndarray] = []
    raw_poly_masks: list[np.ndarray] = []
    protected_empty_mask = np.zeros((h, w), dtype=np.uint8)
    total_completion_mask = np.zeros((h, w), dtype=np.uint8)

    for entry in region_entries:
        is_empty = bool(entry.get("ocr_empty", False) or not str(entry.get("source_text", "")).strip())
        is_skip_pn = (
            entry.get("inpaint_method") == "skipped_page_number"
            or entry.get("semantic_role") == "page_number"
            or entry.get("translation_required") is False
        )
        bbox = tuple(entry["bbox_xyxy"]) if entry.get("bbox_xyxy") else None
        raw_poly = _rasterize_region_mask((h, w), entry.get("polygons", []), bbox, None)
        rmask = cv2.bitwise_and(raw_poly, validated_base) if validated_base is not None else raw_poly
        raw_poly_masks.append(raw_poly)
        region_masks.append(rmask)
        if is_empty or is_skip_pn:
            # Protect the ENTIRE empty-OCR / page-number bbox/polygon so adjacent dilated masks never erase it.
            protected_empty_mask = cv2.bitwise_or(protected_empty_mask, raw_poly)

    decisions: list[FlatBgDecision] = []
    lama_mask = np.zeros((h, w), dtype=np.uint8)
    lama_polygons: list[list[list[int]]] = []
    inv_protected = cv2.bitwise_not(protected_empty_mask)

    for idx, entry in enumerate(region_entries):
        is_skip_pn = (
            entry.get("inpaint_method") == "skipped_page_number"
            or entry.get("semantic_role") == "page_number"
            or entry.get("translation_required") is False
        )
        if is_skip_pn:
            decisions.append(FlatBgDecision(False, "skipped_page_number", "page_number_preserved"))
            continue
        is_empty = bool(entry.get("ocr_empty", False) or not str(entry.get("source_text", "")).strip())
        if is_empty:
            decisions.append(FlatBgDecision(False, "skipped_empty_ocr", "ocr_empty_preserved_for_review"))
            continue

        # Subtract protected empty-OCR pixels from this region's effective mask.
        eff_mask = cv2.bitwise_and(region_masks[idx], inv_protected)
        if not (eff_mask >= 127).any() and entry.get("bbox_xyxy"):
            # KOR-R4-A01: Non-empty region recovered from closed speech-bubble contour (absent from DBNet base_mask).
            eff_mask = _recover_bubble_ink_mask(
                clean_img, tuple(int(v) for v in entry["bbox_xyxy"]), inv_protected=inv_protected
            )
        if not (eff_mask >= 127).any():
            decisions.append(FlatBgDecision(False, "none", "empty_or_protected_mask"))
            continue

        neighbors = protected_empty_mask.copy()
        raw_neighbors = protected_empty_mask.copy()
        for j, other in enumerate(region_masks):
            if j != idx:
                neighbors = cv2.bitwise_or(neighbors, other)
                raw_neighbors = cv2.bitwise_or(raw_neighbors, raw_poly_masks[j])

        dec = classify_region_background(
            clean_img,
            eff_mask,
            tuple(entry["bbox_xyxy"]),  # type: ignore[arg-type]
            config=cfg,
            neighbor_masks=neighbors,
        )
        decisions.append(dec)
        # KOR-R3-A01 / A03: Recover detached orphan glyphs / ellipsis dots inside pure-white bubbles
        # (computed AFTER background classification so rings aren't perturbed).
        orphan_mask = np.zeros((h, w), dtype=np.uint8)
        completion_mask = np.zeros((h, w), dtype=np.uint8)
        bbox = entry.get("bbox_xyxy")
        if bbox is not None:
            bbox_t = tuple(int(v) for v in bbox)
            raw_poly_mask = raw_poly_masks[idx]
            completion_mask = _complete_clipped_ink_mask(
                image_rgb,
                eff_mask,
                raw_poly_mask,
                bbox_t,
                neighbors_mask=raw_neighbors,
                protected_mask=protected_empty_mask,
            )
            orphan_mask = _find_white_surrounded_orphan_mask(
                image_rgb,
                bbox_t,
                neighbors_mask=neighbors,
                own_mask=raw_poly_mask,
            )
            orphan_mask = cv2.bitwise_and(orphan_mask, inv_protected)
            if completion_mask.any():
                eff_mask = cv2.bitwise_or(eff_mask, completion_mask)
                total_completion_mask = cv2.bitwise_or(total_completion_mask, completion_mask)
            if orphan_mask.any():
                eff_mask = cv2.bitwise_or(eff_mask, orphan_mask)

        if dec.is_flat and dec.fill_color_rgb is not None:
            clean_img = apply_flat_background_fill(clean_img, eff_mask, dec.fill_color_rgb)
        else:
            # KOR-R1-A05: For non-flat regions touching dark/mixed artwork (often white-stroked text),
            # expand ONLY within bbox+2px by a 2px halo so outline residue is removed without bleeding
            # onto neighboring SFX/artwork or protected empty-OCR/page-number pixels.
            if bbox is not None:
                bx1, by1, bx2, by2 = [int(v) for v in bbox]
                cx1, cy1, cx2, cy2 = max(0, bx1), max(0, by1), min(w, bx2), min(h, by2)
                if cx2 > cx1 and cy2 > cy1:
                    patch = clean_img[cy1:cy2, cx1:cx2]
                    lum = 0.299 * patch[..., 0] + 0.587 * patch[..., 1] + 0.114 * patch[..., 2]
                    if float(np.percentile(lum, 10)) < 120.0:
                        k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                        dil = cv2.dilate(eff_mask, k_halo, iterations=1)
                        clamp = np.zeros((h, w), dtype=np.uint8)
                        cv2.rectangle(clamp, (max(0, bx1 - 2), max(0, by1 - 2)), (min(w, bx2 + 2), min(h, by2 + 2)), 255, -1)
                        eff_mask = cv2.bitwise_and(cv2.bitwise_and(dil, clamp), inv_protected)
                        if completion_mask.any():
                            eff_mask = cv2.bitwise_or(eff_mask, completion_mask)
                        if orphan_mask.any():
                            eff_mask = cv2.bitwise_or(eff_mask, orphan_mask)
                        # KOR-R3-A03: Absorb white-halo bars vertically flanked by dark artwork (e.g. p006-r016)
                        # without the brittle 35% connected-component cap that dropped thick halos touching white bg.
                        if float(np.percentile(lum, 10)) < 80.0 and float(np.percentile(lum, 90)) > 230.0:
                            raw_poly_mask = _rasterize_region_mask((h, w), entry.get("polygons", []), tuple(bbox), None)
                            bar_mask = _find_dark_flanked_white_bar_mask(
                                clean_img,
                                eff_mask,
                                raw_poly_mask,
                                (bx1, by1, bx2, by2),
                                inv_protected=inv_protected,
                            )
                            if bar_mask.any():
                                eff_mask = cv2.bitwise_or(eff_mask, bar_mask)
            if dec.reason in {"gradient_detected", "ring_color_variance_high", "touches_image_border"}:
                # Reuse the existing LaMa footprint. The fallback changes the
                # fill method only after the on-page surroundings confirm white.
                white = _confirm_white_around_mask(image_rgb, eff_mask, raw_poly_masks[idx], raw_neighbors)
                if white is not None:
                    clean_img = apply_flat_background_fill(clean_img, eff_mask, white)
                    decisions[-1] = FlatBgDecision(True, "opencv_flat", "uniform_white_around_mask", white)
                    continue
            lama_mask = cv2.bitwise_or(lama_mask, eff_mask)
            lama_polygons.extend(entry.get("polygons", []))

    # Double-enforce zero overlap with protected empty-OCR mask before LaMa.
    lama_mask = cv2.bitwise_and(lama_mask, inv_protected)
    if debug_mask_dir is not None and debug_page_id:
        debug_mask_dir.mkdir(parents=True, exist_ok=True)
        if validated_base is not None:
            cv2.imwrite(str(debug_mask_dir / f"{debug_page_id}_before_mask.png"), validated_base)
        cv2.imwrite(str(debug_mask_dir / f"{debug_page_id}_completion_mask.png"), total_completion_mask)
        cv2.imwrite(str(debug_mask_dir / f"{debug_page_id}_after_lama_mask.png"), lama_mask)
    if (lama_mask >= 127).any():
        if lama_runner is None:
            raise RuntimeError("LaMa regions detected but no lama_runner was provided.")
        pre_lama = clean_img.copy()
        lama_out = await lama_runner(pre_lama, lama_mask)
        if lama_out.shape != pre_lama.shape:
            raise ValueError(f"LaMa returned shape {lama_out.shape}, expected {pre_lama.shape}.")
        clean_img = np.where((lama_mask >= 127)[..., None], lama_out, pre_lama).astype(np.uint8)
        clean_img, _ = clean_balloon_residue_explicit(clean_img, lama_mask, lama_polygons, config=cfg)
        # KOR-R4-A03: Post-LaMa CPU vertical directional fill for leftover white halo bars inside solid black hair/ink.
        for idx, (entry, dec) in enumerate(zip(region_entries, decisions)):
            if dec.method == "lama_large" and entry.get("bbox_xyxy"):
                bbox_t = tuple(int(v) for v in entry["bbox_xyxy"])
                pm_full = _rasterize_region_mask((h, w), entry.get("polygons", []), bbox_t, None)
                clean_img, _ = refine_dark_flanked_white_bar_post_lama(
                    clean_img, pm_full, bbox_t, inv_protected=inv_protected
                )

    # Final byte-exact guarantee on protected empty-OCR pixels.
    if (protected_empty_mask >= 127).any():
        clean_img = np.where((protected_empty_mask >= 127)[..., None], image_rgb, clean_img).astype(np.uint8)

    return clean_img, decisions
