"""OCR wrapper delegating to pinned upstream ocr_ar_48px + textline merge + targeted KOR orientation re-check."""

from __future__ import annotations

import re
from typing import Any, Awaitable, Callable

import numpy as np

from .upstream_bridge import add_upstream_to_syspath

_HANGUL_SYL_RE = re.compile(r"[\uAC00-\uD7A3]")
_LATIN_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
_JPN_VALID_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFFA-Za-z0-9]")
_HAN_VALID_RE = re.compile(r"[\u4E00-\u9FFFA-Za-z0-9]")
_PURE_DIGIT_RE = re.compile(r"^\d{1,4}$")


def is_valid_ocr_text_for_language(text: str, source_language: str) -> bool:
    """Script-aware validation for OCR recovery candidates (C6)."""
    s = str(text or "").strip()
    if not s:
        return False
    lang = str(source_language or "").strip().upper()
    if lang == "KOR":
        return bool(_HANGUL_SYL_RE.search(s))
    if lang == "ENG":
        return bool(_LATIN_ALNUM_RE.search(s))
    if lang == "JPN":
        return bool(_JPN_VALID_RE.search(s))
    if lang in ("CHS", "CHT"):
        return bool(_HAN_VALID_RE.search(s))
    return any(ch.isalnum() for ch in s)


def detect_horizontal_row_bands(
    rgb_image: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    *,
    min_rows: int = 2,
) -> list[tuple[int, int, int, int]]:
    """
    Pure image-geometry check: detect stacked horizontal text rows inside a bbox
    separated by near-white horizontal gaps (used for mislabeled multi-strip vertical blocks).
    """
    h_img, w_img = rgb_image.shape[:2]
    x1, y1, x2, y2 = max(0, bbox_xyxy[0]), max(0, bbox_xyxy[1]), min(w_img, bbox_xyxy[2]), min(h_img, bbox_xyxy[3])
    if x2 - x1 < 40 or y2 - y1 < 40:
        return []
    crop = rgb_image[y1:y2, x1:x2]
    if crop.ndim == 3:
        gray = (0.299 * crop[..., 0] + 0.587 * crop[..., 1] + 0.114 * crop[..., 2]).astype(np.uint8)
    else:
        gray = crop.astype(np.uint8)

    # Adaptive ink threshold relative to local background (handles light/white paper or dark backgrounds).
    bg = float(np.percentile(gray, 90))
    if bg < 120:
        # Dark background with bright text
        ink = gray > bg - 40
    else:
        ink = gray < max(120.0, bg - 55.0)
    row_density = ink.mean(axis=1)
    active = row_density > 0.04

    bands: list[tuple[int, int, int, int]] = []
    start: int | None = None
    for row_idx, flag in enumerate(active):
        if flag and start is None:
            start = row_idx
        elif not flag and start is not None:
            if row_idx - start >= 12:
                bands.append((x1, y1 + start, x2, y1 + row_idx))
            start = None
    if start is not None and len(active) - start >= 12:
        bands.append((x1, y1 + start, x2, y2))

    # Merge tiny vertical gaps (< 3px) belonging to same Hangul syllable block (e.g. horizontal stroke spacing)
    merged: list[tuple[int, int, int, int]] = []
    for bx1, by1, bx2, by2 in bands:
        if merged and by1 - merged[-1][3] < 4:
            merged[-1] = (bx1, merged[-1][1], bx2, by2)
        else:
            merged.append((bx1, by1, bx2, by2))

    # Keep only genuinely stacked row bands (height reasonable & aspect wider than tall strip)
    filtered = [b for b in merged if (b[3] - b[1]) >= 14 and (b[3] - b[1]) <= (b[2] - b[0]) * 1.15]
    return filtered if len(filtered) >= min_rows else []


def _text_artifact_score(text: str) -> tuple[int, float]:
    """Lower tuple = cleaner Hangul reading (fewer stray leading/trailing punct artifacts, higher Hangul ratio)."""
    s = text.strip()
    if not s:
        return (999, 0.0)
    bad = 0
    if s[0] in ".,;:)":
        bad += 3
    if s[-1] in "(":
        bad += 2
    bad += len(re.findall(r"[.,;:]{2,}", s))
    non_ws = re.sub(r"\s+", "", s)
    hangul_ratio = len(_HANGUL_SYL_RE.findall(non_ws)) / float(max(1, len(non_ws)))
    return (bad, -hangul_ratio)


async def recheck_mislabeled_vertical_hangul(
    image_rgb: np.ndarray,
    merged_regions: list[Any],
    *,
    source_language: str = "KOR",
    ocr_lines_fn: Callable[[list[tuple[int, int, int, int]]], Awaitable[list[str]]] | None = None,
) -> list[Any]:
    """
    Targeted orientation re-check (K3):
    ONLY inspects vertical regions with >= 2 side-by-side strips & compact aspect (h/w <= 3.0, w >= 45)
    where horizontal projection proves >= 2 white-gutter-separated horizontal rows.
    Never alters true 1-column vertical Hangul labels or non-KOR languages.
    """
    if source_language != "KOR" or not merged_regions or ocr_lines_fn is None:
        return merged_regions

    for reg in merged_regions:
        if not getattr(reg, "vertical", False):
            continue
        raw_lines = getattr(reg, "lines", None)
        if raw_lines is None or len(raw_lines) < 2:
            continue
        x1, y1, x2, y2 = [int(v) for v in reg.xyxy]
        w, h = x2 - x1, y2 - y1
        if w < 45 or h <= 0 or (h / float(w)) > 3.0:
            continue
        row_boxes = detect_horizontal_row_bands(image_rgb, (x1, y1, x2, y2), min_rows=2)
        if not row_boxes:
            continue
        row_texts = await ocr_lines_fn(row_boxes)
        joined = " ".join(t.strip() for t in row_texts if t and t.strip()).strip()
        if not joined or not _HANGUL_SYL_RE.search(joined):
            continue
        orig_text = str(getattr(reg, "text", "") or "")
        if _text_artifact_score(joined) < _text_artifact_score(orig_text):
            reg.text = joined
            # Upstream TextBlock.vertical is a read-only @property backed by `_direction`.
            if hasattr(reg, "_direction"):
                reg._direction = "horizontal"
            else:
                try:
                    reg.vertical = False
                except AttributeError:
                    pass
    return merged_regions


def _detect_edge_border_trim_x(
    crop_rgb: np.ndarray,
    *,
    min_height_ratio: float = 0.72,
    max_comp_width_px: int = 32,
    max_comp_width_ratio: float = 0.25,
    min_remaining_width_px: int = 20,
    min_remaining_ink_ratio: float = 0.40,
) -> tuple[int, int] | None:
    """
    Detect a narrow tall edge-touching speech-bubble border inside an axis-aligned crop
    (Fix 2 for ENG empty-OCR stubs, e.g. wavy bubble contour merged onto the side of a word).
    Returns (trim_x1, trim_x2) in crop-local coordinates if a clean trim exists, else None.
    """
    import cv2

    if crop_rgb.size == 0 or crop_rgb.ndim < 2:
        return None
    bh, bw = crop_rgb.shape[:2]
    if bw < 36 or bh < 16:
        return None
    if crop_rgb.ndim == 3:
        gray = (
            0.299 * crop_rgb[..., 0].astype(np.float32)
            + 0.587 * crop_rgb[..., 1].astype(np.float32)
            + 0.114 * crop_rgb[..., 2].astype(np.float32)
        ).astype(np.uint8)
    else:
        gray = crop_rgb.astype(np.uint8)
    bg = float(np.percentile(gray, 90))
    # Only apply to light-background bubbles to avoid stripping bright letters on dark panels.
    if bg < 150.0:
        return None
    ink = (gray < max(120.0, bg - 55.0)).astype(np.uint8)
    total_ink = int(ink.sum())
    if total_ink < 20:
        return None

    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    left_cut = 0
    right_cut = bw
    max_w = min(max_comp_width_px, int(bw * max_comp_width_ratio))
    border_ids: set[int] = set()

    for cid in range(1, n_lbl):
        cx, cy, cw, ch, _ = [int(v) for v in stats[cid]]
        touches_top_or_bot = cy <= 2 or (cy + ch) >= (bh - 2)
        if not touches_top_or_bot or ch < bh * min_height_ratio or cw > max_w:
            continue
        touches_left = cx <= 2
        touches_right = (cx + cw) >= (bw - 2)
        if touches_left and not touches_right:
            left_cut = max(left_cut, cx + cw)
            border_ids.add(cid)
        elif touches_right and not touches_left:
            right_cut = min(right_cut, cx)
            border_ids.add(cid)

    if not border_ids or (right_cut - left_cut) < min_remaining_width_px:
        return None
    if left_cut == 0 and right_cut == bw:
        return None

    rem_ink = int(ink[:, left_cut:right_cut].sum())
    if rem_ink < total_ink * min_remaining_ink_ratio:
        return None
    # Confirm at least one substantial non-border glyph component remains inside the trimmed window.
    has_glyph = False
    for cid in range(1, n_lbl):
        if cid in border_ids:
            continue
        cx, cy, cw, ch, ca = [int(v) for v in stats[cid]]
        if ca >= 15 and ch >= bh * 0.40 and cx >= left_cut and (cx + cw) <= right_cut:
            has_glyph = True
            break
    if not has_glyph:
        return None
    return left_cut, right_cut


def _make_uniform_padded_canvas(
    crop: np.ndarray,
    *,
    border_pad: int = 16,
    pad_x_override: int | None = None,
    pad_y_override: int | None = None,
) -> tuple[np.ndarray, int, int]:
    """Place `crop` centered inside a uniform background-colored canvas; return (canvas, ox, oy)."""
    fill_val = int(np.percentile(crop, 90))
    px = pad_x_override if pad_x_override is not None else border_pad
    py = pad_y_override if pad_y_override is not None else border_pad
    shape = (
        (crop.shape[0] + 2 * py, crop.shape[1] + 2 * px, crop.shape[2])
        if crop.ndim == 3
        else (crop.shape[0] + 2 * py, crop.shape[1] + 2 * px)
    )
    padded = np.full(shape, fill_val, dtype=crop.dtype)
    padded[py : py + crop.shape[0], px : px + crop.shape[1]] = crop
    return padded, px, py


async def recover_empty_ocr_regions(
    image_rgb: np.ndarray,
    merged_regions: list[Any],
    *,
    source_language: str = "KOR",
    ocr_crop_fn: Callable[[np.ndarray, tuple[int, int, int, int]], Awaitable[str]] | None = None,
    max_retries: int | None = None,
    low_conf_threshold: float = 0.2,
    allow_low_conf_retry: bool = False,
) -> list[Any]:
    """
    Targeted padded single-crop retry for detected regions whose primary OCR came back empty
    (or below `low_conf_threshold` on non-KOR languages when enabled, C6).
    - Preserves exact KOR behavior (Hangul filter, unlimited empty retries).
    - Non-KOR retry applies script-aware validation, min size 14x12px (ENG narrow tall boxes bw>=8, bh>=12
      forced horizontal on uniform background canvas), retry cap (default 5/page), skips page-number-like
      outer margin digits, and never blindly overwrites valid existing text.
    - ENG empty stubs still unresolved after normal retry get one edge-border-trimmed retry (accepted
      only if script-valid and rec_prob >= 0.5).
    """
    if not merged_regions or ocr_crop_fn is None:
        return merged_regions
    lang = str(source_language or "").strip().upper()
    is_kor = lang == "KOR"
    is_eng = lang == "ENG"
    h_img, w_img = image_rgb.shape[:2]
    eff_max_retries = max_retries if max_retries is not None else (None if is_kor else 5)
    retries_used = 0

    def _is_protected_margin_number(txt: str, x1: int, y1: int, x2: int, y2: int) -> bool:
        s = txt.strip()
        if not _PURE_DIGIT_RE.fullmatch(s):
            return False
        bh = max(1, y2 - y1)
        return bh <= h_img * 0.03 and (y1 >= h_img * 0.90 or y2 <= h_img * 0.08)

    async def _call_retry(canvas: np.ndarray, box: tuple[int, int, int, int]) -> tuple[str, float | None]:
        raw_res = await ocr_crop_fn(canvas, box)
        if isinstance(raw_res, tuple):
            return str(raw_res[0] or "").strip(), (float(raw_res[1]) if len(raw_res) > 1 and raw_res[1] is not None else None)
        return str(raw_res or "").strip(), None

    # Prioritize empty regions before low-confidence non-empty regions.
    indexed = list(enumerate(merged_regions))
    indexed.sort(key=lambda pair: (0 if not str(getattr(pair[1], "text", "") or "").strip() else 1, pair[0]))

    for _, reg in indexed:
        orig_text = str(getattr(reg, "text", "") or "").strip()
        orig_prob_raw = getattr(reg, "prob", None)
        orig_prob = float(orig_prob_raw) if orig_prob_raw is not None else None
        is_empty = not orig_text
        is_low_conf = (not is_kor) and allow_low_conf_retry and (orig_prob is not None and orig_prob < low_conf_threshold)

        if not is_empty and not is_low_conf:
            continue
        if eff_max_retries is not None and retries_used >= eff_max_retries:
            break

        x1, y1, x2, y2 = [int(v) for v in reg.xyxy]
        bw, bh = x2 - x1, y2 - y1
        is_narrow_tall_eng = is_eng and bw < bh and bw <= 24 and bh <= 36
        min_bw = 8 if is_narrow_tall_eng else 14
        if bw < min_bw or bh < 12:
            continue
        if not is_kor and orig_text and _is_protected_margin_number(orig_text, x1, y1, x2, y2):
            continue

        border_pad = 16
        if is_narrow_tall_eng:
            # Fix 1 (ENG narrow tall single-letter glyphs like 'I'/'A'): crop tightly (avoid neighbor lines)
            # and pad horizontally strictly on a uniform background canvas so upstream assigns dir='h'.
            pad_xy = 1
            cx1, cy1 = max(0, x1 - pad_xy), max(0, y1 - pad_xy)
            cx2, cy2 = min(w_img, x2 + pad_xy), min(h_img, y2 + pad_xy)
            crop = image_rgb[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue
            target_rel_w = max(crop.shape[1] + 4, crop.shape[0] + 16)
            extra_x = max(border_pad, (target_rel_w - crop.shape[1]) // 2 + 4)
            padded, ox, oy = _make_uniform_padded_canvas(crop, pad_x_override=extra_x, pad_y_override=border_pad)
            half_w = target_rel_w // 2
            mid_x = ox + crop.shape[1] // 2
            rel_box = (
                max(0, mid_x - half_w),
                max(0, oy - 1),
                min(padded.shape[1], mid_x + (target_rel_w - half_w)),
                min(padded.shape[0], oy + crop.shape[0] + 1),
            )
        else:
            # Padded crop with white/border context helps 48px OCR read tight single-line footnotes/short words.
            pad = max(8, min(20, bh // 2))
            cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
            cx2, cy2 = min(w_img, x2 + pad), min(h_img, y2 + pad)
            crop = image_rgb[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue
            padded, ox, oy = _make_uniform_padded_canvas(crop, border_pad=border_pad)
            # Expand rel_box slightly (2–4px) on non-KOR retries so tight detector crops don't clip ascenders/descenders
            # inside ocr_48px.get_transformed_region() (proven live on dakaretai 047 & murcielago 002, C6).
            expand = 0 if is_kor else max(2, min(4, bh // 5))
            rel_box = (
                max(0, ox + (x1 - cx1) - expand),
                max(0, oy + (y1 - cy1) - expand),
                min(padded.shape[1], ox + (x2 - cx1) + expand),
                min(padded.shape[0], oy + (y2 - cy1) + expand),
            )

        retries_used += 1
        recovered, rec_prob = await _call_retry(padded, rel_box)

        if is_valid_ocr_text_for_language(recovered, lang):
            if is_narrow_tall_eng:
                print(f"KANNIMY_OCR_DIRH_RECOVERED: {recovered!r} prob={rec_prob}", flush=True)
            if is_empty:
                reg.text = recovered
                if rec_prob is not None and hasattr(reg, "prob"):
                    reg.prob = rec_prob
            else:
                orig_valid = is_valid_ocr_text_for_language(orig_text, lang)
                if not orig_valid or (rec_prob is not None and orig_prob is not None and rec_prob > orig_prob + 0.05):
                    reg.text = recovered
                    if rec_prob is not None and hasattr(reg, "prob"):
                        reg.prob = rec_prob
                else:
                    try:
                        reg.needs_review = True
                    except AttributeError:
                        pass
                    try:
                        setattr(reg, "_kannimy_needs_review", True)
                    except (AttributeError, TypeError):
                        pass
            continue

        # Fix 2 (ENG empty stub still unresolved): try one edge-border-trimmed crop on clean uniform canvas;
        # accept ONLY when script-valid and rec_prob >= 0.5.
        if is_eng and is_empty and (eff_max_retries is None or retries_used < eff_max_retries):
            tight_x1, tight_y1 = max(0, x1), max(0, y1)
            tight_x2, tight_y2 = min(w_img, x2), min(h_img, y2)
            tight_crop = image_rgb[tight_y1:tight_y2, tight_x1:tight_x2]
            trim = _detect_edge_border_trim_x(tight_crop)
            if trim is not None:
                tx1, tx2 = trim
                trimmed_crop = tight_crop[:, tx1:tx2]
                t_padded, t_ox, t_oy = _make_uniform_padded_canvas(trimmed_crop, border_pad=border_pad)
                t_box = (
                    max(0, t_ox - 2),
                    max(0, t_oy - 2),
                    min(t_padded.shape[1], t_ox + trimmed_crop.shape[1] + 2),
                    min(t_padded.shape[0], t_oy + trimmed_crop.shape[0] + 2),
                )
                retries_used += 1
                t_rec, t_prob = await _call_retry(t_padded, t_box)
                if is_valid_ocr_text_for_language(t_rec, lang) and t_prob is not None and t_prob >= 0.5:
                    print(f"KANNIMY_OCR_TRIM_RECOVERED: {t_rec!r} prob={t_prob}", flush=True)
                    reg.text = t_rec
                    if hasattr(reg, "prob"):
                        reg.prob = t_prob
                    continue

        if is_low_conf:
            try:
                reg.needs_review = True
            except AttributeError:
                pass
            try:
                setattr(reg, "_kannimy_needs_review", True)
            except (AttributeError, TypeError):
                pass
    return merged_regions


def _build_missing_textline_stubs(
    raw_textlines: list[Any],
    ocr_lines: list[Any],
    quad_cls: Any,
) -> list[Any]:
    """Identify detector textlines dropped by OCR (empty text or missing from ocr_lines)."""
    nonempty_boxes: list[tuple[int, int, int, int]] = []
    for ol in ocr_lines:
        txt = str(getattr(ol, "text", "") or "").strip()
        if not txt:
            continue
        pts = np.asarray(getattr(ol, "pts", []), dtype=np.int32)
        if pts.ndim == 2 and pts.shape[0] >= 3:
            nonempty_boxes.append((int(pts[:, 0].min()), int(pts[:, 1].min()), int(pts[:, 0].max()), int(pts[:, 1].max())))

    stubs: list[Any] = []
    for tl in raw_textlines:
        pts = np.asarray(getattr(tl, "pts", []), dtype=np.int32)
        if pts.ndim != 2 or pts.shape[0] < 3:
            continue
        tx1, ty1, tx2, ty2 = int(pts[:, 0].min()), int(pts[:, 1].min()), int(pts[:, 0].max()), int(pts[:, 1].max())
        t_area = max(1, (tx2 - tx1) * (ty2 - ty1))
        covered = False
        for ox1, oy1, ox2, oy2 in nonempty_boxes:
            inter = max(0, min(tx2, ox2) - max(tx1, ox1)) * max(0, min(ty2, oy2) - max(ty1, oy1))
            if inter / float(t_area) >= 0.50:
                covered = True
                break
        if not covered:
            stubs.append(quad_cls(pts, "", 0.85))
    return stubs


def find_missed_speech_bubble_candidates(
    image_rgb: np.ndarray,
    existing_bboxes: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """
    Conservative closed speech-bubble contour recovery for small or colored dialogue balloons
    missed by DBNet (KOR-R4-A01, e.g. small oval '그치...' or saturated red '아빠-♥').

    Detects compact closed white contours (area 900..30000, bbox_fill >= 0.48, no edge touch,
    < 5% overlap with existing detections) containing dark OR saturated colored interior ink
    (ink_ratio 0.025..0.45). Callers MUST require valid Hangul OCR before keeping any candidate!
    """
    import cv2

    h, w = image_rgb.shape[:2]
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    gray = (0.299 * image_rgb[..., 0] + 0.587 * image_rgb[..., 1] + 0.114 * image_rgb[..., 2]).astype(np.uint8)
    ink = (gray < 175) | (hsv[..., 1] > 70)
    white = (gray >= 238) & (hsv[..., 1] < 30)
    border = cv2.dilate((~white).astype(np.uint8), np.ones((3, 3), dtype=np.uint8))
    closed_white = (border == 0).astype(np.uint8)
    n_l, lbls, stats, _ = cv2.connectedComponentsWithStats(closed_white, connectivity=4)

    occ = np.zeros((h, w), dtype=bool)
    for bx1, by1, bx2, by2 in existing_bboxes:
        occ[max(0, by1) : min(h, by2), max(0, bx1) : min(w, bx2)] = True

    cands: list[tuple[int, int, int, int]] = []
    for cid in range(1, n_l):
        cx, cy, cw, ch, carea = [int(v) for v in stats[cid]]
        if carea < 900 or carea > 30000:
            continue
        if cx <= 5 or cy <= 5 or cx + cw >= w - 5 or cy + ch >= h - 5:
            continue
        if cw < 24 or ch < 24 or max(cw / float(ch), ch / float(cw)) > 5.0:
            continue
        comp = lbls == cid
        if float(occ[comp].mean()) > 0.05:
            continue
        pad = 2
        x1, y1, x2, y2 = max(0, cx - pad), max(0, cy - pad), min(w, cx + cw + pad), min(h, cy + ch + pad)
        sub_c = (lbls[y1:y2, x1:x2] == cid).astype(np.uint8) * 255
        ff = 255 - sub_c
        ff_m = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), dtype=np.uint8)
        cv2.floodFill(ff, ff_m, (0, 0), 0)
        holes = (ff == 255) & ink[y1:y2, x1:x2]
        hole_px = int(holes.sum())
        if hole_px < 40:
            continue
        ink_ratio = hole_px / float(max(1, carea + hole_px))
        if ink_ratio < 0.025 or ink_ratio > 0.45:
            continue
        b_area = int(((sub_c > 0) | holes).sum())
        if (b_area / float(max(1, cw * ch))) < 0.48:
            continue
        ys, xs = np.where(holes)
        # Drop tiny detached punctuation-only bands (e.g. 2px-tall '...' far below '그치') from the
        # OCR crop box so aspect ratio stays true horizontal/vertical; orphan-ink inpainting still erases them!
        row_has_ink = holes.any(axis=1)
        bands: list[tuple[int, int]] = []
        b_start: int | None = None
        for r_i, fl in enumerate(row_has_ink):
            if fl and b_start is None:
                b_start = r_i
            elif not fl and b_start is not None:
                bands.append((b_start, r_i))
                b_start = None
        if b_start is not None:
            bands.append((b_start, len(row_has_ink)))
        # Merge bands separated by tiny intra-glyph gaps (< 6px), then keep only text-sized bands (>= 8px).
        m_bands: list[tuple[int, int]] = []
        for by_s, by_e in bands:
            if m_bands and (by_s - m_bands[-1][1]) < 6:
                m_bands[-1] = (m_bands[-1][0], by_e)
            else:
                m_bands.append((by_s, by_e))
        kept_bands = [(s, e) for s, e in m_bands if (e - s) >= 8]
        if kept_bands:
            y_lo, y_hi = kept_bands[0][0], kept_bands[-1][1]
            holes_main = np.zeros_like(holes)
            holes_main[y_lo:y_hi, :] = holes[y_lo:y_hi, :]
            if holes_main.any():
                ys, xs = np.where(holes_main)
        ix1, iy1, ix2, iy2 = x1 + int(xs.min()), y1 + int(ys.min()), x1 + int(xs.max()) + 1, y1 + int(ys.max()) + 1
        if (ix2 - ix1) < 12 or (iy2 - iy1) < 12:
            continue
        cands.append((ix1, iy1, ix2, iy2))
    return cands


def _poly_is_axis_aligned(pts: np.ndarray, max_tilt_deg: float = 15.0) -> bool:
    if pts.ndim != 2 or pts.shape[0] < 3:
        return False
    p0, p1 = pts[0].astype(np.float64), pts[1].astype(np.float64)
    dx, dy = abs(p1[0] - p0[0]), abs(p1[1] - p0[1])
    if dx + dy < 1e-6:
        return True
    angle = float(np.degrees(np.arctan2(dy, dx)))
    return angle <= max_tilt_deg or abs(90.0 - angle) <= max_tilt_deg


def _contiguous_barrier_runs(covs: np.ndarray, offset: int, adj_dark_min: float, peak_dark_min: float) -> list[tuple[int, int]]:
    """Return separate contiguous runs of >= 2 indices meeting adj_dark_min with at least one >= peak_dark_min."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for idx in range(len(covs)):
        if float(covs[idx]) >= adj_dark_min:
            if start is None:
                start = idx
        elif start is not None:
            if (idx - start) >= 2 and float(covs[start:idx].max()) >= peak_dark_min:
                runs.append((offset + start, offset + idx))
            start = None
    if start is not None and (len(covs) - start) >= 2 and float(covs[start:].max()) >= peak_dark_min:
        runs.append((offset + start, offset + len(covs)))
    return runs


def _find_barrier_candidates_in_gap(
    gray: np.ndarray,
    a_pts: np.ndarray,
    b_pts: np.ndarray,
    *,
    min_gap_px: int = 8,
    min_overlap_px: int = 12,
    min_overlap_ratio: float = 0.60,
    dark_thresh: int = 128,
    adj_dark_min: float = 0.85,
    peak_dark_min: float = 0.95,
) -> list[tuple[str, int, int, int, int]]:
    """
    Detect individual contiguous dark barrier runs inside the gap between two axis-aligned textlines.
    Returns list of (axis, b_lo, b_hi, ov_lo, ov_hi). Never merges separate runs into one wide barrier.
    """
    if not (_poly_is_axis_aligned(a_pts) and _poly_is_axis_aligned(b_pts)):
        return []
    h, w = gray.shape[:2]
    ax1, ay1, ax2, ay2 = int(a_pts[:, 0].min()), int(a_pts[:, 1].min()), int(a_pts[:, 0].max()), int(a_pts[:, 1].max())
    bx1, by1, bx2, by2 = int(b_pts[:, 0].min()), int(b_pts[:, 1].min()), int(b_pts[:, 0].max()), int(b_pts[:, 1].max())
    cands: list[tuple[str, int, int, int, int]] = []

    xg1, xg2 = min(ax2, bx2), max(ax1, bx1)
    if (xg2 - xg1) >= min_gap_px:
        y_lo, y_hi = max(0, max(ay1, by1)), min(h, min(ay2, by2))
        ov = y_hi - y_lo
        min_h = max(1, min(ay2 - ay1, by2 - by1))
        if ov >= min_overlap_px and (ov / float(min_h)) >= min_overlap_ratio:
            sx1, sx2 = max(0, xg1 + 1), min(w, xg2 - 1)
            if sx2 - sx1 >= 2:
                covs = (gray[y_lo:y_hi, sx1:sx2] < dark_thresh).mean(axis=0)
                for r_lo, r_hi in _contiguous_barrier_runs(covs, sx1, adj_dark_min, peak_dark_min):
                    cands.append(("v", r_lo, r_hi, y_lo, y_hi))

    yg1, yg2 = min(ay2, by2), max(ay1, by1)
    if (yg2 - yg1) >= min_gap_px:
        x_lo, x_hi = max(0, max(ax1, bx1)), min(w, min(ax2, bx2))
        ov = x_hi - x_lo
        min_w = max(1, min(ax2 - ax1, bx2 - bx1))
        if ov >= min_overlap_px and (ov / float(min_w)) >= min_overlap_ratio:
            sy1, sy2 = max(0, yg1 + 1), min(h, yg2 - 1)
            if sy2 - sy1 >= 2:
                covs = (gray[sy1:sy2, x_lo:x_hi] < dark_thresh).mean(axis=1)
                for r_lo, r_hi in _contiguous_barrier_runs(covs, sy1, adj_dark_min, peak_dark_min):
                    cands.append(("h", r_lo, r_hi, x_lo, x_hi))
    return cands


def _barrier_spans_whole_partition(
    cc_labels: np.ndarray,
    cc_stats: np.ndarray,
    axis: str,
    b_lo: int,
    b_hi: int,
    ov_lo: int,
    ov_hi: int,
    bounds: list[tuple[int, int, int, int]],
    *,
    ext_margin_px: int = 16,
    span_cov_min: float = 0.85,
) -> bool:
    """
    Verify the barrier belongs to a continuous structural border (not a 2px text underline or a
    short local segment extrapolated across unrelated polygons):
    1. Connected dark component must extend >= ext_margin_px beyond BOTH ends of (ov_lo, ov_hi).
    2. Component must cover >= span_cov_min of the full partition span across ALL polygons in group.
    3. Component pixels must not overlap any polygon bbox in the partition.
    """
    if axis == "v":
        patch = cc_labels[ov_lo:ov_hi, b_lo:b_hi]
        span_lo = min(b[1] for b in bounds)
        span_hi = max(b[3] for b in bounds)
    else:
        patch = cc_labels[b_lo:b_hi, ov_lo:ov_hi]
        span_lo = min(b[0] for b in bounds)
        span_hi = max(b[2] for b in bounds)
    ids, counts = np.unique(patch[patch > 0], return_counts=True)
    if ids.size == 0:
        return False
    # Inspect candidate components ordered by pixel count inside the detected barrier strip.
    order = np.argsort(-counts)
    h, w = cc_labels.shape[:2]
    for k in order[:3]:
        cid = int(ids[k])
        bx = int(cc_stats[cid, 0])
        by = int(cc_stats[cid, 1])
        bw = int(cc_stats[cid, 2])
        bh = int(cc_stats[cid, 3])
        if axis == "v":
            cc_lo, cc_hi = by, by + bh
        else:
            cc_lo, cc_hi = bx, bx + bw
        if cc_lo > (ov_lo - ext_margin_px) or cc_hi < (ov_hi + ext_margin_px):
            continue
        # Restrict the component to a narrow corridor around the detected wall (allows gentle
        # balloon curvature up to +-10px) so connected hair/panel frames elsewhere cannot fake span
        # coverage or falsely trigger polygon-intersection rejections (e.g. p004-r009).
        s_lo, s_hi = max(0, span_lo), min(h if axis == "v" else w, span_hi)
        if s_hi <= s_lo:
            continue
        corridor_pad = 10
        c_lo = max(0, b_lo - corridor_pad)
        c_hi = min(w if axis == "v" else h, b_hi + corridor_pad)
        if axis == "v":
            corr_sub = cc_labels[:, c_lo:c_hi] == cid
            row_hit = corr_sub.any(axis=1)
            ys_hit = np.where(row_hit)[0]
            if ys_hit.size == 0 or int(ys_hit[0]) > (ov_lo - ext_margin_px) or int(ys_hit[-1]) < (ov_hi + ext_margin_px):
                continue
            if float(row_hit[s_lo:s_hi].mean()) < span_cov_min:
                continue
        else:
            corr_sub = cc_labels[c_lo:c_hi, :] == cid
            col_hit = corr_sub.any(axis=0)
            xs_hit = np.where(col_hit)[0]
            if xs_hit.size == 0 or int(xs_hit[0]) > (ov_lo - ext_margin_px) or int(xs_hit[-1]) < (ov_hi + ext_margin_px):
                continue
            if float(col_hit[s_lo:s_hi].mean()) < span_cov_min:
                continue
        # Ensure no polygon inside the region intersects the detected barrier strip itself.
        hits_strip = False
        for qx1, qy1, qx2, qy2 in bounds:
            if axis == "v":
                ix1, ix2 = max(b_lo, qx1), min(b_hi, qx2)
                iy1, iy2 = max(0, qy1), min(h, qy2)
            else:
                ix1, ix2 = max(0, qx1), min(w, qx2)
                iy1, iy2 = max(b_lo, qy1), min(b_hi, qy2)
            if ix2 > ix1 and iy2 > iy1 and (cc_labels[iy1:iy2, ix1:ix2] == cid).any():
                hits_strip = True
                break
        if hits_strip:
            continue
        return True
    return False


def _partition_quads_by_barrier(
    gray: np.ndarray,
    quads: list[Any],
    *,
    min_gap_px: int = 8,
    min_overlap_px: int = 12,
    min_overlap_ratio: float = 0.60,
    dark_thresh: int = 128,
    adj_dark_min: float = 0.85,
    peak_dark_min: float = 0.95,
    ext_margin_px: int = 16,
    span_cov_min: float = 0.85,
    _cc_cache: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[list[Any]]:
    """
    Recursively partition a region's OCR Quadrilaterals along verified continuous structural borders.
    Requires both clean two-sided separation AND connected-component span proof so underlines
    and short local segments never trigger false-splits.
    """
    import cv2

    if len(quads) < 2:
        return [quads]
    if _cc_cache is None:
        _, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats((gray < dark_thresh).astype(np.uint8), connectivity=8)
        _cc_cache = (cc_labels, cc_stats)
    cc_labels, cc_stats = _cc_cache

    pts_list = [np.asarray(q.pts, dtype=np.int32) for q in quads]
    bounds = [
        (int(p[:, 0].min()), int(p[:, 1].min()), int(p[:, 0].max()), int(p[:, 1].max()))
        for p in pts_list
    ]
    for i in range(len(quads)):
        for j in range(i + 1, len(quads)):
            cands = _find_barrier_candidates_in_gap(
                gray,
                pts_list[i],
                pts_list[j],
                min_gap_px=min_gap_px,
                min_overlap_px=min_overlap_px,
                min_overlap_ratio=min_overlap_ratio,
                dark_thresh=dark_thresh,
                adj_dark_min=adj_dark_min,
                peak_dark_min=peak_dark_min,
            )
            for axis, b_lo, b_hi, ov_lo, ov_hi in cands:
                mid = (b_lo + b_hi) / 2.0
                left: list[Any] = []
                right: list[Any] = []
                straddles = False
                for k, (qx1, qy1, qx2, qy2) in enumerate(bounds):
                    if axis == "v":
                        if qx2 <= b_hi and not (qx1 < mid < qx2):
                            left.append(quads[k])
                        elif qx1 >= b_lo and not (qx1 < mid < qx2):
                            right.append(quads[k])
                        else:
                            straddles = True
                            break
                    else:
                        if qy2 <= b_hi and not (qy1 < mid < qy2):
                            left.append(quads[k])
                        elif qy1 >= b_lo and not (qy1 < mid < qy2):
                            right.append(quads[k])
                        else:
                            straddles = True
                            break
                if straddles or not left or not right:
                    continue
                if not _barrier_spans_whole_partition(
                    cc_labels,
                    cc_stats,
                    axis,
                    b_lo,
                    b_hi,
                    ov_lo,
                    ov_hi,
                    bounds,
                    ext_margin_px=ext_margin_px,
                    span_cov_min=span_cov_min,
                ):
                    continue
                return _partition_quads_by_barrier(
                    gray,
                    left,
                    min_gap_px=min_gap_px,
                    min_overlap_px=min_overlap_px,
                    min_overlap_ratio=min_overlap_ratio,
                    dark_thresh=dark_thresh,
                    adj_dark_min=adj_dark_min,
                    peak_dark_min=peak_dark_min,
                    ext_margin_px=ext_margin_px,
                    span_cov_min=span_cov_min,
                    _cc_cache=_cc_cache,
                ) + _partition_quads_by_barrier(
                    gray,
                    right,
                    min_gap_px=min_gap_px,
                    min_overlap_px=min_overlap_px,
                    min_overlap_ratio=min_overlap_ratio,
                    dark_thresh=dark_thresh,
                    adj_dark_min=adj_dark_min,
                    peak_dark_min=peak_dark_min,
                    ext_margin_px=ext_margin_px,
                    span_cov_min=span_cov_min,
                    _cc_cache=_cc_cache,
                )
    return [quads]


def _match_region_quads(region_lines: list[Any], ocr_lines: list[Any]) -> list[Any] | None:
    matched: list[Any] = []
    used: set[int] = set()
    ocr_pts = [np.asarray(q.pts, dtype=np.int32) for q in ocr_lines]
    ocr_boxes = [
        (int(p[:, 0].min()), int(p[:, 1].min()), int(p[:, 0].max()), int(p[:, 1].max()))
        if (p.ndim == 2 and p.shape[0] >= 3)
        else (0, 0, 0, 0)
        for p in ocr_pts
    ]
    for raw_ln in region_lines:
        lp = np.asarray(raw_ln, dtype=np.int32)
        if lp.ndim != 2 or lp.shape[0] < 3:
            return None
        found_idx: int | None = None
        for idx, op in enumerate(ocr_pts):
            if idx in used or op.shape != lp.shape:
                continue
            if np.array_equal(op, lp):
                found_idx = idx
                break
        if found_idx is None:
            lx1, ly1, lx2, ly2 = int(lp[:, 0].min()), int(lp[:, 1].min()), int(lp[:, 0].max()), int(lp[:, 1].max())
            la = max(1, (lx2 - lx1) * (ly2 - ly1))
            for idx, (ox1, oy1, ox2, oy2) in enumerate(ocr_boxes):
                if idx in used:
                    continue
                inter = max(0, min(lx2, ox2) - max(lx1, ox1)) * max(0, min(ly2, oy2) - max(ly1, oy1))
                oa = max(1, (ox2 - ox1) * (oy2 - oy1))
                union = max(1, la + oa - inter)
                if inter / float(union) >= 0.99:
                    found_idx = idx
                    break
        if found_idx is None:
            return None
        used.add(found_idx)
        matched.append(ocr_lines[found_idx])
    return matched


def _rebuild_text_block_from_quads(
    group_quads: list[Any],
    total_page_area: float,
    textblock_cls: Any,
) -> Any:
    from collections import Counter

    fg_r = round(float(np.mean([q.fg_r for q in group_quads])))
    fg_g = round(float(np.mean([q.fg_g for q in group_quads])))
    fg_b = round(float(np.mean([q.fg_b for q in group_quads])))
    bg_r = round(float(np.mean([q.bg_r for q in group_quads])))
    bg_g = round(float(np.mean([q.bg_g for q in group_quads])))
    bg_b = round(float(np.mean([q.bg_b for q in group_quads])))

    dirs = [getattr(q, "direction", "h") for q in group_quads]
    top2 = Counter(dirs).most_common(2)
    if len(top2) == 1:
        majority_dir = top2[0][0]
    elif top2[0][1] == top2[1][1]:
        max_ar = -100.0
        majority_dir = top2[0][0]
        for q in group_quads:
            ar = float(getattr(q, "aspect_ratio", 1.0) or 1.0)
            if ar > max_ar:
                max_ar = ar
                majority_dir = getattr(q, "direction", "h")
            if ar > 0 and (1.0 / ar) > max_ar:
                max_ar = 1.0 / ar
                majority_dir = getattr(q, "direction", "h")
    else:
        majority_dir = top2[0][0]

    if majority_dir == "h":
        ordered = sorted(group_quads, key=lambda q: float(q.centroid[1]))
    elif majority_dir == "v":
        ordered = sorted(group_quads, key=lambda q: -float(q.centroid[0]))
    else:
        ordered = list(group_quads)

    total_logprobs = 0.0
    for q in ordered:
        prob = max(float(getattr(q, "prob", 1.0)), 1e-12)
        total_logprobs += float(np.log(prob)) * float(getattr(q, "area", 1.0))
    total_logprobs /= max(1.0, total_page_area)

    font_size = int(min(q.font_size for q in ordered))
    angle = float(np.rad2deg(np.mean([q.angle for q in ordered])) - 90.0)
    if abs(angle) < 3.0:
        angle = 0.0
    lines = [q.pts for q in ordered]
    texts = [q.text for q in ordered]
    dir_name = "horizontal" if majority_dir == "h" else ("vertical" if majority_dir == "v" else "auto")
    return textblock_cls(
        lines,
        texts,
        font_size=font_size,
        angle=angle,
        prob=float(np.exp(total_logprobs)),
        fg_color=(fg_r, fg_g, fg_b),
        bg_color=(bg_r, bg_g, bg_b),
        direction=dir_name,
    )


def _split_regions_across_barriers(
    image_rgb: np.ndarray,
    merged_regions: list[Any],
    ocr_lines: list[Any],
    *,
    textblock_cls: Any,
    min_gap_px: int = 8,
    min_overlap_px: int = 12,
    min_overlap_ratio: float = 0.60,
    dark_thresh: int = 128,
    adj_dark_min: float = 0.85,
    peak_dark_min: float = 0.95,
) -> list[Any]:
    """
    Post-merge CPU guard preventing image-blind upstream textline_merge from joining text across
    solid speech-balloon borders (TASK-KANNIMY-003 / A2: e.g. p004-r009 merging outside SFX '아').
    Reuses existing OCR Quadrilaterals (zero extra GPU OCR) and recomputes all TextBlock attributes.
    """
    if not merged_regions or not ocr_lines:
        return list(merged_regions)
    if image_rgb.ndim == 3:
        gray = (
            0.299 * image_rgb[..., 0].astype(np.float32)
            + 0.587 * image_rgb[..., 1].astype(np.float32)
            + 0.114 * image_rgb[..., 2].astype(np.float32)
        ).astype(np.uint8)
    else:
        gray = image_rgb.astype(np.uint8)

    total_page_area = float(sum(float(getattr(q, "area", 1.0)) for q in ocr_lines)) or 1.0
    out: list[Any] = []
    split_events = 0
    for reg in merged_regions:
        raw_lines = getattr(reg, "lines", None)
        if raw_lines is None or len(raw_lines) < 2:
            out.append(reg)
            continue
        quads = _match_region_quads(list(raw_lines), ocr_lines)
        if not quads or len(quads) < 2:
            out.append(reg)
            continue
        groups = _partition_quads_by_barrier(
            gray,
            quads,
            min_gap_px=min_gap_px,
            min_overlap_px=min_overlap_px,
            min_overlap_ratio=min_overlap_ratio,
            dark_thresh=dark_thresh,
            adj_dark_min=adj_dark_min,
            peak_dark_min=peak_dark_min,
        )
        if len(groups) <= 1:
            out.append(reg)
            continue
        split_events += len(groups) - 1
        for grp in groups:
            out.append(_rebuild_text_block_from_quads(grp, total_page_area, textblock_cls))
    if split_events:
        print(f"KANNIMY_BARRIER_SPLIT_COUNT: {split_events}", flush=True)
    return out


async def run_ocr_and_merge(
    image_rgb: np.ndarray,
    textlines: list[Any],
    config: Any,
    *,
    device: str = "cuda",
    upstream_path: str | None = None,
    verbose: bool = False,
    source_language: str = "",
    debug_ocr_dir: Any | None = None,
    debug_page_id: str = "",
) -> list[Any]:
    """Run upstream multilingual OCR (48px), textline merge, and targeted KOR recovery/re-check."""
    add_upstream_to_syspath(upstream_path)
    from manga_translator.ocr import dispatch as dispatch_ocr
    from manga_translator.textline_merge import dispatch as dispatch_textline_merge
    from manga_translator.utils import Quadrilateral, TextBlock

    ocr_lines = await dispatch_ocr(
        config.ocr.ocr,
        image_rgb,
        textlines,
        config.ocr,
        device,
        verbose,
    )
    ocr_lines = list(ocr_lines or [])

    async def _reocr_padded_crop_with_prob(padded_rgb: np.ndarray, box: tuple[int, int, int, int]) -> tuple[str, float | None]:
        bx1, by1, bx2, by2 = box
        pts = np.array([[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]], dtype=np.int32)
        quads = [Quadrilateral(pts, "", 1.0)]
        res = await dispatch_ocr(config.ocr.ocr, padded_rgb, quads, config.ocr, device, verbose)
        if not res:
            return "", None
        q = res[0]
        txt = str(getattr(q, "text", "") or "")
        prob_raw = getattr(q, "prob", None)
        prob_val = float(prob_raw) if prob_raw is not None else None
        return txt, prob_val

    async def _reocr_padded_crop(padded_rgb: np.ndarray, box: tuple[int, int, int, int]) -> str:
        txt, _ = await _reocr_padded_crop_with_prob(padded_rgb, box)
        return txt

    lang_up = str(source_language or "").strip().upper()
    non_kor_retries_left = 5

    # KOR-R1-A02 / C6: Recover empty/dropped detector textlines BEFORE textline_merge
    # (unlimited Hangul recovery for KOR; capped budget=5 script-validated retry for other languages).
    if textlines:
        stubs = _build_missing_textline_stubs(textlines, ocr_lines, Quadrilateral)
        if stubs:
            if lang_up == "KOR":
                stubs = await recover_empty_ocr_regions(
                    image_rgb, stubs, source_language="KOR", ocr_crop_fn=_reocr_padded_crop
                )
            else:
                # Track budget spent so pre-merge + post-merge share one per-page retry cap (C6).
                _pre_used = 0
                async def _counted_pre_retry(padded_rgb: np.ndarray, box: tuple[int, int, int, int]) -> tuple[str, float | None]:
                    nonlocal _pre_used
                    _pre_used += 1
                    return await _reocr_padded_crop_with_prob(padded_rgb, box)

                stubs = await recover_empty_ocr_regions(
                    image_rgb,
                    stubs,
                    source_language=lang_up or "ENG",
                    ocr_crop_fn=_counted_pre_retry,
                    max_retries=non_kor_retries_left,
                    allow_low_conf_retry=True,
                )
                non_kor_retries_left = max(0, non_kor_retries_left - _pre_used)
            recovered = [s for s in stubs if str(getattr(s, "text", "") or "").strip()]
            if recovered:
                tag = "KANNIMY_KOR_EMPTY_OCR_RECOVERED" if lang_up == "KOR" else "KANNIMY_OCR_EMPTY_RECOVERED"
                print(f"{tag}: {len(recovered)}/{len(stubs)}", flush=True)
                ocr_lines.extend(recovered)

    # KOR-R4-A01: Recover small/colored closed speech bubbles missed completely by DBNet
    # (only retained when padded OCR returns valid Hangul — never erases unverified art!).
    if source_language == "KOR":
        existing_boxes: list[tuple[int, int, int, int]] = []
        for obj in list(textlines or []) + list(ocr_lines):
            pts = np.asarray(getattr(obj, "pts", []), dtype=np.int32)
            if pts.ndim == 2 and pts.shape[0] >= 3:
                existing_boxes.append((int(pts[:, 0].min()), int(pts[:, 1].min()), int(pts[:, 0].max()), int(pts[:, 1].max())))
        bubble_boxes = find_missed_speech_bubble_candidates(image_rgb, existing_boxes)
        if bubble_boxes:
            bubble_stubs = [
                Quadrilateral(
                    np.array([[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]], dtype=np.int32),
                    "",
                    0.90,
                )
                for bx1, by1, bx2, by2 in bubble_boxes
            ]
            bubble_stubs = await recover_empty_ocr_regions(
                image_rgb, bubble_stubs, source_language=source_language, ocr_crop_fn=_reocr_padded_crop
            )
            recovered_bubbles = [s for s in bubble_stubs if str(getattr(s, "text", "") or "").strip()]
            print(f"KANNIMY_KOR_BUBBLE_RECOVERED: {len(recovered_bubbles)}/{len(bubble_boxes)}", flush=True)
            if recovered_bubbles:
                ocr_lines.extend(recovered_bubbles)

    if not ocr_lines:
        return []
    merged = await dispatch_textline_merge(
        ocr_lines,
        image_rgb.shape[1],
        image_rgb.shape[0],
        verbose=verbose,
    )
    if merged:
        import json
        from pathlib import Path

        def _dump_blocks(blocks: list[Any]) -> list[dict[str, Any]]:
            items: list[dict[str, Any]] = []
            for b in blocks:
                raw_lns = getattr(b, "lines", None)
                lns = [np.asarray(ln, dtype=np.int32).tolist() for ln in ([] if raw_lns is None else raw_lns)]
                raw_txts = getattr(b, "texts", None)
                txts = [str(t or "") for t in ([] if raw_txts is None else raw_txts)]
                xy_raw = getattr(b, "xyxy", (0, 0, 0, 0))
                xy = [int(v) for v in xy_raw]
                items.append({
                    "xyxy": xy,
                    "text": str(getattr(b, "text", "") or ""),
                    "texts": txts,
                    "direction": str(getattr(b, "direction", "auto")),
                    "lines": lns,
                })
            return items

        dbg_dir = Path(debug_ocr_dir) if debug_ocr_dir is not None and debug_page_id else None
        if dbg_dir is not None:
            dbg_dir.mkdir(parents=True, exist_ok=True)
            (dbg_dir / f"{debug_page_id}_ocr_pre_split.json").write_text(
                json.dumps({"page_id": debug_page_id, "blocks": _dump_blocks(list(merged))}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        merged = _split_regions_across_barriers(
            image_rgb,
            list(merged),
            ocr_lines,
            textblock_cls=TextBlock,
        )
        if dbg_dir is not None:
            (dbg_dir / f"{debug_page_id}_ocr_post_split.json").write_text(
                json.dumps({"page_id": debug_page_id, "blocks": _dump_blocks(list(merged))}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    if merged:
        if lang_up == "KOR":
            async def _reocr_horizontal(boxes: list[tuple[int, int, int, int]]) -> list[str]:
                pad = 2
                h_img, w_img = image_rgb.shape[:2]
                quads = []
                for bx1, by1, bx2, by2 in boxes:
                    px1, py1 = max(0, bx1 - pad), max(0, by1 - pad)
                    px2, py2 = min(w_img, bx2 + pad), min(h_img, by2 + pad)
                    pts = np.array([[px1, py1], [px2, py1], [px2, py2], [px1, py2]], dtype=np.int32)
                    quads.append(Quadrilateral(pts, "", 1.0))
                res = await dispatch_ocr(config.ocr.ocr, image_rgb, quads, config.ocr, device, verbose)
                return [str(getattr(q, "text", "") or "") for q in (res or [])]

            merged = await recheck_mislabeled_vertical_hangul(
                image_rgb, merged, source_language=source_language, ocr_lines_fn=_reocr_horizontal
            )
            merged = await recover_empty_ocr_regions(
                image_rgb, merged, source_language=source_language, ocr_crop_fn=_reocr_padded_crop
            )
        elif non_kor_retries_left > 0:
            merged = await recover_empty_ocr_regions(
                image_rgb,
                merged,
                source_language=lang_up or "ENG",
                ocr_crop_fn=_reocr_padded_crop_with_prob,
                max_retries=non_kor_retries_left,
                allow_low_conf_retry=True,
            )
    return merged
