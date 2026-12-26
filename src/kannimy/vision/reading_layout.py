"""General layout-aware reading order (4-koma RTL/mixed panels) and conservative page-number guard (K2, K4, K5)."""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

from ..contracts import ReadingDirection, ReadingLayout

_PAGE_NUM_RE = re.compile(r"^\d{1,4}$")


def _bbox_center(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _has_four_koma_tag(tags: Sequence[str] | None) -> bool:
    if not tags:
        return False
    for t in tags:
        norm = re.sub(r"[\s_\-]+", "", str(t).lower())
        if norm in ("4koma", "fourkoma", "yonkoma"):
            return True
    return False


def _to_gray(rgb_image: np.ndarray) -> np.ndarray:
    if rgb_image.ndim == 2:
        return rgb_image.astype(np.uint8)
    # ITU-R BT.601 luminance without requiring cv2 import for pure unit tests
    return (
        0.299 * rgb_image[..., 0].astype(np.float32)
        + 0.587 * rgb_image[..., 1].astype(np.float32)
        + 0.114 * rgb_image[..., 2].astype(np.float32)
    ).astype(np.uint8)


def _find_runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for idx, flag in enumerate(mask):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            if idx - start >= min_len:
                runs.append((start, idx))
            start = None
    if start is not None and len(mask) - start >= min_len:
        runs.append((start, len(mask)))
    return runs


def _detect_panel_structure(rgb_image: np.ndarray) -> list[dict]:
    """
    Detect horizontal panel-row bands and whether each row splits cleanly into 2 columns
    via a continuous vertical white gutter near the center (never hardcoded to W/2).
    """
    gray = _to_gray(rgb_image)
    h, w = gray.shape[:2]
    # Dark ink pixels (panel borders, art, dark tones)
    ink = gray < 210
    # Determine horizontal content bounds (ignore outer white margins)
    col_ink_any = ink.mean(axis=0) > 0.01
    xs = np.where(col_ink_any)[0]
    if len(xs) < w * 0.25:
        return []
    cx1, cx2 = int(xs[0]), int(xs[-1]) + 1
    content_w = max(1, cx2 - cx1)

    # A row is considered a horizontal gutter if almost no dark ink spans the content width.
    # Use 0.008 so even sparse/white manga panels with thin left/right borders stay active content.
    row_ink = ink[:, cx1:cx2].mean(axis=1)
    is_h_content = row_ink > 0.008
    min_panel_h = max(32, int(h * 0.06))
    raw_rows = _find_runs(is_h_content, min_panel_h)
    if not raw_rows:
        return []

    # Merge tiny slivers separated by thin interior whitespace (< 1.2% of page height)
    min_gutter_h = max(10, int(h * 0.008))
    rows: list[tuple[int, int]] = []
    for y1, y2 in raw_rows:
        if rows and y1 - rows[-1][1] < min_gutter_h:
            rows[-1] = (rows[-1][0], y2)
        else:
            rows.append((y1, y2))

    # For each row band, check for a continuous vertical white gutter near the middle [38%, 62%] of content width.
    search_x1 = cx1 + int(content_w * 0.36)
    search_x2 = cx1 + int(content_w * 0.64)
    min_gutter_w = max(10, int(content_w * 0.010))

    bands: list[dict] = []
    for y1, y2 in rows:
        strip = ink[y1:y2, search_x1:search_x2]
        # True column gutter stays near-empty across >= 98.5% of the row height.
        col_empty = strip.mean(axis=0) < 0.015
        v_runs = _find_runs(col_empty, min_gutter_w)
        split_x: float | None = None
        if v_runs:
            # Pick the widest central vertical gutter.
            best = max(v_runs, key=lambda r: (r[1] - r[0], -abs((r[0] + r[1]) / 2.0 - strip.shape[1] / 2.0)))
            split_x = float(search_x1 + (best[0] + best[1]) / 2.0)
        bands.append({"y1": y1, "y2": y2, "split_x": split_x})

    # Group consecutive 2-column bands into zones; keep full-width bands as standalone zones.
    zones: list[dict] = []
    for b in bands:
        if b["split_x"] is None:
            zones.append({"kind": "full", "y1": b["y1"], "y2": b["y2"], "rows": [b], "split_x": None})
        else:
            if zones and zones[-1]["kind"] == "two_col":
                zones[-1]["y2"] = b["y2"]
                zones[-1]["rows"].append(b)
                # Refine split_x as median across the consecutive 2-column rows
                splits = sorted(r["split_x"] for r in zones[-1]["rows"])
                zones[-1]["split_x"] = splits[len(splits) // 2]
            else:
                zones.append({"kind": "two_col", "y1": b["y1"], "y2": b["y2"], "rows": [b], "split_x": b["split_x"]})
    return zones


def resolve_reading_layout(
    requested: ReadingLayout | str | None,
    *,
    tags: Sequence[str] | None = None,
    rgb_image: np.ndarray | None = None,
) -> str:
    """
    Resolve effective reading layout ('standard' | 'four_koma').
    Explicit user setting ('standard' or 'four_koma') always wins.
    'auto' checks series tags ('4-Koma') and verifies actual 2-column panel geometry when image is available.
    """
    req = str(requested or "standard").strip().lower()
    if req in ("standard", "four_koma"):
        return req
    if req != "auto":
        raise ValueError(f"Unsupported reading_layout: {requested!r}")

    if rgb_image is not None:
        zones = _detect_panel_structure(rgb_image)
        has_3plus_two_col = any(z["kind"] == "two_col" and len(z["rows"]) >= 3 for z in zones)
        if has_3plus_two_col:
            return "four_koma"
        if _has_four_koma_tag(tags) and any(z["kind"] == "two_col" for z in zones):
            return "four_koma"
        return "standard"
    return "four_koma" if _has_four_koma_tag(tags) else "standard"


def _sort_within_panel(items: Sequence, direction: ReadingDirection, *, page_height: int | None = None) -> list:
    """Sort bubbles inside a single panel: RTL (or LTR) column groups, top-to-bottom within each group.

    Additionally handles a delayed bottom-center response bubble sitting strictly below an adjacent
    upper reaction bubble (KOR-R2-A03, e.g. p007 '가 가까워!?' at y=777..885 before '넷' at y=986..1022)
    without breaking stacked right-column narration (e.g. p001, p005 row-4).
    """
    if not items:
        return []
    if len(items) == 1:
        return list(items)

    xs_sorted = sorted(
        items,
        key=lambda c: (-_bbox_center(c.bbox_xyxy)[0] if direction == "rtl" else _bbox_center(c.bbox_xyxy)[0], c.bbox_xyxy[1]),
    )
    groups: list[list] = []
    for cand in xs_sorted:
        cx1, cy1, cx2, cy2 = cand.bbox_xyxy
        cw = max(1, cx2 - cx1)
        placed = False
        for g in groups:
            gx1 = min(x.bbox_xyxy[0] for x in g)
            gx2 = max(x.bbox_xyxy[2] for x in g)
            inter = max(0, min(cx2, gx2) - max(cx1, gx1))
            gw = max(1, gx2 - gx1)
            if inter / float(min(cw, gw)) >= 0.25:
                g.append(cand)
                placed = True
                break
        if not placed:
            groups.append([cand])

    groups.sort(
        key=lambda g: (
            -(sum(_bbox_center(x.bbox_xyxy)[0] for x in g) / len(g))
            if direction == "rtl"
            else (sum(_bbox_center(x.bbox_xyxy)[0] for x in g) / len(g))
        )
    )
    for g in groups:
        g.sort(key=lambda x: (_bbox_center(x.bbox_xyxy)[1], x.bbox_xyxy[0]))

    # Swap a single-bubble group sitting strictly below its next (trailing) group when there is a
    # clear proportional vertical gap (KOR-R3-O02) and the trailing group sits strictly higher in the panel.
    if page_height is not None and page_height > 0:
        gap_threshold = max(12, int(page_height * 0.01))
    else:
        heights = sorted(max(1, x.bbox_xyxy[3] - x.bbox_xyxy[1]) for x in items)
        median_h = heights[len(heights) // 2]
        gap_threshold = max(12, int(median_h * 0.35))
    for idx in range(len(groups) - 1):
        cur_g, nxt_g = groups[idx], groups[idx + 1]
        if len(cur_g) == 1 and cur_g[0].bbox_xyxy[1] > max(x.bbox_xyxy[3] for x in nxt_g) + gap_threshold:
            groups[idx], groups[idx + 1] = nxt_g, cur_g

    ordered: list = []
    for g in groups:
        ordered.extend(g)
    return ordered


def _assign_to_row(cy: float, rows: list[dict]) -> int:
    for idx, r in enumerate(rows):
        if r["y1"] <= cy <= r["y2"]:
            return idx
    # Nearest row if sitting slightly in a gutter / margin
    return min(range(len(rows)), key=lambda i: min(abs(cy - rows[i]["y1"]), abs(cy - rows[i]["y2"])))


def sort_four_koma_candidates(
    candidates: Sequence,
    *,
    direction: ReadingDirection = "rtl",
    rgb_image: np.ndarray | None = None,
) -> list:
    """
    Layout-aware sorting for 4-koma and mixed 2-column + full-width pages.
    - Detects horizontal full-width vs 2-column panel zones from page whitespace gutters.
    - Within a 2-column zone with >= 3 stacked panel rows (true 4-koma):
      reads ALL panels of the leading column (right for RTL) top-to-bottom, THEN the trailing column top-to-bottom.
    - Within a 2-column zone with <= 2 rows (standard 2x2 splash/intro like p001):
      reads row-by-row RTL (right-panel then left-panel for row 1, then row 2).
    - Full-width panel zones read RTL (or LTR) inside that panel.
    """
    if not candidates:
        return []
    if rgb_image is None or direction == "ttb":
        # Fallback geometry-free column check only when image is unavailable
        return list(candidates)

    zones = _detect_panel_structure(rgb_image)
    if not zones:
        return list(candidates)

    # Assign each candidate to its vertical zone
    zone_items: list[list] = [[] for _ in zones]
    for cand in candidates:
        _, cy = _bbox_center(cand.bbox_xyxy)
        z_idx = None
        for i, z in enumerate(zones):
            if z["y1"] <= cy <= z["y2"]:
                z_idx = i
                break
        if z_idx is None:
            z_idx = min(range(len(zones)), key=lambda i: min(abs(cy - zones[i]["y1"]), abs(cy - zones[i]["y2"])))
        zone_items[z_idx].append(cand)

    page_h = int(rgb_image.shape[0])
    ordered: list = []
    for z, items in zip(zones, zone_items):
        if not items:
            continue
        if z["kind"] == "full":
            ordered.extend(_sort_within_panel(items, direction, page_height=page_h))
            continue

        split_x = float(z["split_x"])
        rows = z["rows"]
        # True 4-koma column stack (>= 3 panel rows): column-major (right col top->bottom, then left col top->bottom).
        # 2x2 mixed intro/splash (<= 2 panel rows): row-major RTL.
        if len(rows) >= 3:
            col_order = ("R", "L") if direction == "rtl" else ("L", "R")
            for col in col_order:
                col_items = [
                    c for c in items
                    if ((_bbox_center(c.bbox_xyxy)[0] >= split_x) if col == "R" else (_bbox_center(c.bbox_xyxy)[0] < split_x))
                ]
                by_row: dict[int, list] = {}
                for c in col_items:
                    r_idx = _assign_to_row(_bbox_center(c.bbox_xyxy)[1], rows)
                    by_row.setdefault(r_idx, []).append(c)
                for r_idx in sorted(by_row):
                    ordered.extend(_sort_within_panel(by_row[r_idx], direction, page_height=page_h))
        else:
            by_row = {}
            for c in items:
                r_idx = _assign_to_row(_bbox_center(c.bbox_xyxy)[1], rows)
                by_row.setdefault(r_idx, []).append(c)
            col_order = ("R", "L") if direction == "rtl" else ("L", "R")
            for r_idx in sorted(by_row):
                row_items = by_row[r_idx]
                for col in col_order:
                    cell_items = [
                        c for c in row_items
                        if ((_bbox_center(c.bbox_xyxy)[0] >= split_x) if col == "R" else (_bbox_center(c.bbox_xyxy)[0] < split_x))
                    ]
                    ordered.extend(_sort_within_panel(cell_items, direction, page_height=page_h))
    return ordered


def is_margin_page_number(
    source_text: str,
    bbox_xyxy: tuple[int, int, int, int],
    *,
    direction: str,
    rgb_image: np.ndarray,
) -> bool:
    """
    Conservative page-number guard (K2/K5):
    - Pure ASCII digits (1-4 digits)
    - Horizontal orientation
    - Small height (<= 3% of page height)
    - Outer top (y2 <= 8% H) or bottom (y1 >= 90% H) margin
    - Surrounding margin ring is bright flat whitespace (so in-panel numbers near page edges are NEVER suppressed!)
    """
    txt = source_text.strip()
    if not _PAGE_NUM_RE.fullmatch(txt):
        return False
    # Single ASCII digits (e.g. '8') are frequently taller than wide and labeled direction='v' by upstream (C3).
    if direction == "v" and not re.fullmatch(r"[0-9]", txt):
        return False
    gray = _to_gray(rgb_image)
    h, w = gray.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h or x2 <= x1 or y2 <= y1:
        return False
    box_h = y2 - y1
    if box_h > h * 0.03:
        return False
    in_margin = (y1 >= h * 0.90) or (y2 <= h * 0.08)
    if not in_margin:
        return False

    # Confirm a reliable panel-row envelope exists and the candidate lies strictly OUTSIDE it (A02 fail-closed).
    zones = _detect_panel_structure(rgb_image)
    if not zones:
        return False
    env_y1 = min(z["y1"] for z in zones)
    env_y2 = max(z["y2"] for z in zones)
    if not (y2 <= env_y1 or y1 >= env_y2):
        return False

    # Clamp sampling ring so it does not reach back across the panel border into dark panel ink (C3).
    pad = max(6, min(10, box_h // 4))
    rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
    rx2, ry2 = min(w, x2 + pad), min(h, y2 + pad)
    if env_y2 is not None and y1 >= env_y2:
        ry1 = max(env_y2, ry1)
    if env_y1 is not None and y2 <= env_y1:
        ry2 = min(env_y1, ry2)
    patch = gray[ry1:ry2, rx1:rx2]
    mask = np.ones(patch.shape, dtype=bool)
    ix1, iy1 = x1 - rx1, y1 - ry1
    ix2, iy2 = x2 - rx1, y2 - ry1
    mask[max(0, iy1) : min(patch.shape[0], iy2 + 1), max(0, ix1) : min(patch.shape[1], ix2 + 1)] = False
    ring_px = patch[mask]
    if ring_px.size == 0:
        return False
    return float(ring_px.mean()) >= 245.0 and float((ring_px >= 235).mean()) >= 0.95


def apply_semantic_continuation_order(
    regions: Sequence[dict],
    continuations: dict[str, str] | None,
) -> list[dict]:
    """
    Re-sequence regions using optional Local Agent `continues_from` hints ({child_id: parent_id})
    while preserving immutable region_id values, page boundaries, and relative order of all other regions (KOR-R4-A02).

    A child region declaring `continues_from = parent_id` on the same page is moved directly after
    the end of `parent_id`'s continuation chain. Unknown IDs, cross-page hints, and cycles are ignored safely.
    """
    ordered = sorted(regions, key=lambda r: r["reading_order"])
    if not continuations:
        return ordered

    by_id = {r["region_id"]: r for r in ordered}
    children_map: dict[str, list[str]] = {}
    valid_child_ids: set[str] = set()

    def _has_cycle(child_id: str, parent_id: str) -> bool:
        cur = parent_id
        seen: set[str] = {child_id}
        while cur:
            if cur in seen:
                return True
            seen.add(cur)
            cur = continuations.get(cur, "")
        return False

    for child_id, parent_id in continuations.items():
        if not child_id or not parent_id or child_id == parent_id:
            continue
        if child_id not in by_id or parent_id not in by_id:
            continue
        if by_id[child_id].get("page_id") != by_id[parent_id].get("page_id"):
            continue
        if _has_cycle(child_id, parent_id):
            continue
        children_map.setdefault(parent_id, []).append(child_id)
        valid_child_ids.add(child_id)

    if not valid_child_ids:
        return ordered

    # Preserve original visual order among multiple children of the same parent
    orig_pos = {r["region_id"]: idx for idx, r in enumerate(ordered)}
    for pid in children_map:
        children_map[pid].sort(key=lambda cid: orig_pos[cid])

    result: list[dict] = []
    emitted: set[str] = set()

    def _emit(rid: str) -> None:
        if rid in emitted:
            return
        emitted.add(rid)
        result.append(by_id[rid])
        for cid in children_map.get(rid, []):
            _emit(cid)

    for r in ordered:
        rid = r["region_id"]
        if rid in valid_child_ids:
            continue
        _emit(rid)
    # Fallback safety: emit anything unreached (cannot occur after cycle check)
    for r in ordered:
        if r["region_id"] not in emitted:
            result.append(r)
    return result
