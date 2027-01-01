"""Conservative OpenCV flat-background classifier, filler, and explicit residue cleanup (C7)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import cv2
import numpy as np


_WHITE_CONFIRMATION_RING_WIDTH_PX = 12
_WHITE_CONFIRMATION_FLAT_RATIO_MIN = 0.995


@dataclass(frozen=True)
class FlatBgConfig:
    enabled: bool = True
    color_std_max: float = 8.0
    gradient_p95_max: float = 12.0
    ring_flat_ratio_min: float = 0.96
    inside_bg_ratio_min: float = 0.80
    edge_density_max: float = 0.03
    ring_width_px: int = 4
    color_tolerance: int = 12
    residue_cleanup_enabled: bool = True
    residue_color_min: int = 245
    residue_tolerance: int = 8


@dataclass(frozen=True)
class FlatBgDecision:
    is_flat: bool
    method: str  # "opencv_flat" or "lama_large"
    reason: str
    fill_color_rgb: tuple[int, int, int] | None = None
    ring_color_mad: float = 0.0
    ring_flat_ratio: float = 0.0
    gradient_p95: float = 0.0
    edge_density: float = 0.0


def _robust_mad(samples: np.ndarray) -> float:
    """Maximum per-channel median absolute deviation around median color."""
    if samples.size == 0:
        return float("inf")
    med = np.median(samples, axis=0)
    mad = np.median(np.abs(samples - med), axis=0)
    return float(np.max(mad))


def classify_region_background(
    image_rgb: np.ndarray,
    text_mask: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    *,
    config: FlatBgConfig | None = None,
    neighbor_masks: np.ndarray | None = None,
) -> FlatBgDecision:
    """
    Conservatively decide whether a region sits on a uniform flat background.
    Prioritizes artwork preservation: any uncertainty routes to 'lama_large'.
    """
    cfg = config or FlatBgConfig()
    if not cfg.enabled:
        return FlatBgDecision(False, "lama_large", "flat_bg_disabled")

    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    rw = max(1, cfg.ring_width_px)

    if x1 < 0 or y1 < 0 or x2 > w or y2 > h or x2 <= x1 or y2 <= y1:
        return FlatBgDecision(False, "lama_large", "invalid_bbox_bounds")

    # Require a complete ring inside image boundaries so edges aren't blindly guessed.
    if x1 < rw or y1 < rw or x2 + rw > w or y2 + rw > h:
        return FlatBgDecision(False, "lama_large", "touches_image_border")

    rx1, ry1, rx2, ry2 = x1 - rw, y1 - rw, x2 + rw, y2 + rw
    tile = image_rgb[ry1:ry2, rx1:rx2]
    local_mask = (text_mask[ry1:ry2, rx1:rx2] >= 127).astype(np.uint8)

    if not local_mask.any():
        return FlatBgDecision(False, "lama_large", "empty_mask")

    # Build ring outside the local bbox/mask, excluding any neighboring text masks.
    box_zone = np.zeros(tile.shape[:2], dtype=np.uint8)
    box_zone[rw : rw + (y2 - y1), rw : rw + (x2 - x1)] = 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rw + 1, 2 * rw + 1))
    dilated = cv2.dilate(np.maximum(box_zone, local_mask), kernel)
    ring = (dilated > 0) & (box_zone == 0) & (local_mask == 0)

    if neighbor_masks is not None:
        local_neighbors = neighbor_masks[ry1:ry2, rx1:rx2] >= 127
        if local_neighbors[ring].any():
            return FlatBgDecision(False, "lama_large", "overlapping_neighbor_mask")

    ring_pixels = tile[ring].astype(np.float32)
    if ring_pixels.shape[0] < 16:
        return FlatBgDecision(False, "lama_large", "insufficient_ring_samples")

    med_color = np.median(ring_pixels, axis=0)
    ring_mad = _robust_mad(ring_pixels)
    ring_std = float(np.max(np.std(ring_pixels, axis=0)))

    # Flat ratio: fraction of ring pixels close to median color.
    diffs = np.max(np.abs(ring_pixels - med_color), axis=1)
    ring_flat_ratio = float(np.mean(diffs <= cfg.color_tolerance))

    # Gradient check on the ring (catches smooth gradients & screentones).
    gray = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    grad_p95 = float(np.percentile(grad_mag[ring], 95))

    # Edge density on unmasked pixels inside the box & ring (catches balloon rims / artwork lines).
    edges = cv2.Canny(gray.astype(np.uint8), 50, 150) > 0
    unmasked_ring = ring | ((box_zone > 0) & (local_mask == 0))
    edge_density = float(np.mean(edges[unmasked_ring])) if unmasked_ring.any() else 1.0

    # Check if background color also matches non-masked interior pixels (guards against text right on rim).
    unmasked_inside = (box_zone > 0) & (local_mask == 0)
    if unmasked_inside.any():
        inside_pixels = tile[unmasked_inside].astype(np.float32)
        inside_diffs = np.max(np.abs(inside_pixels - med_color), axis=1)
        inside_bg_ratio = float(np.mean(inside_diffs <= max(cfg.color_tolerance, 24)))
    else:
        inside_bg_ratio = 0.0

    if ring_mad > cfg.color_std_max or ring_std > cfg.color_std_max * 1.5:
        return FlatBgDecision(
            False, "lama_large", "ring_color_variance_high",
            ring_color_mad=ring_mad, ring_flat_ratio=ring_flat_ratio,
            gradient_p95=grad_p95, edge_density=edge_density,
        )
    if ring_flat_ratio < cfg.ring_flat_ratio_min:
        return FlatBgDecision(
            False, "lama_large", "ring_not_uniform",
            ring_color_mad=ring_mad, ring_flat_ratio=ring_flat_ratio,
            gradient_p95=grad_p95, edge_density=edge_density,
        )
    if grad_p95 > cfg.gradient_p95_max:
        # A narrow ring can pick up faint source text fringes on white paper.
        # Recheck with a wider ring only if every other narrow-ring guard passes.
        if (
            rw < _WHITE_CONFIRMATION_RING_WIDTH_PX
            and ring_flat_ratio >= _WHITE_CONFIRMATION_FLAT_RATIO_MIN
            and med_color.min() >= 250
            and edge_density <= cfg.edge_density_max
            and (not unmasked_inside.any() or inside_bg_ratio >= cfg.inside_bg_ratio_min)
        ):
            confirmation = classify_region_background(
                image_rgb,
                text_mask,
                bbox_xyxy,
                config=replace(
                    cfg,
                    ring_width_px=_WHITE_CONFIRMATION_RING_WIDTH_PX,
                    ring_flat_ratio_min=max(cfg.ring_flat_ratio_min, _WHITE_CONFIRMATION_FLAT_RATIO_MIN),
                ),
                neighbor_masks=neighbor_masks,
            )
            narrow_color = tuple(int(round(float(c))) for c in med_color)
            if confirmation.is_flat and confirmation.fill_color_rgb == narrow_color:
                return confirmation
        return FlatBgDecision(
            False, "lama_large", "gradient_detected",
            ring_color_mad=ring_mad, ring_flat_ratio=ring_flat_ratio,
            gradient_p95=grad_p95, edge_density=edge_density,
        )
    if edge_density > cfg.edge_density_max:
        return FlatBgDecision(
            False, "lama_large", "artwork_or_rim_edges_detected",
            ring_color_mad=ring_mad, ring_flat_ratio=ring_flat_ratio,
            gradient_p95=grad_p95, edge_density=edge_density,
        )
    if unmasked_inside.any() and inside_bg_ratio < cfg.inside_bg_ratio_min:
        return FlatBgDecision(
            False, "lama_large", "interior_contains_non_flat_content",
            ring_color_mad=ring_mad, ring_flat_ratio=ring_flat_ratio,
            gradient_p95=grad_p95, edge_density=edge_density,
        )

    fill_rgb = tuple(int(np.clip(round(float(c)), 0, 255)) for c in med_color)
    return FlatBgDecision(
        True,
        "opencv_flat",
        "uniform_flat_background",
        fill_color_rgb=fill_rgb,  # type: ignore[arg-type]
        ring_color_mad=round(ring_mad, 3),
        ring_flat_ratio=round(ring_flat_ratio, 4),
        gradient_p95=round(grad_p95, 3),
        edge_density=round(edge_density, 4),
    )


def apply_flat_background_fill(
    image_rgb: np.ndarray,
    text_mask: np.ndarray,
    fill_color_rgb: tuple[int, int, int],
) -> np.ndarray:
    """
    Fill ONLY pixels strictly inside the approved mask (mask >= 127).
    Never paints over the entire bounding box or untouched artwork pixels.
    """
    out = image_rgb.copy()
    mask_bool = text_mask >= 127
    if mask_bool.any():
        out[mask_bool] = np.array(fill_color_rgb, dtype=np.uint8)
    return out


def clean_balloon_residue_explicit(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    region_polygons: Sequence[Sequence[Sequence[int]]],
    *,
    config: FlatBgConfig | None = None,
) -> tuple[np.ndarray, int]:
    """
    Explicit-mask adaptation of upstream clean_balloon_residue() (inpainting/__init__.py L25-53).

    Unlike upstream, this does NOT depend on region.translation being populated, so it works
    cleanly in Kannimy's decoupled Detect+OCR+Inpaint GPU pass without dummy placeholders.
    Preserves connected artwork and every pixel outside mask >= 127.
    """
    cfg = config or FlatBgConfig()
    if not cfg.residue_cleanup_enabled:
        return image_rgb, 0

    out = image_rgb.copy()
    height, width = out.shape[:2]
    cleaned_count = 0

    for poly_raw in region_polygons:
        poly = np.asarray(poly_raw, dtype=np.int32)
        if poly.ndim != 2 or poly.shape[0] < 3:
            continue
        x, y, w, h = cv2.boundingRect(poly)
        if x < 3 or y < 3 or x + w + 3 > width or y + h + 3 > height:
            continue

        rect = np.s_[y - 3 : y + h + 3, x - 3 : x + w + 3]
        tile = out[rect]
        tile_mask = mask[rect]

        inside = np.zeros(tile.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(inside, poly - np.array([x - 3, y - 3], dtype=np.int32), 1)
        ring = cv2.dilate(inside, np.ones((7, 7), dtype=np.uint8)) > inside
        if not ring.any():
            continue

        color = np.median(tile[ring], axis=0)
        if float(color.min()) < cfg.residue_color_min:
            continue

        tol = cfg.residue_tolerance
        lower = np.clip(color - tol, 0, 255).astype(np.uint8)
        upper = np.clip(color + tol, 0, 255).astype(np.uint8)
        flat = cv2.inRange(tile, lower, upper) != 0
        if float(flat[ring].mean()) < 0.98 or float(flat[inside != 0].mean()) < 0.85:
            continue

        non_flat_inside = (inside != 0) & ~flat
        if not non_flat_inside.any():
            continue

        _, labels, stats, _ = cv2.connectedComponentsWithStats((~flat).astype(np.uint8))
        small = (stats[:, cv2.CC_STAT_WIDTH] <= min(w, h)) & (stats[:, cv2.CC_STAT_HEIGHT] <= min(w, h))
        small[0] = False
        # Never delete components touching outside the polygon OR outside the replacement mask.
        small[labels[(inside == 0) | (tile_mask < 127)]] = False
        to_clean = small[labels]
        if to_clean.any():
            tile[to_clean] = np.clip(np.rint(color), 0, 255).astype(np.uint8)
            cleaned_count += 1

    return out, cleaned_count
