"""Explicit opt-in per-region source preservation overrides (kannimy-render-overrides/1.0)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from ..contracts import RegionRecord, RegionsArtifact
from ..workspace import _is_reparse_point, compute_sha256

RENDER_OVERRIDES_SCHEMA_VERSION = "kannimy-render-overrides/1.0"
PreserveReason = Literal[
    "cover_credit",
    "decorative_mark",
    "background_sign",
    "embedded_artwork_text",
    "known_ocr_error",
]


class RenderOverrideEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    region_id: str = Field(min_length=1)
    action: Literal["preserve_source"] = "preserve_source"
    reason: PreserveReason
    note: str = Field(min_length=1)


class RenderOverridesFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["kannimy-render-overrides/1.0"] = RENDER_OVERRIDES_SCHEMA_VERSION
    artifact_sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    output_ns: str = ""
    regions: list[RenderOverrideEntry] = Field(min_length=1)


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON key in render overrides: {k!r}.")
        obj[k] = v
    return obj


def load_render_overrides(
    path: str | Path,
    artifact: RegionsArtifact,
    *,
    output_ns: str | None = None,
) -> tuple[dict[str, RenderOverrideEntry], str]:
    """
    Strictly load and validate a kannimy-render-overrides/1.0 file against regions.json and namespace.
    Returns (overrides_by_region_id, overrides_file_sha256).
    """
    p = Path(path)
    if _is_reparse_point(p) or not p.is_file():
        raise ValueError(f"Render overrides file missing or invalid (symlink/reparse rejected): {p}")
    raw_text = p.read_text(encoding="utf-8")
    try:
        raw_obj = json.loads(raw_text, object_pairs_hook=_no_duplicate_keys_hook)
        parsed = RenderOverridesFile.model_validate(raw_obj)
    except Exception as exc:
        raise ValueError(f"Invalid render overrides file at {p}: {exc}") from exc

    expected_ns = output_ns or ""
    if parsed.output_ns != expected_ns:
        raise ValueError(
            f"Render overrides output_ns mismatch: file='{parsed.output_ns}' != target='{expected_ns}'."
        )
    if parsed.artifact_sha256.lower() != str(artifact.artifact_sha256).lower():
        raise ValueError(
            f"Render overrides artifact_sha256 mismatch: file='{parsed.artifact_sha256}' "
            f"!= artifact='{artifact.artifact_sha256}'."
        )

    region_map: dict[str, RegionRecord] = {r.region_id: r for r in artifact.regions}
    overrides: dict[str, RenderOverrideEntry] = {}
    for entry in parsed.regions:
        if entry.region_id in overrides:
            raise ValueError(f"Duplicate region_id in render overrides: '{entry.region_id}'.")
        rec = region_map.get(entry.region_id)
        if rec is None:
            raise ValueError(f"Render override references unknown region_id: '{entry.region_id}'.")
        if (
            rec.ocr_empty
            or not rec.source_text.strip()
            or not getattr(rec, "translation_required", True)
            or rec.inpaint_method == "skipped_page_number"
        ):
            raise ValueError(
                f"Render override cannot target already-skipped/empty region_id: '{entry.region_id}'."
            )
        overrides[entry.region_id] = entry

    return overrides, compute_sha256(p)


def build_restoration_mask(
    region: RegionRecord,
    img_h: int,
    img_w: int,
    *,
    expand_px: int = 2,
) -> np.ndarray:
    """
    Build a binary restoration mask for copying verified source pixels back onto clean canvas.
    Prefers valid polygons (mildly dilated by `expand_px` to cover inpaint feathering),
    falling back to bbox_xyxy only if no valid polygon is available.
    """
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    used_poly = False
    for raw in getattr(region, "polygons", None) or []:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] != 2 or not np.all(np.isfinite(arr)):
            continue
        if abs(cv2.contourArea(arr)) < 1.0:
            continue
        pts = np.round(arr).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
        used_poly = True
    if not used_poly:
        x1, y1, x2, y2 = region.bbox_xyxy
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(img_w, x2), min(img_h, y2)
        if cx2 <= cx1 or cy2 <= cy1:
            raise ValueError(f"Degenerate bbox for preserved region '{region.region_id}'.")
        mask[cy1:cy2, cx1:cx2] = 1
    if expand_px > 0:
        kernel = np.ones((2 * expand_px + 1, 2 * expand_px + 1), dtype=np.uint8)
        mask = cv2.dilate(mask, kernel)
    return mask.astype(bool)


def apply_source_preservations(
    canvas: Image.Image,
    source_image: Image.Image,
    page_regions: list[RegionRecord],
    preserved_overrides: dict[str, RenderOverrideEntry],
    *,
    source_page_sha256: str = "",
) -> tuple[set[str], list[dict[str, Any]], np.ndarray]:
    """
    Restore exact verified source pixels for explicitly preserved regions onto `canvas` in place.
    Fails closed if any restoration mask overlaps a non-preserved active region.
    Returns (preserved_region_ids, audit_entries, restoration_union_mask).
    """
    img_w, img_h = canvas.size
    if source_image.size != (img_w, img_h):
        raise ValueError(
            f"Source image size {source_image.size} != clean image size {(img_w, img_h)}; cannot preserve source pixels."
        )

    union_mask = np.zeros((img_h, img_w), dtype=bool)
    preserved_regs = [r for r in page_regions if r.region_id in preserved_overrides]
    if not preserved_regs:
        return set(), [], union_mask

    other_active_regs = [
        r
        for r in page_regions
        if r.region_id not in preserved_overrides
        and not r.ocr_empty
        and bool(r.source_text.strip())
        and bool(getattr(r, "translation_required", True))
        and r.inpaint_method != "skipped_page_number"
    ]

    canvas_arr = np.asarray(canvas.convert("RGB"), dtype=np.uint8).copy()
    source_arr = np.asarray(source_image.convert("RGB"), dtype=np.uint8)
    audit_entries: list[dict[str, Any]] = []
    preserved_ids: set[str] = set()

    for reg in preserved_regs:
        mask = build_restoration_mask(reg, img_h, img_w, expand_px=2)
        if not np.any(mask):
            raise ValueError(f"Restoration mask is empty for preserved region '{reg.region_id}'.")

        # Fail closed if restoring source pixels would overwrite or bleed into another active region
        for other in other_active_regs:
            other_mask = build_restoration_mask(other, img_h, img_w, expand_px=0)
            if np.any(mask & other_mask):
                raise ValueError(
                    f"Preserved region '{reg.region_id}' restoration mask overlaps active non-preserved region "
                    f"'{other.region_id}'. Inspect visually and declare preservation explicitly for both or fix layout."
                )

        canvas_arr[mask] = source_arr[mask]
        union_mask |= mask
        entry = preserved_overrides[reg.region_id]
        mask_sha = hashlib.sha256(np.packbits(mask.astype(np.uint8)).tobytes()).hexdigest()
        audit_entries.append({
            "region_id": reg.region_id,
            "page_id": reg.page_id,
            "action": entry.action,
            "reason": entry.reason,
            "note": entry.note,
            "source_text": reg.source_text,
            "source_page_sha256": source_page_sha256,
            "restoration_mask_sha256": mask_sha,
            "restored_pixels": int(mask.sum()),
        })
        preserved_ids.add(reg.region_id)

    canvas.paste(Image.fromarray(canvas_arr))
    return preserved_ids, audit_entries, union_mask
