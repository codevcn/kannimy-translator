"""Deterministic reading-order sorting, stable region IDs, and strict artifact integrity (C6, T1-B03)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..contracts import ReadingDirection, ReadingLayout, RegionRecord, RegionsArtifact
from ..workspace import compute_sha256, ensure_within_dir
from .reading_layout import is_margin_page_number, resolve_reading_layout, sort_four_koma_candidates


class ArtifactIntegrityError(ValueError):
    """Raised when regions.json or its referenced clean/mask artifacts fail integrity checks."""


@dataclass(frozen=True)
class RawRegionCandidate:
    bbox_xyxy: tuple[int, int, int, int]
    polygons: list[list[list[int]]]
    angle: float = 0.0
    source_text: str = ""
    ocr_confidence: float | None = None
    direction: str = "auto"
    font_size_hint: int | None = None
    fg_color_rgb: tuple[int, int, int] = (0, 0, 0)
    bg_color_rgb: tuple[int, int, int] = (255, 255, 255)
    inpaint_method: str = "lama_large"
    inpaint_reason: str = ""
    semantic_role: str | None = None
    speaker_hint: str | None = None
    translation_required: bool = True


def _center(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def sort_region_candidates(
    candidates: Sequence[RawRegionCandidate],
    direction: ReadingDirection = "rtl",
    *,
    row_tolerance_px: float | None = None,
) -> list[RawRegionCandidate]:
    if not candidates:
        return []

    if direction == "ttb":
        return sorted(
            candidates,
            key=lambda c: (c.bbox_xyxy[1], c.bbox_xyxy[0], c.bbox_xyxy[3], c.bbox_xyxy[2]),
        )

    heights = [max(1, c.bbox_xyxy[3] - c.bbox_xyxy[1]) for c in candidates]
    tol = row_tolerance_px if row_tolerance_px is not None else max(18.0, min(heights) * 0.65)
    by_y = sorted(candidates, key=lambda c: (_center(c.bbox_xyxy)[1], c.bbox_xyxy[1], c.bbox_xyxy[0]))

    bands: list[list[RawRegionCandidate]] = []
    for cand in by_y:
        cy = _center(cand.bbox_xyxy)[1]
        if not bands:
            bands.append([cand])
            continue
        band_cy = sum(_center(x.bbox_xyxy)[1] for x in bands[-1]) / len(bands[-1])
        if abs(cy - band_cy) <= tol:
            bands[-1].append(cand)
        else:
            bands.append([cand])

    ordered: list[RawRegionCandidate] = []
    for band in bands:
        if direction == "rtl":
            band_sorted = sorted(band, key=lambda c: (-_center(c.bbox_xyxy)[0], c.bbox_xyxy[1], c.bbox_xyxy[0]))
        else:
            band_sorted = sorted(band, key=lambda c: (_center(c.bbox_xyxy)[0], c.bbox_xyxy[1], c.bbox_xyxy[0]))
        ordered.extend(band_sorted)
    return ordered


def assign_page_region_ids(
    page_index: int,
    candidates: Sequence[RawRegionCandidate],
    direction: ReadingDirection = "rtl",
    *,
    reading_order_offset: int = 0,
    row_tolerance_px: float | None = None,
    reading_layout: ReadingLayout | str = "standard",
    series_tags: Sequence[str] | None = None,
    rgb_image: Any | None = None,
) -> list[RegionRecord]:
    page_id = f"p{page_index + 1:03d}"
    eff_layout = resolve_reading_layout(reading_layout, tags=series_tags, rgb_image=rgb_image)
    if eff_layout == "four_koma" and rgb_image is not None and direction != "ttb":
        ordered = sort_four_koma_candidates(candidates, direction=direction, rgb_image=rgb_image)
    else:
        ordered = sort_region_candidates(candidates, direction=direction, row_tolerance_px=row_tolerance_px)
    records: list[RegionRecord] = []
    for r_idx, cand in enumerate(ordered):
        text_clean = cand.source_text.strip()
        norm_dir = cand.direction if cand.direction in ("h", "v", "auto") else "auto"
        is_empty = len(text_clean) == 0
        inpaint_method = cand.inpaint_method
        inpaint_reason = cand.inpaint_reason
        semantic_role = cand.semantic_role
        translation_required = cand.translation_required

        if (
            not is_empty
            and rgb_image is not None
            and is_margin_page_number(text_clean, cand.bbox_xyxy, direction=norm_dir, rgb_image=rgb_image)
        ):
            # K2/K5: Preserve OCR text (ocr_empty=False!) while skipping inpainting & translation!
            semantic_role = "page_number"
            inpaint_method = "skipped_page_number"
            inpaint_reason = "margin_page_number_preserved"
            translation_required = False
        elif is_empty:
            inpaint_method = "skipped_empty_ocr"
            inpaint_reason = inpaint_reason or "ocr_empty_needs_review"

        records.append(
            RegionRecord(
                region_id=f"{page_id}-r{r_idx + 1:03d}",
                page_id=page_id,
                page_index=page_index,
                reading_order=reading_order_offset + r_idx,
                bbox_xyxy=cand.bbox_xyxy,
                polygons=cand.polygons,
                angle=cand.angle,
                source_text=text_clean,
                ocr_confidence=cand.ocr_confidence,
                ocr_empty=is_empty,
                needs_review=is_empty,
                direction=norm_dir,  # type: ignore[arg-type]
                font_size_hint=cand.font_size_hint,
                fg_color_rgb=cand.fg_color_rgb,
                bg_color_rgb=cand.bg_color_rgb,
                inpaint_method=inpaint_method,  # type: ignore[arg-type]
                inpaint_reason=inpaint_reason,
                semantic_role=semantic_role,
                speaker_hint=cand.speaker_hint,
                translation_required=translation_required,
            )
        )
    return records


def _build_hash_payload(artifact: RegionsArtifact, *, include_skip_semantics: bool) -> dict[str, Any]:
    regions_payload = []
    for r in artifact.regions:
        item: dict[str, Any] = {
            "region_id": r.region_id,
            "page_id": r.page_id,
            "page_index": r.page_index,
            "reading_order": r.reading_order,
            "bbox_xyxy": list(r.bbox_xyxy),
            "polygons": r.polygons,
            "angle": r.angle,
            "source_text": r.source_text,
            "ocr_empty": r.ocr_empty,
            "needs_review": r.needs_review,
            "direction": r.direction,
            "font_size_hint": r.font_size_hint,
            "fg_color_rgb": list(r.fg_color_rgb),
            "bg_color_rgb": list(r.bg_color_rgb),
            "inpaint_method": r.inpaint_method,
        }
        if include_skip_semantics:
            item["translation_required"] = getattr(r, "translation_required", True)
            item["semantic_role"] = r.semantic_role
            item["inpaint_reason"] = r.inpaint_reason
        regions_payload.append(item)

    return {
        "schema_version": artifact.schema_version,
        "job_id": artifact.job_id,
        "upstream_commit": artifact.upstream_commit,
        "effective_config": artifact.effective_config,
        "series_slug": artifact.series_slug,
        "chapter_id": artifact.chapter_id,
        "source_language": artifact.source_language,
        "reading_direction": artifact.reading_direction,
        "provider": artifact.provider,
        "detector": artifact.detector,
        "ocr": artifact.ocr,
        "inpainter": artifact.inpainter,
        "precision": artifact.precision,
        "pages": [
            {
                "page_id": p.page_id,
                "page_index": p.page_index,
                "source_filename": p.source_filename,
                "source_sha256": p.source_sha256,
                "width": p.width,
                "height": p.height,
                "clean_filename": p.clean_filename,
                "clean_sha256": p.clean_sha256,
                "mask_filename": p.mask_filename,
                "mask_sha256": p.mask_sha256,
                "region_count": p.region_count,
                "flat_bg_regions": p.flat_bg_regions,
                "lama_regions": p.lama_regions,
                "empty_ocr_regions": p.empty_ocr_regions,
            }
            for p in artifact.pages
        ],
        "regions": regions_payload,
    }


def compute_artifact_sha256(artifact: RegionsArtifact) -> str:
    """
    Canonical SHA-256 covering ALL structural, skip-semantics & rendering-relevant fields (T1-B03, KOR-R1-A08):
    provenance, pages (incl. clean/mask hashes), and regions (incl. translation_required, semantic_role, inpaint_reason).
    Excludes only volatile timing_ms and artifact_sha256 itself.
    """
    payload = _build_hash_payload(artifact, include_skip_semantics=True)
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_legacy_artifact_sha256(artifact: RegionsArtifact) -> str:
    """Legacy pre-KOR-R1-A08 canonical hash used solely to verify untouched TASK-KANNIMY-001 ENG artifacts."""
    payload = _build_hash_payload(artifact, include_skip_semantics=False)
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def stamp_artifact_sha256(artifact: RegionsArtifact) -> RegionsArtifact:
    seen: set[str] = set()
    for r in artifact.regions:
        if r.region_id in seen:
            raise ArtifactIntegrityError(f"Duplicate region_id in RegionsArtifact: {r.region_id}")
        seen.add(r.region_id)
    digest = compute_artifact_sha256(artifact)
    return artifact.model_copy(update={"artifact_sha256": digest})


def verify_artifact_integrity(
    artifact: RegionsArtifact,
    *,
    clean_dir: Path | None = None,
    verify_clean_files: bool = False,
) -> None:
    """
    Recompute artifact_sha256 and validate page/region invariants, bbox bounds, counts,
    and optional clean PNG SHA-256 hashes (T1-B03, KOR-R1-A08).
    """
    if not artifact.artifact_sha256:
        raise ArtifactIntegrityError("RegionsArtifact is missing artifact_sha256.")
    stored = artifact.artifact_sha256.lower()
    expected = compute_artifact_sha256(artifact)
    if expected.lower() != stored:
        # Strict backward compatibility: allow legacy TASK-KANNIMY-001 hash ONLY when NO region
        # carries skip-semantics overrides (so flipping translation_required True->False ALWAYS fails!).
        has_skip_semantics = any(
            getattr(r, "translation_required", True) is False
            or r.semantic_role is not None
            or r.inpaint_method == "skipped_page_number"
            for r in artifact.regions
        )
        legacy_expected = compute_legacy_artifact_sha256(artifact)
        if has_skip_semantics or legacy_expected.lower() != stored:
            raise ArtifactIntegrityError(
                f"RegionsArtifact hash mismatch (tampered or stale): stored={artifact.artifact_sha256}, computed={expected}."
            )

    pages_by_id = {}
    for p in artifact.pages:
        if p.page_id in pages_by_id:
            raise ArtifactIntegrityError(f"Duplicate page_id '{p.page_id}' in RegionsArtifact.")
        pages_by_id[p.page_id] = p

    seen_rids: set[str] = set()
    region_counts: dict[str, int] = {pid: 0 for pid in pages_by_id}
    for r in artifact.regions:
        if r.region_id in seen_rids:
            raise ArtifactIntegrityError(f"Duplicate region_id '{r.region_id}' in RegionsArtifact.")
        seen_rids.add(r.region_id)
        if r.page_id not in pages_by_id:
            raise ArtifactIntegrityError(f"Region '{r.region_id}' references unknown page_id '{r.page_id}'.")
        page = pages_by_id[r.page_id]
        if r.page_index != page.page_index:
            raise ArtifactIntegrityError(
                f"Region '{r.region_id}' page_index ({r.page_index}) != page ({page.page_index})."
            )
        x1, y1, x2, y2 = r.bbox_xyxy
        if x1 < 0 or y1 < 0 or x2 > page.width or y2 > page.height or x2 <= x1 or y2 <= y1:
            raise ArtifactIntegrityError(
                f"Region '{r.region_id}' bbox {r.bbox_xyxy} out of page bounds {page.width}x{page.height}."
            )
        region_counts[r.page_id] += 1

    for pid, page in pages_by_id.items():
        if region_counts[pid] != page.region_count:
            raise ArtifactIntegrityError(
                f"Page '{pid}' region_count ({page.region_count}) != actual regions ({region_counts[pid]})."
            )
        if verify_clean_files:
            if not clean_dir or not page.clean_filename:
                raise ArtifactIntegrityError(f"Missing clean_filename/clean_dir for page '{pid}'.")
            if not page.clean_sha256:
                raise ArtifactIntegrityError(
                    f"Missing required clean_sha256 for page '{pid}' ({page.clean_filename})."
                )
            cpath = ensure_within_dir(clean_dir / page.clean_filename, clean_dir, label=f"clean {page.clean_filename}")
            if not cpath.is_file():
                raise ArtifactIntegrityError(f"Clean image missing: {cpath}")
            actual_sha = compute_sha256(cpath)
            if actual_sha.lower() != page.clean_sha256.lower():
                raise ArtifactIntegrityError(
                    f"Clean image SHA-256 mismatch for {page.clean_filename}: "
                    f"expected {page.clean_sha256}, got {actual_sha}."
                )
