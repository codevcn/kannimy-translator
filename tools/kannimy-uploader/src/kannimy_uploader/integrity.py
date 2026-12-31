"""Standalone integrity & canonical digest verification mirroring kannimy HEAD 6a699c2.

Provenance (re-implemented without importing `kannimy.*`):
- `compute_artifact_sha256` / `compute_legacy_artifact_sha256` / `verify_artifact_integrity`:
  mirrored from `src/kannimy/vision/regions.py` at commit `6a699c22628cd02dee21496b1ec5756f8024bbab`.
- `compute_handoff_revision_sha256` / `parse_chapter_number` / `detect_chapter_gap`:
  mirrored from `src/kannimy/local_agent/continuity.py` at commit `6a699c22628cd02dee21496b1ec5756f8024bbab`.
- `build_restoration_mask` / `verify_render_overrides_on_disk`:
  mirrored from `src/kannimy/rendering/overrides.py` and `src/kannimy/local_agent/continuity.py`
  at commit `6a699c22628cd02dee21496b1ec5756f8024bbab`.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR
import hashlib
import json
from pathlib import Path
import re
from typing import Any
import unicodedata

import cv2
import numpy as np
from PIL import Image

from kannimy_uploader.errors import IntegrityError
from kannimy_uploader.paths import (
    ensure_contained_path,
    is_symlink_or_reparse_point,
    resolve_output_subpath,
    validate_safe_relative_posix_path,
)

MAX_CHAPTER_NUMBER = Decimal("999999999")
MAX_LISTED_GAP_CHAPTERS = 20
SHA256_HEX_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")
ALLOWED_PRESERVE_REASONS = frozenset({
    "cover_credit",
    "decorative_mark",
    "background_sign",
    "embedded_artwork_text",
    "known_ocr_error",
})


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def natural_sort_key(name: str) -> list[int | str]:
    parts = _NATURAL_SPLIT_RE.split(unicodedata.normalize("NFC", name))
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def load_json_no_duplicates(path: Path, *, label: str) -> Any:
    """Read UTF-8 JSON file strictly rejecting duplicate object keys and NaN/Infinity constants."""
    if is_symlink_or_reparse_point(path) or not path.is_file():
        raise IntegrityError(f"Missing or symlink/reparse {label}: {path}")

    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise IntegrityError(f"Duplicate JSON key {k!r} in {label}: {path}")
            obj[k] = v
        return obj

    def _reject_constant(token: str) -> Any:
        raise IntegrityError(f"Disallowed non-standard JSON constant {token!r} in {label}: {path}")

    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_no_dups,
            parse_constant=_reject_constant,
        )
    except IntegrityError:
        raise
    except Exception as exc:
        raise IntegrityError(f"Malformed JSON in {label} ({path}): {exc}") from exc


def parse_chapter_number(raw: Any) -> Decimal:
    """Parse a chapter number strictly as a finite non-negative Decimal."""
    if isinstance(raw, bool):
        raise IntegrityError(f"Invalid chapter number (boolean): {raw!r}")
    cleaned = str(raw if raw is not None else "").strip()
    if not cleaned:
        raise IntegrityError("Chapter number is empty.")
    try:
        num = Decimal(cleaned)
    except InvalidOperation as exc:
        raise IntegrityError(f"Invalid chapter number: {raw!r}") from exc
    if not num.is_finite() or num < 0:
        raise IntegrityError(f"Chapter number must be finite and >= 0: {raw!r}")
    if num > MAX_CHAPTER_NUMBER or num.adjusted() > 9:
        raise IntegrityError(f"Chapter number exceeds safe range (<= {MAX_CHAPTER_NUMBER}): {raw!r}")
    return num


def format_decimal_number(num: Decimal) -> str:
    """Format Decimal chapter number cleanly without trailing zeros or scientific notation."""
    norm = format(num.normalize(), "f")
    if "." in norm:
        norm = norm.rstrip("0").rstrip(".")
    return norm or "0"


def detect_chapter_gap(prev_num: Decimal, next_num: Decimal) -> str | None:
    """Return a GAP_DETECTED warning string if integer chapters are missing strictly between two chapters."""
    if next_num <= prev_num:
        return None
    first_missing = int(prev_num.to_integral_value(rounding=ROUND_FLOOR)) + 1
    last_missing = int(next_num.to_integral_value(rounding=ROUND_CEILING)) - 1
    if last_missing < first_missing:
        return None
    count = last_missing - first_missing + 1
    if count > MAX_LISTED_GAP_CHAPTERS:
        return (
            f"GAP_DETECTED: missing {count} integer chapter(s) from {first_missing} to {last_missing} "
            f"between {format_decimal_number(prev_num)} and {format_decimal_number(next_num)}."
        )
    joined = ", ".join(str(m) for m in range(first_missing, last_missing + 1))
    return (
        f"GAP_DETECTED: missing integer chapter(s) {joined} "
        f"between {format_decimal_number(prev_num)} and {format_decimal_number(next_num)}."
    )


def snapshot_directory_hashes(directory: Path) -> dict[str, str]:
    """Mirror of `kannimy.workspace.snapshot_directory_hashes`, rejecting symlinks/reparse points."""
    root = directory.resolve()
    snapshot: dict[str, str] = {}
    entries = sorted(root.rglob("*"), key=lambda p: natural_sort_key(str(p.relative_to(root))))
    for entry in entries:
        if is_symlink_or_reparse_point(entry):
            raise IntegrityError(f"Symlink/reparse point blocked inside immutable chapter dir: {entry}")
        if entry.is_file():
            rel = entry.relative_to(root).as_posix()
            snapshot[rel] = compute_sha256(entry)
    return snapshot


def compute_input_fingerprint(
    *,
    chapter_snapshot: dict[str, str],
    artifact_sha256: str,
    handoff_revision_sha256: str,
    translated_sha256: dict[str, str],
    render_overrides_sha256: str | None,
    cover_sha256: str | None,
    series_archive_metadata: dict[str, Any] | None = None,
) -> str:
    payload = {
        "chapter_snapshot": chapter_snapshot,
        "artifact_sha256": artifact_sha256.lower(),
        "handoff_revision_sha256": handoff_revision_sha256.lower(),
        "translated_sha256": {k: v.lower() for k, v in sorted(translated_sha256.items())},
        "render_overrides_sha256": render_overrides_sha256.lower() if render_overrides_sha256 else None,
        "cover_sha256": cover_sha256.lower() if cover_sha256 else None,
        "series_archive_metadata": series_archive_metadata or {},
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _build_artifact_hash_payload(artifact: dict[str, Any], *, include_skip_semantics: bool) -> dict[str, Any]:
    regions_payload: list[dict[str, Any]] = []
    for r in artifact.get("regions") or []:
        item: dict[str, Any] = {
            "region_id": r.get("region_id"),
            "page_id": r.get("page_id"),
            "page_index": r.get("page_index"),
            "reading_order": r.get("reading_order"),
            "bbox_xyxy": list(r.get("bbox_xyxy") or []),
            "polygons": r.get("polygons") if r.get("polygons") is not None else [],
            "angle": r.get("angle", 0.0),
            "source_text": r.get("source_text", ""),
            "ocr_empty": r.get("ocr_empty", False),
            "needs_review": r.get("needs_review", False),
            "direction": r.get("direction", "auto"),
            "font_size_hint": r.get("font_size_hint"),
            "fg_color_rgb": list(r.get("fg_color_rgb", [0, 0, 0])),
            "bg_color_rgb": list(r.get("bg_color_rgb", [255, 255, 255])),
            "inpaint_method": r.get("inpaint_method", "lama_large"),
        }
        if include_skip_semantics:
            item["translation_required"] = r.get("translation_required", True)
            item["semantic_role"] = r.get("semantic_role")
            item["inpaint_reason"] = r.get("inpaint_reason", "")
        regions_payload.append(item)

    pages_payload: list[dict[str, Any]] = []
    for p in artifact.get("pages") or []:
        pages_payload.append({
            "page_id": p.get("page_id"),
            "page_index": p.get("page_index"),
            "source_filename": p.get("source_filename"),
            "source_sha256": p.get("source_sha256"),
            "width": p.get("width"),
            "height": p.get("height"),
            "clean_filename": p.get("clean_filename"),
            "clean_sha256": p.get("clean_sha256"),
            "mask_filename": p.get("mask_filename"),
            "mask_sha256": p.get("mask_sha256"),
            "region_count": p.get("region_count"),
            "flat_bg_regions": p.get("flat_bg_regions", 0),
            "lama_regions": p.get("lama_regions", 0),
            "empty_ocr_regions": p.get("empty_ocr_regions", 0),
        })

    return {
        "schema_version": artifact.get("schema_version", "kannimy-regions/1.0"),
        "job_id": artifact.get("job_id", ""),
        "upstream_commit": artifact.get("upstream_commit", ""),
        "effective_config": artifact.get("effective_config") if artifact.get("effective_config") is not None else {},
        "series_slug": artifact.get("series_slug"),
        "chapter_id": artifact.get("chapter_id"),
        "source_language": artifact.get("source_language"),
        "reading_direction": artifact.get("reading_direction"),
        "provider": artifact.get("provider"),
        "detector": artifact.get("detector"),
        "ocr": artifact.get("ocr"),
        "inpainter": artifact.get("inpainter"),
        "precision": artifact.get("precision") if artifact.get("precision") is not None else {},
        "pages": pages_payload,
        "regions": regions_payload,
    }


def compute_artifact_sha256(artifact: dict[str, Any]) -> str:
    payload = _build_artifact_hash_payload(artifact, include_skip_semantics=True)
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_legacy_artifact_sha256(artifact: dict[str, Any]) -> str:
    payload = _build_artifact_hash_payload(artifact, include_skip_semantics=False)
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_artifact_integrity(
    artifact: dict[str, Any],
    *,
    clean_dir: Path,
    masks_dir: Path | None = None,
) -> None:
    """Verify regions.json schema, canonical digest, invariants, bbox bounds, clean/mask SHA-256."""
    if not isinstance(artifact, dict):
        raise IntegrityError("regions.json must be a JSON object.")
    if artifact.get("schema_version") != "kannimy-regions/1.0":
        raise IntegrityError(f"Unsupported regions.json schema_version: {artifact.get('schema_version')!r}")
    stored = artifact.get("artifact_sha256")
    if not isinstance(stored, str) or not SHA256_HEX_RE.match(stored):
        raise IntegrityError("regions.json is missing a valid artifact_sha256.")

    expected = compute_artifact_sha256(artifact)
    regions = artifact.get("regions")
    pages = artifact.get("pages")
    if not isinstance(pages, list) or not pages:
        raise IntegrityError("regions.json contains zero pages.")
    if not isinstance(regions, list):
        raise IntegrityError("regions.json 'regions' must be a list.")

    if expected.lower() != stored.lower():
        has_skip_semantics = any(
            isinstance(r, dict)
            and (
                r.get("translation_required", True) is False
                or r.get("semantic_role") is not None
                or r.get("inpaint_method") == "skipped_page_number"
            )
            for r in regions
        )
        legacy_expected = compute_legacy_artifact_sha256(artifact)
        if has_skip_semantics or legacy_expected.lower() != stored.lower():
            raise IntegrityError(
                f"regions.json artifact_sha256 mismatch: stored={stored}, computed={expected}."
            )

    pages_by_id: dict[str, dict[str, Any]] = {}
    for p in pages:
        if not isinstance(p, dict):
            raise IntegrityError("regions.json contains non-object page entry.")
        pid = p.get("page_id")
        if not isinstance(pid, str) or not pid or pid in pages_by_id:
            raise IntegrityError(f"Invalid or duplicate page_id in regions.json: {pid!r}")
        pages_by_id[pid] = p

    seen_rids: set[str] = set()
    region_counts: dict[str, int] = {pid: 0 for pid in pages_by_id}
    for r in regions:
        if not isinstance(r, dict):
            raise IntegrityError("regions.json contains non-object region entry.")
        rid = r.get("region_id")
        if not isinstance(rid, str) or not rid or rid in seen_rids:
            raise IntegrityError(f"Invalid or duplicate region_id in regions.json: {rid!r}")
        seen_rids.add(rid)
        pid = r.get("page_id")
        if pid not in pages_by_id:
            raise IntegrityError(f"Region '{rid}' references unknown page_id '{pid}'.")
        page = pages_by_id[pid]
        if r.get("page_index") != page.get("page_index"):
            raise IntegrityError(f"Region '{rid}' page_index mismatch against page '{pid}'.")
        bbox = r.get("bbox_xyxy")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise IntegrityError(f"Region '{rid}' has invalid bbox_xyxy: {bbox!r}")
        x1, y1, x2, y2 = bbox
        pw, ph = int(page["width"]), int(page["height"])
        if x1 < 0 or y1 < 0 or x2 > pw or y2 > ph or x2 <= x1 or y2 <= y1:
            raise IntegrityError(f"Region '{rid}' bbox {bbox} out of page bounds {pw}x{ph}.")
        region_counts[pid] += 1

    if is_symlink_or_reparse_point(clean_dir) or not clean_dir.is_dir():
        raise IntegrityError(f"Missing or symlink/reparse clean/ directory: {clean_dir}")

    for pid, page in pages_by_id.items():
        if region_counts[pid] != page.get("region_count"):
            raise IntegrityError(
                f"Page '{pid}' region_count ({page.get('region_count')}) != actual regions ({region_counts[pid]})."
            )
        clean_name = page.get("clean_filename")
        clean_sha = page.get("clean_sha256")
        if not isinstance(clean_name, str) or not clean_name:
            raise IntegrityError(f"Page '{pid}' missing clean_filename.")
        if not isinstance(clean_sha, str) or not SHA256_HEX_RE.match(clean_sha):
            raise IntegrityError(f"Page '{pid}' missing valid clean_sha256.")
        cpath = ensure_contained_path(clean_dir, clean_name, label=f"clean image {clean_name}")
        if not cpath.is_file():
            raise IntegrityError(f"Clean image missing: {cpath}")
        if compute_sha256(cpath).lower() != clean_sha.lower():
            raise IntegrityError(f"Clean image SHA-256 mismatch for '{clean_name}'.")

        mask_name = page.get("mask_filename")
        mask_sha = page.get("mask_sha256")
        if mask_name or mask_sha:
            if not isinstance(mask_name, str) or not mask_name:
                raise IntegrityError(f"Page '{pid}' declares mask_sha256 without mask_filename.")
            if not isinstance(mask_sha, str) or not SHA256_HEX_RE.match(mask_sha):
                raise IntegrityError(f"Page '{pid}' declares mask_filename '{mask_name}' without valid mask_sha256.")
            if masks_dir is None or is_symlink_or_reparse_point(masks_dir) or not masks_dir.is_dir():
                raise IntegrityError(f"Missing or symlink/reparse masks/ directory for page '{pid}'.")
            mpath = ensure_contained_path(masks_dir, mask_name, label=f"mask image {mask_name}")
            if not mpath.is_file():
                raise IntegrityError(f"Declared mask image missing: {mpath}")
            if compute_sha256(mpath).lower() != mask_sha.lower():
                raise IntegrityError(f"Mask image SHA-256 mismatch for '{mask_name}'.")


def compute_handoff_revision_sha256(
    series_dir: Path,
    chapter_id: str,
    output_ns: str,
    *,
    state: dict[str, Any] | None = None,
) -> str:
    """Compute active handoff revision SHA-256 matching `continuity.py` HEAD 6a699c2."""
    if state is None:
        state_path = resolve_output_subpath(
            series_dir, chapter_id, output_ns, "handoff", "state.json", label="handoff/state.json"
        )
        state = load_json_no_duplicates(state_path, label="handoff/state.json")
    if not isinstance(state, dict) or not isinstance(state.get("chunks"), list):
        raise IntegrityError("Malformed handoff/state.json: 'chunks' must be a list.")

    chunk_hashes: list[dict[str, Any]] = []
    for entry in state["chunks"]:
        if not isinstance(entry, dict):
            raise IntegrityError("Malformed chunk entry in handoff/state.json.")
        req_rel = entry.get("request_file")
        resp_rel = entry.get("response_file")
        req_sha = None
        resp_sha = None
        if isinstance(req_rel, str) and req_rel:
            req_parts = validate_safe_relative_posix_path(req_rel, label="handoff request_file")
            req_path = resolve_output_subpath(
                series_dir, chapter_id, output_ns, "handoff", *req_parts, label="handoff request_file"
            )
            if not req_path.is_file():
                raise IntegrityError(f"Missing handoff request file: {req_path}")
            req_sha = compute_sha256(req_path)
        if entry.get("status") == "SUBMITTED":
            if not isinstance(resp_rel, str) or not resp_rel:
                raise IntegrityError(f"Submitted chunk '{entry.get('request_id')}' missing response_file.")
            resp_parts = validate_safe_relative_posix_path(resp_rel, label="handoff response_file")
            resp_path = resolve_output_subpath(
                series_dir, chapter_id, output_ns, "handoff", *resp_parts, label="handoff response_file"
            )
            if not resp_path.is_file():
                raise IntegrityError(f"Missing committed handoff response file: {resp_path}")
            resp_sha = compute_sha256(resp_path)
        chunk_hashes.append({
            "request_id": entry.get("request_id"),
            "chunk_index": entry.get("chunk_index"),
            "status": entry.get("status"),
            "request_file": req_rel,
            "request_sha256": req_sha,
            "response_file": resp_rel,
            "response_sha256": resp_sha,
            "revision_count": entry.get("revision_count", 0),
        })

    canonical_payload = {
        "chapter_id": state.get("chapter_id"),
        "artifact_sha256": str(state.get("artifact_sha256") or "").lower(),
        "adapter": state.get("adapter"),
        "total_chunks": state.get("total_chunks"),
        "initial_pronoun_state": state.get("initial_pronoun_state") or {},
        "pronoun_state": state.get("pronoun_state") or {},
        "semantic_continuations": state.get("semantic_continuations") or {},
        "chunks": chunk_hashes,
    }
    raw = json.dumps(canonical_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_restoration_mask(region: dict[str, Any], img_h: int, img_w: int, *, expand_px: int = 2) -> np.ndarray:
    """Bit-exact port of `kannimy.rendering.overrides.build_restoration_mask`."""
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    used_poly = False
    for raw in region.get("polygons") or []:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] != 2 or not np.all(np.isfinite(arr)):
            continue
        if abs(cv2.contourArea(arr)) < 1.0:
            continue
        pts = np.round(arr).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
        used_poly = True
    if not used_poly:
        x1, y1, x2, y2 = region["bbox_xyxy"]
        cx1, cy1 = max(0, int(x1)), max(0, int(y1))
        cx2, cy2 = min(img_w, int(x2)), min(img_h, int(y2))
        if cx2 <= cx1 or cy2 <= cy1:
            raise IntegrityError(f"Degenerate bbox for preserved region '{region.get('region_id')}'.")
        mask[cy1:cy2, cx1:cx2] = 1
    if expand_px > 0:
        kernel = np.ones((2 * expand_px + 1, 2 * expand_px + 1), dtype=np.uint8)
        mask = cv2.dilate(mask, kernel)
    return mask.astype(bool)


def verify_render_overrides_on_disk(
    series_dir: Path,
    chapter_id: str,
    output_ns: str,
    artifact: dict[str, Any],
    report_metadata: dict[str, Any],
) -> tuple[int, str | None]:
    """Fail-closed TR-07 verification of committed `render_overrides.json` and recomputed mask hashes."""
    pres_count = report_metadata.get("preserved_region_count", 0)
    if not isinstance(pres_count, int) or isinstance(pres_count, bool) or pres_count < 0:
        raise IntegrityError(f"Invalid metadata.preserved_region_count: {pres_count!r}")
    pres_list = report_metadata.get("preserved_source_regions")
    ov_sha = report_metadata.get("render_overrides_sha256")

    raw_ov = series_dir / "output" / chapter_id / output_ns / "render_overrides.json"
    if pres_count == 0:
        if pres_list not in (None, []) or ov_sha is not None:
            raise IntegrityError(
                "test_report.json has preserved_region_count=0 but non-empty preservation metadata."
            )
        if raw_ov.exists() or is_symlink_or_reparse_point(raw_ov):
            raise IntegrityError(
                f"Committed render_overrides.json exists at '{raw_ov}' while test_report.json reports 0 preserved regions."
            )
        return 0, None

    if not isinstance(ov_sha, str) or not SHA256_HEX_RE.match(ov_sha):
        raise IntegrityError("test_report.json missing valid metadata.render_overrides_sha256.")
    if not isinstance(pres_list, list) or len(pres_list) != pres_count:
        raise IntegrityError("test_report.json preserved_source_regions count mismatch.")

    ov_path = resolve_output_subpath(
        series_dir, chapter_id, output_ns, "render_overrides.json", label="render_overrides.json"
    )
    ov_obj = load_json_no_duplicates(ov_path, label="render_overrides.json")
    if not isinstance(ov_obj, dict):
        raise IntegrityError("render_overrides.json must be a JSON object.")
    if set(ov_obj.keys()) - {"schema_version", "artifact_sha256", "output_ns", "regions"}:
        raise IntegrityError("render_overrides.json contains unexpected top-level keys.")
    if ov_obj.get("schema_version") != "kannimy-render-overrides/1.0":
        raise IntegrityError(f"Unsupported render_overrides schema_version: {ov_obj.get('schema_version')!r}")
    if ov_obj.get("output_ns") != output_ns:
        raise IntegrityError("render_overrides.json output_ns mismatch.")
    if str(ov_obj.get("artifact_sha256") or "").lower() != str(artifact.get("artifact_sha256") or "").lower():
        raise IntegrityError("render_overrides.json artifact_sha256 mismatch against regions.json.")

    disk_sha = compute_sha256(ov_path)
    if disk_sha.lower() != ov_sha.lower():
        raise IntegrityError(f"render_overrides.json SHA-256 mismatch: disk={disk_sha} != report={ov_sha}.")

    region_map = {r["region_id"]: r for r in artifact["regions"]}
    page_map = {p["page_id"]: p for p in artifact["pages"]}

    raw_entries = ov_obj.get("regions")
    if not isinstance(raw_entries, list) or not raw_entries:
        raise IntegrityError("render_overrides.json 'regions' must be a non-empty list.")
    overrides: dict[str, dict[str, Any]] = {}
    for entry in raw_entries:
        if not isinstance(entry, dict):
            raise IntegrityError("render_overrides.json entry must be an object.")
        if set(entry.keys()) != {"region_id", "action", "reason", "note"}:
            raise IntegrityError(f"render_overrides.json entry has invalid keys: {sorted(entry.keys())}")
        rid = entry["region_id"]
        if not isinstance(rid, str) or not rid or rid in overrides:
            raise IntegrityError(f"Invalid or duplicate region_id in render_overrides.json: {rid!r}")
        if entry["action"] != "preserve_source" or entry["reason"] not in ALLOWED_PRESERVE_REASONS:
            raise IntegrityError(f"Invalid preserve_source action/reason for region '{rid}'.")
        if not isinstance(entry["note"], str) or not entry["note"].strip():
            raise IntegrityError(f"Missing preserve_source note for region '{rid}'.")
        reg = region_map.get(rid)
        if reg is None:
            raise IntegrityError(f"render_overrides.json references unknown region_id '{rid}'.")
        if (
            reg.get("ocr_empty")
            or not str(reg.get("source_text") or "").strip()
            or not reg.get("translation_required", True)
            or reg.get("inpaint_method") == "skipped_page_number"
        ):
            raise IntegrityError(f"render_overrides.json cannot target skipped/empty region '{rid}'.")
        overrides[rid] = entry

    audit_by_id: dict[str, dict[str, Any]] = {}
    for item in pres_list:
        if not isinstance(item, dict):
            raise IntegrityError("test_report.json preserved_source_regions contains non-object entry.")
        rid = item.get("region_id")
        if not isinstance(rid, str) or rid not in overrides or rid in audit_by_id:
            raise IntegrityError(f"Invalid or duplicate preserved region_id in test_report.json: {rid!r}")
        audit_by_id[rid] = item

    if set(audit_by_id.keys()) != set(overrides.keys()):
        raise IntegrityError("test_report.json preserved_source_regions IDs mismatch render_overrides.json.")

    for rid, entry in overrides.items():
        rec = audit_by_id[rid]
        if (
            rec.get("action") != entry["action"]
            or rec.get("reason") != entry["reason"]
            or rec.get("note") != entry["note"]
        ):
            raise IntegrityError(f"test_report.json preserved region '{rid}' metadata mismatch.")
        reg = region_map[rid]
        pg = page_map[reg["page_id"]]
        if rec.get("page_id") != reg["page_id"]:
            raise IntegrityError(f"Preserved region '{rid}' page_id mismatch.")
        if rec.get("source_text") != reg.get("source_text", ""):
            raise IntegrityError(f"Preserved region '{rid}' source_text mismatch.")
        if str(rec.get("source_page_sha256") or "").lower() != str(pg.get("source_sha256") or "").lower():
            raise IntegrityError(f"Preserved region '{rid}' source_page_sha256 mismatch.")
        mask = build_restoration_mask(reg, int(pg["height"]), int(pg["width"]), expand_px=2)
        expected_pixels = int(mask.sum())
        expected_mask_sha = hashlib.sha256(np.packbits(mask.astype(np.uint8)).tobytes()).hexdigest()
        rp = rec.get("restored_pixels")
        if not isinstance(rp, int) or isinstance(rp, bool) or rp <= 0 or rp != expected_pixels:
            raise IntegrityError(f"Preserved region '{rid}' restored_pixels mismatch ({rp!r} != {expected_pixels}).")
        if str(rec.get("restoration_mask_sha256") or "").lower() != expected_mask_sha.lower():
            raise IntegrityError(f"Preserved region '{rid}' restoration_mask_sha256 mismatch.")

    return len(overrides), disk_sha.lower()


def verify_translated_outputs_strict(
    series_dir: Path,
    chapter_id: str,
    output_ns: str,
    artifact: dict[str, Any],
    expected_sha256_map: dict[str, str],
) -> tuple[list[str], dict[str, str]]:
    """Verify exact translated/ file set (no extra files/subdirs/symlinks), SHA-256, PNG decode & size."""
    translated_dir = resolve_output_subpath(
        series_dir, chapter_id, output_ns, "translated", label="translated/"
    )
    if not translated_dir.is_dir():
        raise IntegrityError(f"Missing translated/ directory: {translated_dir}")

    pages = sorted(artifact["pages"], key=lambda p: (int(p["page_index"]), str(p["clean_filename"])))
    expected_names = [str(p["clean_filename"]) for p in pages]
    expected_set = set(expected_names)
    if len(expected_set) != len(expected_names):
        raise IntegrityError("Duplicate clean_filename values inside regions.json.")

    disk_entries = list(translated_dir.iterdir())
    disk_names: set[str] = set()
    for entry in disk_entries:
        if is_symlink_or_reparse_point(entry):
            raise IntegrityError(f"Symlink/reparse point blocked inside translated/: {entry}")
        if not entry.is_file():
            raise IntegrityError(f"Unexpected non-file entry inside translated/: {entry.name}")
        disk_names.add(entry.name)

    extra = sorted(disk_names - expected_set)
    missing = sorted(expected_set - disk_names)
    if extra:
        raise IntegrityError(f"Unexpected extra file(s) inside translated/: {extra}")
    if missing:
        raise IntegrityError(f"Missing translated output file(s): {missing}")

    verified_map: dict[str, str] = {}
    for page in pages:
        fn = str(page["clean_filename"])
        expected_sha = expected_sha256_map.get(fn)
        if not isinstance(expected_sha, str) or not SHA256_HEX_RE.match(expected_sha):
            raise IntegrityError(f"Missing or invalid recorded translated SHA-256 for '{fn}'.")
        out_png = ensure_contained_path(translated_dir, fn, label=f"translated page {fn}")
        if out_png.stat().st_size <= 0:
            raise IntegrityError(f"Empty translated PNG: {out_png}")
        actual_sha = compute_sha256(out_png)
        if actual_sha.lower() != expected_sha.lower():
            raise IntegrityError(
                f"Translated PNG SHA-256 mismatch for '{fn}': disk={actual_sha} != report={expected_sha}."
            )
        try:
            with Image.open(out_png) as im:
                if im.format != "PNG":
                    raise IntegrityError(f"Translated file '{fn}' is not PNG (format={im.format!r}).")
                expected_size = (int(page["width"]), int(page["height"]))
                if im.size != expected_size:
                    raise IntegrityError(
                        f"Translated PNG '{fn}' dimensions {im.size} != expected {expected_size}."
                    )
                im.load()
        except IntegrityError:
            raise
        except Exception as exc:
            raise IntegrityError(f"Corrupt translated PNG '{fn}': {exc}") from exc
        verified_map[fn] = actual_sha.lower()

    return expected_names, verified_map
