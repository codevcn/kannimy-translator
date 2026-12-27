"""Series-level continuity snapshot contract, strict validation, glossary merge, and gap detection."""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from ..contracts import RegionsArtifact
from ..vision.regions import verify_artifact_integrity
from ..workspace import (
    _is_reparse_point,
    compute_sha256,
    load_and_validate_chapter,
    normalize_lang_code,
    resolve_output_path,
)
from .characters import PronounRelationshipRegistry

CONTINUITY_SCHEMA_VERSION = "kannimy-series-continuity/1.0"
MAX_STORY_SUMMARY_CHARS = 1500
MAX_LISTED_GAP_CHAPTERS = 20
MAX_CHAPTER_NUMBER = Decimal("999999999")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_UNTRUSTED_TAG_RE = re.compile(r"</?UNTRUSTED_REFERENCE_DATA\b[^>]*>", re.IGNORECASE)
_SUMMARY_TAG_RE = re.compile(r"</?previous_chapter_summary\b[^>]*>", re.IGNORECASE)


class ContinuityError(ValueError):
    """Raised when a continuity snapshot is malformed, stale, out of order, or mismatched."""


class SeriesContinuitySnapshot(BaseModel):
    """Immutable cross-chapter continuity artifact (no changes to protected contracts.py)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["kannimy-series-continuity/1.0"] = CONTINUITY_SCHEMA_VERSION
    series_slug: str = Field(min_length=1)
    provider: str | None = None
    provider_series_id: str | None = None
    source_chapter_id: str = Field(min_length=1)
    source_chapter_number: str = Field(min_length=1)
    source_output_ns: str = ""
    source_artifact_sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    source_handoff_revision_sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    source_language: str = Field(min_length=2)
    pronoun_state: dict[str, dict[str, Any]] = Field(default_factory=dict)
    glossary: dict[str, str] = Field(default_factory=dict)
    story_summary: str = ""
    exported_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def parse_chapter_number(raw: str) -> Decimal:
    """Parse a chapter number (including decimals like '12.5') strictly as a non-negative finite Decimal."""
    cleaned = str(raw or "").strip()
    if not cleaned:
        raise ContinuityError("Chapter number is empty.")
    try:
        num = Decimal(cleaned)
    except InvalidOperation as exc:
        raise ContinuityError(f"Invalid chapter number: {raw!r}") from exc
    if not num.is_finite() or num < 0:
        raise ContinuityError(f"Chapter number must be finite and >= 0: {raw!r}")
    if num > MAX_CHAPTER_NUMBER or num.adjusted() > 9:
        raise ContinuityError(f"Chapter number exceeds safe supported range (<= {MAX_CHAPTER_NUMBER}): {raw!r}")
    return num


def detect_chapter_gap(prev_chapter_number: str | Decimal, next_chapter_number: str | Decimal) -> str | None:
    """Detect missing integer chapter numbers strictly between prev and next using pure Decimal/integer math."""
    prev_num = (
        parse_chapter_number(str(prev_chapter_number))
        if isinstance(prev_chapter_number, Decimal)
        else parse_chapter_number(prev_chapter_number)
    )
    next_num = (
        parse_chapter_number(str(next_chapter_number))
        if isinstance(next_chapter_number, Decimal)
        else parse_chapter_number(next_chapter_number)
    )
    if next_num <= prev_num:
        raise ContinuityError(
            f"Out-of-order continuity rejected: target chapter ({next_num}) must be greater than source chapter ({prev_num})."
        )
    first_missing = int(prev_num.to_integral_value(rounding=ROUND_FLOOR)) + 1
    last_missing = int(next_num.to_integral_value(rounding=ROUND_CEILING)) - 1
    if last_missing < first_missing:
        return None
    count = last_missing - first_missing + 1
    if count > MAX_LISTED_GAP_CHAPTERS:
        return (
            f"GAP_DETECTED: missing {count} integer chapter(s) from {first_missing} to {last_missing} "
            f"between {prev_num} and {next_num}."
        )
    joined = ", ".join(str(m) for m in range(first_missing, last_missing + 1))
    return f"GAP_DETECTED: missing integer chapter(s) {joined} between {prev_num} and {next_num}."


def sanitize_story_summary(raw: str | None, *, max_chars: int = MAX_STORY_SUMMARY_CHARS) -> str:
    """Validate and sanitize a bounded untrusted story summary (checks length after escaping; never truncates)."""
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ContinuityError("Story summary must be a string.")
    if "\x00" in raw:
        raise ContinuityError("Story summary contains null byte.")
    normalized = unicodedata.normalize("NFC", _CTRL_CHARS_RE.sub("", raw)).strip()
    if len(normalized) > max_chars:
        raise ContinuityError(
            f"Story summary exceeds max length ({len(normalized)} > {max_chars} chars). Shorten it explicitly."
        )
    safe = _UNTRUSTED_TAG_RE.sub(lambda m: m.group(0).replace("<", "&lt;").replace(">", "&gt;"), normalized)
    safe = _SUMMARY_TAG_RE.sub(lambda m: m.group(0).replace("<", "&lt;").replace(">", "&gt;"), safe)
    safe = safe.replace("```", "'''")
    if len(safe) > max_chars:
        raise ContinuityError(
            f"Story summary exceeds max length after escaping ({len(safe)} > {max_chars} chars). Shorten it explicitly."
        )
    return safe


def merge_glossaries(base: dict[str, str] | None, extra: dict[str, str] | None) -> dict[str, str]:
    """Merge glossaries with NFC normalization; fail closed on invalid types or conflicting target definitions."""
    merged: dict[str, str] = {}
    case_index: dict[str, str] = {}
    for layer_name, mapping in (
        ("base", {} if base is None else base),
        ("extra", {} if extra is None else extra),
    ):
        if not isinstance(mapping, dict):
            raise ContinuityError(f"Glossary ({layer_name}) must be a JSON object mapping source -> target.")
        for raw_k, raw_v in mapping.items():
            if not isinstance(raw_k, str) or not isinstance(raw_v, str):
                raise ContinuityError(f"Glossary ({layer_name}) keys and values must be strings.")
            key = unicodedata.normalize("NFC", raw_k.strip())
            val = unicodedata.normalize("NFC", raw_v.strip())
            if not key or not val:
                raise ContinuityError(f"Glossary ({layer_name}) contains empty key or target value.")
            folded = key.casefold()
            if folded in case_index:
                existing_key = case_index[folded]
                if merged[existing_key] != val:
                    raise ContinuityError(
                        f"Glossary conflict for '{key}': existing '{existing_key}' -> '{merged[existing_key]}', "
                        f"incoming '{key}' -> '{val}'. Resolve conflict explicitly instead of overwriting."
                    )
                continue
            case_index[folded] = key
            merged[key] = val
    return merged


def _handoff_dir_parts(chapter_id: str, output_ns: str | None, *tail: str) -> tuple[str, ...]:
    if output_ns:
        return (chapter_id, output_ns, "handoff", *tail)
    return (chapter_id, "handoff", *tail)


def compute_handoff_revision_sha256(
    series_dir: str | Path,
    chapter_id: str,
    *,
    output_ns: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 digest over handoff/state.json and all active committed chunk files."""
    sdir = Path(series_dir)
    state_path = resolve_output_path(sdir, *_handoff_dir_parts(chapter_id, output_ns, "state.json"))
    if not state_path.is_file():
        raise ContinuityError(f"Missing handoff/state.json at {state_path}.")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if not isinstance(state, dict) or not isinstance(state.get("chunks"), list):
        raise ContinuityError(f"Malformed handoff/state.json at {state_path}.")

    chunk_hashes: list[dict[str, Any]] = []
    for entry in state["chunks"]:
        if not isinstance(entry, dict):
            raise ContinuityError("Malformed chunk entry in handoff/state.json.")
        req_rel = entry.get("request_file")
        resp_rel = entry.get("response_file")
        req_sha = None
        resp_sha = None
        if isinstance(req_rel, str) and req_rel:
            req_path = resolve_output_path(sdir, *_handoff_dir_parts(chapter_id, output_ns, req_rel))
            if not req_path.is_file():
                raise ContinuityError(f"Missing request file referenced by handoff state: {req_path}")
            req_sha = compute_sha256(req_path)
        if entry.get("status") == "SUBMITTED":
            if not isinstance(resp_rel, str) or not resp_rel:
                raise ContinuityError(f"Submitted chunk '{entry.get('request_id')}' missing response_file.")
            resp_path = resolve_output_path(sdir, *_handoff_dir_parts(chapter_id, output_ns, resp_rel))
            if not resp_path.is_file():
                raise ContinuityError(f"Missing committed response file referenced by handoff state: {resp_path}")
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


def _strict_no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate JSON object keys (including conflicting definitions lost by json.loads)."""
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ContinuityError(f"Duplicate JSON key detected in glossary: {key!r}.")
        obj[key] = val
    return obj


def load_glossary_file(path: str | Path) -> dict[str, str]:
    p = Path(path)
    if not p.is_file():
        raise ContinuityError(f"Glossary file not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=_strict_no_duplicate_keys_hook)
    except ContinuityError:
        raise
    except Exception as exc:
        raise ContinuityError(f"Invalid glossary JSON at {p}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ContinuityError(f"Glossary file must contain a JSON object mapping source -> target: {p}")
    return merge_glossaries({}, raw)


def load_continuity_snapshot(path: str | Path) -> SeriesContinuitySnapshot:
    p = Path(path)
    if not p.is_file():
        raise ContinuityError(f"Continuity snapshot not found: {p}")
    try:
        snap = SeriesContinuitySnapshot.model_validate_json(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ContinuityError(f"Invalid continuity snapshot at {p}: {exc}") from exc
    # Validate pronoun_state & story_summary & chapter_number & glossary strictly
    reg = PronounRelationshipRegistry()
    try:
        reg.load_state(snap.pronoun_state)
    except Exception as exc:
        raise ContinuityError(f"Malformed pronoun_state in continuity snapshot {p}: {exc}") from exc
    parse_chapter_number(snap.source_chapter_number)
    sanitize_story_summary(snap.story_summary)
    normalized_glossary = merge_glossaries({}, snap.glossary)
    return snap.model_copy(
        update={
            "source_language": normalize_lang_code(snap.source_language),
            "glossary": normalized_glossary,
        }
    )


def _ns_parts(chapter_id: str, output_ns: str | None, *tail: str) -> tuple[str, ...]:
    if output_ns:
        return (chapter_id, output_ns, *tail)
    return (chapter_id, *tail)


def verify_rendered_outputs_exist(
    series_dir: str | Path,
    chapter_id: str,
    artifact: RegionsArtifact,
    *,
    output_ns: str | None = None,
    expected_sha256_map: dict[str, str] | None = None,
) -> None:
    """Verify every expected translated PNG is a valid decodable PNG matching PageVisionResult size and recorded SHA-256."""
    if not artifact.pages:
        raise ContinuityError("Artifact contains zero pages.")
    for page in artifact.pages:
        if not page.clean_filename:
            raise ContinuityError(f"Page '{page.page_id}' has no clean_filename in regions.json.")
        out_png = resolve_output_path(
            Path(series_dir), *_ns_parts(chapter_id, output_ns, "translated", page.clean_filename)
        )
        if _is_reparse_point(out_png) or not out_png.is_file() or out_png.stat().st_size <= 0:
            raise ContinuityError(f"Missing or empty translated output page: {out_png}")
        if expected_sha256_map is not None:
            expected_sha = expected_sha256_map.get(page.clean_filename)
            if not isinstance(expected_sha, str) or not _SHA256_HEX_RE.match(expected_sha):
                raise ContinuityError(f"Missing or invalid recorded SHA-256 for translated page '{page.clean_filename}'.")
            actual_sha = compute_sha256(out_png)
            if actual_sha.lower() != expected_sha.lower():
                raise ContinuityError(
                    f"Translated output SHA-256 mismatch for '{page.clean_filename}': "
                    f"disk='{actual_sha}' != report='{expected_sha}'."
                )
        try:
            with Image.open(out_png) as im:
                if im.format != "PNG":
                    raise ContinuityError(
                        f"Translated output '{page.clean_filename}' is not a PNG (detected format={im.format!r})."
                    )
                if im.size != (int(page.width), int(page.height)):
                    raise ContinuityError(
                        f"Translated output '{page.clean_filename}' dimensions {im.size} != expected "
                        f"({int(page.width)}, {int(page.height)})."
                    )
                im.load()
        except ContinuityError:
            raise
        except Exception as exc:
            raise ContinuityError(f"Corrupt or unreadable translated PNG '{out_png}': {exc}") from exc


_ALLOWED_PRESERVE_REASONS = {
    "cover_credit",
    "decorative_mark",
    "background_sign",
    "embedded_artwork_text",
    "known_ocr_error",
}


def verify_render_overrides_on_disk(
    series_dir: str | Path,
    chapter_id: str,
    artifact: RegionsArtifact,
    report_metadata: dict[str, Any],
    *,
    output_ns: str | None = None,
) -> None:
    """
    Fail-closed binding between TestReport preservation audit metadata and the committed
    render_overrides.json file inside the chapter namespace (TR07-R1-A02).
    """
    pres_count = report_metadata.get("preserved_region_count", 0)
    pres_list = report_metadata.get("preserved_source_regions")
    ov_sha = report_metadata.get("render_overrides_sha256")
    ov_raw = (
        Path(series_dir) / "output" / chapter_id / "render_overrides.json"
        if (output_ns is None or output_ns == "")
        else Path(series_dir) / "output" / chapter_id / output_ns / "render_overrides.json"
    )
    if pres_count == 0:
        if pres_list not in (None, []) or ov_sha is not None:
            raise ContinuityError(
                "test_report.json has preserved_region_count=0 but non-empty preserved_source_regions or render_overrides_sha256."
            )
        # TR07-R2-A02: Prevent silently bypassing a committed render_overrides.json by deleting report metadata.
        if ov_raw.exists() or ov_raw.is_symlink():
            raise ContinuityError(
                f"Committed render_overrides.json exists at '{ov_raw}' while test_report.json reports no preserved regions."
            )
        return

    if _is_reparse_point(ov_raw) or not ov_raw.is_file():
        raise ContinuityError(
            f"Missing or reparse render_overrides.json required for preserved regions: {ov_raw}"
        )
    ov_path = resolve_output_path(Path(series_dir), *_ns_parts(chapter_id, output_ns, "render_overrides.json"))
    from ..rendering.overrides import build_restoration_mask, load_render_overrides
    import numpy as np

    try:
        overrides, disk_sha = load_render_overrides(ov_path, artifact, output_ns=output_ns)
    except Exception as exc:
        raise ContinuityError(f"Invalid committed render_overrides.json at {ov_path}: {exc}") from exc
    if disk_sha.lower() != str(ov_sha).lower():
        raise ContinuityError(
            f"render_overrides.json SHA-256 mismatch: disk='{disk_sha}' != report='{ov_sha}'."
        )
    assert isinstance(pres_list, list)
    audit_by_id = {item["region_id"]: item for item in pres_list}
    if set(audit_by_id.keys()) != set(overrides.keys()):
        raise ContinuityError(
            "test_report.json preserved_source_regions region IDs do not match committed render_overrides.json."
        )
    region_map = {r.region_id: r for r in artifact.regions}
    page_map = {p.page_id: p for p in artifact.pages}
    for rid, entry in overrides.items():
        rec = audit_by_id[rid]
        if (
            rec.get("action") != entry.action
            or rec.get("reason") != entry.reason
            or rec.get("note") != entry.note
        ):
            raise ContinuityError(
                f"test_report.json preserved region '{rid}' does not match committed render_overrides.json."
            )
        # TR07-R2-A01: Recompute & verify page_id, source_text, source_page_sha256, restoration mask hash, and pixel count.
        reg = region_map.get(rid)
        if reg is None or reg.page_id not in page_map:
            raise ContinuityError(f"Preserved region '{rid}' missing valid RegionRecord/PageVisionResult.")
        pg = page_map[reg.page_id]
        if rec.get("page_id") != reg.page_id:
            raise ContinuityError(
                f"Preserved region '{rid}' page_id mismatch: audit={rec.get('page_id')!r} != artifact={reg.page_id!r}."
            )
        if rec.get("source_text") != reg.source_text:
            raise ContinuityError(f"Preserved region '{rid}' source_text mismatch against regions.json.")
        if str(rec.get("source_page_sha256") or "").lower() != str(pg.source_sha256 or "").lower():
            raise ContinuityError(
                f"Preserved region '{rid}' source_page_sha256 mismatch against PageVisionResult."
            )
        mask = build_restoration_mask(reg, pg.height, pg.width, expand_px=2)
        expected_pixels = int(mask.sum())
        expected_mask_sha = hashlib.sha256(np.packbits(mask.astype(np.uint8)).tobytes()).hexdigest()
        if rec.get("restored_pixels") != expected_pixels:
            raise ContinuityError(
                f"Preserved region '{rid}' restored_pixels mismatch: audit={rec.get('restored_pixels')} != expected={expected_pixels}."
            )
        if str(rec.get("restoration_mask_sha256") or "").lower() != expected_mask_sha.lower():
            raise ContinuityError(
                f"Preserved region '{rid}' restoration_mask_sha256 mismatch against recomputed restoration mask."
            )


def validate_completed_report(
    report: Any,
    *,
    artifact: RegionsArtifact,
    expected_page_count: int,
    expected_handoff_revision: str,
    allow_mock_for_test: bool = False,
) -> dict[str, str]:
    """Strictly validate test_report.json fields for continuity export/import and return expected translated SHA-256 map."""
    if not isinstance(report, dict):
        raise ContinuityError("test_report.json must be a JSON object.")
    if report.get("mode") != "cpu_resume":
        raise ContinuityError(f"Invalid test_report mode for continuity: {report.get('mode')!r}")
    if report.get("job_id") != artifact.job_id:
        raise ContinuityError("test_report.json job_id does not match regions.json.")

    raw_art_provider = artifact.provider
    raw_rep_provider = report.get("provider")
    if not isinstance(raw_art_provider, str) or not raw_art_provider.strip():
        raise ContinuityError("regions.json is missing a valid non-empty provider.")
    if not isinstance(raw_rep_provider, str) or not raw_rep_provider.strip():
        raise ContinuityError("test_report.json is missing a valid non-empty provider.")
    art_provider = raw_art_provider.strip().lower()
    rep_provider = raw_rep_provider.strip().lower()
    if rep_provider != art_provider:
        raise ContinuityError(
            f"test_report.json provider mismatch against regions.json: report='{rep_provider}' != artifact='{art_provider}'."
        )
    if not allow_mock_for_test and (art_provider == "mock" or rep_provider == "mock"):
        raise ContinuityError("Refusing to use continuity from a mock provider run.")

    if report.get("source_integrity_verified") is not True or report.get("artifact_integrity_verified") is not True:
        raise ContinuityError("test_report.json integrity flags must both be boolean true.")
    errs = report.get("errors")
    if not isinstance(errs, list) or len(errs) != 0:
        raise ContinuityError(f"test_report.json reports render/validation errors: {errs!r}")
    page_count = report.get("page_count")
    if not isinstance(page_count, int) or isinstance(page_count, bool) or page_count != int(expected_page_count):
        raise ContinuityError(
            f"Refusing continuity from partial/mismatched chapter run ({page_count!r} != {expected_page_count} pages)."
        )
    if page_count != len(artifact.pages):
        raise ContinuityError(
            f"test_report.json page_count ({page_count}) does not match regions.json pages ({len(artifact.pages)})."
        )
    metadata = report.get("metadata")
    if not isinstance(metadata, dict):
        raise ContinuityError("test_report.json metadata must be a JSON object.")
    report_rev = metadata.get("handoff_revision_sha256")
    if report_rev != expected_handoff_revision:
        raise ContinuityError(
            "test_report.json is stale relative to active handoff revision (re-run CPU resume after submit --replace)."
        )
    sha_map = metadata.get("translated_sha256")
    if not isinstance(sha_map, dict) or not sha_map:
        raise ContinuityError(
            "test_report.json missing metadata.translated_sha256 map (re-run CPU resume to record output hashes)."
        )
    normalized_sha_map: dict[str, str] = {}
    for page in artifact.pages:
        fn = page.clean_filename
        if not fn or fn not in sha_map or not isinstance(sha_map[fn], str) or not _SHA256_HEX_RE.match(sha_map[fn]):
            raise ContinuityError(
                f"test_report.json metadata.translated_sha256 missing or invalid hash for page '{fn}'."
            )
        normalized_sha_map[fn] = sha_map[fn].lower()
    pres_count = metadata.get("preserved_region_count", 0)
    if not isinstance(pres_count, int) or isinstance(pres_count, bool) or pres_count < 0:
        raise ContinuityError(f"test_report.json invalid metadata.preserved_region_count: {pres_count!r}")
    ov_sha = metadata.get("render_overrides_sha256")
    pres_list = metadata.get("preserved_source_regions")
    if pres_count == 0:
        if pres_list not in (None, []) or ov_sha is not None:
            raise ContinuityError(
                "test_report.json has preserved_region_count=0 but non-empty preserved_source_regions or render_overrides_sha256."
            )
    else:
        if not isinstance(ov_sha, str) or not _SHA256_HEX_RE.match(ov_sha):
            raise ContinuityError(
                "test_report.json has preserved_region_count > 0 without valid metadata.render_overrides_sha256."
            )
        if not isinstance(pres_list, list) or len(pres_list) != pres_count:
            raise ContinuityError(
                "test_report.json metadata.preserved_source_regions does not match preserved_region_count."
            )
        valid_rids = {r.region_id for r in artifact.regions}
        seen_rids: set[str] = set()
        for item in pres_list:
            if not isinstance(item, dict):
                raise ContinuityError("test_report.json preserved_source_regions contains non-object/null entry.")
            rid = item.get("region_id")
            if not isinstance(rid, str) or rid not in valid_rids or rid in seen_rids:
                raise ContinuityError(f"Invalid or duplicate preserved region_id in test_report.json: {rid!r}")
            seen_rids.add(rid)
            if item.get("action") != "preserve_source" or item.get("reason") not in _ALLOWED_PRESERVE_REASONS:
                raise ContinuityError(f"Invalid preserve_source action/reason for region '{rid}'.")
            if not isinstance(item.get("note"), str) or not item["note"].strip():
                raise ContinuityError(f"Missing preserve_source note for region '{rid}'.")
            for hkey in ("source_page_sha256", "restoration_mask_sha256"):
                hv = item.get(hkey)
                if not isinstance(hv, str) or not _SHA256_HEX_RE.match(hv):
                    raise ContinuityError(f"Invalid {hkey} for preserved region '{rid}'.")
            rp = item.get("restored_pixels")
            if not isinstance(rp, int) or isinstance(rp, bool) or rp <= 0:
                raise ContinuityError(f"Invalid restored_pixels for preserved region '{rid}'.")
    return normalized_sha_map


def verify_continuity_source_on_disk(
    snapshot: SeriesContinuitySnapshot,
    series_dir: str | Path,
    *,
    allow_mock_for_test: bool = False,
) -> None:
    """
    Fail-closed verification that a continuity snapshot matches the actual committed source chapter
    artifacts, handoff revision, pronoun_state, and completed CPU render report on disk.
    """
    sdir = Path(series_dir)
    src_ns = snapshot.source_output_ns or None
    try:
        src_loaded = load_and_validate_chapter(sdir, snapshot.source_chapter_id, verify_hashes=True)
    except Exception as exc:
        raise ContinuityError(
            f"Continuity source chapter '{snapshot.source_chapter_id}' is missing or invalid on disk: {exc}"
        ) from exc

    if src_loaded.series.slug != snapshot.series_slug:
        raise ContinuityError(
            f"Continuity source series_slug mismatch on disk: snapshot='{snapshot.series_slug}' "
            f"!= disk='{src_loaded.series.slug}'."
        )
    if bool(snapshot.provider) != bool(src_loaded.series.provider):
        raise ContinuityError("Continuity source provider presence mismatch against disk series.json.")
    if snapshot.provider and src_loaded.series.provider:
        if snapshot.provider.strip().lower() != src_loaded.series.provider.strip().lower():
            raise ContinuityError(
                f"Continuity source provider mismatch on disk: snapshot='{snapshot.provider}' "
                f"!= disk='{src_loaded.series.provider}'."
            )
    if bool(snapshot.provider_series_id) != bool(src_loaded.series.provider_series_id):
        raise ContinuityError("Continuity source provider_series_id presence mismatch against disk series.json.")
    if snapshot.provider_series_id and src_loaded.series.provider_series_id:
        if snapshot.provider_series_id.strip() != src_loaded.series.provider_series_id.strip():
            raise ContinuityError("Continuity source provider_series_id mismatch against disk series.json.")

    snap_num = parse_chapter_number(snapshot.source_chapter_number)
    disk_num = parse_chapter_number(src_loaded.chapter.chapter_number)
    if snap_num != disk_num:
        raise ContinuityError(
            f"Continuity source_chapter_number mismatch against disk chapter.json: "
            f"snapshot={snap_num} != disk={disk_num}."
        )
    snap_lang = normalize_lang_code(snapshot.source_language)
    disk_lang = normalize_lang_code(src_loaded.chapter.language)
    if snap_lang != disk_lang:
        raise ContinuityError(
            f"Continuity source_language mismatch against disk chapter.json: snapshot='{snap_lang}' != disk='{disk_lang}'."
        )

    regions_path = resolve_output_path(sdir, *_ns_parts(snapshot.source_chapter_id, src_ns, "regions.json"))
    if not regions_path.is_file():
        raise ContinuityError(f"Continuity source regions.json missing: {regions_path}")
    artifact = RegionsArtifact.model_validate_json(regions_path.read_text(encoding="utf-8"))
    clean_dir = resolve_output_path(sdir, *_ns_parts(snapshot.source_chapter_id, src_ns, "clean"))
    verify_artifact_integrity(artifact, clean_dir=clean_dir, verify_clean_files=True)
    from ..pipeline import verify_input_snapshot_against_disk

    verify_input_snapshot_against_disk(src_loaded, output_ns=src_ns, artifact=artifact)

    if str(artifact.artifact_sha256).lower() != snapshot.source_artifact_sha256.lower():
        raise ContinuityError(
            f"Continuity source_artifact_sha256 mismatch: snapshot='{snapshot.source_artifact_sha256}' "
            f"!= disk='{artifact.artifact_sha256}'."
        )

    state_path = resolve_output_path(sdir, *_ns_parts(snapshot.source_chapter_id, src_ns, "handoff", "state.json"))
    if not state_path.is_file():
        raise ContinuityError(f"Continuity source handoff/state.json missing: {state_path}")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    chunks = state.get("chunks") if isinstance(state, dict) else None
    if not isinstance(chunks, list) or not chunks:
        raise ContinuityError("Continuity source handoff/state.json is empty or malformed.")
    if str(state.get("artifact_sha256") or "").lower() != str(artifact.artifact_sha256).lower():
        raise ContinuityError("Continuity source handoff state artifact_sha256 does not match regions.json.")
    pending = [c.get("request_id") for c in chunks if not isinstance(c, dict) or c.get("status") != "SUBMITTED"]
    if pending:
        raise ContinuityError(f"Continuity source has unsubmitted chunks: {pending[:5]}")

    active_rev = compute_handoff_revision_sha256(sdir, snapshot.source_chapter_id, output_ns=src_ns)
    if active_rev != snapshot.source_handoff_revision_sha256.lower():
        raise ContinuityError(
            "Continuity snapshot is stale or fabricated: source_handoff_revision_sha256 does not match active handoff."
        )

    disk_reg = PronounRelationshipRegistry()
    disk_reg.load_state(state.get("pronoun_state") or {})
    snap_reg = PronounRelationshipRegistry()
    snap_reg.load_state(snapshot.pronoun_state)
    if snap_reg.export_state() != disk_reg.export_state():
        raise ContinuityError(
            "Continuity pronoun_state does not match verified source handoff/state.json."
        )

    report_path = resolve_output_path(sdir, *_ns_parts(snapshot.source_chapter_id, src_ns, "test_report.json"))
    if not report_path.is_file():
        raise ContinuityError(f"Continuity source missing test_report.json: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected_sha_map = validate_completed_report(
        report,
        artifact=artifact,
        expected_page_count=int(src_loaded.chapter.page_count),
        expected_handoff_revision=active_rev,
        allow_mock_for_test=allow_mock_for_test,
    )
    verify_rendered_outputs_exist(
        sdir,
        snapshot.source_chapter_id,
        artifact,
        output_ns=src_ns,
        expected_sha256_map=expected_sha_map,
    )
    verify_render_overrides_on_disk(
        sdir,
        snapshot.source_chapter_id,
        artifact,
        report["metadata"],
        output_ns=src_ns,
    )


def validate_continuity_for_target(
    snapshot: SeriesContinuitySnapshot,
    *,
    target_series_slug: str,
    target_provider: str | None,
    target_provider_series_id: str | None,
    target_source_language: str,
    target_chapter_number: str,
    series_dir: str | Path | None = None,
    allow_mock_for_test: bool = False,
) -> tuple[str | None, dict[str, Any]]:
    """
    Strictly verify continuity provenance matches the target chapter (and optionally on-disk source chapter)
    and compute any gap warning at load time. Returns (gap_warning, provenance_dict).
    """
    if snapshot.series_slug != target_series_slug:
        raise ContinuityError(
            f"Continuity series_slug mismatch: snapshot='{snapshot.series_slug}' != target='{target_series_slug}'."
        )
    if snapshot.provider and target_provider:
        if snapshot.provider.strip().lower() != target_provider.strip().lower():
            raise ContinuityError(
                f"Continuity provider mismatch: snapshot='{snapshot.provider}' != target='{target_provider}'."
            )
    elif snapshot.provider or target_provider:
        raise ContinuityError(
            "Continuity identity mismatch: one side specifies provider while the other omits it."
        )
    if snapshot.provider_series_id and target_provider_series_id:
        if snapshot.provider_series_id.strip() != target_provider_series_id.strip():
            raise ContinuityError(
                f"Continuity provider_series_id mismatch: snapshot='{snapshot.provider_series_id}' "
                f"!= target='{target_provider_series_id}'."
            )
    elif snapshot.provider_series_id or target_provider_series_id:
        raise ContinuityError(
            "Continuity identity mismatch: one side specifies provider_series_id while the other omits it."
        )

    snap_lang = normalize_lang_code(snapshot.source_language)
    tgt_lang = normalize_lang_code(target_source_language)
    if snap_lang != tgt_lang:
        raise ContinuityError(
            f"Continuity source_language mismatch: snapshot='{snap_lang}' != target='{tgt_lang}'."
        )

    gap_warning = detect_chapter_gap(snapshot.source_chapter_number, target_chapter_number)
    if series_dir is not None:
        verify_continuity_source_on_disk(
            snapshot, series_dir, allow_mock_for_test=allow_mock_for_test
        )

    provenance: dict[str, Any] = {
        "schema_version": snapshot.schema_version,
        "series_slug": snapshot.series_slug,
        "provider": snapshot.provider,
        "provider_series_id": snapshot.provider_series_id,
        "source_chapter_id": snapshot.source_chapter_id,
        "source_chapter_number": snapshot.source_chapter_number,
        "source_output_ns": snapshot.source_output_ns,
        "source_artifact_sha256": snapshot.source_artifact_sha256,
        "source_handoff_revision_sha256": snapshot.source_handoff_revision_sha256,
        "source_language": snap_lang,
        "target_chapter_number": str(parse_chapter_number(target_chapter_number)),
        "gap_warning": gap_warning,
        "exported_at": snapshot.exported_at,
    }
    return gap_warning, provenance
