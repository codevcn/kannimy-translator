"""Fail-closed Pre-Upload Gate and deterministic Decimal chapter selection."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

from PIL import Image

from kannimy_uploader.contracts import ChapterSelection, ValidatedChapter
from kannimy_uploader.errors import (
    IntegrityError,
    InvalidArgumentError,
    NeedsReviewError,
    PreUploadGateError,
)
from kannimy_uploader.integrity import (
    SHA256_HEX_RE,
    compute_handoff_revision_sha256,
    compute_input_fingerprint,
    compute_sha256,
    detect_chapter_gap,
    format_decimal_number,
    load_json_no_duplicates,
    natural_sort_key,
    parse_chapter_number,
    snapshot_directory_hashes,
    verify_artifact_integrity,
    verify_render_overrides_on_disk,
    verify_translated_outputs_strict,
)
from kannimy_uploader.paths import (
    ensure_contained_path,
    ensure_contained_relative,
    ensure_no_reparse_ancestors,
    is_symlink_or_reparse_point,
    resolve_output_subpath,
    validate_safe_namespace,
    validate_safe_relative_posix_path,
    validate_safe_single_segment,
)

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_SERIES_ARCHIVE_FIELDS = (
    "title",
    "original_title",
    "slug",
    "description",
    "tags",
    "authors",
    "artists",
    "status",
    "target_language",
    "reading_direction",
    "series_url",
    "cover_filename",
    "cover_sha256",
)


_ALLOWED_REUSE_ROOT_FILES = frozenset({"regions.json", "input_snapshot.json", "vision_meta.json"})
_ALLOWED_REUSE_SUBDIRS = frozenset({"clean", "masks"})


def _verify_vision_reuse_provenance(
    series_dir: Path,
    series_slug: str,
    chapter_id: str,
    output_ns: str,
    artifact: dict[str, Any],
    art_job_id: str,
    art_provider: str,
    snap: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Fail-closed verification of vision_reuse.json (kannimy-vision-reuse/1.0)."""
    vr_path = resolve_output_subpath(
        series_dir, chapter_id, output_ns, "vision_reuse.json", label="vision_reuse.json"
    )
    vr = load_json_no_duplicates(vr_path, label="vision_reuse.json")
    if not isinstance(vr, dict) or vr.get("schema_version") != "kannimy-vision-reuse/1.0":
        raise IntegrityError("Invalid vision_reuse.json schema.")
    if vr.get("series_slug") != series_slug:
        raise IntegrityError("vision_reuse.json series_slug mismatch.")
    if vr.get("chapter_id") != chapter_id:
        raise IntegrityError("vision_reuse.json chapter_id mismatch.")
    if vr.get("target_output_ns") != output_ns:
        raise IntegrityError("vision_reuse.json target_output_ns mismatch.")

    src_ns = vr.get("source_output_ns")
    if not isinstance(src_ns, str) or not src_ns.strip():
        raise IntegrityError("vision_reuse.json missing source_output_ns.")
    src_ns = validate_safe_namespace(src_ns)
    if src_ns == output_ns:
        raise IntegrityError("vision_reuse.json source_output_ns must differ from target_output_ns.")

    expected_src_logical = f"{series_slug}/{chapter_id}/{src_ns}"
    if snap.get("logical_job_key") != expected_src_logical:
        raise IntegrityError(
            f"input_snapshot.json logical_job_key mismatch for reuse: {snap.get('logical_job_key')!r} != {expected_src_logical!r}."
        )
    if vr.get("logical_job_key") != expected_src_logical:
        raise IntegrityError(
            f"vision_reuse.json logical_job_key mismatch: {vr.get('logical_job_key')!r} != {expected_src_logical!r}."
        )
    if vr.get("source_job_id") != art_job_id:
        raise IntegrityError("vision_reuse.json source_job_id mismatch against regions.json.")

    vr_prov = vr.get("source_provider")
    if not isinstance(vr_prov, str) or not vr_prov.strip():
        raise IntegrityError("vision_reuse.json missing source_provider.")
    if vr_prov.strip().lower() == "mock":
        raise IntegrityError("Refusing reused vision output from mock provider.")
    if vr_prov.strip().lower() != art_provider.strip().lower():
        raise IntegrityError("vision_reuse.json source_provider mismatch against regions.json.")

    art_sha = str(artifact.get("artifact_sha256") or "").lower()
    if str(vr.get("artifact_sha256") or "").lower() != art_sha:
        raise IntegrityError("vision_reuse.json artifact_sha256 mismatch against regions.json.")

    copied = vr.get("copied_files_sha256")
    if not isinstance(copied, dict) or not copied:
        raise IntegrityError("vision_reuse.json missing non-empty copied_files_sha256.")

    required_keys: set[str] = set(_ALLOWED_REUSE_ROOT_FILES)
    for pg in artifact["pages"]:
        required_keys.add(f"clean/{pg['clean_filename']}")
        if pg.get("mask_filename"):
            required_keys.add(f"masks/{pg['mask_filename']}")
    missing_keys = sorted(required_keys - set(copied.keys()))
    if missing_keys:
        raise IntegrityError(f"vision_reuse.json copied_files_sha256 missing required entries: {missing_keys}.")

    for rel_key, expected_sha in copied.items():
        if not isinstance(rel_key, str) or not isinstance(expected_sha, str) or not SHA256_HEX_RE.match(expected_sha):
            raise IntegrityError(f"Invalid entry in vision_reuse.json copied_files_sha256: {rel_key!r}")
        parts = validate_safe_relative_posix_path(rel_key, label="vision_reuse copied file")
        if not (
            (len(parts) == 1 and parts[0] in _ALLOWED_REUSE_ROOT_FILES)
            or (len(parts) == 2 and parts[0] in _ALLOWED_REUSE_SUBDIRS)
        ):
            raise IntegrityError(f"Unexpected file path in vision_reuse.json copied_files_sha256: {rel_key!r}")
        fpath = resolve_output_subpath(series_dir, chapter_id, output_ns, *parts, label=f"vision_reuse:{rel_key}")
        if not fpath.is_file():
            raise IntegrityError(f"Reused file missing on disk: {rel_key}")
        if compute_sha256(fpath).lower() != expected_sha.lower():
            raise IntegrityError(f"Reused file SHA-256 mismatch for '{rel_key}'.")

    return vr, src_ns


def _load_and_validate_series(series_dir: Path) -> tuple[dict[str, Any], bool, str | None, str | None, dict[str, Any]]:
    ensure_no_reparse_ancestors(series_dir, label="series_dir")
    if not series_dir.is_dir():
        raise PreUploadGateError(f"Series directory not found: {series_dir}")
    series_path = ensure_contained_path(series_dir, "series.json", label="series.json")
    series = load_json_no_duplicates(series_path, label="series.json")
    if not isinstance(series, dict):
        raise IntegrityError("series.json must be a JSON object.")
    if series.get("schema_version") != "kannimy-series/1.0":
        raise IntegrityError(f"Unsupported series.json schema_version: {series.get('schema_version')!r}")
    slug = series.get("slug")
    title = series.get("title")
    if not isinstance(slug, str) or not slug.strip():
        raise IntegrityError("series.json missing non-empty slug.")
    if not isinstance(title, str) or not title.strip():
        raise IntegrityError("series.json missing non-empty title.")

    cover_filename = series.get("cover_filename")
    cover_sha_expected = series.get("cover_sha256")
    has_cover = False
    cover_sha_actual: str | None = None
    if cover_filename is not None:
        if not isinstance(cover_filename, str) or not cover_filename.strip():
            raise IntegrityError("series.json cover_filename must be a non-empty string when present.")
        cover_path = ensure_contained_relative(series_dir, cover_filename, label="cover_filename")
        if not cover_path.is_file():
            raise IntegrityError(f"Declared cover file missing on disk: {cover_filename}")
        if cover_path.stat().st_size <= 0:
            raise IntegrityError(f"Declared cover file is empty: {cover_filename}")
        cover_sha_actual = compute_sha256(cover_path).lower()
        if cover_sha_expected is not None:
            if not isinstance(cover_sha_expected, str) or not SHA256_HEX_RE.match(cover_sha_expected):
                raise IntegrityError("series.json cover_sha256 is invalid.")
            if cover_sha_actual != cover_sha_expected.lower():
                raise IntegrityError(
                    f"Cover SHA-256 mismatch for '{cover_filename}': disk={cover_sha_actual} != series={cover_sha_expected}."
                )
        try:
            with Image.open(cover_path) as im:
                im.load()
        except Exception as exc:
            raise IntegrityError(f"Declared cover image is unreadable/corrupt '{cover_filename}': {exc}") from exc
        has_cover = True
    elif cover_sha_expected is not None:
        raise IntegrityError("series.json declares cover_sha256 without cover_filename.")

    archive_meta = {k: series.get(k) for k in _SERIES_ARCHIVE_FIELDS if k in series}
    return series, has_cover, cover_filename, cover_sha_actual, archive_meta


def resolve_selected_chapters(selection: ChapterSelection) -> tuple[list[tuple[str, Decimal]], list[str]]:
    """Resolve mutually exclusive `--chapter` / `--chapters` / `--all` ordered strictly by Decimal."""
    modes = int(selection.chapter_id is not None) + int(bool(selection.chapter_ids)) + int(selection.select_all)
    if modes != 1:
        raise InvalidArgumentError("Specify exactly one of --chapter, --chapters, or --all.")

    validate_safe_namespace(selection.output_ns)
    series_dir = selection.series_dir
    ensure_no_reparse_ancestors(series_dir, label="series_dir")
    if not series_dir.is_dir():
        raise PreUploadGateError(f"Series directory not found: {series_dir}")
    chapters_root = ensure_contained_path(series_dir, "chapters", label="chapters/")
    if not chapters_root.is_dir():
        raise PreUploadGateError(f"chapters/ directory not found in {series_dir}")

    if selection.select_all:
        raw_ids: list[str] = []
        for entry in sorted(chapters_root.iterdir(), key=lambda p: natural_sort_key(p.name)):
            if is_symlink_or_reparse_point(entry):
                raise IntegrityError(f"Blocked symlink/reparse point inside chapters/: {entry}")
            if entry.is_dir():
                raw_ids.append(entry.name)
        if not raw_ids:
            raise PreUploadGateError(f"No chapter directories found under {chapters_root}")
    elif selection.chapter_id is not None:
        raw_ids = [selection.chapter_id]
    else:
        raw_ids = list(selection.chapter_ids or [])

    seen_ids: set[str] = set()
    entries: list[tuple[str, Decimal]] = []
    seen_numbers: dict[Decimal, str] = {}

    for raw_cid in raw_ids:
        cid = validate_safe_single_segment(raw_cid, label="chapter_id")
        if cid in seen_ids:
            raise InvalidArgumentError(f"Duplicate chapter_id in selection: '{cid}'.")
        seen_ids.add(cid)
        ch_dir = ensure_contained_path(chapters_root, cid, label=f"chapter '{cid}'")
        if not ch_dir.is_dir():
            raise PreUploadGateError(f"Chapter directory not found under chapters/: '{cid}'")
        ch_meta_path = ensure_contained_path(ch_dir, "chapter.json", label=f"chapter.json ({cid})")
        ch_meta = load_json_no_duplicates(ch_meta_path, label=f"chapters/{cid}/chapter.json")
        if not isinstance(ch_meta, dict) or ch_meta.get("schema_version") != "kannimy-chapter/1.0":
            raise IntegrityError(f"Invalid chapter.json schema for '{cid}'.")
        ch_num = parse_chapter_number(ch_meta.get("chapter_number"))
        if ch_num in seen_numbers:
            raise PreUploadGateError(
                f"Ambiguous duplicate chapter_number {format_decimal_number(ch_num)} between "
                f"'{seen_numbers[ch_num]}' and '{cid}'."
            )
        seen_numbers[ch_num] = cid
        entries.append((cid, ch_num))

    entries.sort(key=lambda item: (item[1], item[0]))

    warnings: list[str] = []
    for idx in range(len(entries) - 1):
        gap = detect_chapter_gap(entries[idx][1], entries[idx + 1][1])
        if gap:
            warnings.append(gap)
    return entries, warnings


def _extract_checkpoint_entries(data: dict[str, Any], *, chapter_id: str, ckpt_label: str) -> list[dict[str, Any]]:
    """Extract chapter entries from `kannimy-batch-checkpoint/1.0` (`ordered_chapters`) or legacy `chapters`."""
    has_ordered = "ordered_chapters" in data
    has_chapters = "chapters" in data
    if not has_ordered and not has_chapters:
        raise IntegrityError(f"Malformed batch checkpoint missing ordered_chapters/chapters: {ckpt_label}")

    out: list[dict[str, Any]] = []
    for field_name in ("ordered_chapters", "chapters"):
        if field_name not in data:
            continue
        raw = data[field_name]
        if isinstance(raw, list):
            for entry in raw:
                if not isinstance(entry, dict):
                    raise IntegrityError(f"Malformed entry in {ckpt_label} ({field_name}).")
                if entry.get("chapter_id") == chapter_id:
                    out.append(entry)
        elif isinstance(raw, dict):
            for k, entry in raw.items():
                if not isinstance(entry, dict):
                    raise IntegrityError(f"Malformed entry '{k}' in {ckpt_label} ({field_name}).")
                if k == chapter_id or entry.get("chapter_id") == chapter_id:
                    out.append(entry)
        else:
            raise IntegrityError(f"Malformed {field_name} field type in {ckpt_label}.")
    return out


def _find_matching_checkpoint_needs_review(
    series_dir: Path,
    *,
    chapter_id: str,
    output_ns: str,
    artifact_sha256: str,
    handoff_revision_sha256: str,
) -> list[str]:
    """Conservative fail-closed check supporting `ordered_chapters` + root `output_ns` and legacy `chapters`."""
    output_root = series_dir / "output"
    if is_symlink_or_reparse_point(output_root):
        raise IntegrityError(f"Blocked symlink/reparse output directory: {output_root}")
    if not output_root.is_dir():
        return []
    reasons: list[str] = []
    for first_ch in sorted(output_root.iterdir()):
        if is_symlink_or_reparse_point(first_ch):
            if first_ch.name == chapter_id:
                raise IntegrityError(f"Blocked symlink/reparse chapter output dir: {first_ch}")
            continue
        if not first_ch.is_dir():
            continue
        for sub in sorted(first_ch.iterdir()):
            if not sub.name.startswith("batchctl_"):
                continue
            if is_symlink_or_reparse_point(sub):
                raise IntegrityError(f"Blocked symlink/reparse batchctl dir: {sub}")
            if not sub.is_dir():
                continue
            ckpt_files = sorted(sub.glob("checkpoint*.json"))
            for ckpt in ckpt_files:
                ckpt_label = f"{sub.name}/{ckpt.name}"
                if is_symlink_or_reparse_point(ckpt):
                    raise IntegrityError(f"Blocked symlink/reparse checkpoint file: {ckpt_label}")
                if not ckpt.is_file():
                    continue
                try:
                    data = load_json_no_duplicates(ckpt, label=ckpt_label)
                except IntegrityError as exc:
                    raise IntegrityError(
                        f"Malformed batch checkpoint prevents safe NEEDS_REVIEW check: {ckpt_label} ({exc.message})"
                    ) from exc
                if not isinstance(data, dict):
                    raise IntegrityError(f"Malformed batch checkpoint root object: {ckpt_label}")

                root_ns_raw = data.get("output_ns")
                if root_ns_raw is not None and not isinstance(root_ns_raw, str):
                    raise IntegrityError(f"Invalid root output_ns in batch checkpoint: {ckpt_label}")
                root_ns = root_ns_raw.strip() if isinstance(root_ns_raw, str) and root_ns_raw.strip() else None

                candidates = _extract_checkpoint_entries(data, chapter_id=chapter_id, ckpt_label=ckpt_label)
                for item in candidates:
                    item_ns_raw = item.get("output_ns")
                    if item_ns_raw is not None and not isinstance(item_ns_raw, str):
                        raise IntegrityError(f"Invalid chapter output_ns in batch checkpoint: {ckpt_label}")
                    item_ns = item_ns_raw.strip() if isinstance(item_ns_raw, str) and item_ns_raw.strip() else None
                    if root_ns is not None and item_ns is not None and root_ns != item_ns:
                        raise IntegrityError(
                            f"Conflicting output_ns in batch checkpoint {ckpt_label}: root={root_ns!r} vs chapter={item_ns!r}."
                        )
                    eff_ns = item_ns if item_ns is not None else root_ns
                    status_upper = str(item.get("status") or "").upper()
                    if eff_ns is None:
                        if status_upper == "NEEDS_REVIEW":
                            reasons.append(f"batch_checkpoint_needs_review_unbound:{ckpt_label}")
                        continue
                    if eff_ns != output_ns:
                        continue
                    has_art = "artifact_sha256" in item and item["artifact_sha256"] is not None
                    rec_art = item.get("artifact_sha256")
                    if has_art:
                        if not isinstance(rec_art, str) or not SHA256_HEX_RE.fullmatch(rec_art):
                            raise IntegrityError(
                                f"Malformed artifact_sha256 in batch checkpoint {ckpt_label}: {rec_art!r}."
                            )
                        if rec_art.lower() != artifact_sha256.lower():
                            continue
                    has_rev = "handoff_revision_sha256" in item and item["handoff_revision_sha256"] is not None
                    rec_rev = item.get("handoff_revision_sha256")
                    if has_rev:
                        if not isinstance(rec_rev, str) or not SHA256_HEX_RE.fullmatch(rec_rev):
                            raise IntegrityError(
                                f"Malformed handoff_revision_sha256 in batch checkpoint {ckpt_label}: {rec_rev!r}."
                            )
                        if rec_rev.lower() != handoff_revision_sha256.lower():
                            continue
                    if status_upper == "NEEDS_REVIEW":
                        if not has_art:
                            reasons.append(f"batch_checkpoint_needs_review_no_provenance:{ckpt_label}")
                        else:
                            reasons.append(f"batch_checkpoint_needs_review:{ckpt_label}")
    return reasons


def _validate_chapter_source(
    chapters_root: Path,
    chapter_id: str,
) -> tuple[dict[str, Any], Decimal, list[dict[str, Any]], dict[str, str]]:
    ch_dir = ensure_contained_path(chapters_root, chapter_id, label=f"chapter '{chapter_id}'")
    if not ch_dir.is_dir():
        raise PreUploadGateError(f"Chapter directory missing: {ch_dir}")
    ch_meta = load_json_no_duplicates(
        ensure_contained_path(ch_dir, "chapter.json", label="chapter.json"),
        label=f"chapters/{chapter_id}/chapter.json",
    )
    if not isinstance(ch_meta, dict) or ch_meta.get("schema_version") != "kannimy-chapter/1.0":
        raise IntegrityError(f"Invalid chapter.json schema for '{chapter_id}'.")
    ch_num = parse_chapter_number(ch_meta.get("chapter_number"))

    page_count = ch_meta.get("page_count")
    assets = ch_meta.get("assets")
    if not isinstance(page_count, int) or isinstance(page_count, bool) or page_count <= 0:
        raise IntegrityError(f"Invalid or zero page_count in chapter.json for '{chapter_id}': {page_count!r}")
    if not isinstance(assets, list) or len(assets) != page_count:
        raise IntegrityError(
            f"chapter.json page_count ({page_count}) does not match assets length for '{chapter_id}'."
        )

    seen_indices: set[int] = set()
    seen_names: set[str] = set()
    ordered_assets: list[dict[str, Any]] = []
    for asset in assets:
        if not isinstance(asset, dict):
            raise IntegrityError(f"Malformed asset entry in chapter.json for '{chapter_id}'.")
        idx = asset.get("index")
        fn = asset.get("filename")
        w, h, sz, sha = asset.get("width"), asset.get("height"), asset.get("size_bytes"), asset.get("sha256")
        if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0 or idx in seen_indices:
            raise IntegrityError(f"Invalid or duplicate asset index {idx!r} in '{chapter_id}'.")
        seen_indices.add(idx)
        if not isinstance(fn, str) or fn.lower() in seen_names:
            raise IntegrityError(f"Invalid or duplicate asset filename {fn!r} in '{chapter_id}'.")
        seen_names.add(fn.lower())
        if not (isinstance(w, int) and not isinstance(w, bool) and w > 0 and isinstance(h, int) and not isinstance(h, bool) and h > 0):
            raise IntegrityError(f"Invalid asset dimensions for '{fn}' in '{chapter_id}'.")
        if not isinstance(sz, int) or isinstance(sz, bool) or sz < 0:
            raise IntegrityError(f"Invalid asset size_bytes for '{fn}' in '{chapter_id}'.")
        if not isinstance(sha, str) or not SHA256_HEX_RE.match(sha):
            raise IntegrityError(f"Invalid asset sha256 for '{fn}' in '{chapter_id}'.")
        ordered_assets.append(asset)

    ordered_by_index = sorted(ordered_assets, key=lambda a: int(a["index"]))
    ordered_by_nat = sorted(ordered_assets, key=lambda a: natural_sort_key(str(a["filename"])))
    if [a["filename"] for a in ordered_by_index] != [a["filename"] for a in ordered_by_nat]:
        raise IntegrityError(f"chapter.json asset index order disagrees with natural sort order in '{chapter_id}'.")

    for asset in ordered_by_index:
        fn = str(asset["filename"])
        img_path = ensure_contained_path(ch_dir, fn, label=f"source asset {fn}")
        if not img_path.is_file():
            raise IntegrityError(f"Missing source image '{fn}' in '{chapter_id}'.")
        if img_path.stat().st_size != int(asset["size_bytes"]):
            raise IntegrityError(f"Source image size mismatch for '{fn}' in '{chapter_id}'.")
        if compute_sha256(img_path).lower() != str(asset["sha256"]).lower():
            raise IntegrityError(f"Source image SHA-256 mismatch for '{fn}' in '{chapter_id}'.")
        try:
            with Image.open(img_path) as im:
                if im.size != (int(asset["width"]), int(asset["height"])):
                    raise IntegrityError(f"Source image dimensions mismatch for '{fn}' in '{chapter_id}'.")
        except IntegrityError:
            raise
        except Exception as exc:
            raise IntegrityError(f"Unreadable source image '{fn}' in '{chapter_id}': {exc}") from exc

    disk_images = sorted(
        (
            p.name
            for p in ch_dir.iterdir()
            if not is_symlink_or_reparse_point(p) and p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=natural_sort_key,
    )
    if sorted(seen_names) != sorted(n.lower() for n in disk_images):
        raise IntegrityError(
            f"Source images on disk ({disk_images}) do not match chapter.json assets in '{chapter_id}'."
        )

    ch_snapshot = snapshot_directory_hashes(ch_dir)
    return ch_meta, ch_num, ordered_by_index, ch_snapshot


def validate_chapter_for_upload(
    series_dir: Path,
    chapter_id: str,
    output_ns: str,
    *,
    allow_needs_review: bool = False,
) -> ValidatedChapter:
    """Run all fail-closed Pre-Upload Gate checks for one chapter + namespace."""
    validate_safe_single_segment(chapter_id, label="chapter_id")
    validate_safe_namespace(output_ns)

    series, has_cover, cover_filename, cover_sha, archive_meta = _load_and_validate_series(series_dir)
    chapters_root = ensure_contained_path(series_dir, "chapters", label="chapters/")
    ch_meta, ch_num, ordered_assets, ch_snapshot = _validate_chapter_source(chapters_root, chapter_id)
    expected_page_count = int(ch_meta["page_count"])
    expected_source_names = [str(a["filename"]) for a in ordered_assets]

    ns_dir = resolve_output_subpath(series_dir, chapter_id, output_ns, label=f"output/{chapter_id}/{output_ns}")
    if not ns_dir.is_dir():
        raise PreUploadGateError(f"Missing output namespace directory: output/{chapter_id}/{output_ns}")

    # 1. regions.json + clean/ + masks/
    regions_path = resolve_output_subpath(series_dir, chapter_id, output_ns, "regions.json", label="regions.json")
    artifact = load_json_no_duplicates(regions_path, label="regions.json")
    clean_dir = resolve_output_subpath(series_dir, chapter_id, output_ns, "clean", label="clean/")
    masks_raw = ns_dir / "masks"
    masks_dir = (
        resolve_output_subpath(series_dir, chapter_id, output_ns, "masks", label="masks/")
        if (masks_raw.exists() or is_symlink_or_reparse_point(masks_raw))
        else None
    )
    verify_artifact_integrity(artifact, clean_dir=clean_dir, masks_dir=masks_dir)

    if artifact.get("series_slug") != series["slug"]:
        raise IntegrityError(
            f"regions.json series_slug ({artifact.get('series_slug')!r}) != series.json ({series['slug']!r})."
        )
    if artifact.get("chapter_id") != chapter_id:
        raise IntegrityError(f"regions.json chapter_id ({artifact.get('chapter_id')!r}) != '{chapter_id}'.")
    art_job_id = artifact.get("job_id")
    if not isinstance(art_job_id, str) or not art_job_id.strip():
        raise IntegrityError("regions.json missing valid non-empty job_id.")
    art_provider = artifact.get("provider")
    if not isinstance(art_provider, str) or not art_provider.strip():
        raise IntegrityError("regions.json missing valid provider.")
    if art_provider.strip().lower() == "mock":
        raise IntegrityError("Refusing to upload output generated with mock GPU provider.")
    if len(artifact["pages"]) != expected_page_count:
        raise IntegrityError(
            f"Partial/mismatched vision pages ({len(artifact['pages'])} != {expected_page_count}); refusing upload."
        )

    # Cross-check EVERY artifact page 1-to-1 against ordered chapter.json source assets (contiguous 0..N-1).
    art_pages_sorted = sorted(artifact["pages"], key=lambda p: p.get("page_index", -1))
    seen_page_indices: set[int] = set()
    for pos, (asset, pg) in enumerate(zip(ordered_assets, art_pages_sorted)):
        pidx = pg.get("page_index")
        if not isinstance(pidx, int) or isinstance(pidx, bool) or pidx != pos or pidx in seen_page_indices:
            raise IntegrityError(
                f"regions.json page_index values must be unique and contiguous 0..{expected_page_count - 1} (got {pidx!r} at pos {pos})."
            )
        seen_page_indices.add(pidx)
        if pg.get("source_filename") != asset["filename"]:
            raise IntegrityError(
                f"Artifact page {pos} source_filename mismatch: {pg.get('source_filename')!r} != {asset['filename']!r}."
            )
        if str(pg.get("source_sha256") or "").lower() != str(asset["sha256"]).lower():
            raise IntegrityError(
                f"Artifact page {pos} source_sha256 mismatch for '{asset['filename']}'."
            )
        if (int(pg["width"]), int(pg["height"])) != (int(asset["width"]), int(asset["height"])):
            raise IntegrityError(
                f"Artifact page {pos} dimensions mismatch for '{asset['filename']}'."
            )

    # 2. input_snapshot.json (aligned with engine HEAD 6a699c2 `logical_job_key`, plus strict guards on optional fields)
    snap_path = resolve_output_subpath(
        series_dir, chapter_id, output_ns, "input_snapshot.json", label="input_snapshot.json"
    )
    snap = load_json_no_duplicates(snap_path, label="input_snapshot.json")
    if not isinstance(snap, dict) or snap.get("schema_version") != "kannimy-input-snapshot/1.0":
        raise IntegrityError("Invalid input_snapshot.json schema.")
    if snap.get("status") != "COMPLETED":
        raise IntegrityError(f"input_snapshot.json is not COMPLETED (status={snap.get('status')!r}).")

    expected_logical_key = f"{series['slug']}/{chapter_id}/{output_ns}"
    has_provider_field = "provider" in snap
    has_logical_key = "logical_job_key" in snap
    if not has_provider_field and not has_logical_key:
        raise IntegrityError("input_snapshot.json missing both 'provider' and 'logical_job_key' provenance fields.")

    vr_raw = ns_dir / "vision_reuse.json"
    has_reuse_file = vr_raw.exists() or is_symlink_or_reparse_point(vr_raw)
    reuse_meta: dict[str, Any] | None = None
    reuse_source_ns: str | None = None
    if has_reuse_file:
        reuse_meta, reuse_source_ns = _verify_vision_reuse_provenance(
            series_dir,
            series["slug"],
            chapter_id,
            output_ns,
            artifact,
            art_job_id,
            art_provider,
            snap,
        )
    elif has_logical_key and snap.get("logical_job_key") != expected_logical_key:
        raise IntegrityError(
            f"input_snapshot.json logical_job_key mismatch: {snap.get('logical_job_key')!r} != {expected_logical_key!r}."
        )
    if has_provider_field:
        snap_prov = snap.get("provider")
        if not isinstance(snap_prov, str) or snap_prov.strip().lower() != art_provider.strip().lower():
            raise IntegrityError("input_snapshot.json provider missing or mismatch against regions.json.")

    if "chapter_id" in snap and snap.get("chapter_id") != chapter_id:
        raise IntegrityError(f"input_snapshot.json chapter_id mismatch: {snap.get('chapter_id')!r} != '{chapter_id}'.")
    expected_snap_ns = reuse_source_ns if reuse_source_ns is not None else output_ns
    if "output_namespace" in snap and snap.get("output_namespace") != expected_snap_ns:
        raise IntegrityError(
            f"input_snapshot.json output_namespace mismatch: {snap.get('output_namespace')!r} != '{expected_snap_ns}'."
        )
    if "selected_pages" in snap and snap["selected_pages"] is not None:
        sel = snap["selected_pages"]
        if not isinstance(sel, list) or not all(isinstance(x, str) for x in sel) or set(sel) != set(expected_source_names):
            raise IntegrityError(
                f"input_snapshot.json indicates partial/mismatched selected_pages: {sel!r}."
            )
    if snap.get("job_id") != art_job_id:
        raise IntegrityError("input_snapshot.json job_id mismatch against regions.json.")
    if str(snap.get("artifact_sha256") or "").lower() != str(artifact.get("artifact_sha256") or "").lower():
        raise IntegrityError("input_snapshot.json artifact_sha256 mismatch against regions.json.")
    if snap.get("files") != ch_snapshot:
        raise IntegrityError(f"Source immutability violation: chapters/{chapter_id} changed since vision snapshot.")

    # Cross-check optional vision_meta.json when emitted by engine HEAD 6a699c2.
    vm_raw = ns_dir / "vision_meta.json"
    if vm_raw.exists() or is_symlink_or_reparse_point(vm_raw):
        vm_path = resolve_output_subpath(series_dir, chapter_id, output_ns, "vision_meta.json", label="vision_meta.json")
        vm = load_json_no_duplicates(vm_path, label="vision_meta.json")
        if not isinstance(vm, dict) or vm.get("schema_version") != "kannimy-vision-meta/1.0":
            raise IntegrityError("Invalid vision_meta.json schema.")
        if vm.get("job_id") != art_job_id:
            raise IntegrityError("vision_meta.json job_id mismatch against regions.json.")
        if str(vm.get("artifact_sha256") or "").lower() != str(artifact.get("artifact_sha256") or "").lower():
            raise IntegrityError("vision_meta.json artifact_sha256 mismatch against regions.json.")
        vm_prov = vm.get("provider")
        if not isinstance(vm_prov, str) or vm_prov.strip().lower() != art_provider.strip().lower():
            raise IntegrityError("vision_meta.json provider mismatch against regions.json.")

    # 3. handoff/state.json + active revision digest (strict total_chunks + request/response file verification)
    state_path = resolve_output_subpath(
        series_dir, chapter_id, output_ns, "handoff", "state.json", label="handoff/state.json"
    )
    state = load_json_no_duplicates(state_path, label="handoff/state.json")
    if not isinstance(state, dict):
        raise IntegrityError("handoff/state.json must be a JSON object.")
    if state.get("chapter_id") != chapter_id:
        raise IntegrityError("handoff/state.json chapter_id mismatch.")
    if str(state.get("artifact_sha256") or "").lower() != str(artifact.get("artifact_sha256") or "").lower():
        raise IntegrityError("handoff/state.json artifact_sha256 mismatch against regions.json.")
    chunks = state.get("chunks")
    total_chunks = state.get("total_chunks")
    if not isinstance(chunks, list) or not chunks:
        raise IntegrityError("handoff/state.json contains zero chunks.")
    if not isinstance(total_chunks, int) or isinstance(total_chunks, bool) or total_chunks <= 0:
        raise IntegrityError(f"handoff/state.json total_chunks must be a positive int (got {total_chunks!r}).")
    if len(chunks) != total_chunks:
        raise IntegrityError(f"handoff/state.json chunk count ({len(chunks)}) != total_chunks ({total_chunks}).")
    seen_req_ids: set[str] = set()
    for ch_entry in chunks:
        if not isinstance(ch_entry, dict):
            raise IntegrityError("Malformed chunk entry in handoff/state.json.")
        req_id = ch_entry.get("request_id")
        if not isinstance(req_id, str) or not req_id or req_id in seen_req_ids:
            raise IntegrityError(f"Invalid or duplicate request_id in handoff/state.json: {req_id!r}")
        seen_req_ids.add(req_id)
        if ch_entry.get("status") != "SUBMITTED":
            raise IntegrityError(f"Chunk '{req_id}' is not SUBMITTED (status={ch_entry.get('status')!r}).")
        req_rel = ch_entry.get("request_file")
        if not isinstance(req_rel, str) or not req_rel.strip():
            raise IntegrityError(f"Submitted chunk '{req_id}' missing request_file.")
        req_parts = validate_safe_relative_posix_path(req_rel, label="handoff request_file")
        req_path = resolve_output_subpath(series_dir, chapter_id, output_ns, "handoff", *req_parts, label="handoff request_file")
        if not req_path.is_file():
            raise IntegrityError(f"Missing handoff request file for '{req_id}': {req_path}")
        resp_rel = ch_entry.get("response_file")
        if not isinstance(resp_rel, str) or not resp_rel.strip():
            raise IntegrityError(f"Submitted chunk '{req_id}' missing response_file.")
        resp_parts = validate_safe_relative_posix_path(resp_rel, label="handoff response_file")
        resp_path = resolve_output_subpath(series_dir, chapter_id, output_ns, "handoff", *resp_parts, label="handoff response_file")
        if not resp_path.is_file():
            raise IntegrityError(f"Missing handoff response file for '{req_id}': {resp_path}")
    active_rev = compute_handoff_revision_sha256(series_dir, chapter_id, output_ns, state=state)

    # 4. test_report.json
    report_path = resolve_output_subpath(
        series_dir, chapter_id, output_ns, "test_report.json", label="test_report.json"
    )
    report = load_json_no_duplicates(report_path, label="test_report.json")
    if not isinstance(report, dict):
        raise IntegrityError("test_report.json must be a JSON object.")
    if report.get("series_slug") not in (None, series["slug"]):
        raise IntegrityError("test_report.json series_slug mismatch.")
    if report.get("chapter_id") not in (None, chapter_id):
        raise IntegrityError("test_report.json chapter_id mismatch.")
    if report.get("output_namespace") not in (None, output_ns):
        raise IntegrityError("test_report.json output_namespace mismatch.")
    if report.get("mode") != "cpu_resume":
        raise IntegrityError(f"test_report.json mode must be 'cpu_resume', got {report.get('mode')!r}.")
    if report.get("job_id") != art_job_id:
        raise IntegrityError("test_report.json job_id mismatch against regions.json.")
    rep_provider = report.get("provider")
    if not isinstance(rep_provider, str) or rep_provider.strip().lower() != art_provider.strip().lower():
        raise IntegrityError("test_report.json provider mismatch against regions.json.")
    if rep_provider.strip().lower() == "mock":
        raise IntegrityError("Refusing to upload output from mock provider.")
    if report.get("source_integrity_verified") is not True or report.get("artifact_integrity_verified") is not True:
        raise IntegrityError("test_report.json integrity flags must both be boolean true.")
    errs = report.get("errors")
    if not isinstance(errs, list) or len(errs) != 0:
        raise IntegrityError(f"test_report.json contains errors: {errs!r}")
    rep_pages = report.get("page_count")
    if not isinstance(rep_pages, int) or isinstance(rep_pages, bool) or rep_pages != expected_page_count:
        raise IntegrityError(f"Refusing partial/mismatched render ({rep_pages!r} != {expected_page_count} pages).")
    metadata = report.get("metadata")
    if not isinstance(metadata, dict):
        raise IntegrityError("test_report.json metadata must be a JSON object.")
    rep_rv = metadata.get("reused_vision")
    if reuse_meta is not None:
        if not isinstance(rep_rv, dict):
            raise IntegrityError("test_report.json missing metadata.reused_vision for reused namespace.")
        for rk in (
            "schema_version",
            "series_slug",
            "chapter_id",
            "source_output_ns",
            "target_output_ns",
            "source_job_id",
            "logical_job_key",
            "source_provider",
            "artifact_sha256",
            "copied_files_sha256",
        ):
            if rep_rv.get(rk) != reuse_meta.get(rk):
                raise IntegrityError(f"test_report.json metadata.reused_vision mismatch on '{rk}'.")
    elif rep_rv is not None:
        raise IntegrityError("test_report.json declares metadata.reused_vision without vision_reuse.json.")
    if str(metadata.get("handoff_revision_sha256") or "").lower() != active_rev.lower():
        raise IntegrityError("test_report.json is stale relative to active handoff revision (re-run CPU resume).")
    sha_map = metadata.get("translated_sha256")
    if not isinstance(sha_map, dict) or not sha_map:
        raise IntegrityError("test_report.json missing metadata.translated_sha256.")

    # 5. translated/ exact set + SHA-256 + PNG decode + dims
    translated_files, verified_sha_map = verify_translated_outputs_strict(
        series_dir, chapter_id, output_ns, artifact, sha_map
    )

    # 6. TR-07 render_overrides.json + recomputed masks
    preserved_count, overrides_sha = verify_render_overrides_on_disk(
        series_dir, chapter_id, output_ns, artifact, metadata
    )

    # 7. NEEDS_REVIEW policy (only bypassed by explicit --allow-needs-review; integrity never bypassed!)
    needs_review_regions = [r["region_id"] for r in artifact["regions"] if bool(r.get("needs_review"))]
    needs_review_reasons: list[str] = []
    if needs_review_regions:
        needs_review_reasons.append(f"regions_needs_review:{len(needs_review_regions)}")
    empty_ocr_total = int(report.get("empty_ocr_regions") or 0)
    if empty_ocr_total > 0 and not needs_review_regions:
        needs_review_reasons.append(f"empty_ocr_regions:{empty_ocr_total}")
    ckpt_reasons = _find_matching_checkpoint_needs_review(
        series_dir,
        chapter_id=chapter_id,
        output_ns=output_ns,
        artifact_sha256=str(artifact["artifact_sha256"]),
        handoff_revision_sha256=active_rev,
    )
    needs_review_reasons.extend(ckpt_reasons)

    needs_review_count = max(len(needs_review_regions), empty_ocr_total, 1 if ckpt_reasons else 0)
    warnings: list[str] = []
    if preserved_count > 0:
        warnings.append(f"PRESERVED_REGIONS: {preserved_count} region(s) explicitly preserve source artwork.")
    if needs_review_reasons:
        if not allow_needs_review:
            raise NeedsReviewError(
                f"Chapter '{chapter_id}' ({output_ns}) has QA NEEDS_REVIEW flags "
                f"({', '.join(needs_review_reasons)}). Pass --allow-needs-review only after user approval.",
                details={
                    "chapter_id": chapter_id,
                    "needs_review_count": needs_review_count,
                    "needs_review_reasons": needs_review_reasons,
                },
            )
        warnings.append(f"NEEDS_REVIEW_ALLOWED: {', '.join(needs_review_reasons)}")

    fingerprint = compute_input_fingerprint(
        chapter_snapshot=ch_snapshot,
        artifact_sha256=str(artifact["artifact_sha256"]),
        handoff_revision_sha256=active_rev,
        translated_sha256=verified_sha_map,
        render_overrides_sha256=overrides_sha,
        cover_sha256=cover_sha,
        series_archive_metadata=archive_meta,
    )

    return ValidatedChapter(
        series_dir=series_dir.resolve(),
        series_slug=series["slug"],
        series_title=series["title"],
        chapter_id=chapter_id,
        chapter_number=format_decimal_number(ch_num),
        chapter_title=ch_meta.get("chapter_title") if isinstance(ch_meta.get("chapter_title"), str) else None,
        output_ns=output_ns,
        provider=art_provider.strip().lower(),
        job_id=art_job_id,
        artifact_sha256=str(artifact["artifact_sha256"]).lower(),
        handoff_revision_sha256=active_rev.lower(),
        input_fingerprint=fingerprint,
        page_count=expected_page_count,
        translated_files=translated_files,
        translated_sha256=verified_sha_map,
        has_cover=has_cover,
        cover_filename=cover_filename,
        cover_sha256=cover_sha,
        preserved_region_count=preserved_count,
        needs_review_count=needs_review_count,
        needs_review_reasons=needs_review_reasons,
        warnings=warnings,
    )
