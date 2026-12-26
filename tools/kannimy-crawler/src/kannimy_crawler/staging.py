"""Post-Fetch Normalizer & Integrity Gate for staging_fetch providers.

Validates raw files emitted by external CLI/server backends before handing a
normalized AcquisitionManifest to KannimyFolderImporter.

Security note: a staging directory is NOT a security sandbox, and SSRF guards
inside ImageDownloader do not automatically apply to external CLI binaries.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Iterable

from kannimy_crawler.contracts import (
    ACQUISITION_SCHEMA_VERSION,
    AcquisitionManifest,
    AssetDescriptor,
    ChapterDescriptor,
    CrawlOptions,
    CrawlResult,
    ProvenanceDescriptor,
    SeriesDescriptor,
)
from kannimy_crawler.download import (
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_MAX_IMAGE_DIMENSION,
    DEFAULT_MAX_IMAGE_PIXELS,
    inspect_and_verify_image,
)
from kannimy_crawler.errors import StagingValidationError
from kannimy_crawler.paths import (
    atomic_write_bytes,
    create_exclusive_temp_file,
    ensure_no_reparse_ancestors,
    is_symlink_or_reparse_point,
    safe_rmtree,
    validate_safe_single_segment,
)

_ALLOWED_IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
_FORBIDDEN_ARCHIVE_EXTS = frozenset({".cbz", ".cbr", ".zip", ".epub", ".pdf", ".rar", ".7z"})
_NATURAL_TOKEN_RE = re.compile(r"(\d+)")


def natural_sort_key(text: str) -> tuple[tuple[int, int | str], ...]:
    """Deterministic natural numeric sort key so '2.jpg' sorts before '10.jpg'."""
    parts = _NATURAL_TOKEN_RE.split(text.lower())
    key: list[tuple[int, int | str]] = []
    for p in parts:
        if not p:
            continue
        if p.isdigit():
            key.append((0, int(p)))
        else:
            key.append((1, p))
    return tuple(key)


def compute_options_fingerprint(options: CrawlOptions | None, *, include_cover: bool = True, cover_size: str = "original") -> str:
    """Compute canonical SHA-256 fingerprint of CrawlOptions fields affecting staging output."""
    opts = options or CrawlOptions()
    payload = {
        "data_saver": bool(opts.data_saver),
        "group_filter": (opts.group_filter or "").strip().lower() or None,
        "max_image_pixels": opts.max_image_pixels or DEFAULT_MAX_IMAGE_PIXELS,
        "max_image_dimension": opts.max_image_dimension or DEFAULT_MAX_IMAGE_DIMENSION,
        "max_image_bytes": opts.max_image_bytes or DEFAULT_MAX_IMAGE_BYTES,
        "include_cover": bool(include_cover),
        "cover_size": (cover_size or "original").strip().lower(),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scan_raw_directory(raw_root: Path) -> tuple[list[Path], list[Path]]:
    """Safely walk raw_root rejecting symlinks/reparse points and archive outputs.

    Returns (page_image_paths, cover_image_paths).
    """
    ensure_no_reparse_ancestors(raw_root, label="raw staging root")
    if is_symlink_or_reparse_point(raw_root):
        raise StagingValidationError(f"Raw staging root is a symlink or reparse point: {raw_root}")
    if not raw_root.is_dir():
        raise StagingValidationError(f"Raw staging directory does not exist: {raw_root}")

    resolved_root = raw_root.resolve()
    pages_by_parent: dict[Path, list[Path]] = {}
    cover_candidates: list[Path] = []

    for dirpath, dirnames, filenames in os.walk(raw_root, followlinks=False):
        current_dir = Path(dirpath)
        for dname in list(dirnames):
            dpath = current_dir / dname
            if is_symlink_or_reparse_point(dpath):
                raise StagingValidationError(f"Blocked symlink or reparse-point directory in staging: {dpath}")
            if not dpath.resolve().is_relative_to(resolved_root):
                raise StagingValidationError(f"Directory escapes staging root: {dpath}")

        for fname in filenames:
            fpath = current_dir / fname
            if is_symlink_or_reparse_point(fpath):
                raise StagingValidationError(f"Blocked symlink or reparse-point file in staging: {fpath}")
            resolved_file = fpath.resolve()
            if not resolved_file.is_relative_to(resolved_root):
                raise StagingValidationError(f"File escapes staging root: {fpath}")

            ext = fpath.suffix.lower()
            if ext in _FORBIDDEN_ARCHIVE_EXTS:
                raise StagingValidationError(
                    f"Unexpected archive output '{fpath.name}' in raw staging directory; expected raw images only."
                )
            if ext not in _ALLOWED_IMAGE_EXTS:
                continue

            if fpath.stem.lower() == "cover":
                cover_candidates.append(fpath)
            else:
                pages_by_parent.setdefault(current_dir.resolve(), []).append(fpath)

    if len(pages_by_parent) > 1:
        dirs_list = sorted(str(p.relative_to(resolved_root)) for p in pages_by_parent.keys())
        raise StagingValidationError(
            f"Ambiguous multiple image directories in raw staging output: {dirs_list}"
        )
    if not pages_by_parent:
        raise StagingValidationError(f"No valid image files found in raw staging directory: {raw_root}")

    page_files = next(iter(pages_by_parent.values()))
    # Detect natural-sort ties (e.g., '1.png' and '01.png') — fail closed on ambiguous ordering (CRAWLER-R1-O04)
    seen_keys: dict[tuple[tuple[int, int | str], ...], str] = {}
    for pf in page_files:
        k = natural_sort_key(pf.name)
        if k in seen_keys:
            raise StagingValidationError(
                f"Ambiguous natural-sort ordering tie between '{seen_keys[k]}' and '{pf.name}'."
            )
        seen_keys[k] = pf.name
    page_files.sort(key=lambda p: natural_sort_key(p.name))
    cover_candidates.sort(key=lambda p: (len(p.relative_to(resolved_root).parts), natural_sort_key(p.name)))
    return page_files, cover_candidates


def _atomic_copy_verified(src: Path, dst: Path, expected_sha256: str) -> None:
    ensure_no_reparse_ancestors(dst, stop_at=dst.parent, label="normalized target file")
    if is_symlink_or_reparse_point(dst):
        raise StagingValidationError(f"Blocked symlink or reparse point at normalized target: {dst}")
    tmp_dst = create_exclusive_temp_file(dst.parent, prefix=f".{dst.name}.", suffix=".part")
    try:
        shutil.copy2(src, tmp_dst)
        actual_sha = _sha256_file(tmp_dst)
        if actual_sha.lower() != expected_sha256.lower():
            raise StagingValidationError(
                f"SHA-256 mismatch while normalizing '{src.name}' -> '{dst.name}'."
            )
        if is_symlink_or_reparse_point(dst):
            raise StagingValidationError(f"Blocked symlink or reparse point at normalized target: {dst}")
        os.replace(tmp_dst, dst)
    except Exception:
        tmp_dst.unlink(missing_ok=True)
        raise


def _canonical_ext_from_pil_format(pil_format: str | None, fallback_suffix: str) -> str:
    mapping = {
        "JPEG": ".jpg",
        "PNG": ".png",
        "WEBP": ".webp",
    }
    if pil_format and pil_format.upper() in mapping:
        ext = fallback_suffix.lower()
        if ext == ".jpeg" and pil_format.upper() == "JPEG":
            return ".jpg"
        return ext if ext in (".jpg", ".png", ".webp") else mapping[pil_format.upper()]
    return fallback_suffix.lower()


def normalize_staging_directory(
    raw_dir: Path,
    normalized_dir: Path,
    *,
    series: SeriesDescriptor,
    chapter: ChapterDescriptor,
    provider_id: str,
    source_url: str,
    provider_api_version: str = "unknown",
    backend_name: str | None = None,
    backend_version: str | None = None,
    expected_page_count: int | None = None,
    options: CrawlOptions | None = None,
    options_fingerprint: str | None = None,
    extra_cover_candidates: Iterable[Path] | None = None,
    warnings: list[str] | None = None,
    elapsed_time_s: float | None = None,
) -> CrawlResult:
    """Validate raw fetched files and atomically emit normalized staging artifacts."""
    t0 = time.perf_counter()
    opts = options or CrawlOptions()
    max_px = opts.max_image_pixels or DEFAULT_MAX_IMAGE_PIXELS
    max_dim = opts.max_image_dimension or DEFAULT_MAX_IMAGE_DIMENSION
    max_sz = opts.max_image_bytes or DEFAULT_MAX_IMAGE_BYTES
    out_warnings = list(warnings) if warnings else []

    raw_path = Path(raw_dir)
    norm_path = Path(normalized_dir)

    # CRITICAL (CRAWLER-R1-A05): check symlinks/reparse points on UN-RESOLVED path & ancestors BEFORE resolve()/rmtree!
    ensure_no_reparse_ancestors(raw_path, label="raw staging directory")
    ensure_no_reparse_ancestors(norm_path, label="normalized staging directory")

    page_files, detected_covers = _scan_raw_directory(raw_path)
    if expected_page_count is not None and expected_page_count > 0 and len(page_files) != expected_page_count:
        raise StagingValidationError(
            f"Fetched page count mismatch: got {len(page_files)}, expected {expected_page_count}."
        )

    all_cover_candidates: list[Path] = list(detected_covers)
    if extra_cover_candidates:
        raw_root_resolved = raw_path.expanduser().resolve()
        for cand in extra_cover_candidates:
            ensure_no_reparse_ancestors(cand, stop_at=raw_path, label="cover candidate")
            if is_symlink_or_reparse_point(cand):
                raise StagingValidationError(f"Blocked symlink/reparse cover file: {cand}")
            if not cand.expanduser().resolve().is_relative_to(raw_root_resolved):
                raise StagingValidationError(f"Cover file escapes raw staging root: {cand}")
            all_cover_candidates.append(cand)

    # Only delete pre-existing norm_path AFTER un-resolved symlink/reparse and containment checks pass.
    norm_resolved = norm_path.expanduser().resolve()
    if norm_resolved.exists():
        safe_rmtree(norm_resolved, allowed_parent=norm_resolved.parent, label="normalized staging directory")
    norm_resolved.mkdir(parents=True, exist_ok=True)
    normalized_root = norm_resolved

    pad_width = max(3, len(str(len(page_files))))
    assets: list[AssetDescriptor] = []
    for idx, src_path in enumerate(page_files):
        info = inspect_and_verify_image(
            src_path,
            max_pixels=max_px,
            max_dimension=max_dim,
            max_bytes=max_sz,
            require_extension_match=True,
        )
        if not info.is_valid or not info.sha256 or not info.width or not info.height:
            raise StagingValidationError(
                f"Invalid image '{src_path.name}' in raw staging directory: {info.reason}"
            )
        canon_ext = _canonical_ext_from_pil_format(info.pil_format, src_path.suffix)
        target_name = validate_safe_single_segment(f"{idx + 1:0{pad_width}d}{canon_ext}", label="asset filename")
        _atomic_copy_verified(src_path, normalized_root / target_name, info.sha256)
        assets.append(
            AssetDescriptor(
                index=idx,
                filename=target_name,
                url=None,
                sha256=info.sha256,
                width=info.width,
                height=info.height,
                size_bytes=info.size_bytes,
                mime_type=info.mime_type or "application/octet-stream",
            )
        )

    cover_asset: AssetDescriptor | None = None
    if all_cover_candidates:
        cov_src = all_cover_candidates[0]
        cov_info = inspect_and_verify_image(
            cov_src,
            max_pixels=max_px,
            max_dimension=max_dim,
            max_bytes=max_sz,
            require_extension_match=True,
        )
        if cov_info.is_valid and cov_info.sha256 and cov_info.width and cov_info.height:
            cov_ext = _canonical_ext_from_pil_format(cov_info.pil_format, cov_src.suffix)
            cov_name = validate_safe_single_segment(f"cover{cov_ext}", label="cover filename")
            _atomic_copy_verified(cov_src, normalized_root / cov_name, cov_info.sha256)
            cover_asset = AssetDescriptor(
                index=0,
                filename=cov_name,
                url=series.cover_url,
                sha256=cov_info.sha256,
                width=cov_info.width,
                height=cov_info.height,
                size_bytes=cov_info.size_bytes,
                mime_type=cov_info.mime_type or "application/octet-stream",
            )
        else:
            out_warnings.append(f"Skipped invalid cover file '{cov_src.name}': {cov_info.reason}")
    elif not series.cover_url:
        out_warnings.append("Series metadata did not include a cover URL.")

    if not series.authors:
        out_warnings.append("Series metadata did not include author names.")

    updated_chapter = chapter.model_copy(update={"page_count": len(assets), "series": series})
    attribution = f"Acquired via {provider_id} provider"
    if backend_name:
        ver_suffix = f" {backend_version}" if backend_version else ""
        attribution = f"{attribution} ({backend_name}{ver_suffix} backend)"

    provenance = ProvenanceDescriptor(
        retrieved_at=datetime.now(timezone.utc).isoformat(),
        provider_api_version=provider_api_version,
        backend_name=backend_name,
        backend_version=backend_version,
        options_fingerprint=options_fingerprint,
        policy_checked_at=datetime.now(timezone.utc).isoformat(),
        scanlation_groups=list(updated_chapter.scanlation_groups),
        attribution=attribution,
    )
    manifest = AcquisitionManifest(
        schema_version=ACQUISITION_SCHEMA_VERSION,
        provider=provider_id,
        source_url=source_url,
        series=series,
        chapter=updated_chapter,
        assets=assets,
        cover_asset=cover_asset,
        provenance=provenance,
    )
    manifest_path = normalized_root / "acquisition_manifest.json"
    atomic_write_bytes(
        manifest_path,
        manifest.to_json(indent=2).encode("utf-8"),
        allowed_parent=normalized_root,
        label="staging manifest",
    )

    total_elapsed = elapsed_time_s if elapsed_time_s is not None else round(time.perf_counter() - t0, 3)
    return CrawlResult(
        success=True,
        manifest=manifest,
        staging_dir=str(normalized_root),
        downloaded_pages=len(assets),
        total_pages=len(assets),
        new_assets_downloaded=len(assets),
        elapsed_time_s=total_elapsed,
        duplicate_detected=False,
        timing={"staging_normalize_wall_ms": round((time.perf_counter() - t0) * 1000.0, 2)},
        warnings=out_warnings,
        errors=[],
    )


def load_verified_staging_manifest(
    normalized_dir: Path,
    *,
    expected_provider: str,
    expected_chapter_id: str,
    expected_series_id: str | None = None,
    expected_group: str | None = None,
    expected_options_fingerprint: str | None = None,
    options: CrawlOptions | None = None,
) -> CrawlResult | None:
    """Reuse a previously COMPLETED staging fetch ONLY if identity, options, schema,
    filenames/indices, page count, real Pillow image decoding, dimensions, sizes,
    and SHA-256 hashes all verify cleanly.
    """
    norm_path = Path(normalized_dir)
    try:
        ensure_no_reparse_ancestors(norm_path, label="normalized staging directory")
    except StagingValidationError:
        return None
    if not norm_path.is_dir():
        return None

    manifest_path = norm_path / "acquisition_manifest.json"
    if not manifest_path.is_file() or is_symlink_or_reparse_point(manifest_path):
        return None
    try:
        manifest = AcquisitionManifest.from_json(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    if manifest.schema_version != ACQUISITION_SCHEMA_VERSION:
        return None
    if manifest.provider != expected_provider:
        return None
    if expected_series_id is not None and manifest.series.provider_series_id != expected_series_id:
        return None
    if manifest.chapter.provider_chapter_id != expected_chapter_id:
        return None
    if expected_group is not None and expected_group.strip():
        eg = expected_group.strip().lower()
        if not any(g.strip().lower() == eg for g in manifest.chapter.scanlation_groups):
            return None
    if expected_options_fingerprint is not None:
        if manifest.provenance.options_fingerprint != expected_options_fingerprint:
            return None
    if not manifest.assets or manifest.chapter.page_count != len(manifest.assets):
        return None

    opts = options or CrawlOptions()
    max_px = opts.max_image_pixels or DEFAULT_MAX_IMAGE_PIXELS
    max_dim = opts.max_image_dimension or DEFAULT_MAX_IMAGE_DIMENSION
    max_sz = opts.max_image_bytes or DEFAULT_MAX_IMAGE_BYTES

    resolved_root = norm_path.resolve()
    seen_names: set[str] = set()
    ordered_assets = sorted(manifest.assets, key=lambda a: a.index)
    for expected_idx, asset in enumerate(ordered_assets):
        if asset.index != expected_idx:
            return None
        try:
            safe_fn = validate_safe_single_segment(asset.filename, label="asset filename")
        except Exception:
            return None
        if safe_fn.lower() in seen_names:
            return None
        seen_names.add(safe_fn.lower())
        if not asset.sha256 or not asset.width or not asset.height or not asset.size_bytes:
            return None

        img_path = norm_path / safe_fn
        if not img_path.is_file() or is_symlink_or_reparse_point(img_path):
            return None
        if not img_path.resolve().is_relative_to(resolved_root):
            return None
        info = inspect_and_verify_image(
            img_path,
            max_pixels=max_px,
            max_dimension=max_dim,
            max_bytes=max_sz,
            require_extension_match=True,
        )
        if not info.is_valid or not info.sha256:
            return None
        if info.sha256.lower() != asset.sha256.lower():
            return None
        if info.width != asset.width or info.height != asset.height or info.size_bytes != asset.size_bytes:
            return None

    if manifest.cover_asset is not None:
        cov = manifest.cover_asset
        if not cov.sha256 or not cov.width or not cov.height or not cov.size_bytes:
            return None
        try:
            safe_cov = validate_safe_single_segment(cov.filename, label="cover filename")
        except Exception:
            return None
        cov_path = norm_path / safe_cov
        if not cov_path.is_file() or is_symlink_or_reparse_point(cov_path):
            return None
        if not cov_path.resolve().is_relative_to(resolved_root):
            return None
        cov_info = inspect_and_verify_image(
            cov_path,
            max_pixels=max_px,
            max_dimension=max_dim,
            max_bytes=max_sz,
            require_extension_match=True,
        )
        if not cov_info.is_valid or not cov_info.sha256:
            return None
        if cov_info.sha256.lower() != cov.sha256.lower():
            return None
        if cov_info.width != cov.width or cov_info.height != cov.height or cov_info.size_bytes != cov.size_bytes:
            return None

    return CrawlResult(
        success=True,
        manifest=manifest,
        staging_dir=str(resolved_root),
        downloaded_pages=len(manifest.assets),
        total_pages=len(manifest.assets),
        new_assets_downloaded=0,
        elapsed_time_s=0.0,
        duplicate_detected=True,
        warnings=["Reused completed verified staging fetch."],
        errors=[],
    )
