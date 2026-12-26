"""Kannimy Series Folder Importer.

Transfers a verified CrawlResult into the canonical kannimy comic folder layout:
  <series_slug>/
  ├── series.json                  # schema_version: "kannimy-series/1.0"
  ├── lore.txt                     # optional user lore (NEVER overwritten)
  ├── chapters/
  │   └── chapter_<num>/
  │       ├── chapter.json         # schema_version: "kannimy-chapter/1.0"
  │       └── 001.png ...          # verified source images (immutable after import)
  └── output/
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import unicodedata
import uuid

from pydantic import BaseModel, Field

from kannimy_crawler.contracts import (
    KANNIMY_CHAPTER_SCHEMA_VERSION,
    KANNIMY_SERIES_SCHEMA_VERSION,
    AssetDescriptor,
    CrawlResult,
)
from kannimy_crawler.errors import ChapterCollisionError, StagingValidationError
from kannimy_crawler.paths import (
    atomic_write_bytes,
    create_exclusive_temp_file,
    ensure_contained_child,
    ensure_no_reparse_ancestors,
    is_symlink_or_reparse_point,
    safe_rmtree,
    validate_safe_chapter_folder,
    validate_safe_single_segment,
    validate_safe_slug,
)

logger = logging.getLogger(__name__)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

CANONICAL_LORE_TEMPLATE = """# KANNIMY — STORY LORE & QUY TẮC DỊCH TIẾNG VIỆT
# File này là tài liệu tham khảo (tùy chọn) cho AI Agent khi dịch bộ truyện này.
# Bạn có thể chỉnh sửa trực tiếp nhân vật, xưng hô và thuật ngữ bất cứ lúc nào.

## 1. Tổng quan
- Tên gốc: {original_title}
- Tên hiển thị: {title}
- Thể loại / Tags: {tags}
- Tóm tắt:
{description}

## 2. Nhân vật chính
# [Tên gốc] -> [Tên giữ/dịch] | [Giới tính / Vai trò / Tính cách]
- 

## 3. Quy tắc xưng hô 2 chiều
# Ví dụ: A gọi B là "cậu" (xưng "tớ"); B gọi A là "cậu" (xưng "tớ")
- 

## 4. Thuật ngữ & tên riêng (Glossary)
# [Thuật ngữ gốc] -> [Cách dịch thống nhất]
- 

## 5. Giọng điệu & lưu ý thêm
- Phong cách hội thoại: 
- Lưu ý khác: 
"""


def slugify_series_title(title: str, fallback: str = "comic-series") -> str:
    """Convert a series title into a filesystem-safe kebab-case slug."""
    normalized = unicodedata.normalize("NFKD", title or "")
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii").lower()
    slug = _NON_ALNUM_RE.sub("-", ascii_text).strip("-")
    return slug or fallback


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ImportResult(BaseModel):
    """Result summary of importing an acquired chapter into a kannimy series folder."""

    success: bool
    series_dir: str
    chapter_dir: str
    chapter_name: str
    slug: str
    imported_pages: int
    series_json_path: str
    chapter_json_path: str
    lore_file_path: str
    duplicate_detected: bool = False
    new_assets_copied: int = 0
    cover_filename: str | None = None
    cover_sha256: str | None = None
    created_directories: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class KannimyFolderImporter:
    """Imports crawled assets and metadata into the canonical kannimy folder layout."""

    @staticmethod
    def format_chapter_folder_name(chapter_num: str | None) -> str:
        """Format chapter number into standard folder name (e.g. '1' -> 'chapter_01', '56' -> 'chapter_56')."""
        try:
            if chapter_num is None or str(chapter_num).strip() == "":
                return "chapter_01"
            val = float(chapter_num)
            if val.is_integer():
                int_val = int(val)
                width = max(2, len(str(abs(int_val))))
                return f"chapter_{int_val:0{width}d}"
            int_part = int(val)
            frac_text = f"{abs(val - int_part):.6f}".rstrip("0").split(".", 1)[1]
            width = max(2, len(str(abs(int_part))))
            return f"chapter_{int_part:0{width}d}_{frac_text}"
        except (ValueError, TypeError):
            clean = "".join(c if c.isalnum() else "_" for c in str(chapter_num or "")).strip("_")
            return f"chapter_{clean or '01'}"

    @classmethod
    def import_cover(
        cls,
        staged_cover_path: Path,
        cover_asset: AssetDescriptor,
        target_series_dir: Path | str,
        *,
        overwrite_cover: bool = False,
    ) -> tuple[str, str, bool]:
        """Copy verified cover image to <series_dir>/cover.<ext>. Returns (filename, sha256, copied)."""
        raw_series_dir = Path(target_series_dir)
        ensure_no_reparse_ancestors(raw_series_dir, label="series directory")
        series_dir = raw_series_dir.expanduser().resolve()
        series_dir.mkdir(parents=True, exist_ok=True)
        existing_covers = sorted(
            p for p in series_dir.iterdir()
            if p.is_file() and p.stem.lower() == "cover" and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
        )
        if existing_covers and not overwrite_cover:
            existing = existing_covers[0]
            return existing.name, _sha256_file(existing), False

        safe_name = validate_safe_single_segment(cover_asset.filename, label="cover filename")
        dst_cover = ensure_contained_child(series_dir, safe_name, label="cover destination")
        if is_symlink_or_reparse_point(staged_cover_path):
            raise ValueError(f"Staged cover is a symlink or reparse point: {staged_cover_path}")
        tmp_cover = create_exclusive_temp_file(series_dir, prefix=f".{safe_name}.", suffix=".tmp")
        try:
            shutil.copy2(staged_cover_path, tmp_cover)
            actual_sha = _sha256_file(tmp_cover)
            if cover_asset.sha256 and actual_sha.lower() != cover_asset.sha256.lower():
                raise RuntimeError(
                    f"SHA-256 mismatch copying cover {safe_name}: {actual_sha} != {cover_asset.sha256}"
                )
            if is_symlink_or_reparse_point(dst_cover):
                raise StagingValidationError(f"Blocked symlink or reparse point at cover destination: {dst_cover}")
            if overwrite_cover:
                for old in existing_covers:
                    if old != dst_cover:
                        old.unlink(missing_ok=True)
            os.replace(tmp_cover, dst_cover)
        except Exception:
            tmp_cover.unlink(missing_ok=True)
            raise
        return safe_name, actual_sha, True

    @classmethod
    def import_acquisition(
        cls,
        crawl_result: CrawlResult,
        target_series_dir: Path | str,
        *,
        chapter_folder_name: str | None = None,
        source_language: str | None = None,
        target_language: str = "vi",
        slug: str | None = None,
        overwrite_chapter: bool = False,
        overwrite_cover: bool = False,
    ) -> ImportResult:
        """
        Import a verified CrawlResult into the canonical kannimy layout.

        Invariants:
        - NEVER overwrites existing lore.txt or series.json.
        - Writes strict ChapterAsset entries matching kannimy-chapter/1.0 (extra="forbid").
        - Re-verifies SHA-256 of every copied image before writing chapter.json atomically.
        - Keeps chapters/<chapter_name>/ free of legacy acquisition_manifest.json clutter.
        """
        raw_series_dir = Path(target_series_dir)
        raw_staging_dir = Path(crawl_result.staging_dir)
        ensure_no_reparse_ancestors(raw_series_dir, label="series directory")
        ensure_no_reparse_ancestors(raw_staging_dir, label="staging directory")
        series_dir = raw_series_dir.expanduser().resolve()
        staging_dir = raw_staging_dir.resolve()
        manifest = crawl_result.manifest
        series = manifest.series
        chapter = manifest.chapter

        created_dirs: list[str] = []
        warnings: list[str] = []
        resolved_slug = validate_safe_slug(slug) if slug is not None else slugify_series_title(series.title or series_dir.name)
        ch_folder_name = validate_safe_chapter_folder(
            chapter_folder_name if chapter_folder_name is not None else cls.format_chapter_folder_name(chapter.chapter_number)
        )

        # Validate every incoming asset filename BEFORE touching destination files!
        ordered_assets = sorted(manifest.assets, key=lambda a: a.index)
        for asset in ordered_assets:
            validate_safe_single_segment(asset.filename, label="asset filename")
        if manifest.cover_asset is not None:
            validate_safe_single_segment(manifest.cover_asset.filename, label="cover filename")

        # Check existing series.json identity collision BEFORE creating/modifying cover or metadata!
        series_json_path = series_dir / "series.json"
        if series_json_path.is_file():
            ensure_no_reparse_ancestors(series_json_path, stop_at=series_dir, label="series.json")
            try:
                existing_series = json.loads(series_json_path.read_text(encoding="utf-8"))
            except Exception as exc:
                existing_series = None
                logger.warning("Could not parse existing series.json in %s: %s", series_dir, exc)
            if isinstance(existing_series, dict):
                ex_prov = existing_series.get("provider")
                ex_sid = existing_series.get("provider_series_id")
                if (
                    (ex_prov and ex_prov != manifest.provider)
                    or (ex_sid and ex_sid != series.provider_series_id)
                ):
                    raise ChapterCollisionError(
                        f"Series directory '{series_dir.name}' already belongs to a different series "
                        f"(existing provider={ex_prov!r}, series_id={ex_sid!r}; "
                        f"incoming provider={manifest.provider!r}, series_id={series.provider_series_id!r}).",
                        provider=manifest.provider,
                        details={
                            "existing_provider": ex_prov,
                            "existing_series_id": ex_sid,
                            "incoming_series_id": series.provider_series_id,
                        },
                    )

        chapters_root = series_dir / "chapters"
        output_dir = series_dir / "output"
        for d in (series_dir, chapters_root, output_dir):
            ensure_no_reparse_ancestors(d, stop_at=series_dir, label="output directory")
            if not d.exists():
                d.mkdir(parents=True, exist_ok=True)
                created_dirs.append(str(d))

        chapter_dir = ensure_contained_child(chapters_root, ch_folder_name, label="chapter directory")

        # Fail-closed duplicate / collision check on chapters/<chapter_name>/ BEFORE touching cover or metadata!
        chapter_json_path = chapter_dir / "chapter.json"
        is_duplicate = False
        if chapter_dir.exists() and not overwrite_chapter:
            if not chapter_json_path.is_file():
                raise ChapterCollisionError(
                    f"Destination chapter folder '{ch_folder_name}' already exists without a valid chapter.json. "
                    f"Refusing to overwrite without --overwrite or --chapter-folder <unique_name>.",
                    provider=manifest.provider,
                    details={"chapter_folder": ch_folder_name, "reason": "missing_chapter_json"},
                )
            ensure_no_reparse_ancestors(chapter_json_path, stop_at=chapters_root, label="chapter.json")
            try:
                existing_meta = json.loads(chapter_json_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ChapterCollisionError(
                    f"Destination chapter folder '{ch_folder_name}' has an unreadable or corrupt chapter.json: {exc}. "
                    f"Refusing to overwrite without --overwrite or --chapter-folder <unique_name>.",
                    provider=manifest.provider,
                    details={"chapter_folder": ch_folder_name, "reason": "corrupt_chapter_json"},
                ) from exc

            if not isinstance(existing_meta, dict):
                raise ChapterCollisionError(
                    f"Destination chapter folder '{ch_folder_name}' chapter.json is not a JSON object. "
                    f"Refusing to overwrite without --overwrite or --chapter-folder <unique_name>.",
                    provider=manifest.provider,
                    details={"chapter_folder": ch_folder_name, "reason": "invalid_chapter_json"},
                )

            existing_provider = existing_meta.get("provider")
            existing_ch_id = existing_meta.get("provider_chapter_id")
            if not existing_provider or not existing_ch_id:
                raise ChapterCollisionError(
                    f"Destination chapter folder '{ch_folder_name}' chapter.json lacks provider/provider_chapter_id. "
                    f"Refusing to overwrite without --overwrite or --chapter-folder <unique_name>.",
                    provider=manifest.provider,
                    details={"chapter_folder": ch_folder_name, "reason": "incomplete_identity"},
                )
            if existing_provider != manifest.provider or existing_ch_id != chapter.provider_chapter_id:
                raise ChapterCollisionError(
                    f"Destination folder '{ch_folder_name}' already contains a different chapter "
                    f"(existing provider={existing_provider!r}, id={existing_ch_id!r}; "
                    f"incoming provider={manifest.provider!r}, id={chapter.provider_chapter_id!r}). "
                    f"Pass --chapter-folder <unique_name> or --overwrite.",
                    provider=manifest.provider,
                    details={
                        "chapter_folder": ch_folder_name,
                        "existing_provider": existing_provider,
                        "existing_chapter_id": existing_ch_id,
                        "incoming_chapter_id": chapter.provider_chapter_id,
                    },
                )
            existing_assets = existing_meta.get("assets")
            if not isinstance(existing_assets, list):
                raise ChapterCollisionError(
                    f"Destination chapter folder '{ch_folder_name}' chapter.json has invalid assets list. "
                    f"Refusing to overwrite without --overwrite.",
                    provider=manifest.provider,
                    details={"chapter_folder": ch_folder_name, "reason": "invalid_assets"},
                )
            incoming_sigs = [
                (a.index, a.filename, (a.sha256 or "").lower())
                for a in ordered_assets
            ]
            existing_sigs = [
                (a.get("index"), a.get("filename"), str(a.get("sha256") or "").lower())
                for a in existing_assets
                if isinstance(a, dict)
            ]
            hashes_match_incoming = (
                len(incoming_sigs) == len(existing_sigs)
                and incoming_sigs == existing_sigs
                and all(bool(sig[2]) for sig in incoming_sigs)
                and all(
                    (chapter_dir / a["filename"]).is_file()
                    and not is_symlink_or_reparse_point(chapter_dir / a["filename"])
                    and _sha256_file(chapter_dir / a["filename"]).lower() == a["sha256"].lower()
                    for a in existing_assets
                    if isinstance(a, dict) and isinstance(a.get("filename"), str) and isinstance(a.get("sha256"), str)
                )
            )
            if hashes_match_incoming:
                is_duplicate = True
                warnings.append(
                    f"Chapter '{ch_folder_name}' already exists with verified matching identity and SHA-256 ({len(existing_assets)} pages); skipped re-copy."
                )
            else:
                raise ChapterCollisionError(
                    f"Chapter '{ch_folder_name}' already exists for the same chapter ID but incoming assets differ "
                    f"from existing chapter contents. Pass --overwrite to replace or --chapter-folder <unique_name>.",
                    provider=manifest.provider,
                    details={"chapter_folder": ch_folder_name, "chapter_id": chapter.provider_chapter_id},
                )

        # 0. Optional cover image -> <series_dir>/cover.<ext>
        cover_filename: str | None = None
        cover_sha256: str | None = None
        if manifest.cover_asset is not None:
            staged_cover = ensure_contained_child(staging_dir, manifest.cover_asset.filename, label="staged cover")
            if staged_cover.is_file():
                cover_filename, cover_sha256, copied = cls.import_cover(
                    staged_cover,
                    manifest.cover_asset,
                    series_dir,
                    overwrite_cover=overwrite_cover,
                )
                if not copied:
                    warnings.append(f"Preserved existing cover image ({cover_filename}) without overwriting.")

        # 1. series.json (kannimy-series/1.0) — preserve if user already customized it
        if not series_json_path.exists():
            series_doc: dict[str, object] = {
                "schema_version": KANNIMY_SERIES_SCHEMA_VERSION,
                "title": series.title,
                "original_title": series.original_title,
                "slug": resolved_slug,
                "description": series.description or "",
                "tags": list(series.tags),
                "authors": list(series.authors),
                "artists": list(series.artists),
                "status": series.status or "unknown",
                "original_language": series.original_language,
                "source_language": source_language or chapter.language,
                "target_language": target_language,
                "reading_direction": series.reading_direction,
                "provider": manifest.provider,
                "provider_series_id": series.provider_series_id,
                "series_url": series.series_url,
                "attribution": manifest.provenance.attribution,
            }
            if cover_filename:
                series_doc["cover_filename"] = cover_filename
                series_doc["cover_sha256"] = cover_sha256
            resolved_cover_url = (
                (manifest.cover_asset.url if manifest.cover_asset and manifest.cover_asset.url else None)
                or series.cover_url
            )
            if resolved_cover_url:
                series_doc["cover_url"] = resolved_cover_url
            atomic_write_bytes(
                series_json_path,
                (json.dumps(series_doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
                allowed_parent=series_dir,
                label="series.json",
            )
        else:
            warnings.append("Preserved existing series.json without overwriting.")

        # 2. lore.txt — NEVER overwrite
        lore_file = series_dir / "lore.txt"
        if not lore_file.exists():
            lore_text = CANONICAL_LORE_TEMPLATE.format(
                original_title=series.original_title or series.title,
                title=series.title,
                tags=", ".join(series.tags),
                description=series.description or "",
            )
            lore_file.write_text(lore_text, encoding="utf-8")
        else:
            warnings.append("Preserved existing lore.txt without overwriting.")

        if is_duplicate:
            return ImportResult(
                success=True,
                series_dir=str(series_dir),
                chapter_dir=str(chapter_dir),
                chapter_name=ch_folder_name,
                slug=resolved_slug,
                imported_pages=len(ordered_assets),
                series_json_path=str(series_json_path),
                chapter_json_path=str(chapter_json_path),
                lore_file_path=str(lore_file),
                duplicate_detected=True,
                new_assets_copied=0,
                cover_filename=cover_filename,
                cover_sha256=cover_sha256,
                created_directories=created_dirs,
                warnings=warnings,
            )

        # 3. Atomic chapter-level publish (CRAWLER-R1-A06):
        # Stage ALL images + chapter.json in a temporary sibling dir under chapters_root,
        # verify every SHA-256, then atomically replace (with backup & rollback on overwrite).
        tmp_chapter_dir = chapters_root / f".{ch_folder_name}.tmp-{uuid.uuid4().hex[:8]}"
        tmp_chapter_dir.mkdir(parents=True, exist_ok=False)
        assets_out: list[dict[str, object]] = []
        new_copied = 0
        try:
            for asset in ordered_assets:
                src_img = ensure_contained_child(staging_dir, asset.filename, label="staged asset")
                if not src_img.is_file():
                    raise FileNotFoundError(f"Staged image missing: {src_img}")
                if asset.width is None or asset.height is None or asset.size_bytes is None:
                    raise ValueError(f"Incomplete image metadata for asset {asset.filename}")

                dst_img = tmp_chapter_dir / asset.filename
                shutil.copy2(src_img, dst_img)
                actual_sha = _sha256_file(dst_img)
                if asset.sha256 and actual_sha.lower() != asset.sha256.lower():
                    raise RuntimeError(
                        f"SHA-256 mismatch copying {asset.filename}: {actual_sha} != {asset.sha256}"
                    )
                new_copied += 1
                assets_out.append({
                    "index": asset.index,
                    "filename": asset.filename,
                    "width": asset.width,
                    "height": asset.height,
                    "size_bytes": asset.size_bytes,
                    "sha256": actual_sha,
                })

            ch_doc = {
                "schema_version": KANNIMY_CHAPTER_SCHEMA_VERSION,
                "chapter_number": chapter.chapter_number,
                "chapter_title": chapter.title,
                "volume": chapter.volume,
                "language": source_language or chapter.language,
                "scanlation_groups": list(chapter.scanlation_groups),
                "release_date": chapter.release_date,
                "provider": manifest.provider,
                "provider_chapter_id": chapter.provider_chapter_id,
                "source_url": manifest.source_url,
                "retrieved_at": manifest.provenance.retrieved_at,
                "page_count": len(assets_out),
                "assets": assets_out,
            }
            atomic_write_bytes(
                tmp_chapter_dir / "chapter.json",
                (json.dumps(ch_doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
                allowed_parent=tmp_chapter_dir,
                label="chapter.json",
            )

            existed_before = chapter_dir.exists()
            if not existed_before:
                os.replace(tmp_chapter_dir, chapter_dir)
                created_dirs.append(str(chapter_dir))
            else:
                if not overwrite_chapter:
                    raise ChapterCollisionError(
                        f"Refusing to replace existing chapter folder '{ch_folder_name}' without explicit overwrite.",
                        provider=manifest.provider,
                        details={"chapter_folder": ch_folder_name},
                    )
                backup_dir = chapters_root / f".{ch_folder_name}.bak-{uuid.uuid4().hex[:8]}"
                os.replace(chapter_dir, backup_dir)
                try:
                    os.replace(tmp_chapter_dir, chapter_dir)
                except Exception:
                    if not chapter_dir.exists() and backup_dir.exists():
                        os.replace(backup_dir, chapter_dir)
                    raise
                else:
                    safe_rmtree(backup_dir, allowed_parent=chapters_root, label="chapter backup directory")
        except Exception:
            if tmp_chapter_dir.exists():
                safe_rmtree(tmp_chapter_dir, allowed_parent=chapters_root, label="temp chapter staging directory")
            raise

        return ImportResult(
            success=True,
            series_dir=str(series_dir),
            chapter_dir=str(chapter_dir),
            chapter_name=ch_folder_name,
            slug=resolved_slug,
            imported_pages=len(assets_out),
            series_json_path=str(series_json_path),
            chapter_json_path=str(chapter_json_path),
            lore_file_path=str(lore_file),
            duplicate_detected=False,
            new_assets_copied=new_copied,
            cover_filename=cover_filename,
            cover_sha256=cover_sha256,
            created_directories=created_dirs,
            warnings=warnings,
        )
