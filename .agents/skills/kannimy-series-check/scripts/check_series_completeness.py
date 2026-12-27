#!/usr/bin/env python3
"""Read-only completeness audit for a Kannimy comic series folder.

Checks technical validity (schema, v1 languages, file list, sizes, SHA-256,
Pillow dimensions/decode, symlink/traversal guards) PLUS translation readiness
(cover art, rich metadata, and lore.txt overview context).

Zero imports from kannimy.* or kannan.* — runs standalone with Python 3.12+
(Pillow optional for image decode/dimension verification). Never modifies files,
never accesses .env, and never makes network or GPU calls.

Exit codes:
  0  READY       - Valid and complete (optional notes allowed)
  1  INCOMPLETE  - Technically valid, but missing cover/metadata/lore context
  2  INVALID     - Technical/schema/integrity error; do not start translation
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import unicodedata
from pathlib import Path
from typing import Any

try:
    from PIL import Image  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    Image = None  # type: ignore[assignment]

SCHEMA_VERSION = "kannimy-series-check/1.0"
EXPECTED_SERIES_SCHEMA = "kannimy-series/1.0"
EXPECTED_CHAPTER_SCHEMA = "kannimy-chapter/1.0"

SUPPORTED_SOURCE_LANGS = frozenset({"JPN", "CHS", "CHT", "ENG", "KOR"})
TARGET_LANG_VIN = "VIN"
ALLOWED_READING_DIRECTIONS = frozenset({"rtl", "ltr", "ttb"})
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
EXTS_BY_PIL_FORMAT = {
    "JPEG": frozenset({".jpg", ".jpeg"}),
    "PNG": frozenset({".png"}),
    "WEBP": frozenset({".webp"}),
}
LANG_ALIAS_TO_UPSTREAM = {
    "ja": "JPN",
    "jp": "JPN",
    "jpn": "JPN",
    "zh": "CHS",
    "zh-cn": "CHS",
    "zh-hans": "CHS",
    "chs": "CHS",
    "zh-tw": "CHT",
    "zh-hk": "CHT",
    "zh-hant": "CHT",
    "cht": "CHT",
    "en": "ENG",
    "eng": "ENG",
    "ko": "KOR",
    "kor": "KOR",
    "vi": "VIN",
    "vin": "VIN",
}

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")
_SAFE_NAME_RE = re.compile(r"^[^\\/:*?\"<>|\x00]+$")
_SECTION_HEADER_RE = re.compile(r"^##\s+(\d+)\.\s*(.*)$")
_REPARSE_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def _natural_sort_key(name: str) -> list[int | str]:
    parts = _NATURAL_SPLIT_RE.split(unicodedata.normalize("NFC", name))
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _normalize_lang(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    return LANG_ALIAS_TO_UPSTREAM.get(raw.strip().lower().replace("_", "-"))


def _is_nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _is_nonempty_str_list(val: Any) -> bool:
    return isinstance(val, list) and any(_is_nonempty_str(item) for item in val)


def _is_safe_segment(name: Any) -> bool:
    if not isinstance(name, str) or not name or name != name.strip():
        return False
    if name in (".", "..") or "\x00" in name:
        return False
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in name):
        return False
    if not _SAFE_NAME_RE.match(name):
        return False
    return not Path(name).is_absolute()


def _is_reparse_point(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        if os.name == "nt" and hasattr(path, "is_junction") and path.is_junction():
            return True
    except OSError:
        return True
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    return bool(getattr(st, "st_file_attributes", 0) & _REPARSE_ATTR)


def _check_contained_no_reparse(base_dir: Path, segment: str) -> tuple[Path | None, str | None]:
    if not _is_safe_segment(segment):
        return None, f"Unsafe path segment: {segment!r}"
    if _is_reparse_point(base_dir):
        return None, f"Base directory is a symlink or reparse point: {base_dir}"
    candidate = base_dir / segment
    if _is_reparse_point(candidate):
        return None, f"Blocked symlink or reparse point: {segment}"
    base_resolved = base_dir.resolve()
    cand_resolved = candidate.resolve()
    try:
        cand_resolved.relative_to(base_resolved)
    except ValueError:
        return None, f"Path escapes allowed directory: {segment}"
    if cand_resolved == base_resolved:
        return None, f"Path resolves to base directory: {segment}"
    return cand_resolved, None


def _compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_image_with_pillow(path: Path) -> tuple[bool, int | None, int | None, str | None]:
    """Verify image decodability, format/extension match, and dimensions without disabling MAX_IMAGE_PIXELS."""
    if Image is None:
        return True, None, None, None
    try:
        with Image.open(path) as im:
            width, height = im.size
            pil_fmt = (im.format or "").upper()
            if width <= 0 or height <= 0:
                return False, width, height, "non-positive image dimensions"
            allowed_exts = EXTS_BY_PIL_FORMAT.get(pil_fmt)
            if not allowed_exts:
                return False, width, height, f"unsupported image format {pil_fmt!r}"
            if path.suffix.lower() not in allowed_exts:
                return (
                    False,
                    width,
                    height,
                    f"extension {path.suffix.lower()!r} does not match real format {pil_fmt!r}",
                )
            im.verify()
        return True, width, height, None
    except Exception as exc:
        return False, None, None, str(exc)


def _issue(code: str, field: str, message: str) -> dict[str, str]:
    return {"code": code, "field": field, "message": message}


def _check_lore_file(
    series_dir: Path,
    *,
    strict_lore: bool,
    technical_errors: list[dict[str, str]],
    missing_critical: list[dict[str, str]],
    optional_notes: list[dict[str, str]],
) -> None:
    lore_path, sec_err = _check_contained_no_reparse(series_dir, "lore.txt")
    if sec_err:
        technical_errors.append(_issue("UNSAFE_LORE_PATH", "lore.txt", sec_err))
        return
    assert lore_path is not None
    if not lore_path.is_file():
        missing_critical.append(
            _issue("MISSING_LORE_FILE", "lore.txt", "Missing lore.txt at series root.")
        )
        return
    try:
        raw_text = unicodedata.normalize("NFC", lore_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        technical_errors.append(_issue("UNREADABLE_LORE_FILE", "lore.txt", f"Cannot read lore.txt as UTF-8: {exc}"))
        return

    lines = raw_text.splitlines()
    non_comment = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]
    if not non_comment:
        missing_critical.append(
            _issue("EMPTY_LORE_FILE", "lore.txt", "lore.txt contains no non-comment content.")
        )
        return

    # Parse Kannimy numbered template sections when present.
    sections: dict[str, tuple[str, list[str]]] = {}
    cur_num: str | None = None
    cur_title = ""
    cur_body: list[str] = []
    for ln in lines:
        m = _SECTION_HEADER_RE.match(ln.strip())
        if m:
            if cur_num is not None:
                sections[cur_num] = (cur_title, cur_body)
            cur_num = m.group(1)
            cur_title = m.group(2).strip()
            cur_body = []
        elif cur_num is not None:
            cur_body.append(ln)
    if cur_num is not None:
        sections[cur_num] = (cur_title, cur_body)

    is_template = (
        "1" in sections
        and any(ln.strip().startswith("- Thể loại / Tags:") or ln.strip().startswith("- Tóm tắt:") for ln in sections["1"][1])
    )
    if not is_template:
        optional_notes.append(
            _issue("LORE_FREEFORM", "lore.txt", "lore.txt uses freeform structure (non-empty content detected).")
        )
        return

    # Section 1 overview checks (critical for translation context).
    sec1_lines = sections["1"][1]
    tags_val: str | None = None
    summary_parts: list[str] = []
    in_summary = False
    for ln in sec1_lines:
        st = ln.strip()
        if st.startswith("#"):
            continue
        if st.startswith("- Thể loại / Tags:"):
            tags_val = st.split(":", 1)[1].strip()
            in_summary = False
            continue
        if st.startswith("- Tóm tắt:"):
            inline = st.split(":", 1)[1].strip()
            if inline:
                summary_parts.append(inline)
            in_summary = True
            continue
        if in_summary and st:
            summary_parts.append(st)

    if tags_val is None or not tags_val:
        missing_critical.append(
            _issue("LORE_EMPTY_TAGS", "lore.txt#1.tags", "lore.txt section 1 'Thể loại / Tags' is empty.")
        )
    if not summary_parts:
        missing_critical.append(
            _issue("LORE_EMPTY_SUMMARY", "lore.txt#1.summary", "lore.txt section 1 'Tóm tắt' is empty.")
        )

    # Sections 2..5 checks (optional unless --strict-lore).
    target_bucket = missing_critical if strict_lore else optional_notes
    for sec_num in ("2", "3", "4", "5"):
        if sec_num not in sections:
            continue
        sec_title, body = sections[sec_num]
        meaningful = False
        for ln in body:
            st = ln.strip()
            if not st or st.startswith("#"):
                continue
            if st == "-":
                continue
            if st.startswith("- "):
                payload = st[2:].strip()
                if payload.endswith(":") and ":" in payload:
                    continue
                if ":" in payload:
                    label, val = payload.split(":", 1)
                    if label.strip() in ("Phong cách hội thoại", "Lưu ý khác") and not val.strip():
                        continue
            meaningful = True
            break
        if not meaningful:
            target_bucket.append(
                _issue(
                    f"LORE_SECTION_{sec_num}_EMPTY",
                    f"lore.txt#{sec_num}",
                    f"Optional lore.txt section '{sec_num}. {sec_title}' has not been filled in yet.",
                )
            )


def _check_cover(
    series_dir: Path,
    series_data: dict[str, Any],
    *,
    verify_hashes: bool,
    technical_errors: list[dict[str, str]],
    missing_enrichment: list[dict[str, str]],
    optional_notes: list[dict[str, str]],
) -> None:
    cover_filename_raw = series_data.get("cover_filename")
    cover_sha_raw = series_data.get("cover_sha256")
    cover_url_raw = series_data.get("cover_url")

    disk_covers = sorted(
        (
            p
            for p in series_dir.iterdir()
            if p.stem.lower() == "cover" and p.suffix.lower() in IMAGE_EXTENSIONS and (p.is_file() or _is_reparse_point(p))
        ),
        key=lambda p: _natural_sort_key(p.name),
    )

    cover_path: Path | None = None
    if _is_nonempty_str(cover_filename_raw):
        resolved, sec_err = _check_contained_no_reparse(series_dir, str(cover_filename_raw))
        if sec_err:
            technical_errors.append(_issue("UNSAFE_COVER_PATH", "series.json.cover_filename", sec_err))
            return
        assert resolved is not None
        if not resolved.is_file():
            technical_errors.append(
                _issue(
                    "DECLARED_COVER_MISSING",
                    "series.json.cover_filename",
                    f"Declared cover file '{cover_filename_raw}' does not exist on disk.",
                )
            )
            return
        cover_path = resolved
    elif disk_covers:
        cand = disk_covers[0]
        resolved, sec_err = _check_contained_no_reparse(series_dir, cand.name)
        if sec_err:
            technical_errors.append(_issue("UNSAFE_COVER_PATH", cand.name, sec_err))
            return
        cover_path = resolved
        missing_enrichment.append(
            _issue(
                "MISSING_COVER_FILENAME_FIELD",
                "series.json.cover_filename",
                f"Cover file '{cand.name}' exists on disk, but series.json omits cover_filename.",
            )
        )
    else:
        missing_enrichment.append(
            _issue("MISSING_COVER_FILE", "cover.*", "No cover image (cover.jpg/png/webp) found at series root.")
        )
        if not _is_nonempty_str(cover_url_raw):
            optional_notes.append(
                _issue("MISSING_COVER_URL", "series.json.cover_url", "series.json does not include cover_url.")
            )
        return

    assert cover_path is not None
    ok, _, _, img_err = _verify_image_with_pillow(cover_path)
    if not ok:
        technical_errors.append(
            _issue("INVALID_COVER_IMAGE", cover_path.name, f"Cover image failed verification: {img_err}")
        )
        return

    if _is_nonempty_str(cover_sha_raw):
        sha_str = str(cover_sha_raw).strip()
        if not _SHA256_RE.match(sha_str):
            technical_errors.append(
                _issue("INVALID_COVER_SHA256_FORMAT", "series.json.cover_sha256", "cover_sha256 must be a 64-char hex string.")
            )
        elif verify_hashes:
            actual_sha = _compute_sha256(cover_path)
            if actual_sha.lower() != sha_str.lower():
                technical_errors.append(
                    _issue(
                        "COVER_SHA256_MISMATCH",
                        cover_path.name,
                        f"cover_sha256 mismatch: expected {sha_str}, got {actual_sha}.",
                    )
                )
    else:
        missing_enrichment.append(
            _issue(
                "MISSING_COVER_SHA256",
                "series.json.cover_sha256",
                f"Cover file '{cover_path.name}' exists, but series.json omits cover_sha256.",
            )
        )

    if not _is_nonempty_str(cover_url_raw):
        optional_notes.append(
            _issue("MISSING_COVER_URL", "series.json.cover_url", "series.json does not include cover_url (optional when local cover is valid).")
        )


def _check_chapter(
    chapters_root: Path,
    chapter_id: str,
    *,
    verify_hashes: bool,
    technical_errors: list[dict[str, str]],
    optional_notes: list[dict[str, str]],
) -> None:
    prefix = f"chapters/{chapter_id}"
    chapter_dir, sec_err = _check_contained_no_reparse(chapters_root, chapter_id)
    if sec_err:
        technical_errors.append(_issue("UNSAFE_CHAPTER_PATH", prefix, sec_err))
        return
    assert chapter_dir is not None
    if not chapter_dir.is_dir():
        technical_errors.append(_issue("CHAPTER_NOT_FOUND", prefix, f"Chapter directory not found: {chapter_id}"))
        return

    cj_path, cj_err = _check_contained_no_reparse(chapter_dir, "chapter.json")
    if cj_err:
        technical_errors.append(_issue("UNSAFE_CHAPTER_JSON", f"{prefix}/chapter.json", cj_err))
        return
    assert cj_path is not None
    if not cj_path.is_file():
        technical_errors.append(_issue("MISSING_CHAPTER_JSON", f"{prefix}/chapter.json", "Missing chapter.json."))
        return

    try:
        ch_data = json.loads(cj_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        technical_errors.append(_issue("MALFORMED_CHAPTER_JSON", f"{prefix}/chapter.json", f"Invalid JSON: {exc}"))
        return
    if not isinstance(ch_data, dict):
        technical_errors.append(_issue("MALFORMED_CHAPTER_JSON", f"{prefix}/chapter.json", "chapter.json must be a JSON object."))
        return

    if ch_data.get("schema_version") != EXPECTED_CHAPTER_SCHEMA:
        technical_errors.append(
            _issue(
                "INVALID_CHAPTER_SCHEMA",
                f"{prefix}/chapter.json.schema_version",
                f"Expected '{EXPECTED_CHAPTER_SCHEMA}', got {ch_data.get('schema_version')!r}.",
            )
        )
    if not _is_nonempty_str(ch_data.get("chapter_number")):
        technical_errors.append(
            _issue("MISSING_CHAPTER_NUMBER", f"{prefix}/chapter.json.chapter_number", "chapter_number must be a non-empty string.")
        )
    lang_norm = _normalize_lang(ch_data.get("language"))
    if lang_norm not in SUPPORTED_SOURCE_LANGS:
        technical_errors.append(
            _issue(
                "UNSUPPORTED_CHAPTER_LANGUAGE",
                f"{prefix}/chapter.json.language",
                f"Chapter language {ch_data.get('language')!r} is outside v1 supported set {sorted(SUPPORTED_SOURCE_LANGS)}.",
            )
        )

    page_count = ch_data.get("page_count")
    assets = ch_data.get("assets")
    if isinstance(page_count, bool) or not isinstance(page_count, int) or page_count < 0:
        technical_errors.append(
            _issue("INVALID_PAGE_COUNT", f"{prefix}/chapter.json.page_count", f"Invalid page_count: {page_count!r}.")
        )
        return
    if not isinstance(assets, list):
        technical_errors.append(
            _issue("INVALID_ASSETS_LIST", f"{prefix}/chapter.json.assets", "assets must be a list.")
        )
        return
    if page_count != len(assets):
        technical_errors.append(
            _issue(
                "PAGE_COUNT_MISMATCH",
                f"{prefix}/chapter.json",
                f"page_count ({page_count}) does not match len(assets) ({len(assets)}).",
            )
        )

    seen_indices: set[int] = set()
    seen_names: set[str] = set()
    valid_assets: list[dict[str, Any]] = []
    for pos, asset in enumerate(assets):
        field = f"{prefix}/chapter.json.assets[{pos}]"
        if not isinstance(asset, dict):
            technical_errors.append(_issue("INVALID_ASSET_ENTRY", field, "Asset entry must be an object."))
            continue
        idx = asset.get("index")
        fn = asset.get("filename")
        w = asset.get("width")
        h = asset.get("height")
        sz = asset.get("size_bytes")
        sha = asset.get("sha256")
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
            technical_errors.append(_issue("INVALID_ASSET_INDEX", field, f"Invalid asset index: {idx!r}."))
            continue
        if idx in seen_indices:
            technical_errors.append(_issue("DUPLICATE_ASSET_INDEX", field, f"Duplicate asset index: {idx}."))
            continue
        seen_indices.add(idx)

        if not _is_safe_segment(fn):
            technical_errors.append(_issue("UNSAFE_ASSET_FILENAME", field, f"Unsafe asset filename: {fn!r}."))
            continue
        fn_str = str(fn)
        if fn_str.lower() in seen_names:
            technical_errors.append(_issue("DUPLICATE_ASSET_FILENAME", field, f"Duplicate asset filename: {fn_str}."))
            continue
        seen_names.add(fn_str.lower())

        if (
            isinstance(w, bool) or not isinstance(w, int) or w <= 0
            or isinstance(h, bool) or not isinstance(h, int) or h <= 0
            or isinstance(sz, bool) or not isinstance(sz, int) or sz < 0
            or not isinstance(sha, str) or not _SHA256_RE.match(sha)
        ):
            technical_errors.append(
                _issue("INVALID_ASSET_METADATA", f"{prefix}/{fn_str}", "Asset width, height, size_bytes, or sha256 is invalid.")
            )
            continue
        valid_assets.append(asset)

    if len(valid_assets) == len(assets) and valid_assets:
        by_index = [str(a["filename"]) for a in sorted(valid_assets, key=lambda a: int(a["index"]))]
        by_nat = [str(a["filename"]) for a in sorted(valid_assets, key=lambda a: _natural_sort_key(str(a["filename"])))]
        if by_index != by_nat:
            technical_errors.append(
                _issue(
                    "ASSET_ORDER_MISMATCH",
                    f"{prefix}/chapter.json.assets",
                    "Asset index order disagrees with natural filename sort order.",
                )
            )

    disk_imgs = sorted(
        (
            p.name
            for p in chapter_dir.iterdir()
            if (p.is_file() or _is_reparse_point(p)) and p.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=_natural_sort_key,
    )
    if sorted(seen_names) != sorted(n.lower() for n in disk_imgs):
        technical_errors.append(
            _issue(
                "DISK_IMAGE_LIST_MISMATCH",
                prefix,
                f"Disk image count ({len(disk_imgs)})/names do not match chapter.json assets ({len(seen_names)}).",
            )
        )

    for asset in valid_assets:
        fn_str = str(asset["filename"])
        img_path, img_sec_err = _check_contained_no_reparse(chapter_dir, fn_str)
        if img_sec_err:
            technical_errors.append(_issue("UNSAFE_ASSET_PATH", f"{prefix}/{fn_str}", img_sec_err))
            continue
        assert img_path is not None
        if not img_path.is_file():
            technical_errors.append(_issue("MISSING_ASSET_FILE", f"{prefix}/{fn_str}", "Image file listed in chapter.json is missing."))
            continue
        actual_size = img_path.stat().st_size
        if actual_size != int(asset["size_bytes"]):
            technical_errors.append(
                _issue(
                    "ASSET_SIZE_MISMATCH",
                    f"{prefix}/{fn_str}",
                    f"Expected {asset['size_bytes']} bytes, got {actual_size}.",
                )
            )
        if verify_hashes:
            actual_sha = _compute_sha256(img_path)
            if actual_sha.lower() != str(asset["sha256"]).lower():
                technical_errors.append(
                    _issue(
                        "ASSET_SHA256_MISMATCH",
                        f"{prefix}/{fn_str}",
                        f"SHA-256 mismatch: expected {asset['sha256']}, got {actual_sha}.",
                    )
                )
        ok, iw, ih, img_err = _verify_image_with_pillow(img_path)
        if not ok:
            technical_errors.append(
                _issue("CORRUPT_ASSET_IMAGE", f"{prefix}/{fn_str}", f"Image verification failed: {img_err}")
            )
        elif iw is not None and ih is not None and (iw != int(asset["width"]) or ih != int(asset["height"])):
            technical_errors.append(
                _issue(
                    "ASSET_DIMENSION_MISMATCH",
                    f"{prefix}/{fn_str}",
                    f"Expected {asset['width']}x{asset['height']}, got {iw}x{ih}.",
                )
            )

    if not _is_nonempty_str(ch_data.get("chapter_title")):
        optional_notes.append(_issue("MISSING_CHAPTER_TITLE", f"{prefix}/chapter.json.chapter_title", "chapter_title is empty (optional)."))
    if not _is_nonempty_str(ch_data.get("release_date")):
        optional_notes.append(_issue("MISSING_RELEASE_DATE", f"{prefix}/chapter.json.release_date", "release_date is empty (optional)."))
    if not _is_nonempty_str_list(ch_data.get("scanlation_groups")):
        optional_notes.append(_issue("MISSING_SCANLATION_GROUPS", f"{prefix}/chapter.json.scanlation_groups", "scanlation_groups is empty (optional)."))


def check_series(
    series_dir_raw: str | Path,
    *,
    chapter_filter: str | None = None,
    verify_hashes: bool = True,
    strict_lore: bool = False,
) -> dict[str, Any]:
    technical_errors: list[dict[str, str]] = []
    missing_critical: list[dict[str, str]] = []
    missing_enrichment: list[dict[str, str]] = []
    optional_notes: list[dict[str, str]] = []
    checked_chapters: list[str] = []
    slug: str | None = None
    provider: str | None = None

    raw_path = Path(os.path.expanduser(str(series_dir_raw)))
    if not raw_path.exists():
        technical_errors.append(_issue("SERIES_DIR_NOT_FOUND", "series_dir", f"Directory not found: {raw_path}"))
        return _build_report(
            raw_path, slug, provider, verify_hashes, checked_chapters,
            technical_errors, missing_critical, missing_enrichment, optional_notes,
        )
    if _is_reparse_point(raw_path):
        technical_errors.append(_issue("UNSAFE_SERIES_DIR", "series_dir", f"Series directory must not be a symlink/reparse point: {raw_path}"))
        return _build_report(
            raw_path, slug, provider, verify_hashes, checked_chapters,
            technical_errors, missing_critical, missing_enrichment, optional_notes,
        )
    series_dir = raw_path.resolve()
    if not series_dir.is_dir():
        technical_errors.append(_issue("SERIES_DIR_NOT_DIR", "series_dir", f"Path is not a directory: {series_dir}"))
        return _build_report(
            series_dir, slug, provider, verify_hashes, checked_chapters,
            technical_errors, missing_critical, missing_enrichment, optional_notes,
        )

    if Image is None:
        optional_notes.append(
            _issue("PILLOW_NOT_INSTALLED", "runtime", "Pillow is not installed; image decode/dimension checks were skipped.")
        )

    # 1. series.json
    series_data: dict[str, Any] | None = None
    sj_path, sj_err = _check_contained_no_reparse(series_dir, "series.json")
    if sj_err:
        technical_errors.append(_issue("UNSAFE_SERIES_JSON", "series.json", sj_err))
    elif sj_path is None or not sj_path.is_file():
        technical_errors.append(_issue("MISSING_SERIES_JSON", "series.json", "Missing series.json at series root."))
    else:
        try:
            loaded = json.loads(sj_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            technical_errors.append(_issue("MALFORMED_SERIES_JSON", "series.json", f"Invalid JSON: {exc}"))
        else:
            if not isinstance(loaded, dict):
                technical_errors.append(_issue("MALFORMED_SERIES_JSON", "series.json", "series.json must be a JSON object."))
            else:
                series_data = loaded

    if series_data is not None:
        if series_data.get("schema_version") != EXPECTED_SERIES_SCHEMA:
            technical_errors.append(
                _issue(
                    "INVALID_SERIES_SCHEMA",
                    "series.json.schema_version",
                    f"Expected '{EXPECTED_SERIES_SCHEMA}', got {series_data.get('schema_version')!r}.",
                )
            )
        if not _is_nonempty_str(series_data.get("title")):
            technical_errors.append(_issue("MISSING_TITLE", "series.json.title", "title must be a non-empty string."))
        if _is_nonempty_str(series_data.get("slug")):
            slug = str(series_data["slug"]).strip()
        else:
            technical_errors.append(_issue("MISSING_SLUG", "series.json.slug", "slug must be a non-empty string."))

        if _is_nonempty_str(series_data.get("provider")):
            provider = str(series_data["provider"]).strip()

        rdir = series_data.get("reading_direction")
        if rdir not in ALLOWED_READING_DIRECTIONS:
            technical_errors.append(
                _issue(
                    "INVALID_READING_DIRECTION",
                    "series.json.reading_direction",
                    f"Expected one of {sorted(ALLOWED_READING_DIRECTIONS)}, got {rdir!r}.",
                )
            )

        if _normalize_lang(series_data.get("target_language")) != TARGET_LANG_VIN:
            technical_errors.append(
                _issue(
                    "INVALID_TARGET_LANGUAGE",
                    "series.json.target_language",
                    f"target_language {series_data.get('target_language')!r} must normalize to '{TARGET_LANG_VIN}'.",
                )
            )

        if series_data.get("source_language") is not None and _is_nonempty_str(series_data.get("source_language")):
            if _normalize_lang(series_data.get("source_language")) not in SUPPORTED_SOURCE_LANGS:
                technical_errors.append(
                    _issue(
                        "UNSUPPORTED_SOURCE_LANGUAGE",
                        "series.json.source_language",
                        f"source_language {series_data.get('source_language')!r} is outside v1 supported set {sorted(SUPPORTED_SOURCE_LANGS)}.",
                    )
                )

        # Translation-critical context fields.
        if not _is_nonempty_str(series_data.get("description")):
            missing_critical.append(
                _issue("MISSING_DESCRIPTION", "series.json.description", "Series description is empty (reduces translation context).")
            )
        if not _is_nonempty_str_list(series_data.get("tags")):
            missing_critical.append(
                _issue("MISSING_TAGS", "series.json.tags", "Series tags are empty (VI-* phrasing knowledge retrieval will return NO_RELEVANT_ENTRIES).")
            )

        # Metadata enrichment fields.
        if not _is_nonempty_str(series_data.get("original_title")):
            missing_enrichment.append(
                _issue("MISSING_ORIGINAL_TITLE", "series.json.original_title", "original_title is missing/null.")
            )
        if not _is_nonempty_str_list(series_data.get("authors")):
            missing_enrichment.append(
                _issue("MISSING_AUTHORS", "series.json.authors", "authors list is empty.")
            )
        if not _is_nonempty_str_list(series_data.get("artists")):
            missing_enrichment.append(
                _issue("MISSING_ARTISTS", "series.json.artists", "artists list is empty.")
            )
        status_val = str(series_data.get("status") or "").strip().lower()
        if not status_val or status_val == "unknown":
            missing_enrichment.append(
                _issue("MISSING_STATUS", "series.json.status", f"Series status is missing or 'unknown' ({series_data.get('status')!r}).")
            )
        if not _is_nonempty_str(series_data.get("original_language")):
            missing_enrichment.append(
                _issue("MISSING_ORIGINAL_LANGUAGE", "series.json.original_language", "original_language is missing/null.")
            )

        # 2. Cover check
        _check_cover(
            series_dir,
            series_data,
            verify_hashes=verify_hashes,
            technical_errors=technical_errors,
            missing_enrichment=missing_enrichment,
            optional_notes=optional_notes,
        )

    # 3. lore.txt check
    _check_lore_file(
        series_dir,
        strict_lore=strict_lore,
        technical_errors=technical_errors,
        missing_critical=missing_critical,
        optional_notes=optional_notes,
    )

    # 4. chapters/ check
    chapters_root, ch_root_err = _check_contained_no_reparse(series_dir, "chapters")
    if ch_root_err:
        technical_errors.append(_issue("UNSAFE_CHAPTERS_DIR", "chapters", ch_root_err))
    elif chapters_root is None or not chapters_root.is_dir():
        technical_errors.append(_issue("MISSING_CHAPTERS_DIR", "chapters", "Missing chapters/ directory."))
    else:
        if chapter_filter is not None:
            target_names = [chapter_filter.strip()]
        else:
            target_names = sorted(
                (p.name for p in chapters_root.iterdir() if p.is_dir() or _is_reparse_point(p)),
                key=_natural_sort_key,
            )
        if not target_names:
            technical_errors.append(_issue("NO_CHAPTERS_FOUND", "chapters", "No chapter folders found under chapters/."))
        else:
            for ch_name in target_names:
                checked_chapters.append(ch_name)
                _check_chapter(
                    chapters_root,
                    ch_name,
                    verify_hashes=verify_hashes,
                    technical_errors=technical_errors,
                    optional_notes=optional_notes,
                )

    return _build_report(
        series_dir, slug, provider, verify_hashes, checked_chapters,
        technical_errors, missing_critical, missing_enrichment, optional_notes,
    )


def _build_report(
    series_dir: Path,
    slug: str | None,
    provider: str | None,
    verify_hashes: bool,
    checked_chapters: list[str],
    technical_errors: list[dict[str, str]],
    missing_critical: list[dict[str, str]],
    missing_enrichment: list[dict[str, str]],
    optional_notes: list[dict[str, str]],
) -> dict[str, Any]:
    if technical_errors:
        status = "INVALID"
        exit_code = 2
    elif missing_critical or missing_enrichment:
        status = "INCOMPLETE"
        exit_code = 1
    else:
        status = "READY"
        exit_code = 0

    actions: list[str] = []
    if status == "INVALID":
        actions.append("Stop before translation/GPU: fix technical/schema/integrity errors or re-acquire the chapter.")
    elif status == "INCOMPLETE":
        if missing_critical:
            actions.append(
                "Ask the user whether to populate missing description/tags/lore overview (never fabricate) "
                "or explicitly proceed with reduced translation context and no VI-* tag retrieval."
            )
        if missing_enrichment:
            codes = {item["code"] for item in missing_enrichment}
            if "MISSING_COVER_FILE" in codes:
                if provider == "mangadex":
                    actions.append("Optionally fetch cover art with kannimy-crawler fetch-cover.")
                else:
                    actions.append(
                        "Add a verified cover.<ext> and metadata from a legitimate source or user input "
                        "(CLI-backed providers such as webtoons/comix may omit cover/authors)."
                    )
            else:
                actions.append("Fill missing series metadata (original_title, authors, artists, status, original_language) from verified sources.")
        actions.append("Before running cloud GPU vision, still run `python -m kannimy.cli validate` without --skip-hash.")
    else:
        actions.append("Ready for kannimy-translate-flow (run `python -m kannimy.cli validate` without --skip-hash at handoff).")

    return {
        "schema_version": SCHEMA_VERSION,
        "series_dir": str(series_dir),
        "slug": slug,
        "provider": provider,
        "status": status,
        "exit_code": exit_code,
        "hashes_verified": verify_hashes,
        "pillow_verified": Image is not None,
        "checked_chapters": checked_chapters,
        "summary": {
            "technical_errors": len(technical_errors),
            "missing_context_critical": len(missing_critical),
            "missing_metadata_enrichment": len(missing_enrichment),
            "optional_notes": len(optional_notes),
        },
        "checks": {
            "technical_errors": technical_errors,
            "missing_context_critical": missing_critical,
            "missing_metadata_enrichment": missing_enrichment,
            "optional_notes": optional_notes,
        },
        "recommended_actions": actions,
    }


def _print_human(report: dict[str, Any]) -> None:
    s = report["summary"]
    print(f"[{report['status']}] {report['series_dir']} (provider={report['provider'] or 'unknown'}, exit={report['exit_code']})")
    print(
        f"  Chapters checked: {len(report['checked_chapters'])} ({', '.join(report['checked_chapters']) or 'none'}) | "
        f"hashes_verified={report['hashes_verified']} | pillow_verified={report['pillow_verified']}"
    )
    print(
        f"  technical_errors={s['technical_errors']} | missing_context_critical={s['missing_context_critical']} | "
        f"missing_metadata_enrichment={s['missing_metadata_enrichment']} | optional_notes={s['optional_notes']}"
    )
    for label, key in (
        ("Technical errors", "technical_errors"),
        ("Missing critical context", "missing_context_critical"),
        ("Missing metadata/cover", "missing_metadata_enrichment"),
        ("Optional notes", "optional_notes"),
    ):
        items = report["checks"][key]
        if not items:
            continue
        print(f"  {label}:")
        for it in items:
            print(f"    - [{it['code']}] {it['field']}: {it['message']}")
    if report["recommended_actions"]:
        print("  Recommended actions:")
        for act in report["recommended_actions"]:
            print(f"    * {act}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only completeness check for a Kannimy comic series folder before translation."
    )
    parser.add_argument("series_dir", help="Path to the series root directory.")
    parser.add_argument("--chapter", default=None, help="Check only a single chapter folder (default: all chapters).")
    parser.add_argument("--skip-hash", action="store_true", help="Skip SHA-256 verification (quick structural check only).")
    parser.add_argument(
        "--strict-lore",
        action="store_true",
        help="Treat empty optional lore.txt sections (2..5) as INCOMPLETE instead of optional notes.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdio()
    args = build_parser().parse_args(argv)
    report = check_series(
        args.series_dir,
        chapter_filter=args.chapter,
        verify_hashes=not bool(args.skip_hash),
        strict_lore=bool(args.strict_lore),
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_human(report)
    return int(report["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
