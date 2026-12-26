"""Workspace loader, schema validation, immutability & path traversal guards."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .contracts import SUPPORTED_SOURCE_LANGS, TARGET_LANG_VIN, ChapterAsset, ChapterMeta, SeriesMeta

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")
_SAFE_NAME_RE = re.compile(r"^[^\\/:*?\"<>|\x00]+$")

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


class WorkspaceError(ValueError):
    """Raised on invalid input workspace structure, metadata, or integrity."""


class PathSecurityError(ValueError):
    """Raised when attempting path traversal, symlink/junction escape, or mutating chapters/."""


def normalize_lang_code(raw: str | None) -> str:
    if not raw:
        raise WorkspaceError("Language code is empty.")
    key = raw.strip().lower().replace("_", "-")
    if key in LANG_ALIAS_TO_UPSTREAM:
        return LANG_ALIAS_TO_UPSTREAM[key]
    raise WorkspaceError(f"Unsupported language code: {raw!r}")


def validate_v1_source_language(raw: str | None) -> str:
    code = normalize_lang_code(raw)
    if code not in SUPPORTED_SOURCE_LANGS:
        raise WorkspaceError(
            f"Source language {raw!r} (normalized {code!r}) is outside v1 supported set {SUPPORTED_SOURCE_LANGS}."
        )
    return code


def validate_v1_target_language(raw: str | None) -> str:
    code = normalize_lang_code(raw)
    if code != TARGET_LANG_VIN:
        raise WorkspaceError(
            f"Target language {raw!r} (normalized {code!r}) must normalize to '{TARGET_LANG_VIN}'."
        )
    return code


def natural_sort_key(name: str) -> list[int | str]:
    """Natural sort key (e.g. '2.png' before '10.png')."""
    parts = _NATURAL_SPLIT_RE.split(unicodedata.normalize("NFC", name))
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def compute_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_within_dir(target: Path, allowed_root: Path, *, label: str = "path") -> Path:
    """Resolve both paths and reject traversal, symlink/junction escapes, or cross-drive escapes."""
    if "\x00" in str(target):
        raise PathSecurityError(f"Null byte rejected in {label}: {target!r}")
    root_resolved = allowed_root.resolve()
    target_resolved = target.resolve()
    try:
        target_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise PathSecurityError(
            f"Path traversal blocked: {label} ({target_resolved}) escapes allowed root ({root_resolved})."
        ) from exc
    return target_resolved


def _is_reparse_point(path: Path) -> bool:
    """Detect symlinks and Windows NTFS junctions."""
    try:
        if path.is_symlink():
            return True
        if os.name == "nt" and hasattr(path, "is_junction") and path.is_junction():
            return True
    except OSError:
        return True
    return False


def _validate_output_root(series_dir: Path) -> tuple[Path, Path]:
    """
    Validate output/ itself does not escape series_dir via symlink or Windows NTFS junction.
    """
    series_root = series_dir.resolve()
    raw_output = series_root / "output"
    chapters_root = (series_root / "chapters").resolve()

    if raw_output.exists() or _is_reparse_point(raw_output):
        output_resolved = raw_output.resolve()
        # Reject output/ if it is a symlink/junction pointing outside series_root or into chapters/.
        if _is_reparse_point(raw_output):
            raise PathSecurityError(
                f"Output directory must not be a symlink or NTFS junction: {raw_output}"
            )
        ensure_within_dir(output_resolved, series_root, label="output directory")
    else:
        output_resolved = raw_output.resolve()
        ensure_within_dir(output_resolved, series_root, label="output directory")

    try:
        output_resolved.relative_to(chapters_root)
    except ValueError:
        return output_resolved, chapters_root
    raise PathSecurityError(f"Output directory must not point inside chapters/: {output_resolved}")


def resolve_output_path(series_dir: str | Path, *relative_parts: str) -> Path:
    """
    Resolve a safe destination path strictly inside <series_dir>/output/.
    Guarantees output/ itself and every nested segment stay inside series_dir and outside chapters/.
    """
    series_root = Path(series_dir).resolve()
    output_root, chapters_root = _validate_output_root(series_root)

    if not relative_parts:
        return output_root

    candidate = output_root
    for part in relative_parts:
        if not part or "\x00" in part:
            raise PathSecurityError(f"Invalid empty or null path segment: {part!r}")
        p = Path(part)
        if p.is_absolute() or p.drive:
            raise PathSecurityError(f"Absolute or drive-qualified segment blocked in output path: {part!r}")
        if ".." in p.parts:
            raise PathSecurityError(f"Parent traversal ('..') blocked in output path: {part!r}")
        candidate = candidate / p
        # Reject intermediate reparse points (symlinks/junctions) that could redirect writes.
        if (candidate.exists() or _is_reparse_point(candidate)) and _is_reparse_point(candidate):
            raise PathSecurityError(f"Symlink/junction blocked inside output path: {candidate}")

    resolved = ensure_within_dir(candidate, output_root, label="output path")
    try:
        resolved.relative_to(chapters_root)
    except ValueError:
        return resolved
    raise PathSecurityError(f"Refusing to write inside immutable chapters/ directory: {resolved}")


def assert_not_inside_chapters(series_dir: str | Path, target: str | Path) -> None:
    """Explicitly refuse any mutating write targeting <series_dir>/chapters/."""
    chapters_root = (Path(series_dir).resolve() / "chapters").resolve()
    target_resolved = Path(target).resolve()
    try:
        target_resolved.relative_to(chapters_root)
    except ValueError:
        return
    raise PathSecurityError(f"Immutable input violation: cannot write inside chapters/: {target_resolved}")


def atomic_write_bytes(series_dir: str | Path, dest: str | Path, data: bytes) -> Path:
    """Atomically write bytes strictly inside verified <series_dir>/output/."""
    series_root = Path(series_dir).resolve()
    output_root, _ = _validate_output_root(series_root)
    dest_candidate = Path(dest)
    if (dest_candidate.exists() or _is_reparse_point(dest_candidate)) and _is_reparse_point(dest_candidate):
        raise PathSecurityError(f"Refusing to overwrite symlink/junction: {dest_candidate}")
    dest_path = ensure_within_dir(dest_candidate, output_root, label="output write destination")
    assert_not_inside_chapters(series_root, dest_path)

    # Check every existing parent between output_root and dest_path for reparse points.
    rel = dest_path.relative_to(output_root)
    walk = output_root
    for part in rel.parts[:-1]:
        walk = walk / part
        if (walk.exists() or _is_reparse_point(walk)) and _is_reparse_point(walk):
            raise PathSecurityError(f"Symlink/junction blocked in output ancestor: {walk}")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".kannimy_", suffix=".tmp", dir=str(dest_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dest_path


def atomic_write_text(series_dir: str | Path, dest: str | Path, text: str) -> Path:
    """Atomically write UTF-8 text strictly inside <series_dir>/output/."""
    return atomic_write_bytes(series_dir, dest, text.encode("utf-8"))


def atomic_write_json(series_dir: str | Path, dest: str | Path, payload: object) -> Path:
    """Atomically write pretty UTF-8 JSON strictly inside <series_dir>/output/."""
    content = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    return atomic_write_text(series_dir, dest, content)


def validate_chapter_id(chapter_id: str) -> str:
    clean = chapter_id.strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean or not _SAFE_NAME_RE.match(clean):
        raise PathSecurityError(f"Invalid chapter identifier: {chapter_id!r}")
    return clean


def snapshot_directory_hashes(directory: str | Path) -> dict[str, str]:
    """Snapshot relative POSIX paths -> SHA-256 for every file under directory."""
    root = Path(directory).resolve()
    snapshot: dict[str, str] = {}
    for entry in sorted(root.rglob("*"), key=lambda p: natural_sort_key(str(p.relative_to(root)))):
        if entry.is_file():
            rel = entry.relative_to(root).as_posix()
            snapshot[rel] = compute_sha256(entry)
    return snapshot


@dataclass(frozen=True)
class LoadedChapter:
    series_dir: Path
    chapter_dir: Path
    chapter_id: str
    series: SeriesMeta
    chapter: ChapterMeta
    lore_text: str
    image_paths: list[Path]
    source_hashes: dict[str, str]
    chapter_snapshot: dict[str, str]


def load_series_meta(series_dir: str | Path) -> SeriesMeta:
    sdir = Path(series_dir).resolve()
    series_file = ensure_within_dir(sdir / "series.json", sdir, label="series.json")
    if not series_file.is_file():
        raise WorkspaceError(f"Missing series.json in {sdir}")
    try:
        data = json.loads(series_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise WorkspaceError(f"Malformed series.json: {exc}") from exc
    series = SeriesMeta.model_validate(data)
    validate_v1_target_language(series.target_language)
    if series.source_language is not None:
        validate_v1_source_language(series.source_language)
    return series


def load_lore_text(series_dir: str | Path) -> str:
    """Read optional lore.txt as UTF-8 NFC; missing or empty returns ''."""
    sdir = Path(series_dir).resolve()
    lore_file = ensure_within_dir(sdir / "lore.txt", sdir, label="lore.txt")
    if not lore_file.is_file():
        return ""
    return unicodedata.normalize("NFC", lore_file.read_text(encoding="utf-8"))


def _verify_asset_file(chapter_dir: Path, asset: ChapterAsset) -> tuple[Path, str]:
    img_path = ensure_within_dir(chapter_dir / asset.filename, chapter_dir, label=f"asset {asset.filename}")
    if not img_path.is_file():
        raise WorkspaceError(f"Chapter asset missing: {img_path}")

    actual_size = img_path.stat().st_size
    if actual_size != asset.size_bytes:
        raise WorkspaceError(
            f"Size mismatch for {asset.filename}: expected {asset.size_bytes} bytes, got {actual_size}."
        )

    actual_hash = compute_sha256(img_path)
    if actual_hash.lower() != asset.sha256.lower():
        raise WorkspaceError(
            f"SHA-256 mismatch for {asset.filename}: expected {asset.sha256}, got {actual_hash}."
        )

    with Image.open(img_path) as im:
        width, height = im.size
    if (width, height) != (asset.width, asset.height):
        raise WorkspaceError(
            f"Dimension mismatch for {asset.filename}: expected {asset.width}x{asset.height}, got {width}x{height}."
        )
    return img_path, actual_hash


def load_and_validate_chapter(
    series_dir: str | Path,
    chapter_id: str,
    *,
    verify_hashes: bool = True,
) -> LoadedChapter:
    """Load and validate series.json, lore.txt, chapter.json, and chapter images."""
    sdir = Path(series_dir).resolve()
    if not sdir.is_dir():
        raise WorkspaceError(f"Series directory not found: {sdir}")

    cid = validate_chapter_id(chapter_id)
    chapters_root = sdir / "chapters"
    chapter_dir = ensure_within_dir(chapters_root / cid, chapters_root, label=f"chapter {cid}")
    if not chapter_dir.is_dir():
        raise WorkspaceError(f"Chapter directory not found: {chapter_dir}")

    series = load_series_meta(sdir)
    lore_text = load_lore_text(sdir)

    chapter_file = ensure_within_dir(chapter_dir / "chapter.json", chapter_dir, label="chapter.json")
    if not chapter_file.is_file():
        raise WorkspaceError(f"Missing chapter.json in {chapter_dir}")
    try:
        chapter_data = json.loads(chapter_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise WorkspaceError(f"Malformed chapter.json: {exc}") from exc
    chapter = ChapterMeta.model_validate(chapter_data)

    # Enforce v1 supported source languages (JPN, CHS, CHT, ENG, KOR) & VIN target.
    validate_v1_source_language(chapter.language)
    validate_v1_target_language(series.target_language)

    if chapter.page_count != len(chapter.assets):
        raise WorkspaceError(
            f"page_count mismatch in chapter.json: declared {chapter.page_count}, listed {len(chapter.assets)} assets."
        )

    # Reject duplicate asset.index and ensure index order matches natural sort order.
    seen_indices: set[int] = set()
    for asset in chapter.assets:
        if asset.index in seen_indices:
            raise WorkspaceError(f"Duplicate asset index in chapter.json: {asset.index}")
        seen_indices.add(asset.index)

    ordered_by_index = sorted(chapter.assets, key=lambda a: a.index)
    ordered_by_natural = sorted(chapter.assets, key=lambda a: natural_sort_key(a.filename))
    if [a.filename for a in ordered_by_index] != [a.filename for a in ordered_by_natural]:
        raise WorkspaceError(
            "chapter.json asset index order disagrees with natural filename sort order."
        )

    image_paths: list[Path] = []
    source_hashes: dict[str, str] = {}
    seen_names: set[str] = set()

    for asset in ordered_by_index:
        if asset.filename.lower() in seen_names:
            raise WorkspaceError(f"Duplicate filename in chapter.json: {asset.filename}")
        seen_names.add(asset.filename.lower())
        if verify_hashes:
            img_path, digest = _verify_asset_file(chapter_dir, asset)
        else:
            img_path = ensure_within_dir(chapter_dir / asset.filename, chapter_dir, label=f"asset {asset.filename}")
            if not img_path.is_file():
                raise WorkspaceError(f"Chapter asset missing: {img_path}")
            digest = asset.sha256.lower()
        image_paths.append(img_path)
        source_hashes[asset.filename] = digest

    # Strict consistency check against disk files.
    disk_images = sorted(
        (p.name for p in chapter_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=natural_sort_key,
    )
    if sorted(seen_names) != sorted(name.lower() for name in disk_images):
        raise WorkspaceError(
            f"Chapter images on disk ({disk_images}) do not match chapter.json assets ({[a.filename for a in ordered_by_index]})."
        )

    # Full chapter directory snapshot (includes chapter.json, file list, and all hashes).
    chapter_snapshot = snapshot_directory_hashes(chapter_dir) if verify_hashes else {}

    return LoadedChapter(
        series_dir=sdir,
        chapter_dir=chapter_dir,
        chapter_id=cid,
        series=series,
        chapter=chapter,
        lore_text=lore_text,
        image_paths=image_paths,
        source_hashes=source_hashes,
        chapter_snapshot=chapter_snapshot,
    )


def verify_source_immutability(loaded: LoadedChapter) -> bool:
    """
    Confirm the entire chapters/<id>/ folder (chapter.json, file list, and every file SHA-256)
    is byte-for-byte identical to the initial snapshot.
    """
    if loaded.chapter_snapshot:
        return snapshot_directory_hashes(loaded.chapter_dir) == loaded.chapter_snapshot
    for img_path in loaded.image_paths:
        expected = loaded.source_hashes[img_path.name]
        if compute_sha256(img_path).lower() != expected.lower():
            return False
    return True


def list_images_natural(directory: str | Path) -> list[Path]:
    """List image files in natural sort order (useful for generic folders/fixtures)."""
    d = Path(directory)
    if not d.is_dir():
        raise WorkspaceError(f"Image directory not found: {d}")
    files = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(files, key=lambda p: natural_sort_key(p.name))
