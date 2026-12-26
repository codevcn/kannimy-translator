"""Shared filesystem path-safety and symlink/reparse-point guards for kannimy-crawler."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import stat
import tempfile

from kannimy_crawler.errors import InvalidArgumentError, StagingValidationError

_REPARSE_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
_SAFE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_WINDOWS_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
})


def is_symlink_or_reparse_point(path: Path) -> bool:
    """Detect POSIX symlinks as well as Windows symlinks/junctions/reparse points."""
    try:
        if path.is_symlink():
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
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & _REPARSE_ATTR)


def _unresolved_absolute_parts(path: Path) -> tuple[str, ...]:
    """Expand `~` and anchor relative paths to cwd WITHOUT calling abspath/normpath/resolve,
    preserving literal `..` components so symlink ancestors before `..` are never collapsed away.
    """
    expanded = Path(os.path.expanduser(str(path)))
    if expanded.is_absolute():
        return expanded.parts
    if expanded.drive and not expanded.root:
        # Windows drive-relative path (e.g. C:sub\\link\\..\\victim): anchor to that drive's cwd only.
        drive_cwd = Path(os.path.abspath(expanded.drive))
        return (*drive_cwd.parts, *expanded.parts[1:])
    cwd = Path(os.getcwd())
    if not expanded.parts:
        return cwd.parts
    return (*cwd.parts, *expanded.parts)


def ensure_no_reparse_ancestors(path: Path, *, stop_at: Path | None = None, label: str = "path") -> None:
    """Check `path` (expanduser applied, un-resolved and un-collapsed!) and ancestors for symlinks/reparse points.

    Must be called BEFORE `.resolve()` or destructive filesystem operations.
    """
    parts = _unresolved_absolute_parts(path)
    boundary = Path(*_unresolved_absolute_parts(stop_at)) if stop_at is not None else None

    for end_idx in range(len(parts), 0, -1):
        current = Path(*parts[:end_idx])
        if is_symlink_or_reparse_point(current):
            raise StagingValidationError(f"Blocked symlink or reparse point at {label}: {current}")
        if boundary is not None and current == boundary:
            break


def validate_safe_single_segment(name: str, *, label: str = "filename") -> str:
    """Ensure `name` is a single safe path segment with no traversal, separators, or reserved names."""
    if not isinstance(name, str):
        raise InvalidArgumentError(f"Invalid {label}: expected string.")
    if not name or name != name.strip():
        raise InvalidArgumentError(f"Invalid {label}: empty or has leading/trailing whitespace ({name!r}).")
    if "\x00" in name or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in name):
        raise InvalidArgumentError(f"Invalid {label}: contains control characters ({name!r}).")
    if name in (".", "..") or name.endswith(".") or name.endswith(" "):
        raise InvalidArgumentError(f"Invalid {label}: unsafe segment ({name!r}).")
    if "/" in name or "\\" in name or ":" in name:
        raise InvalidArgumentError(f"Invalid {label}: path separators or drive prefixes not allowed ({name!r}).")
    if Path(name).is_absolute():
        raise InvalidArgumentError(f"Invalid {label}: absolute paths not allowed ({name!r}).")
    stem = name.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        raise InvalidArgumentError(f"Invalid {label}: Windows reserved device name ({name!r}).")
    return name


def validate_safe_slug(slug: str) -> str:
    """Validate a series folder slug."""
    clean = validate_safe_single_segment(slug, label="slug")
    if not _SAFE_SLUG_RE.match(clean):
        raise InvalidArgumentError(
            f"Invalid slug '{slug}'. Expected lowercase alphanumeric kebab/dot/underscore name."
        )
    return clean


def validate_safe_chapter_folder(name: str) -> str:
    """Validate a chapter folder name under chapters/."""
    return validate_safe_single_segment(name, label="chapter folder name")


def ensure_contained_child(base_dir: Path, segment: str, *, label: str = "path") -> Path:
    """Return `base_dir / segment` after rejecting traversal and symlink/reparse escapes."""
    safe_seg = validate_safe_single_segment(segment, label=label)
    raw_base = Path(os.path.expanduser(str(base_dir)))
    ensure_no_reparse_ancestors(raw_base, label="base directory")
    candidate = raw_base / safe_seg
    ensure_no_reparse_ancestors(candidate, stop_at=raw_base, label=label)
    resolved_base = raw_base.resolve()
    resolved_cand = candidate.resolve()
    if not resolved_cand.is_relative_to(resolved_base) or resolved_cand == resolved_base:
        raise StagingValidationError(f"{label} escapes allowed directory '{raw_base}': {segment!r}")
    return candidate


def safe_rmtree(target: Path, *, allowed_parent: Path, label: str = "directory") -> None:
    """Remove `target` only after verifying it is not a symlink/reparse point and stays inside `allowed_parent`."""
    raw_parent = Path(os.path.expanduser(str(allowed_parent)))
    raw_target = Path(os.path.expanduser(str(target)))

    # Reject symlink/reparse on un-collapsed paths BEFORE resolving!
    ensure_no_reparse_ancestors(raw_parent, label=f"{label} parent directory")
    ensure_no_reparse_ancestors(raw_target, stop_at=raw_parent, label=label)

    resolved_parent = raw_parent.resolve()
    resolved_target = raw_target.resolve()
    if resolved_target == resolved_parent:
        raise StagingValidationError(f"Refusing to remove allowed parent directory itself: {resolved_parent}")
    if not resolved_target.is_relative_to(resolved_parent):
        raise StagingValidationError(
            f"Refusing to remove {label} outside allowed parent '{resolved_parent}': {raw_target}"
        )
    if resolved_target.exists():
        shutil.rmtree(resolved_target)


def create_exclusive_temp_file(parent_dir: Path, *, prefix: str = ".kannimy-", suffix: str = ".tmp") -> Path:
    """Create an exclusive new temp file inside an already-verified non-reparse directory."""
    raw_parent = Path(os.path.expanduser(str(parent_dir)))
    ensure_no_reparse_ancestors(raw_parent, label="temp file parent directory")
    fd, tmp_name = tempfile.mkstemp(dir=str(raw_parent.resolve()), prefix=prefix, suffix=suffix)
    os.close(fd)
    return Path(tmp_name)


def atomic_write_bytes(target: Path, data: bytes, *, allowed_parent: Path | None = None, label: str = "file") -> None:
    """Safely write bytes via exclusive temp file and atomic replace, rejecting symlinks/reparse points."""
    raw_target = Path(os.path.expanduser(str(target)))
    ensure_no_reparse_ancestors(raw_target, label=label)
    if is_symlink_or_reparse_point(raw_target):
        raise StagingValidationError(f"Blocked symlink or reparse point at {label}: {raw_target}")

    if allowed_parent is not None:
        raw_parent = Path(os.path.expanduser(str(allowed_parent)))
        ensure_no_reparse_ancestors(raw_parent, label=f"{label} parent directory")
        ensure_no_reparse_ancestors(raw_target, stop_at=raw_parent, label=label)
        resolved_parent = raw_parent.resolve()
    else:
        resolved_parent = raw_target.resolve().parent

    resolved_target = raw_target.resolve()
    if not resolved_target.is_relative_to(resolved_parent):
        raise StagingValidationError(f"{label} escapes allowed directory '{resolved_parent}': {raw_target}")

    tmp_path = create_exclusive_temp_file(resolved_target.parent, prefix=f".{resolved_target.name}.", suffix=".tmp")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data)
        if is_symlink_or_reparse_point(resolved_target):
            raise StagingValidationError(f"Blocked symlink or reparse point at {label}: {resolved_target}")
        os.replace(tmp_path, resolved_target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
