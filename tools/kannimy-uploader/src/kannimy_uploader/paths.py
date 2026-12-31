"""Filesystem path containment, symlink/reparse-point guards, and atomic writes.

Mirrors the defensive patterns used in kannimy-crawler without importing it.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import stat
import tempfile

from kannimy_uploader.errors import PathSecurityError

_REPARSE_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
_WINDOWS_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
})
_SAFE_NS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def is_symlink_or_reparse_point(path: Path) -> bool:
    """Detect POSIX symlinks as well as Windows symlinks, junctions, and reparse points."""
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True
    if os.name == "nt" and hasattr(path, "is_junction"):
        try:
            if path.is_junction():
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
    """Expand `~` and anchor relative paths without collapsing `..` or resolving symlinks."""
    expanded = Path(os.path.expanduser(str(path)))
    if expanded.is_absolute():
        return expanded.parts
    if expanded.drive and not expanded.root:
        drive_cwd = Path(os.path.abspath(expanded.drive))
        return (*drive_cwd.parts, *expanded.parts[1:])
    cwd = Path(os.getcwd())
    if not expanded.parts:
        return cwd.parts
    return (*cwd.parts, *expanded.parts)


def ensure_no_reparse_ancestors(path: Path, *, stop_at: Path | None = None, label: str = "path") -> None:
    """Reject symlinks/reparse points on `path` and its ancestors before calling `.resolve()`."""
    parts = _unresolved_absolute_parts(path)
    boundary = Path(*_unresolved_absolute_parts(stop_at)) if stop_at is not None else None
    for end_idx in range(len(parts), 0, -1):
        current = Path(*parts[:end_idx])
        if is_symlink_or_reparse_point(current):
            raise PathSecurityError(f"Blocked symlink or reparse point at {label}: {current}")
        if boundary is not None and current == boundary:
            break


def validate_safe_single_segment(name: str, *, label: str = "filename") -> str:
    """Validate that `name` is a single safe path segment without traversal or device names."""
    if not isinstance(name, str):
        raise PathSecurityError(f"Invalid {label}: expected string.")
    if not name or name != name.strip():
        raise PathSecurityError(f"Invalid {label}: empty or has leading/trailing whitespace ({name!r}).")
    if "\x00" in name or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in name):
        raise PathSecurityError(f"Invalid {label}: contains control characters ({name!r}).")
    if name in (".", "..") or name.endswith(".") or name.endswith(" "):
        raise PathSecurityError(f"Invalid {label}: unsafe segment ({name!r}).")
    if "/" in name or "\\" in name or ":" in name:
        raise PathSecurityError(f"Invalid {label}: separators or drive prefixes not allowed ({name!r}).")
    if Path(name).is_absolute():
        raise PathSecurityError(f"Invalid {label}: absolute path not allowed ({name!r}).")
    stem = name.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        raise PathSecurityError(f"Invalid {label}: Windows reserved device name ({name!r}).")
    return name


def validate_safe_namespace(output_ns: str) -> str:
    """Validate an explicit output namespace segment (never empty)."""
    clean = validate_safe_single_segment(output_ns, label="output_ns")
    if not _SAFE_NS_RE.match(clean):
        raise PathSecurityError(
            f"Invalid output_ns '{output_ns}'. Expected alphanumeric name using '.', '_', or '-'."
        )
    return clean


def validate_safe_relative_posix_path(rel_path: str, *, label: str = "relative path") -> tuple[str, ...]:
    """Validate a forward-slash relative path without traversal, drive letters, or reserved names."""
    if not isinstance(rel_path, str) or not rel_path or rel_path != rel_path.strip():
        raise PathSecurityError(f"Invalid {label}: empty or whitespace-padded ({rel_path!r}).")
    if "\x00" in rel_path or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in rel_path):
        raise PathSecurityError(f"Invalid {label}: control characters rejected ({rel_path!r}).")
    if rel_path.startswith("/") or rel_path.startswith("\\") or "\\" in rel_path or ":" in rel_path:
        raise PathSecurityError(f"Invalid {label}: must be a clean relative POSIX path ({rel_path!r}).")
    if Path(rel_path).is_absolute():
        raise PathSecurityError(f"Invalid {label}: absolute path rejected ({rel_path!r}).")
    parts = rel_path.split("/")
    safe_parts = tuple(validate_safe_single_segment(part, label=label) for part in parts)
    return safe_parts


def ensure_contained_path(base_dir: Path, *relative_parts: str, label: str = "path") -> Path:
    """Join validated single segments under `base_dir`, rejecting reparse points and escapes."""
    raw_base = Path(os.path.expanduser(str(base_dir)))
    ensure_no_reparse_ancestors(raw_base, label=f"{label} base")
    if not relative_parts:
        return raw_base.resolve()
    candidate = raw_base
    for part in relative_parts:
        safe_seg = validate_safe_single_segment(part, label=label)
        candidate = candidate / safe_seg
        if is_symlink_or_reparse_point(candidate):
            raise PathSecurityError(f"Blocked symlink or reparse point at {label}: {candidate}")
    resolved_base = raw_base.resolve()
    resolved_cand = candidate.resolve()
    if resolved_cand == resolved_base or not resolved_cand.is_relative_to(resolved_base):
        raise PathSecurityError(f"{label} escapes allowed directory '{resolved_base}': {relative_parts!r}")
    return resolved_cand


def ensure_contained_relative(base_dir: Path, rel_path: str, *, label: str = "path") -> Path:
    """Resolve a validated relative POSIX path strictly inside `base_dir`."""
    parts = validate_safe_relative_posix_path(rel_path, label=label)
    return ensure_contained_path(base_dir, *parts, label=label)


def resolve_output_subpath(series_dir: Path, *relative_parts: str, label: str = "output path") -> Path:
    """Resolve a path strictly inside `<series_dir>/output/` and strictly outside `chapters/`."""
    raw_series = Path(os.path.expanduser(str(series_dir)))
    ensure_no_reparse_ancestors(raw_series, label="series_dir")
    resolved_series = raw_series.resolve()
    raw_output = raw_series / "output"
    if is_symlink_or_reparse_point(raw_output):
        raise PathSecurityError(f"Blocked symlink or reparse point at output directory: {raw_output}")
    output_root = raw_output.resolve()
    chapters_root = (resolved_series / "chapters").resolve()
    if not output_root.is_relative_to(resolved_series) or output_root == resolved_series:
        raise PathSecurityError(f"output directory escapes series_dir: {output_root}")
    if output_root.is_relative_to(chapters_root):
        raise PathSecurityError(f"output directory must not point inside chapters/: {output_root}")
    if not relative_parts:
        return output_root
    target = ensure_contained_path(raw_output, *relative_parts, label=label)
    if target.is_relative_to(chapters_root):
        raise PathSecurityError(f"Refusing path inside immutable chapters/: {target}")
    return target


def atomic_write_bytes(target: Path, data: bytes, *, allowed_parent: Path, label: str = "file") -> Path:
    """Write bytes via exclusive temp file + flush + fsync + os.replace strictly inside `allowed_parent`."""
    raw_parent = Path(os.path.expanduser(str(allowed_parent)))
    raw_target = Path(os.path.expanduser(str(target)))
    ensure_no_reparse_ancestors(raw_parent, label=f"{label} parent")
    if is_symlink_or_reparse_point(raw_target):
        raise PathSecurityError(f"Blocked symlink or reparse point at {label}: {raw_target}")
    ensure_no_reparse_ancestors(raw_target, stop_at=raw_parent, label=label)

    resolved_parent = raw_parent.resolve()
    resolved_target = raw_target.resolve()
    if resolved_target == resolved_parent or not resolved_target.is_relative_to(resolved_parent):
        raise PathSecurityError(f"{label} escapes allowed directory '{resolved_parent}': {raw_target}")

    resolved_target.parent.mkdir(parents=True, exist_ok=True)
    ensure_no_reparse_ancestors(resolved_target.parent, stop_at=raw_parent, label=f"{label} dir")

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{resolved_target.name}.",
        suffix=".tmp",
        dir=str(resolved_target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if is_symlink_or_reparse_point(resolved_target):
            raise PathSecurityError(f"Blocked symlink or reparse point at {label}: {resolved_target}")
        os.replace(tmp_path, resolved_target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return resolved_target


def atomic_write_from_stream(target: Path, src_path: Path, *, allowed_parent: Path, label: str = "file", chunk_bytes: int = 1024 * 1024) -> tuple[Path, str, int]:
    """Stream-copy `src_path` to `target` atomically (fsync + os.replace) returning (path, sha256, size)."""
    import hashlib

    raw_parent = Path(os.path.expanduser(str(allowed_parent)))
    raw_target = Path(os.path.expanduser(str(target)))
    ensure_no_reparse_ancestors(raw_parent, label=f"{label} parent")
    if is_symlink_or_reparse_point(raw_target):
        raise PathSecurityError(f"Blocked symlink or reparse point at {label}: {raw_target}")
    ensure_no_reparse_ancestors(raw_target, stop_at=raw_parent, label=label)

    resolved_parent = raw_parent.resolve()
    resolved_target = raw_target.resolve()
    if resolved_target == resolved_parent or not resolved_target.is_relative_to(resolved_parent):
        raise PathSecurityError(f"{label} escapes allowed directory '{resolved_parent}': {raw_target}")

    resolved_target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{resolved_target.name}.", suffix=".tmp", dir=str(resolved_target.parent))
    tmp_path = Path(tmp_name)
    digest = hashlib.sha256()
    total = 0
    try:
        with src_path.open("rb") as src_fh, os.fdopen(fd, "wb") as dst_fh:
            for chunk in iter(lambda: src_fh.read(chunk_bytes), b""):
                dst_fh.write(chunk)
                digest.update(chunk)
                total += len(chunk)
            dst_fh.flush()
            os.fsync(dst_fh.fileno())
        if is_symlink_or_reparse_point(resolved_target):
            raise PathSecurityError(f"Blocked symlink or reparse point at {label}: {resolved_target}")
        os.replace(tmp_path, resolved_target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return resolved_target, digest.hexdigest(), total


def safe_rmtree_owned_temp(target: Path, *, allowed_parent: Path, label: str = "temp dir") -> None:
    """Remove an uploader-owned temporary directory strictly inside `allowed_parent`, never following symlinks."""
    import shutil

    raw_parent = Path(os.path.expanduser(str(allowed_parent)))
    raw_target = Path(os.path.expanduser(str(target)))
    ensure_no_reparse_ancestors(raw_parent, label=f"{label} parent")
    ensure_no_reparse_ancestors(raw_target, stop_at=raw_parent, label=label)

    resolved_parent = raw_parent.resolve()
    resolved_target = raw_target.resolve()
    if resolved_target == resolved_parent or not resolved_target.is_relative_to(resolved_parent):
        raise PathSecurityError(f"Refusing to remove {label} outside allowed parent '{resolved_parent}': {raw_target}")
    if not resolved_target.exists():
        return
    # Refuse deleting symlinks nested inside temp dir by removing them as links only via onerror-free walk.
    for root, dirs, files in os.walk(resolved_target, topdown=False, followlinks=False):
        root_p = Path(root)
        for name in files:
            fp = root_p / name
            try:
                fp.unlink(missing_ok=True)
            except OSError:
                pass
        for name in dirs:
            dp = root_p / name
            if is_symlink_or_reparse_point(dp):
                try:
                    os.rmdir(dp)
                except OSError:
                    try:
                        dp.unlink(missing_ok=True)
                    except OSError:
                        pass
            else:
                try:
                    os.rmdir(dp)
                except OSError:
                    pass
    try:
        os.rmdir(resolved_target)
    except OSError:
        if resolved_target.is_dir() and not is_symlink_or_reparse_point(resolved_target):
            shutil.rmtree(resolved_target, ignore_errors=True)
