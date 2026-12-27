"""Bundled static resource resolution via importlib.resources with repo-root fallback."""

from __future__ import annotations

from contextlib import contextmanager
from importlib import resources
from pathlib import Path
from typing import Iterator

from .config import find_project_root

_BUNDLED_DIRNAME = "_bundled"


def _bundled_traversable(*parts: str):
    node = resources.files("kannimy").joinpath(_BUNDLED_DIRNAME)
    for part in parts:
        node = node.joinpath(part)
    return node


def has_bundled_resource(*parts: str) -> bool:
    """Return True if the requested resource exists inside installed package data."""
    try:
        node = _bundled_traversable(*parts)
        return node.is_file() or node.is_dir()
    except (FileNotFoundError, ModuleNotFoundError, TypeError):
        return False


@contextmanager
def as_resource_path(*parts: str, start: Path | None = None) -> Iterator[Path]:
    """
    Yield a filesystem Path to a static Kannimy resource (safe for zipped packages too).

    Resolution order:
    1. Repo / editable / worker-bundle root adjacent to `start` (or this package file).
    2. Installed wheel package data under `kannimy/_bundled/` via `importlib.resources`.
    3. Legacy `cwd`-based repo root via `find_project_root()`.
    """
    pkg_start = start if start is not None else Path(__file__).resolve()
    try:
        root = find_project_root(pkg_start)
        candidate = root.joinpath(*parts)
        if candidate.exists():
            yield candidate
            return
    except FileNotFoundError:
        pass

    if has_bundled_resource(*parts):
        node = _bundled_traversable(*parts)
        with resources.as_file(node) as extracted:
            yield extracted
        return

    try:
        root = find_project_root()
        candidate = root.joinpath(*parts)
        if candidate.exists():
            yield candidate
            return
    except FileNotFoundError:
        pass

    raise FileNotFoundError(f"Could not locate Kannimy resource: {'/'.join(parts)}")


def resolve_resource_path(*parts: str, start: Path | None = None) -> Path:
    """
    Return a persistent filesystem Path to a static Kannimy resource.

    Works for repo checkouts, editable installs, Kaggle/Modal worker bundles, and standard
    unpacked wheels. Raises RuntimeError if the installed resource is non-filesystem-backed
    (e.g. inside a zip archive), in which case callers should use `as_resource_path()`.
    """
    pkg_start = start if start is not None else Path(__file__).resolve()
    try:
        root = find_project_root(pkg_start)
        candidate = root.joinpath(*parts)
        if candidate.exists():
            return candidate
    except FileNotFoundError:
        pass

    if has_bundled_resource(*parts):
        node = _bundled_traversable(*parts)
        if isinstance(node, Path) or hasattr(node, "__fspath__"):
            return Path(node)
        raise RuntimeError(
            f"Bundled resource '{'/'.join(parts)}' is not backed by a persistent filesystem path; "
            "use as_resource_path() instead."
        )

    try:
        root = find_project_root()
        candidate = root.joinpath(*parts)
        if candidate.exists():
            return candidate
    except FileNotFoundError:
        pass

    raise FileNotFoundError(f"Could not locate Kannimy resource: {'/'.join(parts)}")


def read_resource_bytes(*parts: str, start: Path | None = None) -> bytes:
    """Read raw bytes of a static Kannimy resource."""
    with as_resource_path(*parts, start=start) as path:
        return path.read_bytes()


def read_resource_text(*parts: str, encoding: str = "utf-8", start: Path | None = None) -> str:
    """Read UTF-8 text of a static Kannimy resource."""
    return read_resource_bytes(*parts, start=start).decode(encoding)
