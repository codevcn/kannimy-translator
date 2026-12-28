"""Custom setuptools build hook to bundle repo-root configs/assets into kannimy/_bundled/."""

from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

_ROOT = Path(__file__).resolve().parent
_BUNDLE_DIRS = (
    "configs",
    "assets/fonts",
    "assets/vi_pack",
    "workers",
)
_BUNDLE_FILES = (
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
)


class build_py(_build_py):
    """Copy canonical static resources into build_lib/kannimy/_bundled for non-editable wheels."""

    def run(self) -> None:
        super().run()
        if getattr(self, "editable_mode", False):
            return
        bundle_root = Path(self.build_lib) / "kannimy" / "_bundled"
        if bundle_root.exists():
            shutil.rmtree(bundle_root)
        bundle_root.mkdir(parents=True, exist_ok=True)
        for rel_dir in _BUNDLE_DIRS:
            src_dir = _ROOT / rel_dir
            if not src_dir.is_dir():
                continue
            dst_dir = bundle_root / rel_dir
            shutil.copytree(
                src_dir,
                dst_dir,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store"),
            )
        for rel_file in _BUNDLE_FILES:
            src_file = _ROOT / rel_file
            if src_file.is_file():
                dst_file = bundle_root / rel_file
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)


setup(cmdclass={"build_py": build_py})
