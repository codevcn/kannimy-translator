"""Tests verifying package isolation (C1) and provider-agnostic architecture (C2)."""

from __future__ import annotations

import ast
from pathlib import Path
import pytest

from kannimy_uploader.errors import InvalidArgumentError
from kannimy_uploader.providers.comi_read.provider import ComiReadProvider
from kannimy_uploader.registry import UploadRegistry

UPLOADER_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = UPLOADER_ROOT / "src" / "kannimy_uploader"
FORBIDDEN_IMPORTS = ("kannimy", "kannan", "kannimy_crawler")


def test_zero_forbidden_runtime_imports() -> None:
    py_files = list(SRC_ROOT.rglob("*.py"))
    assert len(py_files) >= 12, f"Expected uploader source files under {SRC_ROOT}, found {len(py_files)}"
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in FORBIDDEN_IMPORTS, f"Forbidden import {alias.name!r} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                assert top not in FORBIDDEN_IMPORTS, f"Forbidden from-import {node.module!r} in {py_file}"


def test_runner_is_provider_agnostic() -> None:
    runner_src = (SRC_ROOT / "runner.py").read_text(encoding="utf-8").lower()
    for forbidden in ("comi_read", "comiread-cli", ".cbz", "comicinfo", "409", "507", "503"):
        assert forbidden not in runner_src, f"Provider-specific token {forbidden!r} leaked into runner.py"


def test_registry_register_get_describe_and_unknown() -> None:
    reg = UploadRegistry()
    prov = ComiReadProvider()
    reg.register(prov)
    assert reg.list_providers() == ["comi_read"]
    assert reg.get("COMI_READ") is prov
    desc = reg.describe_providers()
    assert len(desc) == 1
    assert desc[0]["provider_id"] == "comi_read"
    assert desc[0]["capabilities"]["artifact_format"] == "cbz"
    with pytest.raises(InvalidArgumentError):
        reg.get("nonexistent_service")


def test_pyproject_license_and_entrypoint() -> None:
    text = (UPLOADER_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = { text = "GPL-3.0-only" }' in text
    assert 'kannimy-uploader = "kannimy_uploader.cli:main"' in text
