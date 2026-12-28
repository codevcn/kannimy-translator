"""Shared pytest isolation fixtures for the Kannimy engine test suite."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_user_fonts_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Prevent host custom fonts in LOCALAPPDATA/kannimy/fonts from leaking into tests."""
    isolated = tmp_path / "_isolated_user_fonts"
    monkeypatch.setenv("KANNIMY_USER_FONTS_DIR", str(isolated))
    return isolated
