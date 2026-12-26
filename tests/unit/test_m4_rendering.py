"""Unit tests for Milestone 4 (C14-C15): Be Vietnam Pro 100% NFC coverage, swappable registry, layout & renderer."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kannimy.contracts import RegionRecord
from kannimy.rendering.font_registry import (
    VIETNAMESE_NFC_CHARSET,
    FontEntry,
    FontRegistry,
    verify_font_vietnamese_coverage,
)
from kannimy.rendering.layout import LayoutOverflowError, fit_text_to_box, wrap_text_nfc
from kannimy.rendering.renderer import RenderConfig, render_page_regions


def test_c14_be_vietnam_pro_100_percent_vietnamese_nfc_coverage():
    reg = FontRegistry()
    entry = reg.get("be_vietnam_pro")
    assert entry.license == "SIL OFL 1.1"
    assert entry.license_path is not None and entry.license_path.is_file()

    for weight in ("regular", "bold"):
        font_path = entry.resolve_path(weight)
        report = verify_font_vietnamese_coverage(font_path)
        assert report.passed is True, (
            f"{weight} missing cmap={report.missing_cmap} render={report.missing_render}"
        )
        assert report.coverage_ratio == 1.0
        assert report.cmap_covered == report.total_chars
        assert report.render_covered == report.total_chars
    assert len(VIETNAMESE_NFC_CHARSET) > 190


def test_c14_font_registry_is_swappable(monkeypatch: pytest.MonkeyPatch):
    reg = FontRegistry()
    orig_entry = reg.get("be_vietnam_pro")

    # Programmatic swap/add
    alt_entry = FontEntry(
        font_id="custom_alt",
        family="Custom Alt",
        license="SIL OFL 1.1",
        weights={"regular": orig_entry.resolve_path("bold")},
    )
    reg.register(alt_entry)
    assert "custom_alt" in reg.available_fonts()

    # Env override picks swapped font
    monkeypatch.setenv("KANNIMY_DEFAULT_FONT", "custom_alt")
    assert reg.default_font_id == "custom_alt"
    font, loaded_entry, _ = reg.load_pillow_font(18, verify_sha256=False)
    assert loaded_entry.font_id == "custom_alt"
    assert font.size == 18


def test_c15_nfc_normalization_and_no_hyphenation():
    reg = FontRegistry()
    sample_nfc = unicodedata.normalize("NFC", "Được rồi, mình thử hết sức nhé! Ế ộ ử ữ ậ.")
    sample_nfd = unicodedata.normalize("NFD", sample_nfc)
    assert sample_nfc != sample_nfd

    l_nfc, _ = fit_text_to_box(sample_nfc, 240, 120, reg, preferred_size=22, min_font_size=10)
    l_nfd, _ = fit_text_to_box(sample_nfd, 240, 120, reg, preferred_size=22, min_font_size=10)
    assert l_nfc.lines == l_nfd.lines
    assert l_nfc.font_size == l_nfd.font_size

    # Verify hyphenation never inserts '-' into words
    lines, _ = wrap_text_nfc("Tuyệt vời quá chừng luôn đó cậu ơi!", 90, lambda s: len(s) * 10)
    assert all(not ln.endswith("-") for ln in lines)


def test_c15_renderer_keeps_same_as_source_and_raises_on_overflow():
    reg = FontRegistry()
    clean = Image.new("RGB", (320, 200), color=(255, 255, 255))
    regions = [
        RegionRecord(
            region_id="p001-r001",
            page_id="p001",
            page_index=0,
            reading_order=0,
            bbox_xyxy=(20, 20, 160, 90),
            source_text="Hinoka",
            font_size_hint=24,
        ),
        RegionRecord(
            region_id="p001-r002",
            page_id="p001",
            page_index=0,
            reading_order=1,
            bbox_xyxy=(170, 20, 300, 90),
            source_text="",
            ocr_empty=True,
            needs_review=True,
        ),
    ]
    rendered, count = render_page_regions(
        clean,
        regions,
        {"p001-r001": "Hinoka"},  # IDENTICAL to source_text — MUST be rendered!
        reg,
        config=RenderConfig(min_font_size=10),
    )
    assert count == 1
    arr = np.asarray(rendered)
    # Ink must actually exist inside p001-r001 bbox
    assert (arr[20:90, 20:160] < 240).any(), "Region identical to source_text was skipped!"
    # Empty-OCR region untouched (pure white)
    assert (arr[20:90, 170:300] == 255).all()

    # Overflow at min_font_size MUST raise LayoutOverflowError instead of silently clipping
    tiny_region = [
        RegionRecord(
            region_id="p001-r003",
            page_id="p001",
            page_index=0,
            reading_order=0,
            bbox_xyxy=(10, 10, 36, 28),
            source_text="Very long text",
        )
    ]
    with pytest.raises(LayoutOverflowError):
        render_page_regions(
            clean,
            tiny_region,
            {"p001-r003": "Câu thoại quá dài không thể nhét vừa vào bóng thoại cực nhỏ này được đâu!"},
            reg,
            config=RenderConfig(min_font_size=10, overflow_policy="error"),
        )
