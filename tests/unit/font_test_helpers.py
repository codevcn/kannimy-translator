"""Shared helpers for split unit test modules."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import numpy as np
import pytest
from PIL import Image
from kannimy.cli import main as cli_main
from kannimy.contracts import RegionRecord
from kannimy.pipeline import run_prepare_stage, run_resume_stage, run_submit_stage, run_vision_stage
from kannimy.rendering.font_registry import (
    FontCoverageReport,
    FontRegistry,
    FontRegistryError,
    parse_ttf_cmap_codepoints_bytes,
)
from kannimy.rendering.renderer import RenderConfig, render_page_regions
from kannimy.rendering.user_fonts import (
    USER_FONT_REGISTRY_SCHEMA,
    add_user_font,
    list_fonts,
    remove_user_font,
    reset_active_default_font,
    set_active_default_font,
    slugify_font_id,
    validate_custom_font_file,
)
from kannimy.resources import resolve_resource_path
from kannimy.workspace import compute_sha256


def _blank_glyph_keep_cmap(src_ttf: Path, dest_ttf: Path, ch: str, *, rename_family: str | None = None) -> None:
    """Keep `ch` in cmap while replacing its outline with an empty glyph so Pillow renders blank."""
    from fontTools.ttLib import TTFont
    from fontTools.ttLib.tables._g_l_y_f import Glyph

    tt = TTFont(str(src_ttf))
    gname = tt.getBestCmap().get(ord(ch))
    assert gname is not None
    tt["glyf"][gname] = Glyph()
    tt["hmtx"].metrics[gname] = (500, 0)
    if rename_family:
        name_tbl = tt["name"]
        for rec in name_tbl.names:
            if rec.nameID in (1, 4, 16):
                name_tbl.setName(rename_family, rec.nameID, rec.platformID, rec.platEncID, rec.langID)
    tt.save(str(dest_ttf))
    tt.close()


def _build_real_cff_otf_from_ttf(src_ttf: Path, out_otf: Path) -> None:
    """Convert a static TrueType .ttf into a real spec-valid static OpenType CFF (.otf) via FontBuilder."""
    pytest.importorskip("fontTools")
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.qu2cuPen import Qu2CuPen
    from fontTools.pens.t2CharStringPen import T2CharStringPen
    from fontTools.ttLib import TTFont

    ttf = TTFont(str(src_ttf))
    glyph_order = ttf.getGlyphOrder()
    glyph_set = ttf.getGlyphSet()
    hmtx = dict(ttf["hmtx"].metrics)
    upm = ttf["head"].unitsPerEm
    best_cmap = dict(ttf.getBestCmap() or {})

    charstrings = {}
    for gname in glyph_order:
        width = hmtx[gname][0]
        t2_pen = T2CharStringPen(width=width, glyphSet=glyph_set)
        q2c_pen = Qu2CuPen(t2_pen, max_err=1.0, all_cubic=True)
        glyph_set[gname].draw(q2c_pen)
        charstrings[gname] = t2_pen.getCharString()

    fb = FontBuilder(upm, isTTF=False)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(best_cmap)
    fb.setupCFF(
        psName="BeVietnamProCFF-Regular",
        fontInfo={"FullName": "Be Vietnam Pro CFF", "FamilyName": "Be Vietnam Pro CFF"},
        charStringsDict=charstrings,
        privateDict={},
    )
    fb.setupHorizontalMetrics(hmtx)
    fb.setupHorizontalHeader(ascent=ttf["hhea"].ascent, descent=ttf["hhea"].descent)
    fb.setupNameTable({"familyName": "Be Vietnam Pro CFF", "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost()
    fb.save(str(out_otf))


def _build_real_fvar_ttf_from_ttf(src_ttf: Path, out_ttf: Path) -> None:
    """Attach a real OpenType 'fvar' table to a copy of a static TTF (no monkeypatching)."""
    pytest.importorskip("fontTools")
    from fontTools.ttLib import TTFont, newTable
    from fontTools.ttLib.tables._f_v_a_r import Axis

    ttf = TTFont(str(src_ttf))
    fvar = newTable("fvar")
    axis = Axis()
    axis.axisTag = "wght"
    axis.minValue = 100.0
    axis.defaultValue = 400.0
    axis.maxValue = 900.0
    axis.flags = 0
    axis.axisNameID = 256
    fvar.axes = [axis]
    fvar.instances = []
    ttf["name"].setName("Weight", 256, 3, 1, 0x0409)
    ttf["fvar"] = fvar
    ttf.save(str(out_ttf))


def _bundled_bold_ttf() -> Path:
    return resolve_resource_path("assets", "fonts", "be-vietnam-pro", "BeVietnamPro-Bold.ttf")


def _bundled_regular_ttf() -> Path:
    return resolve_resource_path("assets", "fonts", "be-vietnam-pro", "BeVietnamPro-Regular.ttf")


def _make_minimal_sfnt_with_cmap(cmap_payload: bytes) -> bytes:
    header = struct.pack(">IHHHH", 0x00010000, 1, 16, 0, 0)
    record = b"cmap" + struct.pack(">III", 0, 28, len(cmap_payload))
    return header + record + cmap_payload


def _strip_cmap_chars(src_ttf: Path, dest_ttf: Path, chars_to_remove: str, *, rename_family: str | None = None) -> None:
    """Create a real static TTF copy missing exact codepoints from every cmap subtable."""
    from fontTools.ttLib import TTFont

    remove_cps = {ord(ch) for ch in chars_to_remove}
    tt = TTFont(str(src_ttf))
    for sub in tt["cmap"].tables:
        if hasattr(sub, "cmap"):
            for cp in list(sub.cmap):
                if cp in remove_cps:
                    del sub.cmap[cp]
    if rename_family:
        name_tbl = tt["name"]
        for rec in name_tbl.names:
            if rec.nameID in (1, 4, 16):
                name_tbl.setName(rename_family, rec.nameID, rec.platformID, rec.platEncID, rec.langID)
    tt.save(str(dest_ttf))
    tt.close()
