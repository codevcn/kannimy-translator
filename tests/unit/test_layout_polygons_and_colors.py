"""Polygon collision, safe_rect, vertical rotation, stroke contrast, and protected-region tests."""

from __future__ import annotations
import asyncio
import json
import os
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image, ImageDraw
from kannimy.config import load_default_render_min_font_size
from kannimy.contracts import (
    PageVisionResult,
    PronounUpdateProposal,
    RegionRecord,
    RegionsArtifact,
)
from kannimy.local_agent.adapters.antigravity_handoff import AntigravityHandoffAdapter
from kannimy.providers.gpu.base import (
    GpuDuplicateJobError,
    GpuJobFailedError,
    GpuUncertainStateError,
    VisionJobRequest,
    compute_request_fingerprint,
)
from kannimy.providers.gpu.modal_provider import ModalGpuProvider, plan_modal_batches
from kannimy.providers.gpu.registry import GpuProviderRegistry
from kannimy.rendering.font_registry import FontRegistry
from kannimy.rendering.layout import LayoutOverflowError
from kannimy.rendering.renderer import RenderConfig, _pick_colors, render_page_regions
from kannimy.vision.ocr import is_valid_ocr_text_for_language, recover_empty_ocr_regions
from kannimy.vision.reading_layout import is_margin_page_number
from kannimy.vision.regions import stamp_artifact_sha256
from kannimy.workspace import compute_sha256
from layout_test_helpers import _reg


def test_c1_tilted_non_overlapping_polygons_98pct_bbox_overlap():
    """Exact dakaretai_b1 p011-r008/r009 geometry: 98% bbox overlap, 0% polygon overlap."""
    freg = FontRegistry()
    img = Image.new("RGB", (1518, 2160), (245, 245, 245))
    r1 = _reg(
        "p001-r001",
        (812, 997, 1081, 1087),
        polys=[[[812, 1059], [1074, 997], [1081, 1025], [818, 1087]]],
        angle=-12.1,
        source_text="Thanks again for today.",
    )
    r2 = _reg(
        "p001-r002",
        (810, 1011, 914, 1056),
        reading_order=1,
        polys=[[[810, 1034], [909, 1011], [914, 1033], [815, 1056]]],
        angle=-12.8,
        source_text="I'm home",
    )
    out, count = render_page_regions(
        img,
        [r1, r2],
        {"p001-r001": "Hôm nay cảm ơn em.", "p001-r002": "Anh về"},
        freg,
        config=RenderConfig(min_font_size=10, overflow_policy="error"),
    )
    assert count == 2
    # Confirm ink actually appears in both polygons (not clipped away).
    arr = np.asarray(out.convert("L"))
    assert int((arr[1010:1045, 950:1060] < 180).sum()) > 10
    assert int((arr[1012:1055, 810:910] < 180).sum()) > 10


def test_c1_positive_angle_tilted_vs_horizontal_no_collision():
    """Exact dakaretai_b2 p015-r010 vs p015-r012 (+14.8°) geometry."""
    freg = FontRegistry()
    img = Image.new("RGB", (1518, 2160), (255, 255, 255))
    r1 = _reg(
        "p001-r001",
        (1113, 1494, 1310, 1721),
        polys=[
            [[1154, 1496], [1265, 1494], [1266, 1529], [1155, 1531]],
            [[1113, 1612], [1310, 1612], [1310, 1643], [1113, 1643]],
            [[1129, 1687], [1293, 1689], [1293, 1721], [1129, 1719]],
        ],
        angle=0.0,
        source_text="THERE MUST BE MANY CUSTOMERS",
    )
    r2 = _reg(
        "p001-r002",
        (1028, 1694, 1267, 1830),
        reading_order=1,
        polys=[
            [[1037, 1694], [1191, 1731], [1182, 1769], [1028, 1732]],
            [[1057, 1737], [1267, 1799], [1258, 1830], [1048, 1768]],
        ],
        angle=14.8,
        source_text="Since it's a drunkards' den...",
    )
    out, count = render_page_regions(
        img,
        [r1, r2],
        {"p001-r001": "Chắc nhiều khách hay tán em lắm nhỉ...", "p001-r002": "Vì chỗ đó toàn dân nhậu mà..."},
        freg,
        config=RenderConfig(min_font_size=10, overflow_policy="error"),
    )
    assert count == 2
    assert out.size == (1518, 2160)


def test_c1_axis_aligned_l_shaped_safe_rect_avoids_neighbor_poly():
    """Exact murcielago p017-r001 vs p017-r003 concave overlap -> safe_rect trims away collision."""
    freg = FontRegistry()
    img = Image.new("RGB", (980, 1400), (255, 255, 255))
    r1 = _reg(
        "p001-r001",
        (790, 0, 894, 272),
        polys=[
            [[790, 0], [889, 0], [889, 41], [790, 41]],
            [[810, 44], [874, 44], [874, 86], [810, 86]],
            [[799, 90], [885, 90], [885, 134], [799, 134]],
            [[839, 134], [885, 134], [885, 179], [839, 179]],
            [[826, 183], [892, 181], [894, 224], [828, 227]],
            [[836, 230], [888, 230], [888, 272], [836, 272]],
        ],
        source_text="ARRANGING DEATH TO HAPPEN",
    )
    r2 = _reg(
        "p001-r002",
        (732, 203, 829, 257),
        reading_order=1,
        polys=[
            [[732, 205], [829, 203], [829, 228], [732, 229]],
            [[744, 233], [816, 233], [816, 257], [744, 257]],
        ],
        source_text="I DON'T CARE.",
    )
    out, count = render_page_regions(
        img,
        [r1, r2],
        {"p001-r001": "sắp đặt để cái chết xảy ra thôi.", "p001-r002": "Tôi chẳng quan tâm."},
        freg,
        config=RenderConfig(min_font_size=10, overflow_policy="error"),
    )
    assert count == 2
    assert out.size == (980, 1400)


def test_c1_narrow_vertical_region_rotates_90_and_single_char_stays_upright():
    freg = FontRegistry()
    img = Image.new("RGB", (300, 300), (255, 255, 255))
    r_vert = _reg("p001-r001", (80, 50, 105, 145), direction="v", source_text="桃枝 司")
    r_single = _reg("p001-r002", (200, 50, 219, 100), reading_order=1, direction="v", source_text="I")
    out, count = render_page_regions(
        img,
        [r_vert, r_single],
        {"p001-r001": "Momoe Tsukasa", "p001-r002": "I"},
        freg,
        config=RenderConfig(min_font_size=10, overflow_policy="error"),
    )
    assert count == 2
    # Check ink spans vertically inside r_vert (25x95).
    arr = np.asarray(out.convert("L"))
    ys, _ = np.where(arr[50:145, 80:105] < 180)
    assert ys.size > 20 and (int(ys.max()) - int(ys.min())) > 40


def test_c1_degenerate_poly_image_edge_and_true_collision_raise():
    freg = FontRegistry()
    img = Image.new("RGB", (120, 120), (255, 255, 255))
    # True unsolvable collision: two identical small overlapping regions.
    ra = _reg("p001-r001", (20, 20, 70, 50), source_text="One")
    rb = _reg("p001-r002", (22, 22, 72, 52), reading_order=1, source_text="Two")
    with pytest.raises(LayoutOverflowError):
        render_page_regions(
            img, [ra, rb], {"p001-r001": "Một câu rất dài", "p001-r002": "Hai câu rất dài"},
            freg, config=RenderConfig(min_font_size=10, overflow_policy="error"),
        )
    # Tilted region near image border clips outside -> raises LayoutOverflowError.
    r_edge = _reg("p001-r003", (0, 0, 50, 20), angle=35.0, polys=[[[0, 0], [50, 0], [50, 20], [0, 20]]], source_text="Edge")
    with pytest.raises(LayoutOverflowError):
        render_page_regions(
            img, [r_edge], {"p001-r003": "Chữ sát mép ảnh dài"},
            freg, config=RenderConfig(min_font_size=10, overflow_policy="error"),
        )


def test_c1_vietnamese_stacked_diacritics_tilted_render():
    freg = FontRegistry()
    img = Image.new("RGB", (500, 300), (255, 255, 255))
    r = _reg("p001-r001", (100, 80, 380, 180), angle=-10.0, polys=[[[100, 120], [375, 72], [382, 118], [108, 166]]])
    out, cnt = render_page_regions(img, [r], {"p001-r001": "Ệ Ấ Ố Ồ Ắ — Tiếng Việt chuẩn!"}, freg, config=RenderConfig(min_font_size=10))
    assert cnt == 1
    assert out.size == (500, 300)


def test_c2_uniform_dark_no_stroke_textured_dark_keeps_stroke_and_thin_credits_fit():
    freg = FontRegistry()
    # Strictly uniform black credit banner (18-20px tall).
    dark_img = Image.new("RGB", (700, 100), (10, 10, 10))
    r_credit = _reg("p001-r001", (20, 20, 557, 40), source_text="CXC SCANS IS CURRENTLY LOOKING FOR PEOPLE")
    fg, stroke, sw = _pick_colors(r_credit, clean_image=dark_img)
    assert fg == (248, 248, 248) and stroke is None and sw == 0

    # Fits cleanly at default min_font_size=10 from configs/default.toml!
    out, cnt = render_page_regions(
        dark_img,
        [r_credit],
        {"p001-r001": "CXC Scans đang tìm người"},
        freg,
        config=RenderConfig(min_font_size=None, overflow_policy="error"),
    )
    assert cnt == 1 and out.size == (700, 100)

    # Textured dark panel (high std / p90-p10 > 25) MUST keep contrast stroke=2!
    arr = np.full((60, 200, 3), 25, dtype=np.uint8)
    arr[:, ::2, :] = 105
    tex_img = Image.fromarray(arr)
    r_tex = _reg("p001-r002", (0, 0, 200, 60))
    fg_t, stroke_t, sw_t = _pick_colors(r_tex, clean_image=tex_img)
    assert fg_t == (248, 248, 248) and stroke_t == (15, 15, 15) and sw_t == 2

    # Uniform light background -> dark ink, no stroke.
    light_img = Image.new("RGB", (200, 60), (250, 250, 250))
    fg_l, stroke_l, sw_l = _pick_colors(r_tex, clean_image=light_img)
    assert fg_l == (15, 15, 15) and stroke_l is None and sw_l == 0

    # Single source of truth config validation.
    assert load_default_render_min_font_size() == 10


def test_c2_invalid_config_min_font_size_fails_fast(tmp_path: Path):
    bad = tmp_path / "bad.toml"
    bad.write_text("[rendering]\nmin_font_size = 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="min_font_size"):
        load_default_render_min_font_size(bad)


def test_r2_a01_alpha_low_value_bounds_and_protected_region_collision():
    from kannimy.rendering.renderer import _check_alpha_collisions, _place_layer_on_canvas

    # alpha=8 outside image boundary MUST raise LayoutOverflowError when overflow_policy='error'.
    layer = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
    layer.putpixel((0, 10), (255, 0, 0, 8))
    layer.putpixel((10, 10), (0, 0, 0, 255))
    with pytest.raises(LayoutOverflowError, match="clip outside image"):
        _place_layer_on_canvas(50, 50, layer, 5.0, 25.0, region_id="p001-r001", overflow_policy="error")

    # alpha=8 inside exclusion mask MUST be flagged as neighbor_polygon collision.
    ink = np.asarray(layer.getchannel("A"), dtype=np.uint8) > 0
    excl = np.zeros((50, 50), dtype=bool)
    excl[20, 10] = True  # aligns with layer (0, 10) when pasted at (10, 10)
    assert _check_alpha_collisions(50, 50, 10, 10, ink, excl_mask=excl, rendered_ink_canvas=None) == "neighbor_polygon"

    # Active region colliding with skipped_page_number (protected) MUST raise instead of drawing over it.
    freg = FontRegistry()
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    r_act = _reg("p001-r001", (10, 10, 60, 40), source_text="Hello")
    r_prot = _reg("p001-r002", (12, 12, 58, 38), reading_order=1, source_text="99", inpaint_method="skipped_page_number")
    with pytest.raises(LayoutOverflowError):
        render_page_regions(img, [r_act, r_prot], {"p001-r001": "Câu dài đè số trang"}, freg, config=RenderConfig(min_font_size=10))


def test_r3_a01_protected_polygon_inside_active_polygon_not_subtracted():
    freg = FontRegistry()
    img = Image.new("RGB", (200, 140), (255, 255, 255))
    # Short text "Hi" easily fits inside (20, 20, 140, 100) by itself.
    r_active = _reg(
        "p001-r001", (20, 20, 140, 100),
        polys=[[[20, 20], [140, 20], [140, 100], [20, 100]]],
        source_text="Hi",
    )
    out_solo, cnt_solo = render_page_regions(
        img, [r_active], {"p001-r001": "Hi"}, freg,
        config=RenderConfig(min_font_size=10, overflow_policy="error"),
    )
    assert cnt_solo == 1

    # Case 1: Protected polygon covers ENTIRE active polygon -> MUST raise collision (NOT Text overflow).
    r_prot_full = _reg(
        "p001-r002", (20, 20, 140, 100), reading_order=1,
        polys=[[[20, 20], [140, 20], [140, 100], [20, 100]]],
        source_text="",
    ).model_copy(update={"ocr_empty": True, "translation_required": False})
    with pytest.raises(LayoutOverflowError, match="collision"):
        render_page_regions(
            img, [r_active, r_prot_full], {"p001-r001": "Hi"}, freg,
            config=RenderConfig(min_font_size=10, overflow_policy="error"),
        )

    # Case 2: Protected 25x25 polygon nested STRICTLY inside active polygon center (68..93, 48..73).
    # Either renderer dodges it cleanly with 0 inked pixels inside protected rect, or fails with collision.
    r_prot_inner = _reg(
        "p001-r003", (68, 48, 93, 73), reading_order=1,
        polys=[[[68, 48], [93, 48], [93, 73], [68, 73]]],
        source_text="",
    ).model_copy(update={"ocr_empty": True, "translation_required": False})
    # Without protection, "Hi" indeed writes pixels into (68..93, 48..73)!
    solo_patch = np.asarray(out_solo.crop((68, 48, 93, 73)))
    assert np.any(solo_patch < 250), "Sanity check: solo render must touch center protected box."
    try:
        out_dodged, cnt_d = render_page_regions(
            img, [r_active, r_prot_inner], {"p001-r001": "Hi"}, freg,
            config=RenderConfig(min_font_size=10, overflow_policy="error"),
        )
        assert cnt_d == 1
        prot_patch = np.asarray(out_dodged.crop((68, 48, 93, 73)))
        assert np.all(prot_patch == 255), "Zero inked pixels allowed inside nested protected polygon!"
    except LayoutOverflowError as exc:
        assert "collision" in str(exc).lower()
