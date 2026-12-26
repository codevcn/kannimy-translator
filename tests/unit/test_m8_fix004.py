"""Comprehensive regression & edge-case tests for TASK-KANNIMY-004 (C1–C7)."""

from __future__ import annotations

import asyncio
import json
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


def _reg(
    rid: str,
    bbox: tuple[int, int, int, int],
    *,
    page_id: str = "p001",
    page_index: int = 0,
    reading_order: int = 0,
    polys: list[list[list[int]]] | None = None,
    angle: float = 0.0,
    direction: str = "h",
    source_text: str = "Hello",
    font_size_hint: int | None = None,
    inpaint_method: str = "opencv_flat",
) -> RegionRecord:
    x1, y1, x2, y2 = bbox
    default_polys = polys if polys is not None else [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]
    return RegionRecord(
        region_id=rid,
        page_id=page_id,
        page_index=page_index,
        reading_order=reading_order,
        bbox_xyxy=bbox,
        polygons=default_polys,
        angle=angle,
        direction=direction,  # type: ignore[arg-type]
        source_text=source_text,
        font_size_hint=font_size_hint,
        inpaint_method=inpaint_method,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# C1: Geometry-aware renderer (OBB, safe_rect, vertical 90°, alpha collision)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# C2: Contrast selection & single-source min_font_size config
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# C3: Page-number guard (clamped pad + single vertical ASCII digit)
# ---------------------------------------------------------------------------


def test_c3_page_number_guard_clamped_pad_and_single_digit_vertical():
    # White page with dark panel ending at y=2016 and page number at y=2033..2075 (17px below panel).
    arr = np.full((2160, 1518, 3), 255, dtype=np.uint8)
    arr[150:2016, 100:1418] = 200
    arr[2010:2016, 100:1418] = 10  # thick black panel bottom border
    arr[2033:2075, 1345:1390] = 30  # page number '22'
    assert is_margin_page_number("22", (1338, 2033, 1396, 2075), direction="h", rgb_image=arr) is True

    # Single ASCII digit '8' labeled direction='v' outside envelope in separate clean margin spot passes.
    assert is_margin_page_number("8", (200, 2039, 226, 2071), direction="v", rgb_image=arr) is True

    # Multi-digit labeled direction='v' MUST still be rejected.
    assert is_margin_page_number("12", (1366, 2039, 1392, 2071), direction="v", rgb_image=arr) is False

    # Number inside panel MUST NEVER be suppressed.
    assert is_margin_page_number("42", (500, 1960, 560, 2000), direction="h", rgb_image=arr) is False

    # Real fixture read-only check when dataset exists locally.
    real_dir = Path(r"D:\D-Personal\projects-ver-later\comic-translator\for-testing\dakaretai-hito-jd-dakedo-arasa-joshi-ni-kawarete-imasu\chapters\chapter_01")
    if real_dir.is_dir():
        for fn, txt, bb, dr, expected in [
            ("022.png", "22", (1338, 2033, 1396, 2075), "h", True),
            ("026.png", "26", (1338, 2033, 1397, 2075), "h", True),
            ("008.png", "8", (1366, 2039, 1392, 2071), "v", False),  # full-bleed artwork pushes env_y2=2158
            ("019.png", "19", (123, 2033, 179, 2075), "h", False),  # full-bleed artwork pushes env_y2=2158
            ("014.png", "12", (94, 1982, 124, 2009), "h", False),   # touches artwork
        ]:
            with Image.open(real_dir / fn) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            assert is_margin_page_number(txt, bb, direction=dr, rgb_image=rgb) is expected, fn


# ---------------------------------------------------------------------------
# C4: Handoff submit --replace (conservative guards + revision history)
# ---------------------------------------------------------------------------


def _make_handoff_fixture(tmp_path: Path, n_regions: int = 60):
    series_dir = tmp_path / "series"
    series_dir.mkdir(parents=True, exist_ok=True)
    regs = [
        _reg(f"p001-r{i + 1:03d}", (10, 10 + i * 2, 100, 30 + i * 2), reading_order=i, source_text=f"Line {i + 1}")
        for i in range(n_regions)
    ]
    art = stamp_artifact_sha256(
        RegionsArtifact(
            job_id="job-c4",
            upstream_commit="35bb0de1effe55e795188c072655808dad1b14c7",
            series_slug="demo",
            chapter_id="chapter_01",
            source_language="ENG",
            reading_direction="rtl",
            provider="mock",
            detector="default",
            ocr="48px",
            inpainter="lama_large",
            pages=[PageVisionResult(page_id="p001", page_index=0, source_filename="001.png", source_sha256="a" * 64, width=200, height=400, region_count=n_regions)],
            regions=regs,
        )
    )
    adapter = AntigravityHandoffAdapter()
    reqs = adapter.prepare_handoff(art, series_dir=series_dir, chapter_id="chapter_01", series_reference={"title": "Demo", "tags": []}, output_ns="ns")
    return series_dir, art, adapter, reqs


def _resp_payload(req, mapping_override: dict[str, str] | None = None, *, pronoun_updates=None, continues_map=None):
    mapping_override = mapping_override or {}
    continues_map = continues_map or {}
    return json.dumps({
        "schema_version": "kannimy-translation-response/1.0",
        "request_id": req.request_id,
        "artifact_sha256": req.artifact_sha256,
        "translations": [
            {
                "region_id": r.region_id,
                "translation": mapping_override.get(r.region_id, f"Dịch {r.region_id}"),
                **({"continues_from": continues_map[r.region_id]} if r.region_id in continues_map else {}),
            }
            for r in req.regions
        ],
        "pronoun_updates": pronoun_updates or [],
    }, ensure_ascii=False)


def test_c4_replace_chunk_after_all_submitted_and_negative_guards(tmp_path: Path):
    series_dir, art, adapter, reqs = _make_handoff_fixture(tmp_path, n_regions=70)
    assert len(reqs) >= 2
    for r in reqs:
        adapter.submit_response(series_dir, "chapter_01", _resp_payload(r), output_ns="ns")

    last_req = reqs[-1]
    target_rid = last_req.regions[0].region_id

    # Without --replace must still fail closed.
    with pytest.raises(ValueError, match="already been submitted"):
        adapter.submit_response(series_dir, "chapter_01", _resp_payload(last_req), request_id=last_req.request_id, output_ns="ns")

    # Wrong request_id rejected.
    with pytest.raises(ValueError, match="Unknown chunk"):
        adapter.submit_response(series_dir, "chapter_01", _resp_payload(last_req), request_id="nope", output_ns="ns", replace=True)

    # Pronoun transition mutation rejected without losing old response.
    bad_pronoun = [{
        "speaker": "A", "listener": "B", "pronoun_pair": "tao/mày",
        "reason": "test", "at_region_id": target_rid, "confidence": 0.9, "evidence": "ev", "symmetric": True,
    }]
    with pytest.raises(ValueError, match="pronoun_state"):
        adapter.submit_response(
            series_dir, "chapter_01", _resp_payload(last_req, pronoun_updates=bad_pronoun),
            request_id=last_req.request_id, output_ns="ns", replace=True,
        )

    # Semantic continuation mutation rejected.
    with pytest.raises(ValueError, match="semantic_continuations"):
        adapter.submit_response(
            series_dir, "chapter_01",
            _resp_payload(last_req, continues_map={last_req.regions[1].region_id: target_rid}),
            request_id=last_req.request_id, output_ns="ns", replace=True,
        )

    # Missing region rejected by unchanged StrictTranslationValidator.
    bad_missing = json.loads(_resp_payload(last_req))
    bad_missing["translations"].pop()
    with pytest.raises(Exception):
        adapter.submit_response(
            series_dir, "chapter_01", json.dumps(bad_missing),
            request_id=last_req.request_id, output_ns="ns", replace=True,
        )

    # Valid replace succeeds, writes revision backup, leaves other chunks untouched.
    adapter.submit_response(
        series_dir, "chapter_01", _resp_payload(last_req, {target_rid: "Bản sửa ngắn"}),
        request_id=last_req.request_id, output_ns="ns", replace=True,
    )
    merged = adapter.load_merged_translations(series_dir, "chapter_01", art, output_ns="ns")
    assert merged[target_rid] == "Bản sửa ngắn"
    assert merged[reqs[0].regions[0].region_id] == f"Dịch {reqs[0].regions[0].region_id}"
    st = json.loads((series_dir / "output" / "chapter_01" / "ns" / "handoff" / "state.json").read_text(encoding="utf-8"))
    target_state = next(c for c in st["chunks"] if c["request_id"] == last_req.request_id)
    prev_rel = target_state["last_revision_backup"]
    new_rel = target_state["response_file"]
    assert prev_rel != new_rel
    rev_file = series_dir / "output" / "chapter_01" / "ns" / "handoff" / prev_rel
    assert rev_file.is_file()
    assert f"Dịch {target_rid}" in rev_file.read_text(encoding="utf-8")
    assert (series_dir / "output" / "chapter_01" / "ns" / "handoff" / new_rel).is_file()


def test_c4_replace_updates_pending_next_chunk_tail(tmp_path: Path):
    series_dir, _, adapter, reqs = _make_handoff_fixture(tmp_path, n_regions=70)
    r1 = reqs[0]
    r2 = reqs[1]
    adapter.submit_response(series_dir, "chapter_01", _resp_payload(r1), output_ns="ns")
    tail_rid = r1.regions[-1].region_id
    adapter.submit_response(
        series_dir, "chapter_01", _resp_payload(r1, {tail_rid: "Câu đuôi mới"}),
        request_id=r1.request_id, output_ns="ns", replace=True,
    )
    st = json.loads((series_dir / "output" / "chapter_01" / "ns" / "handoff" / "state.json").read_text(encoding="utf-8"))
    orig_r2_path = series_dir / "output" / "chapter_01" / "ns" / "handoff" / f"{r2.request_id}_request.json"
    orig_r2 = json.loads(orig_r2_path.read_text(encoding="utf-8"))
    assert not any(item["known_translation"] == "Câu đuôi mới" for item in orig_r2["previous_chunk_tail"])
    r2_entry = next(c for c in st["chunks"] if c["request_id"] == r2.request_id)
    r2_path = series_dir / "output" / "chapter_01" / "ns" / "handoff" / r2_entry["request_file"]
    r2_updated = json.loads(r2_path.read_text(encoding="utf-8"))
    assert any(item["known_translation"] == "Câu đuôi mới" for item in r2_updated["previous_chunk_tail"])
    r2_prompt_path = series_dir / "output" / "chapter_01" / "ns" / "handoff" / r2_entry["prompt_file"]
    assert r2_prompt_path.is_file() and "Câu đuôi mới" in r2_prompt_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# C6: Multilingual OCR recovery (ENG/JPN/CHS/CHT + cap + protection + KOR intact)
# ---------------------------------------------------------------------------


def test_c6_multilingual_script_validators_and_recovery_budget():
    assert is_valid_ocr_text_for_language("Hello 123", "ENG") is True
    assert is_valid_ocr_text_for_language("!!! ...", "ENG") is False
    assert is_valid_ocr_text_for_language("こんにちは", "JPN") is True
    assert is_valid_ocr_text_for_language("你好", "CHS") is True
    assert is_valid_ocr_text_for_language("안녕", "KOR") is True
    assert is_valid_ocr_text_for_language("Hello", "KOR") is False

    img = np.full((300, 300, 3), 255, dtype=np.uint8)
    calls = []

    async def fake_ocr(crop, box):
        calls.append(box)
        return ("Recovered text", 0.85)

    # 7 empty regions + 1 tiny speck + 1 outer margin page number -> max 5 retries executed, speck/pnum skipped.
    regs = [
        SimpleNamespace(xyxy=(20, 20 + i * 25, 120, 40 + i * 25), text="", prob=None, needs_review=True)
        for i in range(7)
    ]
    regs.append(SimpleNamespace(xyxy=(10, 250, 20, 258), text="", prob=None))  # tiny 10x8 speck
    regs.append(SimpleNamespace(xyxy=(20, 280, 50, 288), text="12", prob=0.1))  # margin page number
    asyncio.run(recover_empty_ocr_regions(img, regs, source_language="ENG", ocr_crop_fn=fake_ocr, max_retries=5, allow_low_conf_retry=True))
    assert len(calls) == 5
    # Verify non-KOR retry actually expands rel_box by 4px per side (bbox 100x20 -> 108x28).
    assert (calls[0][2] - calls[0][0]) == 108 and (calls[0][3] - calls[0][1]) == 28
    assert regs[0].text == "Recovered text"
    assert regs[5].text == "" and regs[6].text == ""  # beyond budget
    assert regs[8].text == "12"  # page number untouched

    # Existing valid low-conf ENG text MUST NOT be overwritten merely because retry is longer.
    reg_lc = SimpleNamespace(xyxy=(20, 20, 120, 45), text="Hi", prob=0.15, needs_review=False)

    async def fake_longer(crop, box):
        return ("Hello much longer", 0.16)

    asyncio.run(recover_empty_ocr_regions(img, [reg_lc], source_language="ENG", ocr_crop_fn=fake_longer, allow_low_conf_retry=True))
    assert reg_lc.text == "Hi" and reg_lc.needs_review is True


# ---------------------------------------------------------------------------
# C5 & C7: Reporting provenance & Modal client-side auto-batching
# ---------------------------------------------------------------------------


def _write_dummy_png(path: Path, w: int = 80, h: int = 80, color=(240, 240, 240)) -> str:
    Image.new("RGB", (w, h), color).save(path, format="PNG")
    return compute_sha256(path)


def test_c7_plan_batches_page_and_byte_caps_and_oversized_single(tmp_path: Path):
    imgs = []
    for i in range(5):
        p = tmp_path / f"{i + 1:03d}.png"
        p.write_bytes(b"x" * 1000)
        imgs.append(p)
    assert [len(b) for b in plan_modal_batches(imgs, max_batch_pages=2, max_batch_bytes=10000)] == [2, 2, 1]
    assert [len(b) for b in plan_modal_batches(imgs, max_batch_pages=24, max_batch_bytes=2500)] == [2, 2, 1]
    with pytest.raises(GpuJobFailedError, match="exceeds modal max_batch_bytes"):
        plan_modal_batches(imgs, max_batch_pages=24, max_batch_bytes=500)


def test_c7_modal_autobatch_merges_47_pages_atomically_and_preserves_c5_timing(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test-1234567890")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test-1234567890")
    series_dir = tmp_path / "series"
    ch_dir = series_dir / "chapters" / "chapter_01"
    ch_dir.mkdir(parents=True)
    imgs = []
    hashes = {}
    for i in range(47):
        p = ch_dir / f"{i + 1:03d}.png"
        hashes[p.name] = _write_dummy_png(p, w=60, h=80)
        imgs.append(p)

    cfg = tmp_path / "modal.toml"
    cfg.write_text(
        '[provider]\nname="modal"\napp_name="kannimy-vision"\nvolume_name="kannimy-models"\ngpu="L4"\n'
        '[lifecycle]\ntimeout_s=60\n[precision]\nlama="bf16"\ndetector="fp16"\nocr="fp16"\nfallback="fp32"\n'
        '[modal]\nmax_batch_pages=24\nmax_batch_bytes=41943040\n',
        encoding="utf-8",
    )

    calls = []

    def fake_runner(cmd, **kwargs):
        manifest_path = Path(cmd[cmd.index("--manifest") + 1])
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        calls.append(len(manifest["pages"]))
        (out_dir / "clean").mkdir(parents=True, exist_ok=True)
        pages = []
        regions = []
        for idx, item in enumerate(manifest["pages"]):
            pid = f"p{idx + 1:03d}"
            c_sha = _write_dummy_png(out_dir / "clean" / f"{pid}.png", w=60, h=80, color=(255, 255, 255))
            pages.append(PageVisionResult(
                page_id=pid, page_index=idx, source_filename=item["filename"], source_sha256=item["sha256"],
                width=60, height=80, clean_filename=f"{pid}.png", clean_sha256=c_sha,
                region_count=1, flat_bg_regions=1, timing_ms={"total_ms": 1000.0},
            ))
            regions.append(_reg(f"{pid}-r001", (5, 5, 50, 25), page_id=pid, page_index=idx, reading_order=idx, source_text=f"T-{item['filename']}"))
        art = stamp_artifact_sha256(RegionsArtifact(
            job_id=manifest["job_id"],
            upstream_commit="35bb0de1effe55e795188c072655808dad1b14c7",
            effective_config={"detector": "default", "ocr": "48px", "inpainter": "lama_large", "detection_size": 2048, "inpainting_size": 2048, "request_fingerprint": manifest["request_fingerprint"]},
            series_slug="dakaretai", chapter_id="chapter_01", source_language="ENG", reading_direction="rtl",
            provider="modal", detector="default", ocr="48px", inpainter="lama_large",
            precision={"detector_runtime_dtype": "fp32", "ocr_runtime_dtype": "fp32", "lama_runtime_dtype": "bf16", "gpu_name": "NVIDIA L4"},
            pages=pages, regions=regions,
        ))
        (out_dir / "regions.json").write_text(json.dumps(art.model_dump()), encoding="utf-8")
        (out_dir / "modal_pip_freeze.txt").write_text("torch==2.5.0\n", encoding="utf-8")
        (out_dir / "modal_provider_meta.json").write_text(json.dumps({"provider_gpu_time_s": 12.5}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    req = VisionJobRequest(
        job_id="parent-47", logical_job_key="dakaretai/chapter_01/modal",
        series_dir=series_dir, series_slug="dakaretai", chapter_id="chapter_01",
        source_language="ENG", reading_direction="rtl", image_paths=imgs, source_hashes=hashes,
        output_dir=series_dir / "output" / "chapter_01" / "modal", output_namespace="modal",
    )
    reg = GpuProviderRegistry()
    reg.register("modal", lambda: ModalGpuProvider(config_path=cfg, runner=fake_runner))
    res = reg.dispatch_with_policy(req, primary="modal", allow_auto_fallback=False)
    assert calls == [24, 23]
    assert len(res.artifact.pages) == 47
    assert [p.page_id for p in res.artifact.pages] == [f"p{i + 1:03d}" for i in range(47)]
    assert [r.region_id for r in res.artifact.regions] == [f"p{i + 1:03d}-r001" for i in range(47)]
    assert [r.reading_order for r in res.artifact.regions] == list(range(47))
    assert res.gpu_time_s == 25.0  # 12.5 + 12.5 across 2 sub-jobs
    assert res.estimated_cost_usd is None  # no billing rate configured -> never fabricated (C5)
    assert res.metadata["batch_count"] == 2
    assert (series_dir / "output" / "chapter_01" / "modal" / "modal_pip_freeze.txt").is_file()


def test_c7_modal_autobatch_timeout_on_batch2_leaves_no_partial_artifact(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test-1234567890")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test-1234567890")
    series_dir = tmp_path / "series"
    ch_dir = series_dir / "chapters" / "chapter_01"
    ch_dir.mkdir(parents=True)
    imgs = []
    hashes = {}
    for i in range(3):
        p = ch_dir / f"{i + 1:03d}.png"
        hashes[p.name] = _write_dummy_png(p, w=60, h=80)
        imgs.append(p)
    cfg = tmp_path / "modal.toml"
    cfg.write_text(
        '[provider]\nname="modal"\napp_name="kannimy-vision"\nvolume_name="kannimy-models"\ngpu="L4"\n'
        '[lifecycle]\ntimeout_s=60\n[precision]\nlama="bf16"\ndetector="fp16"\nocr="fp16"\nfallback="fp32"\n'
        '[modal]\nmax_batch_pages=2\nmax_batch_bytes=41943040\n',
        encoding="utf-8",
    )
    count = 0

    def timeout_on_second(cmd, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=60)
        manifest_path = Path(cmd[cmd.index("--manifest") + 1])
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        (out_dir / "clean").mkdir(parents=True, exist_ok=True)
        pages = []
        for idx, item in enumerate(manifest["pages"]):
            pid = f"p{idx + 1:03d}"
            c_sha = _write_dummy_png(out_dir / "clean" / f"{pid}.png", w=60, h=80)
            pages.append(PageVisionResult(page_id=pid, page_index=idx, source_filename=item["filename"], source_sha256=item["sha256"], width=60, height=80, clean_filename=f"{pid}.png", clean_sha256=c_sha, region_count=0))
        art = stamp_artifact_sha256(RegionsArtifact(
            job_id=manifest["job_id"], upstream_commit="35bb0de1effe55e795188c072655808dad1b14c7",
            effective_config={"detector": "default", "ocr": "48px", "inpainter": "lama_large", "detection_size": 2048, "inpainting_size": 2048, "request_fingerprint": manifest["request_fingerprint"]},
            series_slug="demo", chapter_id="chapter_01", source_language="ENG", reading_direction="rtl",
            provider="modal", detector="default", ocr="48px", inpainter="lama_large",
            precision={"detector_runtime_dtype": "fp32", "ocr_runtime_dtype": "fp32", "lama_runtime_dtype": "bf16", "gpu_name": "NVIDIA L4"},
            pages=pages, regions=[],
        ))
        (out_dir / "regions.json").write_text(json.dumps(art.model_dump()), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    req = VisionJobRequest(
        job_id="parent-timeout", logical_job_key="demo/chapter_01/modal",
        series_dir=series_dir, series_slug="demo", chapter_id="chapter_01",
        source_language="ENG", reading_direction="rtl", image_paths=imgs, source_hashes=hashes,
        output_dir=series_dir / "output" / "chapter_01" / "modal", output_namespace="modal",
    )
    reg = GpuProviderRegistry()
    reg.register("modal", lambda: ModalGpuProvider(config_path=cfg, runner=timeout_on_second))
    with pytest.raises(GpuUncertainStateError):
        reg.dispatch_with_policy(req, primary="modal", allow_auto_fallback=False)

    assert count == 2  # NEVER auto-retried after UNCERTAIN
    assert not (series_dir / "output" / "chapter_01" / "modal" / "regions.json").exists()
    # Parent ledger entry MUST block duplicate retry while UNCERTAIN!
    req_dup = VisionJobRequest(**{**req.__dict__, "job_id": "parent-dup"})
    with pytest.raises(GpuDuplicateJobError):
        reg.dispatch_with_policy(req_dup, primary="modal", allow_auto_fallback=False)


def test_c5_cpu_resume_preserves_vision_meta_without_double_counting(tmp_path: Path):
    from kannimy.pipeline import run_prepare_stage, run_resume_stage, run_submit_stage, run_vision_stage
    from kannimy.providers.gpu.base import VisionJobResult
    from kannimy.providers.gpu.mock_provider import MockGpuProvider

    sdir = tmp_path / "c5_series"
    ch_dir = sdir / "chapters" / "chapter_01"
    ch_dir.mkdir(parents=True)
    p = ch_dir / "001.png"
    sha = _write_dummy_png(p, w=200, h=200)
    (sdir / "series.json").write_text(json.dumps({
        "schema_version": "kannimy-series/1.0", "title": "C5", "slug": "c5-series",
        "source_language": "en", "target_language": "vi", "reading_direction": "rtl",
    }), encoding="utf-8")
    (sdir / "lore.txt").write_text("C5 lore", encoding="utf-8")
    (ch_dir / "chapter.json").write_text(json.dumps({
        "schema_version": "kannimy-chapter/1.0", "chapter_number": "1", "language": "en",
        "page_count": 1,
        "assets": [{"index": 0, "filename": "001.png", "width": 200, "height": 200, "size_bytes": p.stat().st_size, "sha256": sha}],
    }), encoding="utf-8")

    class TimedMockProvider(MockGpuProvider):
        def run_vision_job(self, req):
            res = super().run_vision_job(req)
            return VisionJobResult(
                job_id=res.job_id, provider=res.provider, mode=res.mode,
                artifact=res.artifact, regions_path=res.regions_path, clean_dir=res.clean_dir,
                gpu_time_s=0.0, estimated_cost_usd=None,
                metadata={"provider_gpu_time_s": 14.25, "provider_wall_time_s": 21.5, "batch_count": 2},
            )

    run_vision_stage(sdir, "chapter_01", provider="mock", output_ns="c5", gpu_provider_instance=TimedMockProvider())
    reqs = run_prepare_stage(sdir, "chapter_01", output_ns="c5")
    run_submit_stage(sdir, "chapter_01", _resp_payload(reqs[0]), output_ns="c5")

    rep1 = run_resume_stage(sdir, "chapter_01", output_ns="c5")
    rep2 = run_resume_stage(sdir, "chapter_01", output_ns="c5")
    assert rep1.gpu_time_s == 14.25
    assert rep2.gpu_time_s == 14.25  # never doubled across repeated CPU resumes
    assert rep1.estimated_cost_usd is None
    assert rep1.metadata["provider_wall_time_s"] == 21.5
    assert rep1.metadata["batch_count"] == 2
    assert isinstance(rep1.metadata["gpu_page_time_s"], float)
    assert rep1.metadata["min_font_size"] == 10


# ---------------------------------------------------------------------------
# Round 2 regression tests (FIX004-R1-A01..A08)
# ---------------------------------------------------------------------------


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


def test_r2_a02_page_number_guard_fail_closed_when_zones_empty():
    # Exact ChatGPT R1 probe: 600x1000 sparse bottom region -> zones=[] MUST return False!
    arr = np.full((1000, 600, 3), 255, dtype=np.uint8)
    arr[915:940, 275:305] = 20  # '12'
    arr[960:970, 50:120] = 20   # sparse mark near bottom margin
    assert is_margin_page_number("12", (275, 915, 305, 940), direction="h", rgb_image=arr) is False
    # Out-of-bounds bbox also fails closed.
    assert is_margin_page_number("12", (-5, 915, 30, 940), direction="h", rgb_image=arr) is False


def test_r2_a03_replace_all_or_nothing_state_write_and_pending_prompt_failures(tmp_path: Path, monkeypatch):
    import kannimy.local_agent.adapters.antigravity_handoff as ah

    series_dir, art, adapter, reqs = _make_handoff_fixture(tmp_path, n_regions=70)
    r1, r2 = reqs[0], reqs[1]
    adapter.submit_response(series_dir, "chapter_01", _resp_payload(r1), output_ns="ns")
    adapter.submit_response(series_dir, "chapter_01", _resp_payload(r2), output_ns="ns")
    target_rid = r2.regions[0].region_id

    # Inject OSError strictly on final state.json write -> committed response MUST stay unchanged!
    real_write_json = ah.atomic_write_json

    def fail_on_state(sdir, dest, payload):
        if Path(dest).name == "state.json":
            raise OSError("injected disk error on state.json")
        return real_write_json(sdir, dest, payload)

    monkeypatch.setattr(ah, "atomic_write_json", fail_on_state)
    with pytest.raises(OSError, match="state.json"):
        adapter.submit_response(
            series_dir, "chapter_01", _resp_payload(r2, {target_rid: "BẢN MỚI LỖI"}),
            request_id=r2.request_id, output_ns="ns", replace=True,
        )
    monkeypatch.setattr(ah, "atomic_write_json", real_write_json)
    merged = adapter.load_merged_translations(series_dir, "chapter_01", art, output_ns="ns")
    assert merged[target_rid] == f"Dịch {target_rid}"

    # Verify two consecutive replacements keep BOTH previous immutable revision files.
    adapter.submit_response(
        series_dir, "chapter_01", _resp_payload(r2, {target_rid: "Bản sửa 1"}),
        request_id=r2.request_id, output_ns="ns", replace=True,
    )
    adapter.submit_response(
        series_dir, "chapter_01", _resp_payload(r2, {target_rid: "Bản sửa 2"}),
        request_id=r2.request_id, output_ns="ns", replace=True,
    )
    st = json.loads((series_dir / "output" / "chapter_01" / "ns" / "handoff" / "state.json").read_text(encoding="utf-8"))
    hist = st["chunks"][1]["revision_history"]
    assert len(hist) == 2
    assert hist[0]["previous_response_file"] != hist[1]["previous_response_file"]
    for h in hist:
        assert (series_dir / "output" / "chapter_01" / "ns" / "handoff" / h["previous_response_file"]).is_file()
        assert (series_dir / "output" / "chapter_01" / "ns" / "handoff" / h["new_response_file"]).is_file()

    # Failure during pending next prompt write preserves prior pending pointer & state.
    s2, art2, ad2, rq2 = _make_handoff_fixture(tmp_path / "p2", n_regions=70)
    ad2.submit_response(s2, "chapter_01", _resp_payload(rq2[0]), output_ns="ns")
    old_state_bytes = (s2 / "output" / "chapter_01" / "ns" / "handoff" / "state.json").read_bytes()
    real_write_text = ah.atomic_write_text

    def fail_prompt(sdir, dest, text):
        if "prompt" in Path(dest).name:
            raise OSError("injected prompt failure")
        return real_write_text(sdir, dest, text)

    monkeypatch.setattr(ah, "atomic_write_text", fail_prompt)
    with pytest.raises(OSError, match="prompt failure"):
        ad2.submit_response(
            s2, "chapter_01", _resp_payload(rq2[0], {rq2[0].regions[-1].region_id: "Đuôi lỗi"}),
            request_id=rq2[0].request_id, output_ns="ns", replace=True,
        )
    monkeypatch.setattr(ah, "atomic_write_text", real_write_text)
    assert (s2 / "output" / "chapter_01" / "ns" / "handoff" / "state.json").read_bytes() == old_state_bytes


def test_r2_a04_billing_rate_validation_fail_closed(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test-1234567890")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test-1234567890")
    base = '[provider]\nname="modal"\napp_name="kannimy-vision"\nvolume_name="kannimy-models"\ngpu="L4"\n[lifecycle]\ntimeout_s=60\n[precision]\nlama="bf16"\ndetector="fp16"\nocr="fp16"\nfallback="fp32"\n'

    # Negative, NaN, Inf, bool MUST fail closed!
    for bad_val in ("-0.01", "nan", "inf", "true"):
        cfg = tmp_path / f"bad_{bad_val}.toml"
        cfg.write_text(base + f"[billing]\ngpu_rate_usd_per_s = {bad_val}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="gpu_rate_usd_per_s"):
            ModalGpuProvider(config_path=cfg)

    # Zero & positive rates succeed and record rate value + provenance.
    for val, expected in (("0.0", 0.0), ("0.0002", 0.008)):
        cfg = tmp_path / f"ok_{val}.toml"
        cfg.write_text(base + f'[billing]\ngpu_rate_usd_per_s = {val}\nrate_provenance = "test-rate"\n', encoding="utf-8")
        sdir = tmp_path / f"s_{val}"
        ch = sdir / "chapters" / "chapter_01"
        ch.mkdir(parents=True)
        p = ch / "001.png"
        sha = _write_dummy_png(p, w=60, h=80)

        def ok_runner(cmd, **kw):
            manifest = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text(encoding="utf-8"))
            out_dir = Path(cmd[cmd.index("--output-dir") + 1])
            (out_dir / "clean").mkdir(parents=True, exist_ok=True)
            c_sha = _write_dummy_png(out_dir / "clean" / "p001.png", w=60, h=80)
            art = stamp_artifact_sha256(RegionsArtifact(
                job_id=manifest["job_id"], upstream_commit="35bb0de1effe55e795188c072655808dad1b14c7",
                effective_config={"detector": "default", "ocr": "48px", "inpainter": "lama_large", "detection_size": 2048, "inpainting_size": 2048, "request_fingerprint": manifest["request_fingerprint"]},
                series_slug="demo", chapter_id="chapter_01", source_language="ENG", reading_direction="rtl",
                provider="modal", detector="default", ocr="48px", inpainter="lama_large",
                precision={"detector_runtime_dtype": "fp32", "ocr_runtime_dtype": "fp32", "lama_runtime_dtype": "bf16", "gpu_name": "NVIDIA L4"},
                pages=[PageVisionResult(page_id="p001", page_index=0, source_filename="001.png", source_sha256=sha, width=60, height=80, clean_filename="p001.png", clean_sha256=c_sha, region_count=0)],
                regions=[],
            ))
            (out_dir / "regions.json").write_text(json.dumps(art.model_dump()), encoding="utf-8")
            (out_dir / "modal_provider_meta.json").write_text(json.dumps({"provider_gpu_time_s": 40.0}), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        req = VisionJobRequest(
            job_id=f"j-{val}", series_dir=sdir, series_slug="demo", chapter_id="chapter_01",
            source_language="ENG", reading_direction="rtl", image_paths=[p], source_hashes={p.name: sha},
            output_dir=sdir / "output" / "chapter_01" / "modal", output_namespace="modal",
        )
        res = ModalGpuProvider(config_path=cfg, runner=ok_runner).run_vision_job(req)
        assert res.estimated_cost_usd == expected
        assert res.metadata["cost_rate_usd_per_s"] == float(val)
        assert res.metadata["cost_rate_provenance"] == "test-rate"


def test_r2_a05_low_conf_needs_review_propagates_through_pipeline_worker(tmp_path: Path):
    from kannimy.vision.pipeline_worker import WorkerJobSpec, execute_shared_vision_pipeline
    from kannimy.vision.precision import GpuCapability

    img_p = tmp_path / "001.png"
    sha = _write_dummy_png(img_p, w=200, h=120)

    # Deliberately omit any `needs_review` attribute on FakeReg (mirrors upstream TextBlock).
    class UpstreamLikeTextBlock:
        def __init__(self):
            self.xyxy = (20, 20, 140, 50)
            self.lines = [np.array([[20, 20], [140, 20], [140, 50], [20, 50]], dtype=np.int32)]
            self.text = "Hmm"
            self.prob = 0.12
            self.vertical = False
            self.angle = 0.0
            self.font_size = 14

        def get_font_colors(self):
            return (0, 0, 0), (255, 255, 255)

    async def det_fn(img, cfg, dev):
        return [], np.zeros((120, 200), dtype=np.uint8), np.zeros((120, 200), dtype=np.uint8)

    async def ocr_fn(img, tls, cfg, dev):
        return [UpstreamLikeTextBlock()]

    async def lama_fn(img, m, cfg, dev):
        return img.copy()

    job = WorkerJobSpec(
        job_id="a05-test", series_slug="s", chapter_id="chapter_01", source_language="ENG",
        reading_direction="rtl", provider_name="mock", image_paths=[img_p], source_hashes={img_p.name: sha},
        output_dir=tmp_path / "out", model_dir=tmp_path / "models",
    )
    # Call det_fn returning one dummy textline so ocr_fn executes.
    async def det_with_tl(img, cfg, dev):
        return [SimpleNamespace(pts=np.array([[20, 20], [140, 20], [140, 50], [20, 50]], dtype=np.int32))], None, np.zeros((120, 200), dtype=np.uint8)

    art = asyncio.run(execute_shared_vision_pipeline(
        job,
        torch_module=SimpleNamespace(),
        capability_override=GpuCapability("CPU", False, None, False, 0.0, "cpu"),
        skip_checkpoint_verify=True,
        detect_fn=det_with_tl,
        ocr_fn=ocr_fn,
        lama_fn=lama_fn,
    ))
    assert len(art.regions) == 1
    assert art.regions[0].ocr_empty is False
    assert art.regions[0].needs_review is True


def test_r2_a06_a07_a08_publish_rollback_masks_and_no_fallback_after_batch1(tmp_path: Path, monkeypatch):
    import kannimy.providers.gpu.modal_provider as mp

    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test-1234567890")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test-1234567890")
    cfg = tmp_path / "modal.toml"
    cfg.write_text(
        '[provider]\nname="modal"\napp_name="kannimy-vision"\nvolume_name="kannimy-models"\ngpu="L4"\n'
        '[lifecycle]\ntimeout_s=60\n[precision]\nlama="bf16"\ndetector="fp16"\nocr="fp16"\nfallback="fp32"\n'
        '[modal]\nmax_batch_pages=1\nmax_batch_bytes=41943040\n',
        encoding="utf-8",
    )

    def _setup(name: str, n: int):
        sdir = tmp_path / name
        ch = sdir / "chapters" / "chapter_01"
        ch.mkdir(parents=True)
        imgs = []
        hashes = {}
        for i in range(n):
            p = ch / f"{i + 1:03d}.png"
            hashes[p.name] = _write_dummy_png(p, w=60, h=80)
            imgs.append(p)
        req = VisionJobRequest(
            job_id=f"j-{name}", logical_job_key=f"{name}/chapter_01/modal",
            series_dir=sdir, series_slug=name, chapter_id="chapter_01", source_language="ENG",
            reading_direction="rtl", image_paths=imgs, source_hashes=hashes,
            output_dir=sdir / "output" / "chapter_01" / "modal", output_namespace="modal",
        )
        return sdir, req

    def _emit_batch(cmd, *, emit_mask=True, bad_mask=False, freeze_text="a==1\n"):
        manifest = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text(encoding="utf-8"))
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        (out_dir / "clean").mkdir(parents=True, exist_ok=True)
        (out_dir / "masks").mkdir(parents=True, exist_ok=True)
        pages = []
        for idx, item in enumerate(manifest["pages"]):
            pid = f"p{idx + 1:03d}"
            c_sha = _write_dummy_png(out_dir / "clean" / f"{pid}.png", w=60, h=80)
            m_sha = _write_dummy_png(out_dir / "masks" / f"{pid}_mask.png", w=60, h=80, color=(0, 0, 0)) if emit_mask else "0" * 64
            pages.append(PageVisionResult(
                page_id=pid, page_index=idx, source_filename=item["filename"], source_sha256=item["sha256"],
                width=60, height=80, clean_filename=f"{pid}.png", clean_sha256=c_sha,
                mask_filename=f"{pid}_mask.png", mask_sha256=("f" * 64 if bad_mask else m_sha), region_count=0,
            ))
        art = stamp_artifact_sha256(RegionsArtifact(
            job_id=manifest["job_id"], upstream_commit="35bb0de1effe55e795188c072655808dad1b14c7",
            effective_config={"detector": "default", "ocr": "48px", "inpainter": "lama_large", "detection_size": 2048, "inpainting_size": 2048, "request_fingerprint": manifest["request_fingerprint"]},
            series_slug=manifest["series_slug"], chapter_id="chapter_01", source_language="ENG", reading_direction="rtl",
            provider="modal", detector="default", ocr="48px", inpainter="lama_large",
            precision={"detector_runtime_dtype": "fp32", "ocr_runtime_dtype": "fp32", "lama_runtime_dtype": "bf16", "gpu_name": "NVIDIA L4"},
            pages=pages, regions=[],
        ))
        (out_dir / "regions.json").write_text(json.dumps(art.model_dump()), encoding="utf-8")
        if freeze_text is not None:
            (out_dir / "modal_pip_freeze.txt").write_text(freeze_text, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    # A07: Single-batch publishes mask + refuses missing/corrupted mask.
    s1, req1 = _setup("mask_ok", 1)
    ModalGpuProvider(config_path=cfg, runner=lambda cmd, **kw: _emit_batch(cmd, emit_mask=True)).run_vision_job(req1)
    assert (s1 / "output" / "chapter_01" / "modal" / "masks" / "p001_mask.png").is_file()

    # A06: Existing completed namespace MUST be refused without modifying prior regions.json!
    old_reg_bytes = (s1 / "output" / "chapter_01" / "modal" / "regions.json").read_bytes()
    with pytest.raises(GpuJobFailedError, match="already contains completed artifact"):
        ModalGpuProvider(config_path=cfg, runner=lambda cmd, **kw: _emit_batch(cmd)).run_vision_job(req1)
    assert (s1 / "output" / "chapter_01" / "modal" / "regions.json").read_bytes() == old_reg_bytes

    # A07: Missing / wrong-hash mask rejected cleanly.
    _, req_bm = _setup("bad_mask", 1)
    with pytest.raises(GpuJobFailedError, match="(?i)mask"):
        ModalGpuProvider(config_path=cfg, runner=lambda cmd, **kw: _emit_batch(cmd, emit_mask=False)).run_vision_job(req_bm)
    with pytest.raises(GpuJobFailedError, match="Mask SHA-256 mismatch"):
        ModalGpuProvider(config_path=cfg, runner=lambda cmd, **kw: _emit_batch(cmd, emit_mask=True, bad_mask=True)).run_vision_job(req_bm)

    # A07: Multi-batch divergent pip-freeze preserves exact batch identity & refuses config mismatch.
    s_mb, req_mb = _setup("mb_freeze", 2)
    mb_calls = 0

    def runner_div_freeze(cmd, **kw):
        nonlocal mb_calls
        mb_calls += 1
        return _emit_batch(cmd, freeze_text=f"pkg=={mb_calls}.0\n")

    res_mb = ModalGpuProvider(config_path=cfg, runner=runner_div_freeze).run_vision_job(req_mb)
    assert res_mb.metadata["pip_freeze_by_batch"] == {
        "b01": "modal_pip_freeze_b01.txt",
        "b02": "modal_pip_freeze_b02.txt",
    }
    mb_out = s_mb / "output" / "chapter_01" / "modal"
    assert (mb_out / "modal_pip_freeze_b01.txt").read_text(encoding="utf-8") == "pkg==1.0\n"
    assert (mb_out / "modal_pip_freeze_b02.txt").read_text(encoding="utf-8") == "pkg==2.0\n"
    assert (mb_out / "masks" / "p001_mask.png").is_file()
    assert (mb_out / "masks" / "p002_mask.png").is_file()

    # A07: Multi-batch missing freeze on batch 2 preserves b01 file and marks b02=None.
    s_mb2, req_mb2 = _setup("mb_miss_fz", 2)
    mb2_calls = 0

    def runner_miss_freeze(cmd, **kw):
        nonlocal mb2_calls
        mb2_calls += 1
        return _emit_batch(cmd, freeze_text=("pkg==1.0\n" if mb2_calls == 1 else None))

    res_mb2 = ModalGpuProvider(config_path=cfg, runner=runner_miss_freeze).run_vision_job(req_mb2)
    assert res_mb2.metadata["pip_freeze_by_batch"] == {"b01": "modal_pip_freeze_b01.txt", "b02": None}

    # A06: Mid-publish failure rolls back clean/masks/freeze so namespace stays empty.
    s_rb, req_rb = _setup("rollback", 1)
    real_write_json = mp.atomic_write_json

    def fail_regions_publish(sd, dest, payload):
        if Path(dest).name == "regions.json":
            raise OSError("injected publish failure")
        return real_write_json(sd, dest, payload)

    monkeypatch.setattr(mp, "atomic_write_json", fail_regions_publish)
    with pytest.raises(OSError, match="publish failure"):
        ModalGpuProvider(config_path=cfg, runner=lambda cmd, **kw: _emit_batch(cmd)).run_vision_job(req_rb)
    monkeypatch.setattr(mp, "atomic_write_json", real_write_json)
    out_rb = s_rb / "output" / "chapter_01" / "modal"
    assert not (out_rb / "regions.json").exists()
    assert not (out_rb / "clean" / "p001.png").exists()
    assert not (out_rb / "masks" / "p001_mask.png").exists()

    # A08: Batch 1 succeeds, batch 2 raises OSError -> auto-fallback MUST NOT dispatch fallback provider!
    _, req_fb = _setup("no_fb", 2)
    b_cnt = 0
    fb_called = {"flag": False}

    def runner_b2_oserr(cmd, **kw):
        nonlocal b_cnt
        b_cnt += 1
        if b_cnt == 2:
            raise OSError("CLI disappeared on batch 2")
        return _emit_batch(cmd)

    class FakeFallback:
        def run_vision_job(self, r):
            fb_called["flag"] = True
            raise AssertionError("Fallback MUST NOT run after batch 1 executed GPU!")

    reg = GpuProviderRegistry()
    reg.register("modal", lambda: ModalGpuProvider(config_path=cfg, runner=runner_b2_oserr))
    reg.register("kaggle", FakeFallback)
    with pytest.raises(GpuJobFailedError, match="auto-fallback blocked"):
        reg.dispatch_with_policy(req_fb, primary="modal", fallback="kaggle", allow_auto_fallback=True, max_primary_retries=0)
    assert fb_called["flag"] is False


# ---------------------------------------------------------------------------
# Round 3 regressions (FIX004-R2-A01..A03 + O02)
# ---------------------------------------------------------------------------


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


def test_r3_a02_run_vision_stage_refuses_completed_modal_ns_without_clobbering_snapshot(tmp_path: Path, monkeypatch):
    from kannimy.pipeline import run_vision_stage, verify_input_snapshot_against_disk
    from kannimy.workspace import load_and_validate_chapter

    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test-1234567890")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test-1234567890")
    sdir = tmp_path / "series"
    ch = sdir / "chapters" / "chapter_01"
    ch.mkdir(parents=True)
    img_p = ch / "001.png"
    sha = _write_dummy_png(img_p, w=60, h=80)
    (sdir / "series.json").write_text(
        json.dumps({
            "schema_version": "kannimy-series/1.0", "title": "Demo", "slug": "demo",
            "source_language": "en", "target_language": "vi", "reading_direction": "rtl",
        }),
        encoding="utf-8",
    )
    (sdir / "lore.txt").write_text("Demo lore", encoding="utf-8")
    (ch / "chapter.json").write_text(
        json.dumps({
            "schema_version": "kannimy-chapter/1.0", "chapter_number": "1", "language": "en",
            "page_count": 1,
            "assets": [{"index": 0, "filename": "001.png", "width": 60, "height": 80, "size_bytes": img_p.stat().st_size, "sha256": sha}],
        }),
        encoding="utf-8",
    )
    cfg = tmp_path / "modal.toml"
    cfg.write_text(
        '[provider]\nname="modal"\napp_name="kannimy-vision"\nvolume_name="kannimy-models"\ngpu="L4"\n'
        '[lifecycle]\ntimeout_s=60\n[precision]\nlama="bf16"\ndetector="fp16"\nocr="fp16"\nfallback="fp32"\n',
        encoding="utf-8",
    )

    def ok_runner(cmd, **kw):
        manifest = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text(encoding="utf-8"))
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        (out_dir / "clean").mkdir(parents=True, exist_ok=True)
        c_sha = _write_dummy_png(out_dir / "clean" / "p001.png", w=60, h=80)
        art = stamp_artifact_sha256(RegionsArtifact(
            job_id=manifest["job_id"], upstream_commit="35bb0de1effe55e795188c072655808dad1b14c7",
            effective_config={"detector": "default", "ocr": "48px", "inpainter": "lama_large", "detection_size": 2048, "inpainting_size": 2048, "request_fingerprint": manifest["request_fingerprint"]},
            series_slug="demo", chapter_id="chapter_01", source_language="ENG", reading_direction="rtl",
            provider="modal", detector="default", ocr="48px", inpainter="lama_large",
            precision={"detector_runtime_dtype": "fp32", "ocr_runtime_dtype": "fp32", "lama_runtime_dtype": "bf16", "gpu_name": "NVIDIA L4"},
            pages=[PageVisionResult(page_id="p001", page_index=0, source_filename="001.png", source_sha256=sha, width=60, height=80, clean_filename="p001.png", clean_sha256=c_sha, region_count=0)],
            regions=[],
        ))
        (out_dir / "regions.json").write_text(json.dumps(art.model_dump()), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    prov = ModalGpuProvider(config_path=cfg, runner=ok_runner)
    res1 = run_vision_stage(sdir, "chapter_01", provider="modal", output_ns="modal", gpu_provider_instance=prov)
    ns_dir = sdir / "output" / "chapter_01" / "modal"
    old_reg = (ns_dir / "regions.json").read_bytes()
    old_snap = (ns_dir / "input_snapshot.json").read_bytes()
    old_meta = (ns_dir / "vision_meta.json").read_bytes()

    # Second run on same completed namespace MUST fail WITHOUT overwriting snapshot/meta/regions!
    with pytest.raises(GpuJobFailedError, match="already contains completed artifact"):
        run_vision_stage(sdir, "chapter_01", provider="modal", output_ns="modal", gpu_provider_instance=prov)

    assert (ns_dir / "regions.json").read_bytes() == old_reg
    assert (ns_dir / "input_snapshot.json").read_bytes() == old_snap
    assert (ns_dir / "vision_meta.json").read_bytes() == old_meta
    loaded = load_and_validate_chapter(sdir, "chapter_01", verify_hashes=False)
    verify_input_snapshot_against_disk(loaded, output_ns="modal", artifact=res1.artifact)

    # Fresh namespace failure MUST still write FAILED snapshot.
    def fail_runner(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom")

    with pytest.raises(GpuJobFailedError, match="boom"):
        run_vision_stage(sdir, "chapter_01", provider="modal", output_ns="modal_fail", gpu_provider_instance=ModalGpuProvider(config_path=cfg, runner=fail_runner))
    fail_snap = json.loads((sdir / "output" / "chapter_01" / "modal_fail" / "input_snapshot.json").read_text(encoding="utf-8"))
    assert fail_snap["status"] == "FAILED"


def test_r3_a03_verify_batch_masks_rejects_traversal_and_existing_dest_guard(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test-1234567890")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test-1234567890")
    cfg = tmp_path / "modal.toml"
    cfg.write_text(
        '[provider]\nname="modal"\napp_name="kannimy-vision"\nvolume_name="kannimy-models"\ngpu="L4"\n'
        '[lifecycle]\ntimeout_s=60\n[precision]\nlama="bf16"\ndetector="fp16"\nocr="fp16"\nfallback="fp32"\n',
        encoding="utf-8",
    )

    def _mk_req(name: str):
        sdir = tmp_path / name
        ch = sdir / "chapters" / "chapter_01"
        ch.mkdir(parents=True)
        p = ch / "001.png"
        sha = _write_dummy_png(p, w=60, h=80)
        return sdir, VisionJobRequest(
            job_id=f"j-{name}", logical_job_key=f"{name}/chapter_01/modal",
            series_dir=sdir, series_slug=name, chapter_id="chapter_01", source_language="ENG",
            reading_direction="rtl", image_paths=[p], source_hashes={p.name: sha},
            output_dir=sdir / "output" / "chapter_01" / "modal", output_namespace="modal",
        )

    for idx, bad_name in enumerate(["../outside.png", "sub/p001_mask.png", r"C:\outside.png", "/abs/p001_mask.png"]):
        _, req = _mk_req(f"trav_{idx}")

        def trav_runner(cmd, _bad=bad_name, **kw):
            manifest = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text(encoding="utf-8"))
            out_dir = Path(cmd[cmd.index("--output-dir") + 1])
            (out_dir / "clean").mkdir(parents=True, exist_ok=True)
            (out_dir / "masks").mkdir(parents=True, exist_ok=True)
            c_sha = _write_dummy_png(out_dir / "clean" / "p001.png", w=60, h=80)
            outside_sha = _write_dummy_png(out_dir / "outside.png", w=60, h=80, color=(0, 0, 0))
            page = manifest["pages"][0]
            art = stamp_artifact_sha256(RegionsArtifact(
                job_id=manifest["job_id"], upstream_commit="35bb0de1effe55e795188c072655808dad1b14c7",
                effective_config={"detector": "default", "ocr": "48px", "inpainter": "lama_large", "detection_size": 2048, "inpainting_size": 2048, "request_fingerprint": manifest["request_fingerprint"]},
                series_slug=manifest["series_slug"], chapter_id="chapter_01", source_language="ENG", reading_direction="rtl",
                provider="modal", detector="default", ocr="48px", inpainter="lama_large",
                precision={"detector_runtime_dtype": "fp32", "ocr_runtime_dtype": "fp32", "lama_runtime_dtype": "bf16", "gpu_name": "NVIDIA L4"},
                pages=[PageVisionResult(
                    page_id="p001", page_index=0, source_filename=page["filename"], source_sha256=page["sha256"],
                    width=60, height=80, clean_filename="p001.png", clean_sha256=c_sha,
                    mask_filename=_bad, mask_sha256=outside_sha, region_count=0,
                )],
                regions=[],
            ))
            (out_dir / "regions.json").write_text(json.dumps(art.model_dump()), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with pytest.raises(GpuJobFailedError, match="Invalid mask_filename"):
            ModalGpuProvider(config_path=cfg, runner=trav_runner).run_vision_job(req)

    # O02: Incomplete namespace with pre-existing clean/p001.png must NOT be overwritten or deleted!
    s_o2, req_o2 = _mk_req("preexist")
    pre_clean = s_o2 / "output" / "chapter_01" / "modal" / "clean" / "p001.png"
    pre_clean.parent.mkdir(parents=True, exist_ok=True)
    pre_clean.write_bytes(b"KEEP_ME")

    def ok_pre(cmd, **kw):
        manifest = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text(encoding="utf-8"))
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        (out_dir / "clean").mkdir(parents=True, exist_ok=True)
        c_sha = _write_dummy_png(out_dir / "clean" / "p001.png", w=60, h=80)
        page = manifest["pages"][0]
        art = stamp_artifact_sha256(RegionsArtifact(
            job_id=manifest["job_id"], upstream_commit="35bb0de1effe55e795188c072655808dad1b14c7",
            effective_config={"detector": "default", "ocr": "48px", "inpainter": "lama_large", "detection_size": 2048, "inpainting_size": 2048, "request_fingerprint": manifest["request_fingerprint"]},
            series_slug=manifest["series_slug"], chapter_id="chapter_01", source_language="ENG", reading_direction="rtl",
            provider="modal", detector="default", ocr="48px", inpainter="lama_large",
            precision={"detector_runtime_dtype": "fp32", "ocr_runtime_dtype": "fp32", "lama_runtime_dtype": "bf16", "gpu_name": "NVIDIA L4"},
            pages=[PageVisionResult(page_id="p001", page_index=0, source_filename=page["filename"], source_sha256=page["sha256"], width=60, height=80, clean_filename="p001.png", clean_sha256=c_sha, region_count=0)],
            regions=[],
        ))
        (out_dir / "regions.json").write_text(json.dumps(art.model_dump()), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with pytest.raises(GpuJobFailedError, match="pre-existing destination"):
        ModalGpuProvider(config_path=cfg, runner=ok_pre).run_vision_job(req_o2)
    assert pre_clean.read_bytes() == b"KEEP_ME"


# ---------------------------------------------------------------------------
# Murcielago OCR Edge-Case Fixes (Fix 1: ENG narrow-tall dir='h', Fix 2: edge border trim)
# ---------------------------------------------------------------------------


def test_fix1_eng_narrow_tall_single_letter_forced_horizontal_and_non_eng_unchanged():
    img = np.full((120, 120, 3), 255, dtype=np.uint8)
    # Paint dark neighbor ink right below the box (mimics p028-r001 touching 'WON\'T')
    img[47:60, 30:80] = 0
    # Paint narrow tall 'I' inside (40, 30, 53, 46) -> 13x16 (< 14px width!)
    img[32:44, 45:48] = 0

    seen_calls = []

    async def fake_ocr(canvas, box):
        seen_calls.append((canvas.copy(), box))
        return ("I", 0.999)

    # ENG 13x16 MUST retry with horizontal rel_box (rw > rh) so upstream sets dir='h'.
    reg_eng = SimpleNamespace(xyxy=(40, 30, 53, 46), text="", prob=None)
    asyncio.run(recover_empty_ocr_regions(img, [reg_eng], source_language="ENG", ocr_crop_fn=fake_ocr))
    assert len(seen_calls) == 1
    _, (bx1, by1, bx2, by2) = seen_calls[0]
    assert (bx2 - bx1) > (by2 - by1), "ENG narrow tall retry must force horizontal aspect ratio"
    assert reg_eng.text == "I" and reg_eng.prob == 0.999

    # Neighbor ink far below (y=55+) must NOT be copied inside the horizontal canvas.
    canvas0 = seen_calls[0][0]
    assert int((canvas0[-5:, :] < 100).sum()) == 0

    # Non-ENG (KOR/JPN) 13x16 MUST remain skipped (unchanged bw >= 14 guard).
    seen_non = []

    async def fake_non(canvas, box):
        seen_non.append(box)
        return ("あ", 0.95)

    for lang in ("KOR", "JPN"):
        reg_x = SimpleNamespace(xyxy=(40, 30, 53, 46), text="", prob=None)
        asyncio.run(recover_empty_ocr_regions(img, [reg_x], source_language=lang, ocr_crop_fn=fake_non))
        assert reg_x.text == ""
    assert seen_non == []


def test_fix2_eng_edge_border_trim_recovery_and_prob_threshold():
    from kannimy.vision.ocr import _detect_edge_border_trim_x

    # Synthetic white bubble crop (150x50) with words inside + wavy dark border on right edge.
    crop = np.full((50, 150, 3), 255, dtype=np.uint8)
    for x in (12, 34, 56, 78, 100):
        crop[10:44, x : x + 12] = 10  # mock letters
    # Tall wavy border spanning top..bottom touching right edge (x=139..149)
    for y in range(42):
        wx = 143 + int(4 * np.sin(y / 5.0))
        crop[y, wx : min(150, wx + 3)] = 10

    trim = _detect_edge_border_trim_x(crop)
    assert trim is not None
    tx1, tx2 = trim
    assert tx1 == 0 and 112 <= tx2 <= 140

    # Clean crop with NO edge-touching tall border -> None (never trims real text).
    clean_crop = np.full((50, 150, 3), 255, dtype=np.uint8)
    for x in (12, 34, 56, 78, 100):
        clean_crop[10:44, x : x + 12] = 10
    assert _detect_edge_border_trim_x(clean_crop) is None

    # Dark panel crop -> None.
    assert _detect_edge_border_trim_x(np.full((50, 150, 3), 20, dtype=np.uint8)) is None

    # Full recover_empty_ocr_regions flow: normal retry returns invalid/empty, trimmed retry prob=0.45 rejected.
    img = np.full((120, 220, 3), 255, dtype=np.uint8)
    img[20:70, 20:170] = crop
    calls_low = []

    async def ocr_low(canvas, box):
        calls_low.append(canvas.shape[1])
        if len(calls_low) == 1:
            return ("", 0.05)
        return ("WHERE'S", 0.45)  # below 0.5 -> MUST be rejected!

    reg_low = SimpleNamespace(xyxy=(20, 20, 170, 70), text="", prob=None)
    asyncio.run(recover_empty_ocr_regions(img, [reg_low], source_language="ENG", ocr_crop_fn=ocr_low))
    assert len(calls_low) == 2 and reg_low.text == ""

    # Trimmed retry prob=0.95 >= 0.5 -> ACCEPTED!
    calls_ok = []

    async def ocr_ok(canvas, box):
        calls_ok.append(canvas.shape[1])
        if len(calls_ok) == 1:
            return ("", 0.05)
        return ("WHERE'S", 0.95)

    reg_ok = SimpleNamespace(xyxy=(20, 20, 170, 70), text="", prob=None)
    asyncio.run(recover_empty_ocr_regions(img, [reg_ok], source_language="ENG", ocr_crop_fn=ocr_ok))
    assert len(calls_ok) == 2 and reg_ok.text == "WHERE'S" and reg_ok.prob == 0.95

    # Read-only real murcielago 024.png check when dataset exists locally.
    real_024 = Path(r"D:\D-Personal\projects-ver-later\comic-translator\for-testing\murcielago\chapters\chapter_09\024.png")
    if real_024.is_file():
        with Image.open(real_024) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        tr24 = _detect_edge_border_trim_x(rgb[1160:1211, 10:167])
        assert tr24 == (0, 137), tr24
