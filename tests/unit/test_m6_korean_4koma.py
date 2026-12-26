"""Regression tests for Korean 4-koma live validation fixes (TASK-KANNIMY-002: K2, K3, K4, K5, K9)."""

from __future__ import annotations

import asyncio
import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from kannimy.contracts import RegionRecord, RegionsArtifact
from kannimy.local_agent.adapters.antigravity_handoff import AntigravityHandoffAdapter
from kannimy.local_agent.characters import PronounRelationshipRegistry
from kannimy.rendering.font_registry import FontRegistry
from kannimy.rendering.renderer import RenderConfig, _pick_colors, render_page_regions
from kannimy.vision.inpainting import inpaint_page_routed
from kannimy.vision.ocr import (
    detect_horizontal_row_bands,
    recheck_mislabeled_vertical_hangul,
    recover_empty_ocr_regions,
)
from kannimy.vision.reading_layout import is_margin_page_number, resolve_reading_layout
from kannimy.vision.regions import (
    ArtifactIntegrityError,
    RawRegionCandidate,
    assign_page_region_ids,
    compute_legacy_artifact_sha256,
    stamp_artifact_sha256,
    verify_artifact_integrity,
)


def _make_4koma_page(rows: int = 4, w: int = 1000, h: int = 1600, *, full_bottom: bool = False) -> np.ndarray:
    im = Image.new("RGB", (w, h), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    total_rows = rows + (1 if full_bottom else 0)
    margin_x, margin_y, gap_x, gap_y = 80, 100, 50, 40
    row_h = (h - 2 * margin_y - (total_rows - 1) * gap_y) // total_rows
    col_w = (w - 2 * margin_x - gap_x) // 2
    for r in range(rows):
        y1 = margin_y + r * (row_h + gap_y)
        y2 = y1 + row_h
        # Right column panel & left column panel with dark borders
        dr.rectangle((margin_x, y1, margin_x + col_w, y2), fill=(240, 240, 240), outline=(0, 0, 0), width=5)
        dr.rectangle((margin_x + col_w + gap_x, y1, w - margin_x, y2), fill=(240, 240, 240), outline=(0, 0, 0), width=5)
    if full_bottom:
        y1 = margin_y + rows * (row_h + gap_y)
        y2 = y1 + row_h
        dr.rectangle((margin_x, y1, w - margin_x, y2), fill=(240, 240, 240), outline=(0, 0, 0), width=5)
    return np.asarray(im, dtype=np.uint8)


def test_k4_four_koma_rtl_column_order_and_standard_unchanged():
    page = _make_4koma_page(rows=4)
    cands = [
        RawRegionCandidate((650, 140, 820, 220), [], source_text="R1"),
        RawRegionCandidate((150, 145, 320, 225), [], source_text="L1"),
        RawRegionCandidate((660, 520, 820, 600), [], source_text="R2"),
        RawRegionCandidate((160, 515, 320, 595), [], source_text="L2"),
        RawRegionCandidate((650, 880, 820, 960), [], source_text="R3"),
        RawRegionCandidate((150, 885, 320, 965), [], source_text="L3"),
        RawRegionCandidate((650, 1250, 820, 1330), [], source_text="R4"),
        RawRegionCandidate((150, 1255, 320, 1335), [], source_text="L4"),
    ]
    # Explicit four_koma reads ENTIRE right column top->bottom, THEN left column top->bottom
    fk = assign_page_region_ids(0, cands, direction="rtl", reading_layout="four_koma", rgb_image=page)
    assert [r.source_text for r in fk] == ["R1", "R2", "R3", "R4", "L1", "L2", "L3", "L4"]

    # Auto mode activates four_koma via tag + panel geometry
    assert resolve_reading_layout("auto", tags=["Comedy", "4-Koma"], rgb_image=page) == "four_koma"
    # Default 'standard' preserves legacy row-band RTL order (ENG PoC untouched!)
    std = assign_page_region_ids(0, cands, direction="rtl", reading_layout="standard", rgb_image=page)
    assert [r.source_text for r in std] == ["R1", "L1", "R2", "L2", "R3", "L3", "R4", "L4"]


def test_k4_mixed_2x2_plus_full_width_bottom_panel():
    page = _make_4koma_page(rows=2, full_bottom=True)
    cands = [
        RawRegionCandidate((650, 180, 820, 260), [], source_text="R1"),
        RawRegionCandidate((160, 185, 330, 265), [], source_text="L1"),
        RawRegionCandidate((650, 660, 820, 740), [], source_text="R2"),
        RawRegionCandidate((160, 665, 330, 745), [], source_text="L2"),
        # Wide bottom panel: right column stacked (B_R1 above B_R2, slight horizontal offset) then left B_L
        RawRegionCandidate((690, 1100, 790, 1200), [], source_text="B_R1"),
        RawRegionCandidate((740, 1340, 840, 1380), [], source_text="B_R2"),
        RawRegionCandidate((180, 1260, 310, 1340), [], source_text="B_L"),
    ]
    fk = assign_page_region_ids(0, cands, direction="rtl", reading_layout="four_koma", rgb_image=page)
    assert [r.source_text for r in fk] == ["R1", "L1", "R2", "L2", "B_R1", "B_R2", "B_L"]


def test_k2_k5_page_number_guard_preserves_margin_digits_and_skips_inpaint_translation(tmp_path: Path):
    im = Image.new("RGB", (1000, 1600), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    # Main panel frame ending at y=1470 (white interior with black border and simple panel artwork lines)
    dr.rectangle((80, 100, 920, 1470), fill=(255, 255, 255), outline=(0, 0, 0), width=6)
    dr.rectangle((180, 220, 820, 620), outline=(40, 40, 40), width=4)
    dr.rectangle((220, 740, 760, 1180), fill=(200, 200, 200))
    # Case 1 (KOR-R1-A01): '42' inside WHITE panel near bottom edge (~90% height) -> MUST return False!
    dr.rectangle((450, 1440, 485, 1460), fill=(0, 0, 0))
    # Case 2: real printed page number '10' strictly BELOW panel envelope in outer margin (y=1500..1530) -> True!
    dr.rectangle((860, 1500, 895, 1530), fill=(0, 0, 0))
    # Textured artwork strip near the bottom margin for overlapping LaMa test
    for x in range(830, 910, 4):
        dr.line((x, 1480, x + 2, 1550), fill=(80, 120, 180), width=2)
    # Restore clean bright white margin ring around '10' so margin check passes cleanly
    dr.rectangle((840, 1485, 915, 1545), fill=(255, 255, 255))
    dr.rectangle((860, 1500, 895, 1530), fill=(0, 0, 0))
    rgb = np.asarray(im, dtype=np.uint8)

    assert is_margin_page_number("10", (860, 1500, 895, 1530), direction="h", rgb_image=rgb) is True
    assert is_margin_page_number("42", (450, 1440, 485, 1460), direction="h", rgb_image=rgb) is False
    assert is_margin_page_number("안녕", (860, 1500, 895, 1530), direction="h", rgb_image=rgb) is False

    recs = assign_page_region_ids(
        0,
        [
            RawRegionCandidate((450, 1440, 485, 1460), [], source_text="안녕", direction="h"),
            RawRegionCandidate((860, 1500, 895, 1530), [], source_text="10", direction="h"),
        ],
        direction="rtl",
        rgb_image=rgb,
    )
    pn = [r for r in recs if r.source_text == "10"][0]
    assert pn.ocr_empty is False
    assert pn.semantic_role == "page_number"
    assert pn.inpaint_method == "skipped_page_number"
    assert pn.translation_required is False

    # Overlapping translatable LaMa region MUST invoke lama_runner yet NEVER erase protected page-number pixels!
    full_mask = np.full((1600, 1000), 255, dtype=np.uint8)
    lama_calls = {"count": 0}

    async def fake_lama(img_in, m_in):
        lama_calls["count"] += 1
        # Verify protected page-number area was subtracted from lama_mask passed to LaMa!
        assert not (m_in[1500:1530, 860:895] >= 127).any()
        return np.full_like(img_in, 128)

    clean, decisions = asyncio.run(
        inpaint_page_routed(
            rgb,
            full_mask,
            [
                {
                    "bbox_xyxy": (820, 1475, 920, 1555),
                    "polygons": [[[820, 1475], [920, 1475], [920, 1555], [820, 1555]]],
                    "source_text": "텍스트",
                    "ocr_empty": False,
                    "inpaint_method": "lama_large",
                    "translation_required": True,
                },
                {
                    "bbox_xyxy": pn.bbox_xyxy,
                    "polygons": [],
                    "source_text": pn.source_text,
                    "ocr_empty": pn.ocr_empty,
                    "inpaint_method": pn.inpaint_method,
                    "semantic_role": pn.semantic_role,
                    "translation_required": pn.translation_required,
                },
            ],
            lama_runner=fake_lama,
        )
    )
    assert lama_calls["count"] == 1
    assert decisions[0].method == "lama_large"
    assert decisions[1].method == "skipped_page_number"
    # Page-number pixels preserved byte-exact while overlapping neighbor pixels were inpainted to 128!
    assert np.array_equal(clean[1500:1530, 860:895], rgb[1500:1530, 860:895])
    assert int(clean[1478, 825, 0]) == 128

    # Renderer & handoff skip skipped_page_number cleanly without requiring a translation
    out_im, rendered_count = render_page_regions(
        Image.fromarray(clean), [pn], {}, FontRegistry(), config=RenderConfig()
    )
    assert rendered_count == 0
    assert out_im.size == (1000, 1600)

    # Backwards compatibility: RegionRecord without translation_required defaults to True
    legacy = RegionRecord(
        region_id="p001-r001", page_id="p001", page_index=0, reading_order=0,
        bbox_xyxy=(10, 10, 80, 40), source_text="Hello",
    )
    assert legacy.translation_required is True

    art = stamp_artifact_sha256(
        RegionsArtifact(
            job_id="kor-pn-test",
            series_slug="s",
            chapter_id="chapter_01",
            source_language="KOR",
            reading_direction="rtl",
            provider="mock",
            detector="default",
            ocr="48px",
            inpainter="lama_large",
            pages=[],
            regions=[legacy, pn.model_copy(update={"region_id": "p001-r002"})],
        )
    )
    reqs = AntigravityHandoffAdapter().prepare_handoff(
        art, series_dir=tmp_path, chapter_id="chapter_01", series_reference={"tags": []}, output_ns="test"
    )
    assert [it.region_id for it in reqs[0].regions] == ["p001-r001"]


def test_k3_targeted_orientation_recheck_handles_mislabeled_horizontal_and_preserves_true_vertical():
    # Synthetic mislabeled horizontal 3-row block (w=90, h=140 -> h/w=1.55 <= 3.0)
    im = Image.new("RGB", (200, 200), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    for y in (20, 65, 110):
        dr.rectangle((30, y, 110, y + 24), fill=(0, 0, 0))
    rgb = np.asarray(im, dtype=np.uint8)
    assert len(detect_horizontal_row_bands(rgb, (25, 15, 115, 145))) == 3

    # Mimic upstream TextBlock: numpy.ndarray lines + read-only @property vertical backed by _direction.
    class FakeTextBlock:
        def __init__(self, xyxy, lines, text, direction="vertical"):
            self.xyxy = xyxy
            self.lines = np.array(lines, dtype=np.int32)
            self.text = text
            self._direction = direction

        @property
        def vertical(self):
            return self._direction.startswith("v")

    bad_reg = FakeTextBlock(
        (25, 15, 115, 145),
        [[[25, 15], [70, 15], [70, 145], [25, 145]], [[70, 15], [115, 15], [115, 145], [70, 145]]],
        ".안을와고 집일도주",
    )
    true_vert = FakeTextBlock(
        (150, 10, 180, 190),
        [[[150, 10], [180, 10], [180, 190], [150, 190]]],
        "성적도 우수",
    )

    called = {"count": 0}

    async def fake_reocr(boxes):
        called["count"] += 1
        return ["집안", "일을", "도와주고"]

    out = asyncio.run(
        recheck_mislabeled_vertical_hangul(rgb, [bad_reg, true_vert], source_language="KOR", ocr_lines_fn=fake_reocr)
    )
    assert called["count"] == 1
    assert out[0].vertical is False
    assert out[0].text == "집안 일을 도와주고"
    assert out[1].vertical is True
    assert out[1].text == "성적도 우수"

    # Non-KOR source language MUST skip the re-check entirely
    bad_jpn = types.SimpleNamespace(
        xyxy=(25, 15, 115, 145),
        lines=[[[25, 15], [70, 15], [70, 145], [25, 145]], [[70, 15], [115, 15], [115, 145], [70, 145]]],
        vertical=True,
        text="縦書き",
    )
    called["count"] = 0
    asyncio.run(recheck_mislabeled_vertical_hangul(rgb, [bad_jpn], source_language="JPN", ocr_lines_fn=fake_reocr))
    assert called["count"] == 0


def test_k7_stacked_vietnamese_diacritics_centered_inside_tight_box():
    # Regression from live bad-girl modal_kor_v2 p006-r001 ('Ối chà', 83x35, font_size_hint=35):
    # font.getmetrics() underestimates stacked uppercase Vietnamese diacritics ('Ố'),
    # causing 1px upward bleed even with 10px spare room at the bottom unless ink-centered.
    from kannimy.rendering.font_registry import FontRegistry
    from kannimy.rendering.renderer import RenderConfig, render_page_regions

    canvas = Image.new("RGB", (200, 100), (255, 255, 255))
    reg = RegionRecord(
        region_id="p006-r001",
        page_id="p006",
        page_index=0,
        reading_order=0,
        bbox_xyxy=(50, 30, 133, 65),
        source_text="어이쿠",
        font_size_hint=35,
    )
    out_im, count = render_page_regions(
        canvas,
        [reg],
        {"p006-r001": "Ối chà"},
        FontRegistry(),
        config=RenderConfig(min_font_size=7, overflow_policy="error"),
    )
    assert count == 1
    assert out_im.size == (200, 100)


def test_k2_k3_recover_empty_ocr_regions_padded_retry():
    rgb = np.full((200, 300, 3), 255, dtype=np.uint8)
    empty_short = types.SimpleNamespace(xyxy=(40, 50, 150, 90), text="")
    tiny_noise = types.SimpleNamespace(xyxy=(10, 10, 18, 18), text="")
    already_ok = types.SimpleNamespace(xyxy=(180, 50, 260, 90), text="기존")
    calls = {"n": 0}

    async def fake_crop_ocr(padded_img, rel_box):
        calls["n"] += 1
        assert padded_img.shape[0] > 40 and padded_img.shape[1] > 110
        assert rel_box[2] > rel_box[0] and rel_box[3] > rel_box[1]
        return "엄마의"

    asyncio.run(recover_empty_ocr_regions(rgb, [empty_short, tiny_noise, already_ok], source_language="KOR", ocr_crop_fn=fake_crop_ocr))
    assert calls["n"] == 1
    assert empty_short.text == "엄마의"
    assert tiny_noise.text == ""
    assert already_ok.text == "기존"

    # Non-KOR (JPN) retries under C6, but Hangul output is REJECTED by JPN script validator!
    empty_jpn = types.SimpleNamespace(xyxy=(40, 50, 150, 90), text="")
    calls["n"] = 0
    asyncio.run(recover_empty_ocr_regions(rgb, [empty_jpn], source_language="JPN", ocr_crop_fn=fake_crop_ocr))
    assert calls["n"] == 1
    assert empty_jpn.text == ""


def test_k6_symmetric_peer_vs_hierarchical_pronoun_registration():
    reg = PronounRelationshipRegistry()
    # Peer-symmetric classmates (Yuu <-> Suzu both say 'tớ / cậu')
    reg.transition_relationship("yuu", "suzu", "tớ / cậu", "relationship_change", "p002-r022", confidence=0.95, symmetric=True)
    assert reg.get_relationship("yuu", "suzu") == "tớ / cậu"
    assert reg.get_relationship("suzu", "yuu") == "tớ / cậu"
    # Hierarchical junior <-> senior (Yuu -> Atori 'em / chị', Atori -> Yuu 'chị / em')
    reg.transition_relationship("yuu", "atori", "em / chị", "hierarchy_reveal", "p006-r021", confidence=0.95, symmetric=False)
    assert reg.get_relationship("yuu", "atori") == "em / chị"
    assert reg.get_relationship("atori", "yuu") == "chị / em"


def test_k7_pick_colors_uses_actual_clean_image_pixels():
    # Stale metadata says light bg=(248,247,245) & dark fg=(2,2,0), but ACTUAL clean image is dark!
    stale_reg = RegionRecord(
        region_id="p001-r003", page_id="p001", page_index=0, reading_order=0,
        bbox_xyxy=(10, 10, 90, 50), source_text="test",
        fg_color_rgb=(2, 2, 0), bg_color_rgb=(248, 247, 245),
    )
    light_im = Image.new("RGB", (120, 80), (255, 255, 255))
    fg, stroke, sw = _pick_colors(stale_reg, clean_image=light_im)
    assert fg[0] < 40 and stroke is None and sw == 0

    # Strictly uniform dark background -> crisp light ink with NO redundant stroke (TASK-KANNIMY-004 C2).
    dark_im = Image.new("RGB", (120, 80), (35, 35, 35))
    fg, stroke, sw = _pick_colors(stale_reg, clean_image=dark_im)
    assert fg[0] > 220 and stroke is None and sw == 0

    # Textured dark background -> MUST retain contrast stroke=2!
    tex_dark = np.full((80, 120, 3), 25, dtype=np.uint8)
    tex_dark[:, ::2, :] = 100
    fg, stroke, sw = _pick_colors(stale_reg, clean_image=Image.fromarray(tex_dark))
    assert fg[0] > 220 and stroke is not None and stroke[0] < 40 and sw == 2

    # Mixed white + black hair artwork -> contrasting stroke guaranteed!
    mixed_arr = np.full((80, 120, 3), 255, dtype=np.uint8)
    mixed_arr[:, :50, :] = 10
    fg, stroke, sw = _pick_colors(stale_reg, clean_image=Image.fromarray(mixed_arr))
    assert stroke is not None and sw == 2 and abs(fg[0] - stroke[0]) > 200


def test_k9_translation_required_bound_in_artifact_sha256_and_legacy_eng_compatible():
    import pytest
    from kannimy.contracts import PageVisionResult

    page = PageVisionResult(
        page_id="p001", page_index=0, source_filename="001.png",
        source_sha256="a" * 64, width=200, height=200, region_count=1,
    )
    reg = RegionRecord(
        region_id="p001-r001", page_id="p001", page_index=0, reading_order=0,
        bbox_xyxy=(10, 10, 80, 40), source_text="Hello", translation_required=True,
    )
    base = RegionsArtifact(
        job_id="j1", series_slug="s", chapter_id="chapter_01", source_language="ENG",
        reading_direction="ltr", provider="mock", detector="default", ocr="48px", inpainter="lama_large",
        pages=[page], regions=[reg],
    )
    # 1. Newly stamped artifact rejects flipping translation_required True -> False!
    stamped = stamp_artifact_sha256(base)
    verify_artifact_integrity(stamped)
    tampered = stamped.model_copy(update={"regions": [reg.model_copy(update={"translation_required": False})]})
    with pytest.raises(ArtifactIntegrityError):
        verify_artifact_integrity(tampered)

    # 2. Untouched historical TASK-KANNIMY-001 ENG artifact (legacy hash, all translation_required=True) still PASSES!
    legacy_hash = compute_legacy_artifact_sha256(base)
    legacy_art = base.model_copy(update={"artifact_sha256": legacy_hash})
    verify_artifact_integrity(legacy_art)

    # 3. Flipping translation_required True -> False on a legacy-hashed artifact MUST STILL FAIL!
    legacy_tampered = legacy_art.model_copy(update={"regions": [reg.model_copy(update={"translation_required": False})]})
    with pytest.raises(ArtifactIntegrityError):
        verify_artifact_integrity(legacy_tampered)


def test_k5_lama_dark_mixed_halo_dilation_clamped_and_protected():
    # Dark artwork image with a white-stroked text region near a protected page-number box.
    rgb = np.full((120, 200, 3), 30, dtype=np.uint8)
    page_mask = np.zeros((120, 200), dtype=np.uint8)
    # Core text mask inside bbox (20, 20, 100, 60)
    page_mask[30:50, 35:85] = 255
    seen_mask: dict[str, np.ndarray] = {}

    async def fake_lama(img_in, m_in):
        seen_mask["m"] = m_in.copy()
        return np.full_like(img_in, 100)

    clean, decisions = asyncio.run(
        inpaint_page_routed(
            rgb,
            page_mask,
            [
                {
                    "bbox_xyxy": (20, 20, 100, 60),
                    "polygons": [[[20, 20], [100, 20], [100, 60], [20, 60]]],
                    "source_text": "텍스트",
                    "ocr_empty": False,
                    "inpaint_method": "lama_large",
                    "translation_required": True,
                },
                {
                    "bbox_xyxy": (80, 25, 110, 55),
                    "polygons": [],
                    "source_text": "10",
                    "ocr_empty": False,
                    "inpaint_method": "skipped_page_number",
                    "semantic_role": "page_number",
                    "translation_required": False,
                },
            ],
            lama_runner=fake_lama,
        )
    )
    assert decisions[0].method == "lama_large"
    m = seen_mask["m"]
    # Halo expanded slightly (2px) around (30:50, 35:85)
    assert int(m[28, 50]) == 255
    # Still strictly clamped outside bbox+2px (e.g. row 10 far away untouched)
    assert int(m[10, 50]) == 0
    # Protected region (25:55, 80:110) remains 0 in mask and byte-exact in output!
    assert not (m[25:55, 80:110] >= 127).any()
    assert np.array_equal(clean[25:55, 80:110], rgb[25:55, 80:110])


def test_k4_within_panel_vertical_tier_before_horizontal_x():
    # Regression from live p007 row-2 right panel (KOR-R2-A03):
    # upper-left '가 가까워!?' (y=777..885) MUST precede lower-middle '넷' (y=986..1022)
    # even though '넷' has a larger center X!
    page = _make_4koma_page(rows=4, w=1668, h=2388)
    cands = [
        RawRegionCandidate((1365, 831, 1470, 932), [], source_text="제대로 지켜주고 있잖아?"),
        RawRegionCandidate((1007, 986, 1041, 1022), [], source_text="넷"),
        RawRegionCandidate((875, 777, 967, 885), [], source_text="가 가까워!?"),
    ]
    fk = assign_page_region_ids(0, cands, direction="rtl", reading_layout="four_koma", rgb_image=page)
    assert [r.source_text for r in fk] == ["제대로 지켜주고 있잖아?", "가 가까워!?", "넷"]


def test_k5_white_outline_connected_halo_on_dark_artwork():
    # Synthetic dark hair (15) with a thick white text halo bar (255) touching a text mask.
    rgb = np.full((120, 200, 3), 15, dtype=np.uint8)
    # White outline bar extending 4px below core mask inside bbox+6px
    rgb[50:56, 40:95, :] = 255
    page_mask = np.zeros((120, 200), dtype=np.uint8)
    page_mask[35:51, 45:90] = 255
    seen_mask: dict[str, np.ndarray] = {}

    async def fake_lama(img_in, m_in):
        seen_mask["m"] = m_in.copy()
        return np.full_like(img_in, 15)

    asyncio.run(
        inpaint_page_routed(
            rgb,
            page_mask,
            [
                {
                    "bbox_xyxy": (35, 30, 105, 58),
                    "polygons": [[[35, 30], [105, 30], [105, 58], [35, 58]]],
                    "source_text": "스즈",
                    "ocr_empty": False,
                    "inpaint_method": "lama_large",
                    "translation_required": True,
                }
            ],
            lama_runner=fake_lama,
        )
    )
    m = seen_mask["m"]
    # White halo bar at row 54 must now be covered by refined mask!
    assert int(m[54, 70]) == 255
    # Far-away pixels remain untouched
    assert int(m[10, 70]) == 0


def test_k3_score_kor_spatial_multi_region_merge_p002_suzu(tmp_path: Path):
    import json, sys
    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import score_kor

    reg_p = tmp_path / "regions.json"
    gt_p = tmp_path / "gt_ann.json"
    reg_p.write_text(json.dumps({
        "job_id": "t", "artifact_sha256": "0" * 64,
        "regions": [
            {"region_id": "p002-r022", "page_id": "p002", "reading_order": 0, "bbox_xyxy": [221, 1853, 303, 1897], "source_text": "스즈", "ocr_empty": False},
            {"region_id": "p002-r023", "page_id": "p002", "reading_order": 1, "bbox_xyxy": [215, 1904, 304, 1956], "source_text": "짱!?", "ocr_empty": False},
        ],
    }, ensure_ascii=False), encoding="utf-8")
    gt_p.write_text(json.dumps({
        "pages": {
            "p002": {
                "layout": "four_koma_2col_rtl",
                "items": [{"gt_index": 20, "panel_id": "L4", "text": "스 스즈 짱!?", "bbox_xyxy": [200, 1790, 320, 1970]}],
            }
        }
    }, ensure_ascii=False), encoding="utf-8")
    res = score_kor.score_run_spatial(reg_p, gt_p)
    assert res["duplicate_region_assignments"] == 0
    assert res["spatial_detected_items"] == 1
    assert res["ocr_matched_items"] == 1
    assert res["matches_table"][0]["split_merged"] is True
    assert res["matches_table"][0]["region_ids"] == ["p002-r022", "p002-r023"]


def test_k10_score_kor_spatial_prevents_double_match_p008_gt7_gt8(tmp_path: Path):
    import json, sys
    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import score_kor

    reg_p = tmp_path / "regions.json"
    gt_p = tmp_path / "gt_ann.json"
    reg_p.write_text(json.dumps({
        "job_id": "t", "artifact_sha256": "0" * 64,
        "regions": [
            {"region_id": "p008-r010", "page_id": "p008", "reading_order": 0, "bbox_xyxy": [887, 1873, 918, 2007], "source_text": "※과호흡", "ocr_empty": False},
        ],
    }, ensure_ascii=False), encoding="utf-8")
    # Even if GT #7's annotation bbox overlaps p008-r010, ONE predicted region may own at most ONE GT item!
    gt_p.write_text(json.dumps({
        "pages": {
            "p008": {
                "layout": "four_koma_2col_rtl",
                "items": [
                    {"gt_index": 7, "panel_id": "R4", "text": "크흡", "bbox_xyxy": [885, 1750, 960, 1950]},
                    {"gt_index": 8, "panel_id": "R4", "text": "※과호흡", "bbox_xyxy": [887, 1873, 918, 2007]},
                ],
            }
        }
    }, ensure_ascii=False), encoding="utf-8")
    res = score_kor.score_run_spatial(reg_p, gt_p)
    assert res["duplicate_region_assignments"] == 0
    assert res["ocr_matched_items"] == 1
    assert res["spatial_detected_items"] == 1
    assert res["matches_table"][0]["gt_index"] == 8
    assert res["missed_items"][0]["gt_index"] == 7


def test_k2_k5_white_surrounded_orphan_mask_and_dark_bar_without_35pct_cap():
    from kannimy.vision.inpainting import _find_dark_flanked_white_bar_mask, _find_white_surrounded_orphan_mask

    # 1. Pure white bubble with detached ellipsis dots below bbox ('젠장' + '...') -> recovered!
    im = np.full((200, 200, 3), 255, dtype=np.uint8)
    # Core text strokes inside bbox (70, 50, 130, 90)
    im[58:82, 82:118, :] = 0
    # Detached ellipsis dots 16px below bbox
    for dx in (86, 98, 110):
        im[106:112, dx : dx + 5, :] = 0
    orph = _find_white_surrounded_orphan_mask(
        im,
        (70, 50, 130, 90),
        neighbors_mask=np.zeros((200, 200), dtype=np.uint8),
    )
    assert int(orph[108, 88]) == 255
    assert int(orph[108, 100]) == 255
    assert int(orph[108, 112]) == 255
    # Unrelated white background stays untouched
    assert int(orph[10, 10]) == 0

    # Mixed dark-artwork region MUST NOT trigger orphan expansion (avoids eating eyes/hair/art!)
    dark_im = im.copy()
    dark_im[:, 120:, :] = 10
    orph_dark = _find_white_surrounded_orphan_mask(
        dark_im,
        (70, 50, 130, 90),
        neighbors_mask=np.zeros((200, 200), dtype=np.uint8),
    )
    assert not orph_dark.any()

    # 2. Dark-flanked white-bar connected to a giant white background (>35% ROI area!) -> STILL caught!
    bar_im = np.full((200, 260, 3), 255, dtype=np.uint8)
    # Solid dark hair on right half (x >= 120), leaving a giant connected white panel on left (x < 120)
    bar_im[:, 120:, :] = 10
    # White horizontal text-halo bar extending into dark hair, CONNECTED to the giant left white panel!
    bar_im[110:124, 100:200, :] = 255
    # Model a realistic tight text-line polygon overlapping the white bar (dark hair visible above y=104 & below y=124).
    poly_mask = np.zeros((200, 260), dtype=np.uint8)
    poly_mask[108:118, 100:195] = 255
    eff_mask = np.zeros((200, 260), dtype=np.uint8)
    eff_mask[109:117, 102:192] = 255
    bar_m = _find_dark_flanked_white_bar_mask(
        bar_im,
        eff_mask,
        poly_mask,
        (65, 80, 205, 130),
        inv_protected=np.full((200, 260), 255, dtype=np.uint8),
    )
    # Horizontal bar inside dark hair (y=118, x=150) IS captured cleanly
    assert int(bar_m[118, 150]) == 255
    # Giant white panel background on left (y=90, x=80) and above hair (y=20, x=150) remain 0!
    assert int(bar_m[90, 80]) == 0
    assert int(bar_m[20, 150]) == 0


def test_k2_missed_closed_speech_bubble_candidate_detector():
    from kannimy.vision.ocr import find_missed_speech_bubble_candidates

    # White page with 2 closed oval bubbles: one black text ('그치'), one saturated red text ('아빠-♥')
    im = Image.new("RGB", (400, 300), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    # Bubble 1: closed oval with black ink inside (not detected yet)
    dr.ellipse((40, 40, 110, 150), fill=(255, 255, 255), outline=(40, 40, 40), width=2)
    dr.rectangle((62, 75, 88, 112), fill=(0, 0, 0))
    # Bubble 2: closed oval with saturated red/coral ink inside (like '아빠-♥')
    dr.ellipse((200, 60, 280, 190), fill=(255, 255, 255), outline=(0, 0, 0), width=2)
    dr.rectangle((228, 90, 252, 160), fill=(235, 60, 55))
    # Bubble 3: already-detected oval -> MUST be ignored!
    dr.ellipse((300, 60, 370, 170), fill=(255, 255, 255), outline=(0, 0, 0), width=2)
    dr.rectangle((320, 90, 350, 140), fill=(0, 0, 0))
    rgb = np.asarray(im, dtype=np.uint8)
    cands = find_missed_speech_bubble_candidates(rgb, [(310, 80, 360, 150)])
    assert len(cands) == 2


def test_k4_semantic_continuation_order_p005_and_preserves_p007_flashback():
    from kannimy.vision.reading_layout import apply_semantic_continuation_order

    # Mimic p005 row-3 left: r018 (narration) -> r019 ('배고파') -> r020 ('젠장') -> r021 (continuation of r018)
    p5_regs = [
        {"region_id": "p005-r018", "page_id": "p005", "reading_order": 90},
        {"region_id": "p005-r019", "page_id": "p005", "reading_order": 91},
        {"region_id": "p005-r020", "page_id": "p005", "reading_order": 92},
        {"region_id": "p005-r021", "page_id": "p005", "reading_order": 93},
    ]
    out_p5 = apply_semantic_continuation_order(p5_regs, {"p005-r021": "p005-r018"})
    assert [r["region_id"] for r in out_p5] == ["p005-r018", "p005-r021", "p005-r019", "p005-r020"]

    # Mimic p007 row-4 left: no continues_from hint across flashback -> order strictly unchanged!
    p7_regs = [
        {"region_id": "p007-r021", "page_id": "p007", "reading_order": 141},
        {"region_id": "p007-r022", "page_id": "p007", "reading_order": 142},
        {"region_id": "p007-r023", "page_id": "p007", "reading_order": 143},
        {"region_id": "p007-r024", "page_id": "p007", "reading_order": 144},
    ]
    assert [r["region_id"] for r in apply_semantic_continuation_order(p7_regs, {})] == [
        "p007-r021", "p007-r022", "p007-r023", "p007-r024"
    ]
    # Cycle / cross-page safety
    assert [r["region_id"] for r in apply_semantic_continuation_order(p5_regs, {"p005-r018": "p005-r021", "p005-r021": "p005-r018"})] == [
        "p005-r018", "p005-r019", "p005-r020", "p005-r021"
    ]


def test_k5_post_lama_vertical_dark_fill_erases_white_bar_preserves_mid_grey_wall():
    from kannimy.vision.inpainting import refine_dark_flanked_white_bar_post_lama

    # 1. Solid black hair (10) with leftover horizontal white bar (255) -> filled smoothly to ~10!
    im = np.full((120, 160, 3), 10, dtype=np.uint8)
    im[55:68, 40:120, :] = 255
    pm = np.zeros((120, 160), dtype=np.uint8)
    pm[45:72, 35:125] = 255
    fixed, count = refine_dark_flanked_white_bar_post_lama(im, pm, (30, 35, 130, 75))
    assert count > 0
    assert int(fixed[60, 80, 0]) < 30

    # 2. Mid-grey colored building wall (70, 75, 90) like p001-r002 -> MUST remain untouched!
    wall = np.full((120, 160, 3), (70, 75, 90), dtype=np.uint8)
    wall[55:68, 40:120, :] = 255
    _, count_wall = refine_dark_flanked_white_bar_post_lama(wall, pm, (30, 35, 130, 75))
    assert count_wall == 0


def test_k4_production_handoff_submit_and_effective_reading_order(tmp_path: Path):
    import json, sys
    from kannimy.contracts import PageVisionResult
    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import score_kor

    p5 = PageVisionResult(page_id="p005", page_index=0, source_filename="005.png", source_sha256="a" * 64, width=1000, height=1600, region_count=4)
    p7 = PageVisionResult(page_id="p007", page_index=1, source_filename="007.png", source_sha256="b" * 64, width=1000, height=1600, region_count=3)
    regs = [
        RegionRecord(region_id="p005-r018", page_id="p005", page_index=0, reading_order=0, bbox_xyxy=(650, 200, 780, 360), source_text="가만있으면…"),
        RegionRecord(region_id="p005-r019", page_id="p005", page_index=0, reading_order=1, bbox_xyxy=(350, 480, 396, 580), source_text="배고파"),
        RegionRecord(region_id="p005-r020", page_id="p005", page_index=0, reading_order=2, bbox_xyxy=(233, 200, 277, 230), source_text="젠장"),
        RegionRecord(region_id="p005-r021", page_id="p005", page_index=0, reading_order=3, bbox_xyxy=(185, 420, 289, 550), source_text="군데군데서.."),
        RegionRecord(region_id="p007-r021", page_id="p007", page_index=1, reading_order=4, bbox_xyxy=(620, 1200, 770, 1340), source_text="아아차"),
        RegionRecord(region_id="p007-r022", page_id="p007", page_index=1, reading_order=5, bbox_xyxy=(460, 1180, 550, 1260), source_text="봐보"),
        RegionRecord(region_id="p007-r024", page_id="p007", page_index=1, reading_order=6, bbox_xyxy=(190, 1200, 310, 1360), source_text="깜빡했다"),
    ]
    art = stamp_artifact_sha256(
        RegionsArtifact(
            job_id="sem-int-test", series_slug="s", chapter_id="chapter_01", source_language="KOR",
            reading_direction="rtl", provider="mock", detector="default", ocr="48px", inpainter="lama_large",
            pages=[p5, p7], regions=regs,
        )
    )
    adapter = AntigravityHandoffAdapter()
    reqs = adapter.prepare_handoff(art, series_dir=tmp_path, chapter_id="chapter_01", series_reference={"tags": ["4-Koma"]}, output_ns="prod")
    prompt_txt = (tmp_path / "output/chapter_01/prod/handoff/chapter_01-chunk_01_prompt.md").read_text(encoding="utf-8")
    assert "continues_from" in prompt_txt

    resp = {
        "schema_version": "kannimy-translation-response/1.0",
        "request_id": reqs[0].request_id,
        "artifact_sha256": art.artifact_sha256,
        "translations": [
            {"region_id": r.region_id, "translation": f"VI {r.region_id}", **({"continues_from": "p005-r018"} if r.region_id == "p005-r021" else {})}
            for r in reqs[0].regions
        ],
        "pronoun_updates": [],
    }
    adapter.submit_response(tmp_path, "chapter_01", json.dumps(resp), output_ns="prod")
    eff_path, conts = adapter.write_effective_reading_order(tmp_path, "chapter_01", art, output_ns="prod")
    assert conts == {"p005-r021": "p005-r018"}
    eff = json.loads(eff_path.read_text(encoding="utf-8"))
    assert eff["artifact_sha256"] == art.artifact_sha256
    assert eff["pages"]["p005"] == ["p005-r018", "p005-r021", "p005-r019", "p005-r020"]
    assert eff["pages"]["p007"] == ["p007-r021", "p007-r022", "p007-r024"]

    # Scorer consumes production-emitted effective_reading_order.json directly -> 0 inversions!
    reg_p = tmp_path / "regions.json"
    gt_p = tmp_path / "gt.json"
    reg_p.write_text(art.model_dump_json(), encoding="utf-8")
    gt_p.write_text(json.dumps({
        "pages": {
            "p005": {
                "layout": "four_koma_2col_rtl",
                "items": [
                    {"gt_index": 0, "panel_id": "L3", "text": "가만있으면…", "bbox_xyxy": [650, 200, 780, 360]},
                    {"gt_index": 1, "panel_id": "L3", "text": "군데군데서..", "bbox_xyxy": [185, 420, 289, 550]},
                    {"gt_index": 2, "panel_id": "L3", "text": "배고파", "bbox_xyxy": [350, 480, 396, 580]},
                    {"gt_index": 3, "panel_id": "L3", "text": "젠장", "bbox_xyxy": [233, 200, 277, 230]},
                ],
            }
        }
    }, ensure_ascii=False), encoding="utf-8")
    res = score_kor.score_run_spatial(reg_p, gt_p, effective_order_json=eff_path)
    assert res["pairwise_inversions_gt_order"] == 0
    assert res["pairwise_inversions_cross_column"] == 0
    assert res["duplicate_region_assignments"] == 0
