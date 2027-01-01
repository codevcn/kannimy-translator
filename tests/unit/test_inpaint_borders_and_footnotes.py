"""Regression and negative-case tests for TASK-KANNIMY-003 (A1, A2, A3)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from kannimy.contracts import RegionRecord, TranslationRequest, TranslationRequestItem
from kannimy.local_agent.strict_validator import StrictTranslationValidator
from kannimy.rendering.font_registry import FontRegistry
from kannimy.rendering.renderer import RenderConfig, render_page_regions
from kannimy.vision.inpainting import _complete_clipped_ink_mask, inpaint_page_routed
from kannimy.vision.ocr import _split_regions_across_barriers


def _poly(x1: int, y1: int, x2: int, y2: int) -> list[list[int]]:
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def test_white_mask_surround_at_page_edge_preserves_nearby_rim():
    image = np.full((80, 140, 3), 255, dtype=np.uint8)
    image[67:, 55:79] = 0
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[55:, 35:96] = 255
    entries = [{
        "bbox_xyxy": (35, 55, 95, 78),
        "polygons": [_poly(35, 55, 95, 78)],
        "source_text": "Text at the page edge",
    }]

    cleaned, decisions = asyncio.run(inpaint_page_routed(image, mask, entries))
    assert decisions[0].reason == "uniform_white_around_mask"
    assert np.all(cleaned[67:, 55:79] == 255)

    with_rim = image.copy()
    with_rim[45:, 100] = 0

    async def retain_source(pre: np.ndarray, effective_mask: np.ndarray) -> np.ndarray:
        assert not effective_mask[:, 100].any()
        return pre

    cleaned, decisions = asyncio.run(inpaint_page_routed(with_rim, mask, entries, lama_runner=retain_source))
    assert decisions[0].reason == "touches_image_border"
    assert np.array_equal(cleaned[:, 100], with_rim[:, 100])


def test_a1_completes_clipped_stroke_on_flat_background_without_touching_border():
    img = np.full((120, 140, 3), 255, dtype=np.uint8)
    # Two stacked textline polygons with a 5px vertical gap (like p003-r005).
    p0 = _poly(30, 30, 110, 50)
    p1 = _poly(30, 56, 110, 76)
    # Stroke starts inside p0 (y=42..50) and clips 2px past p0 bottom (y=51..52).
    img[42:53, 45:55] = 0
    img[42:53, 70:85] = 15
    # Also draw a distant speech-bubble border outside bbox+6px (must never be touched).
    img[:, 8:12] = 0
    img[:, 128:132] = 0

    base_mask = np.zeros((120, 140), dtype=np.uint8)
    base_mask[42:51, 45:55] = 255
    base_mask[42:51, 70:85] = 255
    entries = [
        {
            "region_id": "r1",
            "bbox_xyxy": (30, 30, 110, 76),
            "polygons": [p0, p1],
            "source_text": "실현한 듯한 풍기위원장",
            "ocr_empty": False,
        }
    ]
    clean, decs = asyncio.run(inpaint_page_routed(img, base_mask, entries))
    assert decs[0].method == "opencv_flat"
    # Clipped rows y=51..52 are completely erased.
    assert int((clean[51:53, 45:55] < 200).sum()) == 0
    assert int((clean[51:53, 70:85] < 200).sum()) == 0
    # Outer bubble borders remain byte-exact.
    assert np.array_equal(clean[:, 8:12], img[:, 8:12])
    assert np.array_equal(clean[:, 128:132], img[:, 128:132])


def test_a1_completes_clipped_stroke_inside_lama_region_and_survives_clamp():
    img = np.full((140, 160, 3), 255, dtype=np.uint8)
    # Dark border inside bbox right edge forces lama_large routing (like p005-r010).
    img[20:120, 128:134] = 0
    # Main glyph stroke inside poly[0] y=40..70, clipped 4px downward into white interior y=71..74.
    img[58:75, 60:72] = 0
    # Second line below gap
    img[82:102, 55:95] = 0

    p0 = _poly(40, 40, 130, 70)
    p1 = _poly(50, 78, 100, 106)
    base_mask = np.zeros((140, 160), dtype=np.uint8)
    base_mask[58:71, 60:72] = 255
    base_mask[82:102, 55:95] = 255
    seen_mask: dict[str, np.ndarray] = {}

    async def _mock_lama(pre: np.ndarray, lama_mask: np.ndarray) -> np.ndarray:
        seen_mask["m"] = lama_mask.copy()
        return pre

    entries = [
        {
            "region_id": "r_lama",
            "bbox_xyxy": (40, 40, 130, 106),
            "polygons": [p0, p1],
            "source_text": "떨어져서",
            "ocr_empty": False,
        }
    ]
    _, decs = asyncio.run(inpaint_page_routed(img, base_mask, entries, lama_runner=_mock_lama))
    assert decs[0].method == "lama_large"
    assert "m" in seen_mask
    # Clipped stroke y=71..74 MUST be included in the mask passed to LaMa.
    assert (seen_mask["m"][71:75, 60:72] >= 127).all()
    # Dark border far from polygon ink must stay untouched.
    assert (seen_mask["m"][20:120, 128:134] == 0).all()


def test_a1_negative_cases_preserve_borders_dark_art_halftone_long_strokes_and_protected():
    h, w = 120, 120
    zeros = np.zeros((h, w), dtype=np.uint8)
    poly_m = np.zeros((h, w), dtype=np.uint8)
    poly_m[30:60, 30:70] = 255
    eff_m = poly_m.copy()
    bbox = (30, 30, 70, 60)

    # 1. Curved/connected border touching bbox+6px window edge -> rejected.
    img_border = np.full((h, w, 3), 255, dtype=np.uint8)
    img_border[55:80, 45:49] = 0
    assert int(_complete_clipped_ink_mask(img_border, eff_m, poly_m, bbox, neighbors_mask=zeros, protected_mask=zeros).sum()) == 0

    # 2. Dark artwork background around protruding stroke -> rejected.
    img_dark = np.full((h, w, 3), 40, dtype=np.uint8)
    img_dark[55:63, 45:55] = 0
    assert int(_complete_clipped_ink_mask(img_dark, eff_m, poly_m, bbox, neighbors_mask=zeros, protected_mask=zeros).sum()) == 0

    # 3. Halftone / textured background around protrusion (p10 < 230 / MAD > 5) -> rejected.
    img_ht = np.full((h, w, 3), 255, dtype=np.uint8)
    img_ht[56:72, 35:65] = 228
    for yy in range(56, 72, 2):
        for xx in range(35, 65, 2):
            img_ht[yy, xx] = 190
    img_ht[55:63, 45:52] = 0
    assert int(_complete_clipped_ink_mask(img_ht, eff_m, poly_m, bbox, neighbors_mask=zeros, protected_mask=zeros).sum()) == 0

    # 3b. Halftone BLACK dots on PURE WHITE paper (must NOT be hidden by ink exclusion!).
    img_ht_w = np.full((h, w, 3), 255, dtype=np.uint8)
    for yy in range(56, 74, 3):
        for xx in range(36, 66, 3):
            img_ht_w[yy, xx] = 0
    img_ht_w[55:63, 45:52] = 0
    assert int(_complete_clipped_ink_mask(img_ht_w, eff_m, poly_m, bbox, neighbors_mask=zeros, protected_mask=zeros).sum()) == 0

    # 3c. Thin dark artwork line running across the local 2-4px ring near protruding ink -> rejected.
    img_art = np.full((h, w, 3), 255, dtype=np.uint8)
    img_art[55:63, 45:52] = 0
    img_art[65, 34:68] = 0  # thin 1px artwork line 2px below protruding stroke
    assert int(_complete_clipped_ink_mask(img_art, eff_m, poly_m, bbox, neighbors_mask=zeros, protected_mask=zeros).sum()) == 0

    # 4. Protruding stroke longer than max_dist_px (6px) -> rejected.
    img_long = np.full((h, w, 3), 255, dtype=np.uint8)
    img_long[55:68, 45:50] = 0  # extends 8px below y=59 (to y=67), wait max edge of window is 66, use top/tall box
    poly_tall = np.zeros((h, w), dtype=np.uint8)
    poly_tall[30:50, 30:70] = 255
    img_long2 = np.full((h, w, 3), 255, dtype=np.uint8)
    img_long2[45:58, 45:50] = 0  # extends y=50..57 (8px from poly bottom y=49), inside bbox [30,30,70,65]
    assert int(_complete_clipped_ink_mask(img_long2, poly_tall, poly_tall, (30, 30, 70, 65), neighbors_mask=zeros, protected_mask=zeros).sum()) == 0

    # 5. Neighbor mask overlap -> rejected.
    img_ok = np.full((h, w, 3), 255, dtype=np.uint8)
    img_ok[55:63, 45:52] = 0
    neigh = np.zeros((h, w), dtype=np.uint8)
    neigh[61:66, 44:54] = 255
    assert int(_complete_clipped_ink_mask(img_ok, eff_m, poly_m, bbox, neighbors_mask=neigh, protected_mask=zeros).sum()) == 0

    # 6. Protected empty/page-number mask overlap -> rejected.
    prot = np.zeros((h, w), dtype=np.uint8)
    prot[60:66, 44:54] = 255
    assert int(_complete_clipped_ink_mask(img_ok, eff_m, poly_m, bbox, neighbors_mask=zeros, protected_mask=prot).sum()) == 0


def _make_fake_quad(x1: int, y1: int, x2: int, y2: int, text: str, *, fg=(0, 0, 0), bg=(255, 255, 255), direction: str = "h", prob: float = 0.95):
    import types

    pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    return types.SimpleNamespace(
        pts=pts,
        text=text,
        prob=prob,
        area=float(w * h),
        font_size=float(min(w, h)),
        angle=np.pi / 2.0,
        direction=direction,
        aspect_ratio=float(w) / float(h),
        centroid=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
        fg_r=fg[0],
        fg_g=fg[1],
        fg_b=fg[2],
        bg_r=bg[0],
        bg_g=bg[1],
        bg_b=bg[2],
    )


def _make_fake_quad_pts(pts_arr: np.ndarray, text: str, *, fg=(0, 0, 0), bg=(255, 255, 255), direction: str = "h"):
    import types

    xs, ys = pts_arr[:, 0], pts_arr[:, 1]
    w, h = max(1, int(xs.max() - xs.min())), max(1, int(ys.max() - ys.min()))
    return types.SimpleNamespace(
        pts=pts_arr.astype(np.int32),
        text=text,
        prob=0.9,
        area=float(w * h),
        font_size=float(min(w, h)),
        angle=np.pi / 2.0,
        direction=direction,
        aspect_ratio=float(w) / float(h),
        centroid=(float(xs.mean()), float(ys.mean())),
        fg_r=fg[0],
        fg_g=fg[1],
        fg_b=fg[2],
        bg_r=bg[0],
        bg_g=bg[1],
        bg_b=bg[2],
    )


class _FakeTextBlock:
    """Minimal standalone replica of upstream TextBlock for CPU-only unit testing."""

    def __init__(self, lines, texts=None, font_size=-1, angle=0, prob=1.0, fg_color=(0, 0, 0), bg_color=(255, 255, 255), direction="auto"):
        self.lines = np.array(lines, dtype=np.int32)
        self.texts = list(texts or [])
        self.text = " ".join(t for t in self.texts if t)
        self.font_size = round(font_size)
        self.angle = angle
        self.prob = prob
        self.fg_colors = fg_color
        self.bg_colors = bg_color
        self._direction = direction

    @property
    def xyxy(self):
        return (
            int(self.lines[..., 0].min()),
            int(self.lines[..., 1].min()),
            int(self.lines[..., 0].max()),
            int(self.lines[..., 1].max()),
        )

    @property
    def direction(self):
        if self._direction == "horizontal":
            return "h"
        if self._direction == "vertical":
            return "v"
        return "auto"


def test_a2_splits_across_vertical_balloon_border_incl_indirect_merge():
    img = np.full((300, 320, 3), 255, dtype=np.uint8)
    # Continuous solid black speech-balloon border at x=142..145 (4px wide).
    img[20:280, 142:146] = 0
    # 5 dialogue lines inside bubble (x=160..282) + 1 outside SFX '아' (x=88..132).
    q_sfx = _make_fake_quad(88, 106, 132, 141, "oh", fg=(25, 25, 25))
    q_d0 = _make_fake_quad(177, 23, 265, 63, "오히려")
    q_d1 = _make_fake_quad(160, 72, 282, 110, "지금 바로")  # tiny 4px y-overlap with q_sfx!
    q_d2 = _make_fake_quad(187, 116, 255, 159, "던져")  # strong y-overlap with q_sfx -> triggers barrier!
    q_d3 = _make_fake_quad(174, 162, 269, 208, "줬으면")
    q_d4 = _make_fake_quad(194, 207, 249, 250, "해!")
    all_q = [q_d0, q_d1, q_sfx, q_d2, q_d3, q_d4]
    parent = _FakeTextBlock([q.pts for q in all_q], [q.text for q in all_q], font_size=35, fg_color=(20, 20, 20), bg_color=(255, 255, 255), direction="horizontal")

    res = _split_regions_across_barriers(img, [parent], all_q, textblock_cls=_FakeTextBlock)
    assert len(res) == 2
    by_n = sorted(res, key=lambda b: len(b.lines))
    sfx_blk, dlg_blk = by_n[0], by_n[1]
    assert len(sfx_blk.lines) == 1 and sfx_blk.text.strip() == "oh"
    assert sfx_blk.xyxy == (88, 106, 132, 141)
    assert len(dlg_blk.lines) == 5
    assert "oh" not in dlg_blk.text
    assert dlg_blk.text == "오히려 지금 바로 던져 줬으면 해!"
    assert dlg_blk.xyxy == (160, 23, 282, 250)
    assert dlg_blk.fg_colors == (0, 0, 0)
    assert dlg_blk.direction == "h"


def test_a2_splits_across_horizontal_border_and_rejects_negative_cases():
    # Positive: horizontal border between stacked lines.
    img_h = np.full((200, 200, 3), 255, dtype=np.uint8)
    img_h[95:99, 10:190] = 0
    qa = _make_fake_quad(40, 40, 150, 82, "윗줄")
    qb = _make_fake_quad(40, 110, 150, 152, "아랫줄")
    parent_h = _FakeTextBlock([qa.pts, qb.pts], [qa.text, qb.text], font_size=40, direction="horizontal")
    res_h = _split_regions_across_barriers(img_h, [parent_h], [qa, qb], textblock_cls=_FakeTextBlock)
    assert len(res_h) == 2

    # Negative 1: thin 1px line / strikethrough -> must NOT split.
    img_thin = np.full((200, 200, 3), 255, dtype=np.uint8)
    img_thin[96, 10:190] = 0
    assert len(_split_regions_across_barriers(img_thin, [parent_h], [qa, qb], textblock_cls=_FakeTextBlock)) == 1

    # Negative 1b (FIX003-R1-A02 Probe 1): thick 2px underline confined to text width (x=40..149) -> must NOT split.
    img_u2 = np.full((200, 200, 3), 255, dtype=np.uint8)
    img_u2[96:98, 40:150] = 0
    assert len(_split_regions_across_barriers(img_u2, [parent_h], [qa, qb], textblock_cls=_FakeTextBlock)) == 1

    # Negative 1c (FIX003-R1-A02 Probe 2): short vertical segment ONLY between upper pair must NOT split lower pair.
    img_short_v = np.full((260, 260, 3), 255, dtype=np.uint8)
    img_short_v[35:105, 128:132] = 0  # stops well above the lower two polygons (y=150..210)!
    q_ul = _make_fake_quad(30, 40, 110, 100, "UL")
    q_ur = _make_fake_quad(150, 40, 230, 100, "UR")
    q_ll = _make_fake_quad(30, 150, 110, 210, "LL")
    q_lr = _make_fake_quad(150, 150, 230, 210, "LR")
    parent_short = _FakeTextBlock(
        [q_ul.pts, q_ur.pts, q_ll.pts, q_lr.pts],
        ["UL", "UR", "LL", "LR"],
        font_size=30,
        direction="horizontal",
    )
    assert len(_split_regions_across_barriers(img_short_v, [parent_short], [q_ul, q_ur, q_ll, q_lr], textblock_cls=_FakeTextBlock)) == 1

    # Negative 1d: two separate narrow dark columns with a white gap must NOT be merged into one wide barrier.
    img_two_col = np.full((260, 260, 3), 255, dtype=np.uint8)
    img_two_col[10:250, 120] = 0
    img_two_col[10:250, 138] = 0
    assert len(_split_regions_across_barriers(img_two_col, [parent_short], [q_ul, q_ur, q_ll, q_lr], textblock_cls=_FakeTextBlock)) == 1

    # Negative 2: dashed/short border (< 85% coverage on two adjacent rows) -> must NOT split.
    img_dash = np.full((200, 200, 3), 255, dtype=np.uint8)
    img_dash[95:98, 40:90] = 0  # only 50/110 px (~45%)
    assert len(_split_regions_across_barriers(img_dash, [parent_h], [qa, qb], textblock_cls=_FakeTextBlock)) == 1

    # Negative 3: strongly tilted polygon (> 15 deg) -> must NOT split.
    img_v = np.full((200, 260, 3), 255, dtype=np.uint8)
    img_v[:, 128:132] = 0
    tilt_a = _make_fake_quad_pts(np.array([[40, 60], [100, 95], [85, 130], [25, 95]], dtype=np.int32), "A")
    tilt_b = _make_fake_quad(150, 70, 210, 120, "B")
    parent_t = _FakeTextBlock([tilt_a.pts, tilt_b.pts], [tilt_a.text, tilt_b.text], font_size=30, direction="horizontal")
    assert len(_split_regions_across_barriers(img_v, [parent_t], [tilt_a, tilt_b], textblock_cls=_FakeTextBlock)) == 1

    # Negative 4: intermediate polygon straddling the barrier -> must NOT split.
    q_left = _make_fake_quad(30, 60, 110, 120, "L")
    q_right = _make_fake_quad(150, 60, 230, 120, "R")
    q_mid = _make_fake_quad(100, 135, 160, 175, "MID")
    parent_m = _FakeTextBlock([q_left.pts, q_mid.pts, q_right.pts], ["L", "MID", "R"], font_size=30, direction="horizontal")
    assert len(_split_regions_across_barriers(img_v, [parent_m], [q_left, q_mid, q_right], textblock_cls=_FakeTextBlock)) == 1

    # Negative 5: curved partial arc not maintaining 2 adjacent >= 85% columns -> must NOT split.
    pil_arc = Image.new("RGB", (260, 200), (255, 255, 255))
    ImageDraw.Draw(pil_arc).arc([120, 40, 170, 140], start=120, end=240, fill=(0, 0, 0), width=2)
    img_arc = np.asarray(pil_arc)
    q_l2 = _make_fake_quad(30, 50, 108, 130, "L2")
    q_r2 = _make_fake_quad(155, 50, 230, 130, "R2")
    parent_a = _FakeTextBlock([q_l2.pts, q_r2.pts], ["L2", "R2"], font_size=30, direction="horizontal")
    assert len(_split_regions_across_barriers(img_arc, [parent_a], [q_l2, q_r2], textblock_cls=_FakeTextBlock)) == 1


def test_a3_footnote_rule_no_validator_regex_and_p005_r024_renders_full_label():
    repo = Path(__file__).resolve().parents[2]
    rules_txt = (repo / "assets" / "vi_pack" / "master_vi_rules.md").read_text(encoding="utf-8")
    assert "#### FOOTNOTES AND TRANSLATOR NOTES" in rules_txt
    for needle in ("역주", "訳注", "TL/N", "Chú thích:", "CT:", "ND:", "Chú:"):
        assert needle in rules_txt
    for sec in range(1, 21):
        assert f"### {sec}. " in rules_txt

    # Validator must NOT reject ordinary dialogue starting with "Chú:" (no hard regex added).
    req = TranslationRequest(
        request_id="req-1",
        chapter_id="chapter_01",
        artifact_sha256="a" * 64,
        source_language="KOR",
        master_rules_version="kannimy-vi-rules/v1.0",
        master_rules_sha256="b" * 64,
        knowledge_status="OK",
        regions=[TranslationRequestItem(region_id="p001-r001", page_id="p001", reading_order=0, source_text="아저씨: 뭐해?", bbox_xyxy=(0, 0, 100, 40))],
    )
    raw = (
        '{"schema_version":"kannimy-translation-response/1.0",'
        '"request_id":"req-1","artifact_sha256":"' + "a" * 64 + '",'
        '"translations":[{"region_id":"p001-r001","translation":"Chú: cháu làm gì thế?"}],'
        '"pronoun_updates":[]}'
    )
    parsed = StrictTranslationValidator.parse_and_validate(req, raw)
    assert parsed.translations[0].translation == "Chú: cháu làm gì thế?"

    # p005-r024 bbox (127x25) must fit full '*Chú thích: kẻ ngoài vòng pháp luật' at min_font_size=7.
    fr = FontRegistry(repo / "assets" / "fonts" / "registry.json")
    canvas = Image.new("RGB", (900, 2300), (255, 255, 255))
    rec = RegionRecord(
        region_id="p005-r024",
        page_id="p005",
        page_index=4,
        reading_order=23,
        bbox_xyxy=(669, 2175, 796, 2200),
        source_text="*역주)무법자",
        font_size_hint=25,
        inpaint_method="lama_large",
    )
    out_im, cnt = render_page_regions(
        canvas,
        [rec],
        {"p005-r024": "*Chú thích: kẻ ngoài vòng pháp luật"},
        fr,
        config=RenderConfig(min_font_size=7),
    )
    assert cnt == 1
    # Confirm ink rendered inside bbox.
    crop = np.asarray(out_im.crop((669, 2175, 796, 2200)))
    assert int((crop < 200).any(axis=-1).sum()) > 50


def test_a1_absorbs_1px_antialiased_fringe_gray_222_around_verified_stroke():
    # Models the p005-r010 / (1157, 1874) case where an anti-aliased pixel (gray=222) sits
    # immediately adjacent to a verified clipped stroke on pure white paper.
    img = np.full((120, 120, 3), 255, dtype=np.uint8)
    poly_m = np.zeros((120, 120), dtype=np.uint8)
    poly_m[30:60, 30:70] = 255
    eff_m = poly_m.copy()
    zeros = np.zeros((120, 120), dtype=np.uint8)
    # Core stroke clipped 4px downward (y=60..63), plus 1px AA fringe gray=222 at left edge (x=47).
    img[55:64, 48:52] = 0
    img[62, 47] = 222
    # Nearby bright paper pixel 2px away (gray=250) and farther gray=222 pixel (2px away) must stay excluded.
    img[62, 45] = 222

    comp = _complete_clipped_ink_mask(img, eff_m, poly_m, (30, 30, 70, 70), neighbors_mask=zeros, protected_mask=zeros)
    assert comp[62, 48] == 255  # clipped core ink included
    assert comp[62, 47] == 255  # 1px adjacent AA fringe gray=222 included
    assert comp[62, 45] == 0    # 2px-away pixel must NOT be pulled in
    assert comp[62, 46] == 0    # white background pixel (255) must NOT be pulled in
