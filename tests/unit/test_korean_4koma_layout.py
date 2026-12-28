"""Korean 4-koma panel ordering, semantic continuation, and score_kor spatial matching tests."""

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

