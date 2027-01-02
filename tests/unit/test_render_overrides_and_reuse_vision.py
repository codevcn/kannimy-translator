"""Unit & regression tests for TR-07 Part A: compact ink-aware fit, safe white-space expansion,
explicit source preservation overrides, and CPU-only reuse-vision."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from kannimy.contracts import PageVisionResult, RegionRecord, RegionsArtifact, TranslationResponseItem
from kannimy.local_agent.continuity import (
    ContinuityError,
    validate_completed_report,
    verify_render_overrides_on_disk,
)
from kannimy.pipeline import (
    run_continuity_export,
    run_prepare_stage,
    run_resume_stage,
    run_reuse_vision_stage,
    run_submit_stage,
    run_vision_stage,
)
from kannimy.rendering.font_registry import FontRegistry
from kannimy.rendering.layout import LayoutOverflowError
from kannimy.rendering.overrides import apply_source_preservations, load_render_overrides
from kannimy.rendering import renderer
from kannimy.rendering.renderer import RenderConfig, render_page_regions
from kannimy.workspace import compute_sha256


def _make_region(
    rid: str,
    bbox: tuple[int, int, int, int],
    *,
    text: str = "Sample",
    direction: str = "h",
    ocr_empty: bool = False,
    poly: list[list[float]] | None = None,
) -> RegionRecord:
    x1, y1, x2, y2 = bbox
    default_poly = [[[float(x1), float(y1)], [float(x2), float(y1)], [float(x2), float(y2)], [float(x1), float(y2)]]]
    return RegionRecord(
        region_id=rid,
        page_id="p001",
        page_index=0,
        reading_order=0,
        bbox_xyxy=bbox,
        polygons=[poly] if poly is not None else default_poly,
        angle=0.0,
        direction=direction,
        source_text="" if ocr_empty else text,
        ocr_empty=ocr_empty,
        ocr_confidence=None if ocr_empty else 0.99,
        bg_color_rgb=(255, 255, 255),
        fg_color_rgb=(15, 15, 15),
        inpaint_method="skipped_empty_ocr" if ocr_empty else "opencv_flat",
        translation_required=not ocr_empty,
    )


from factories import make_series


def _make_series_chapter(tmp_path: Path, *, slug: str = "tr07-s", ch_id: str = "chapter_01") -> Path:
    return make_series(
        tmp_path,
        slug=slug,
        title="TR07 Test",
        chapter_id=ch_id,
        provider="mangadex",
        provider_series_id="tr07-uuid",
        lore_text="Lore stays immutable.",
        draw_fn=lambda im: ImageDraw.Draw(im).rectangle([20, 20, 80, 60], fill=(20, 20, 20)),
    ).series_dir


@pytest.mark.parametrize("case", ["I", "⌶", "ellipsis", "border", "other_speaker", "overflow"])
def test_split_english_pronoun_join_stays_inside_the_original_balloon(case, monkeypatch):
    fonts = FontRegistry()
    config = RenderConfig(font_id="be_vietnam_pro", min_font_size=10)
    clean = Image.new("RGB", (280, 180), "white")
    source = clean.copy()
    prefix = _make_region(
        "p001-r001", (90, 36, 111, 58), text="⌶" if case == "⌶" else "I", direction="v"
    )
    body = _make_region("p001-r002", (65, 60, 135, 110), text="JUST REMEMBERED.")
    other = _make_region("p001-r003", (165, 60, 245, 110), text="REALLY?")
    body = body.model_copy(update={"reading_order": 2 if case == "⌶" else 1})
    other = other.model_copy(update={"reading_order": 1 if case == "⌶" else 2})
    regions = [prefix, body, other]
    items = {
        prefix.region_id: TranslationResponseItem(
            region_id=prefix.region_id, translation="…" if case == "ellipsis" else "Tôi", speaker="ran"
        ),
        body.region_id: TranslationResponseItem(
            region_id=body.region_id, translation="vừa nhớ ra.",
            speaker="terumi" if case == "other_speaker" else "ran",
            continues_from=prefix.region_id if case == "⌶" else None,
        ),
        other.region_id: TranslationResponseItem(region_id=other.region_id, translation="Thật à?", speaker="terumi"),
    }
    if case == "border":
        ImageDraw.Draw(source).line((65, 59, 134, 59), fill="black")
    translations = {rid: item.translation for rid, item in items.items()}
    baseline, _ = render_page_regions(clean, regions, translations, fonts, config=config, source_image=source)
    if case == "overflow":
        def fail_combined_layout(*args, **kwargs):
            assert kwargs["_fixed_boxes"] == {body.region_id}
            raise LayoutOverflowError("No fit for the combined line")

        monkeypatch.setattr(renderer, "render_page_regions", fail_combined_layout)

    meta: dict = {}
    output, count = render_page_regions(
        clean, regions, translations, fonts, config=config, source_image=source,
        render_meta_out=meta, english_translation_items=items,
    )
    assert count == meta["rendered_region_count"] == 3
    diff = np.any(np.asarray(output) != np.asarray(baseline), axis=2)
    if case in {"I", "⌶"}:
        assert meta["joined_pronoun_regions"] == [
            {"prefix_region_id": prefix.region_id, "body_region_id": body.region_id}
        ]
        assert diff[36:110, 65:135].any()
        diff[36:110, 65:135] = False
    else:
        assert "joined_pronoun_regions" not in meta
    assert not diff.any()


def test_c1_compact_ink_aware_fits_tight_vietnamese_and_still_rejects_impossible():
    freg = FontRegistry()
    cfg = RenderConfig(min_font_size=10, overflow_policy="error")
    clean = Image.new("RGB", (220, 60), (255, 255, 255))

    # 13px tall horizontal box: standard ascent+descent (13px) + pad (2px) fails, compact ink-aware succeeds at 10px!
    r_tight = _make_region("p001-r001", (10, 10, 190, 23), text="*ESSENTIALLY")
    meta: dict = {}
    out, cnt = render_page_regions(
        clean, [r_tight], {"p001-r001": "*Gập ngón tay lại"}, freg, config=cfg, render_meta_out=meta
    )
    assert cnt == 1
    assert meta["compact_fallback_regions"] == ["p001-r001"]
    assert not np.array_equal(np.asarray(clean), np.asarray(out))

    # Impossible tiny box (14x16 with wide text) MUST still raise LayoutOverflowError
    r_imp = _make_region("p001-r002", (10, 30, 24, 46), text="X")
    with pytest.raises(LayoutOverflowError):
        render_page_regions(clean, [r_imp], {"p001-r002": "Hừm rất dài"}, freg, config=cfg)


def test_recovers_shrunken_single_line_at_ocr_size_without_changing_other_text():
    fonts = FontRegistry()
    config = RenderConfig(font_id="be_vietnam_pro", min_font_size=10)
    clean = Image.new("RGB", (280, 220), "white")
    source = clean.copy()
    ImageDraw.Draw(source).line((80, 95, 87, 95), fill=(224, 224, 224))
    small = _make_region("p001-r001", (40, 60, 240, 95)).model_copy(update={"font_size_hint": 35})
    normal = _make_region("p001-r002", (40, 135, 240, 195)).model_copy(update={"font_size_hint": 35})
    translations = {small.region_id: "XIN CHÀO.", normal.region_id: "CẢM ƠN."}
    baseline, _ = render_page_regions(clean, [small, normal], translations, fonts, config=config)

    meta: dict = {}
    enlarged, _ = render_page_regions(
        clean, [small, normal], translations, fonts, config=config, source_image=source, render_meta_out=meta
    )
    (expansion,) = meta["expanded_regions"]
    assert expansion["region_id"] == small.region_id
    assert expansion["font_size_before"] < 0.8 * 35
    assert expansion["font_size_after"] == 35
    x1, y1, x2, y2 = expansion["expanded_rect_xyxy"]
    assert (x1 + x2, y1 + y2) == (40 + 240, 60 + 95)
    diff = np.any(np.asarray(enlarged) != np.asarray(baseline), axis=2)
    assert diff[y1:y2, x1:x2].any()
    diff[y1:y2, x1:x2] = False
    assert not diff.any()


@pytest.mark.parametrize(("width", "expected_size"), [(126, 31), (118, None)])
def test_font_size_recovery_uses_largest_single_line_size_above_floor(width, expected_size):
    fonts = FontRegistry()
    config = RenderConfig(font_id="be_vietnam_pro", min_font_size=10)
    image = Image.new("RGB", (280, 180), "white")
    region = _make_region("p001-r001", (55, 60, 55 + width, 98)).model_copy(update={"font_size_hint": 38})
    translations = {region.region_id: "VẬY NÊN..."}
    meta: dict = {}
    rendered, _ = render_page_regions(
        image, [region], translations, fonts, config=config, source_image=image, render_meta_out=meta
    )

    if expected_size is None:
        baseline, _ = render_page_regions(image, [region], translations, fonts, config=config)
        assert meta["expanded_regions"] == []
        assert np.array_equal(np.asarray(baseline), np.asarray(rendered))
    else:
        (expansion,) = meta["expanded_regions"]
        assert expansion["font_size_before"] < expected_size
        assert expansion["font_size_after"] == expected_size


@pytest.mark.parametrize("blocker", ["source_rim", "clean_rim", "protected_region"])
def test_font_size_recovery_keeps_original_layout_when_whitespace_is_blocked(blocker):
    fonts = FontRegistry()
    config = RenderConfig(font_id="be_vietnam_pro", min_font_size=10)
    clean = Image.new("RGB", (280, 180), "white")
    source = clean.copy()
    small = _make_region("p001-r001", (40, 60, 240, 95)).model_copy(update={"font_size_hint": 35})
    regions = [small]
    translations = {small.region_id: "XIN CHÀO."}
    if blocker == "protected_region":
        regions.append(_make_region("p001-r002", (30, 97, 250, 115), ocr_empty=True))
    else:
        image = source if blocker == "source_rim" else clean
        ImageDraw.Draw(image).line((0, 97, 279, 97), fill=(20, 20, 20))
    baseline, _ = render_page_regions(clean, regions, translations, fonts, config=config)

    meta: dict = {}
    result, _ = render_page_regions(
        clean, regions, translations, fonts, config=config, source_image=source, render_meta_out=meta
    )
    assert meta["expanded_regions"] == []
    assert np.array_equal(np.asarray(baseline), np.asarray(result))


def test_c2_safe_whitespace_expansion_checks_both_source_and_clean_and_blocks_artwork():
    freg = FontRegistry()
    cfg = RenderConfig(min_font_size=10, overflow_policy="error")
    # Small box 44x34 inside clean bright white bubble on BOTH source and clean
    clean = Image.new("RGB", (220, 220), (255, 255, 255))
    src_white = Image.new("RGB", (220, 220), (255, 255, 255))
    r = _make_region("p001-r001", (88, 93, 132, 127), text="THANK YOU.. BYE")
    meta: dict = {}
    # Force safe whitespace expansion (text that overflows 44x34 even compact, fits expanded <=24px/side)
    long_vi = "Cảm ơn bạn rất nhiều nhé!"
    out, cnt = render_page_regions(
        clean,
        [r],
        {"p001-r001": long_vi},
        freg,
        config=cfg,
        source_image=src_white,
        render_meta_out=meta,
    )
    assert cnt == 1
    assert len(meta["expanded_regions"]) == 1
    ex1, ey1, ex2, ey2 = meta["expanded_regions"][0]["expanded_rect_xyxy"]
    assert ex1 >= 88 - 24 and ey1 >= 93 - 24 and ex2 <= 132 + 24 and ey2 <= 127 + 24
    assert not np.array_equal(np.asarray(clean), np.asarray(out))

    # If artwork sits right outside the box in SOURCE (even though CLEAN looks pure white after inpaint!),
    # expansion MUST NOT overwrite artwork and must fail closed!
    src_art = Image.new("RGB", (220, 220), (255, 255, 255))
    draw = ImageDraw.Draw(src_art)
    draw.rectangle([0, 0, 220, 92], fill=(20, 20, 20))
    draw.rectangle([0, 128, 220, 220], fill=(20, 20, 20))
    draw.rectangle([0, 0, 87, 220], fill=(20, 20, 20))
    draw.rectangle([133, 0, 220, 220], fill=(20, 20, 20))
    with pytest.raises(LayoutOverflowError):
        render_page_regions(
            clean, [r], {"p001-r001": long_vi}, freg, config=cfg, source_image=src_art
        )

    # TR07-R1-A01: Light gray artwork RGB(216,216,216) right outside bbox MUST be rejected!
    src_gray = Image.new("RGB", (220, 220), (216, 216, 216))
    ImageDraw.Draw(src_gray).rectangle([88, 93, 132, 127], fill=(255, 255, 255))
    with pytest.raises(LayoutOverflowError):
        render_page_regions(
            clean, [r], {"p001-r001": long_vi}, freg, config=cfg, source_image=src_gray
        )

    # TR07-R1-A01: Bright halftone pattern (alternating 255 / 236 -> std > 5, range > 15) MUST be rejected!
    ht_arr = np.full((220, 220, 3), 255, dtype=np.uint8)
    ht_arr[::2, ::2] = 236
    ht_arr[93:127, 88:132] = 255
    with pytest.raises(LayoutOverflowError):
        render_page_regions(
            clean, [r], {"p001-r001": long_vi}, freg, config=cfg, source_image=Image.fromarray(ht_arr)
        )

    # TR07-R1-A01: Neighbor polygon within 2px clearance blocks expansion!
    r_neighbor = _make_region("p001-r002", (80, 60, 140, 91), ocr_empty=True)
    r_neighbor2 = _make_region("p001-r003", (80, 129, 140, 160), ocr_empty=True)
    r_neighbor3 = _make_region("p001-r004", (50, 90, 86, 130), ocr_empty=True)
    r_neighbor4 = _make_region("p001-r005", (134, 90, 170, 130), ocr_empty=True)
    with pytest.raises(LayoutOverflowError):
        render_page_regions(
            clean,
            [r, r_neighbor, r_neighbor2, r_neighbor3, r_neighbor4],
            {"p001-r001": long_vi},
            freg,
            config=cfg,
            source_image=src_white,
        )


def test_c3_render_overrides_validation_restoration_overlap_and_report_gate(tmp_path: Path):
    freg = FontRegistry()
    art = RegionsArtifact(
        job_id="j1",
        series_slug="s",
        chapter_id="c1",
        provider="modal",
        source_language="ENG",
        reading_direction="rtl",
        detector="default",
        ocr="48px",
        inpainter="lama_large_512px",
        precision={"lama": "bf16"},
        artifact_sha256="a" * 64,
        pages=[
            PageVisionResult(
                page_id="p001",
                page_index=0,
                source_filename="001.png",
                source_sha256="f" * 64,
                clean_filename="p001.png",
                width=200,
                height=200,
                region_count=3,
            )
        ],
        regions=[
            _make_region("p001-r001", (10, 10, 180, 90), ocr_empty=True),
            _make_region("p001-r002", (20, 50, 170, 80), text="AUTHOR: TEST"),
            _make_region("p001-r003", (20, 55, 160, 85), text="OVERLAPPING ACTIVE"),
        ],
    )

    # Reject bad override files: duplicate JSON keys, wrong hash, wrong ns, unknown region, empty region, bad reason
    bad_cases = [
        '{"schema_version":"kannimy-render-overrides/1.0","artifact_sha256":"' + "a" * 64 + '","artifact_sha256":"' + "b" * 64 + '","output_ns":"ns1","regions":[{"region_id":"p001-r002","action":"preserve_source","reason":"cover_credit","note":"x"}]}',
        json.dumps({"schema_version": "kannimy-render-overrides/1.0", "artifact_sha256": "b" * 64, "output_ns": "ns1", "regions": [{"region_id": "p001-r002", "action": "preserve_source", "reason": "cover_credit", "note": "x"}]}),
        json.dumps({"schema_version": "kannimy-render-overrides/1.0", "artifact_sha256": "a" * 64, "output_ns": "wrong", "regions": [{"region_id": "p001-r002", "action": "preserve_source", "reason": "cover_credit", "note": "x"}]}),
        json.dumps({"schema_version": "kannimy-render-overrides/1.0", "artifact_sha256": "a" * 64, "output_ns": "ns1", "regions": [{"region_id": "p001-r999", "action": "preserve_source", "reason": "cover_credit", "note": "x"}]}),
        json.dumps({"schema_version": "kannimy-render-overrides/1.0", "artifact_sha256": "a" * 64, "output_ns": "ns1", "regions": [{"region_id": "p001-r001", "action": "preserve_source", "reason": "cover_credit", "note": "x"}]}),
        json.dumps({"schema_version": "kannimy-render-overrides/1.0", "artifact_sha256": "a" * 64, "output_ns": "ns1", "regions": [{"region_id": "p001-r002", "action": "preserve_source", "reason": "bogus_reason", "note": "x"}]}),
        json.dumps({"schema_version": "kannimy-render-overrides/1.0", "artifact_sha256": "a" * 64, "output_ns": "ns1", "regions": [
            {"region_id": "p001-r002", "action": "preserve_source", "reason": "cover_credit", "note": "x"},
            {"region_id": "p001-r002", "action": "preserve_source", "reason": "cover_credit", "note": "y"},
        ]}),
    ]
    for i, raw in enumerate(bad_cases):
        p = tmp_path / f"bad_ov_{i}.json"
        p.write_text(raw, encoding="utf-8")
        with pytest.raises(ValueError):
            load_render_overrides(p, art, output_ns="ns1")

    # Valid override on p001-r002 MUST fail closed when overlapping non-preserved active p001-r003
    ov_path = tmp_path / "ov.json"
    ov_path.write_text(
        json.dumps({
            "schema_version": "kannimy-render-overrides/1.0",
            "artifact_sha256": "a" * 64,
            "output_ns": "ns1",
            "regions": [{"region_id": "p001-r002", "action": "preserve_source", "reason": "cover_credit", "note": "Keep author"}],
        }),
        encoding="utf-8",
    )
    overrides, _ = load_render_overrides(ov_path, art, output_ns="ns1")
    clean = Image.new("RGB", (200, 200), (0, 0, 0))
    src = Image.new("RGB", (200, 200), (255, 0, 0))
    with pytest.raises(ValueError, match="overlaps active non-preserved"):
        apply_source_preservations(clean, src, art.regions, overrides, source_page_sha256="c" * 64)

    # Without p001-r003 (only enclosing empty p001-r001), restoration succeeds and preserves exact source pixels!
    meta: dict = {}
    out, cnt = render_page_regions(
        clean,
        [art.regions[0], art.regions[1]],
        {"p001-r002": "TÁC GIẢ: TEST"},
        freg,
        config=RenderConfig(min_font_size=10, overflow_policy="error"),
        source_image=src,
        preserved_overrides=overrides,
        source_page_sha256="c" * 64,
        render_meta_out=meta,
    )
    assert cnt == 0
    assert meta["preserved_region_count"] == 1
    assert meta["preserved_source_regions"][0]["region_id"] == "p001-r002"
    assert tuple(out.getpixel((50, 65))) == (255, 0, 0)

    # validate_completed_report rejects preserved_region_count > 0 without valid render_overrides_sha256
    bad_rep = {
        "mode": "cpu_resume",
        "job_id": "j1",
        "provider": "modal",
        "source_integrity_verified": True,
        "artifact_integrity_verified": True,
        "errors": [],
        "page_count": 1,
        "metadata": {
            "handoff_revision_sha256": "d" * 64,
            "translated_sha256": {"p001.png": "e" * 64},
            "preserved_region_count": 1,
            "preserved_source_regions": [],
            "render_overrides_sha256": None,
        },
    }
    with pytest.raises(ContinuityError, match="render_overrides_sha256"):
        validate_completed_report(bad_rep, artifact=art, expected_page_count=1, expected_handoff_revision="d" * 64)

    # TR07-R1-A02: null audit entry and count=0 with non-empty list rejected!
    bad_null = json.loads(json.dumps(bad_rep))
    bad_null["metadata"]["render_overrides_sha256"] = "1" * 64
    bad_null["metadata"]["preserved_source_regions"] = [None]
    with pytest.raises(ContinuityError, match="non-object/null"):
        validate_completed_report(bad_null, artifact=art, expected_page_count=1, expected_handoff_revision="d" * 64)

    bad_zero = json.loads(json.dumps(bad_rep))
    bad_zero["metadata"]["preserved_region_count"] = 0
    bad_zero["metadata"]["preserved_source_regions"] = [{"region_id": "p001-r002"}]
    with pytest.raises(ContinuityError, match="preserved_region_count=0"):
        validate_completed_report(bad_zero, artifact=art, expected_page_count=1, expected_handoff_revision="d" * 64)

    # TR07-R1-A02 & TR07-R2-A01: verify_render_overrides_on_disk checks exact page_id, source_page_sha256,
    # recomputed restoration_mask_sha256, restored_pixels, missing/tampered file, and deleted metadata bypass!
    from kannimy.rendering.overrides import build_restoration_mask
    real_mask = build_restoration_mask(art.regions[1], 200, 200, expand_px=2)
    real_pixels = int(real_mask.sum())
    real_mask_sha = hashlib.sha256(np.packbits(real_mask.astype(np.uint8)).tobytes()).hexdigest()

    sdir = tmp_path / "ov_series"
    ns_dir = sdir / "output" / "c1" / "ns1"
    ns_dir.mkdir(parents=True)
    valid_audit = {
        "preserved_region_count": 1,
        "render_overrides_sha256": compute_sha256(ov_path),
        "preserved_source_regions": [{
            "region_id": "p001-r002",
            "page_id": "p001",
            "action": "preserve_source",
            "reason": "cover_credit",
            "note": "Keep author",
            "source_text": "AUTHOR: TEST",
            "source_page_sha256": "f" * 64,
            "restoration_mask_sha256": real_mask_sha,
            "restored_pixels": real_pixels,
        }],
    }
    with pytest.raises(ContinuityError, match="Missing or reparse"):
        verify_render_overrides_on_disk(sdir, "c1", art, valid_audit, output_ns="ns1")
    (ns_dir / "render_overrides.json").write_bytes(ov_path.read_bytes())
    verify_render_overrides_on_disk(sdir, "c1", art, valid_audit, output_ns="ns1")

    # Wrong page_id, wrong source_page_sha256, wrong mask hash, wrong pixel count -> ALL rejected!
    for key, bad_val in (
        ("page_id", "p999"),
        ("source_page_sha256", "0" * 64),
        ("restoration_mask_sha256", "1" * 64),
        ("restored_pixels", 999999),
    ):
        bad_aud = json.loads(json.dumps(valid_audit))
        bad_aud["preserved_source_regions"][0][key] = bad_val
        with pytest.raises(ContinuityError):
            verify_render_overrides_on_disk(sdir, "c1", art, bad_aud, output_ns="ns1")

    # TR07-R2-A02: deleting all preservation metadata from report while render_overrides.json exists -> rejected!
    with pytest.raises(ContinuityError, match="Committed render_overrides.json exists"):
        verify_render_overrides_on_disk(sdir, "c1", art, {}, output_ns="ns1")

    # Tamper note inside disk override -> SHA mismatch rejected
    tampered = json.loads(ov_path.read_text(encoding="utf-8"))
    tampered["regions"][0]["note"] = "Tampered note"
    (ns_dir / "render_overrides.json").write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ContinuityError, match="SHA-256 mismatch"):
        verify_render_overrides_on_disk(sdir, "c1", art, valid_audit, output_ns="ns1")

    # TR07-R1-A03: All pixels inside 2px-dilated restoration mask remain byte-exact after rendering neighbor!
    r_pres = _make_region("p001-r002", (20, 50, 170, 80), text="KEEP")
    r_near = _make_region("p001-r004", (20, 83, 170, 120), text="NEAR")
    ov_near = {"p001-r002": overrides["p001-r002"]}
    clean2 = Image.new("RGB", (200, 200), (255, 255, 255))
    src2 = Image.new("RGB", (200, 200), (255, 0, 0))
    out2, cnt2 = render_page_regions(
        clean2,
        [r_pres, r_near],
        {"p001-r002": "GIỮ", "p001-r004": "Gần sát"},
        freg,
        config=RenderConfig(min_font_size=10, overflow_policy="error"),
        source_image=src2,
        preserved_overrides=ov_near,
        source_page_sha256="c" * 64,
    )
    assert cnt2 == 1
    out2_arr = np.asarray(out2)
    # Entire dilated mask [48:83, 18:173] must remain pure red (255,0,0), zero ink bleed!
    assert np.all(out2_arr[48:83, 18:173] == np.array([255, 0, 0], dtype=np.uint8))


def test_c4_reuse_vision_independent_copy_and_full_downstream_flow(tmp_path: Path):
    sdir = _make_series_chapter(tmp_path)
    run_vision_stage(sdir, "chapter_01", provider="mock", output_ns="v1")
    reqs_v1 = run_prepare_stage(sdir, "chapter_01", output_ns="v1")
    resp_v1 = json.dumps({
        "schema_version": "kannimy-translation-response/1.0",
        "request_id": reqs_v1[0].request_id,
        "artifact_sha256": reqs_v1[0].artifact_sha256,
        "translations": [{"region_id": r.region_id, "translation": "Xin chào"} for r in reqs_v1[0].regions],
        "pronoun_updates": [],
    }, ensure_ascii=False)
    run_submit_stage(sdir, "chapter_01", resp_v1, output_ns="v1", request_id=reqs_v1[0].request_id)

    # Reject same namespace
    with pytest.raises(ValueError, match="must differ"):
        run_reuse_vision_stage(sdir, "chapter_01", from_ns="v1", output_ns="v1")

    res = run_reuse_vision_stage(sdir, "chapter_01", from_ns="v1", output_ns="v2")
    assert res["status"] == "REUSED" and res["incremental_gpu_cost_usd"] == 0.0

    # Refuse overwrite existing destination
    with pytest.raises(FileExistsError):
        run_reuse_vision_stage(sdir, "chapter_01", from_ns="v1", output_ns="v2")

    v1_dir = sdir / "output" / "chapter_01" / "v1"
    v2_dir = sdir / "output" / "chapter_01" / "v2"
    # Must NOT copy handoff/, translated/, test_report.json, or _jobs_ledger.json
    assert not (v2_dir / "handoff").exists()
    assert not (v2_dir / "translated").exists()
    assert not (v2_dir / "_jobs_ledger.json").exists()
    assert (v2_dir / "vision_reuse.json").is_file()
    # Independent file copies (different inode, no symlink)
    assert not (v2_dir / "regions.json").is_symlink()
    assert os.stat(v1_dir / "regions.json").st_ino != os.stat(v2_dir / "regions.json").st_ino

    # Full prepare -> submit -> resume -> continuity-export works on reused namespace v2
    reqs_v2 = run_prepare_stage(sdir, "chapter_01", output_ns="v2")
    resp_v2 = json.dumps({
        "schema_version": "kannimy-translation-response/1.0",
        "request_id": reqs_v2[0].request_id,
        "artifact_sha256": reqs_v2[0].artifact_sha256,
        "translations": [{"region_id": r.region_id, "translation": "Chào bạn"} for r in reqs_v2[0].regions],
        "pronoun_updates": [],
    }, ensure_ascii=False)
    run_submit_stage(sdir, "chapter_01", resp_v2, output_ns="v2", request_id=reqs_v2[0].request_id)
    rep_v2 = run_resume_stage(sdir, "chapter_01", output_ns="v2")
    assert rep_v2.metadata["reused_vision"]["source_output_ns"] == "v1"
    assert rep_v2.metadata["reused_vision"]["incremental_gpu_cost_usd"] == 0.0
    exp = run_continuity_export(
        sdir, "chapter_01", output_ns="v2", out_path=v2_dir / "continuity.json", allow_mock_for_test=True
    )
    assert exp["status"] == "OK"


def test_c4_reuse_vision_hardening_reparse_ledger_masks_and_failure_cleanup(tmp_path: Path, monkeypatch):
    import shutil
    import kannimy.pipeline as pl

    sdir = _make_series_chapter(tmp_path, slug="tr07-h")
    run_vision_stage(sdir, "chapter_01", provider="mock", output_ns="v1")

    # Reject invalid/traversal namespaces and Windows reserved names / trailing dot (TR07-R2-O01)
    for bad_ns in ("../chapter_02", "a/b", ".hidden", "v1\\x", "", "CON", "nul", "v1."):
        with pytest.raises(ValueError, match="Invalid"):
            run_reuse_vision_stage(sdir, "chapter_01", from_ns=bad_ns, output_ns="v2")
        with pytest.raises(ValueError, match="Invalid"):
            run_reuse_vision_stage(sdir, "chapter_01", from_ns="v1", output_ns=bad_ns)

    # TR07-R1-A04: Reject reparse/alias BEFORE resolve_output_path()
    raw_src = sdir / "output" / "chapter_01" / "v1"
    orig_is_reparse = pl._is_reparse_point
    monkeypatch.setattr(
        pl,
        "_is_reparse_point",
        lambda p: True if os.path.normcase(str(p)) == os.path.normcase(str(raw_src)) else orig_is_reparse(p),
    )
    with pytest.raises(Exception, match="symlink/junction"):
        run_reuse_vision_stage(sdir, "chapter_01", from_ns="v1", output_ns="v2")
    assert not (sdir / "output" / "chapter_01" / "v2").exists()
    monkeypatch.setattr(pl, "_is_reparse_point", orig_is_reparse)

    # TR07-R1-A05: Non-mock ledger checks (bad provider / missing / wrong logical_job_key)
    art_path = raw_src / "regions.json"
    art_raw = json.loads(art_path.read_text(encoding="utf-8"))
    art_raw["provider"] = "modal"
    from kannimy.vision.regions import compute_artifact_sha256
    art_obj = RegionsArtifact.model_validate(art_raw)
    art_obj = art_obj.model_copy(update={"artifact_sha256": compute_artifact_sha256(art_obj)})
    art_path.write_text(art_obj.model_dump_json(indent=2), encoding="utf-8")
    snap_path = raw_src / "input_snapshot.json"
    snap_raw = json.loads(snap_path.read_text(encoding="utf-8"))
    snap_raw["artifact_sha256"] = art_obj.artifact_sha256
    snap_path.write_text(json.dumps(snap_raw), encoding="utf-8")

    # TR07-R2-A04: Missing vision_meta.json on non-mock fails closed
    vmeta_p = raw_src / "vision_meta.json"
    if vmeta_p.exists():
        vmeta_p.unlink()
    ledger_p = raw_src / "_jobs_ledger.json"
    ledger_p.write_text(json.dumps({
        art_obj.job_id: {"status": "COMPLETED", "provider": "modal", "logical_job_key": snap_raw["logical_job_key"]}
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Missing required vision_meta.json"):
        run_reuse_vision_stage(sdir, "chapter_01", from_ns="v1", output_ns="v2")

    # Missing provider in vision_meta.json on non-mock fails closed
    vmeta_p.write_text(json.dumps({"job_id": art_obj.job_id, "artifact_sha256": art_obj.artifact_sha256}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing required provider"):
        run_reuse_vision_stage(sdir, "chapter_01", from_ns="v1", output_ns="v2")

    # Missing ledger fails closed (with historical vision_meta.json omitting output_namespace!)
    vmeta_p.write_text(json.dumps({"job_id": art_obj.job_id, "artifact_sha256": art_obj.artifact_sha256, "provider": "modal"}), encoding="utf-8")
    if ledger_p.exists():
        ledger_p.unlink()
    with pytest.raises(RuntimeError, match="_jobs_ledger.json"):
        run_reuse_vision_stage(sdir, "chapter_01", from_ns="v1", output_ns="v2")

    # TR07-R2-A04: Missing logical_job_key in ledger fails closed
    ledger_p.write_text(json.dumps({
        art_obj.job_id: {"status": "COMPLETED", "provider": "modal"}
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing required logical_job_key"):
        run_reuse_vision_stage(sdir, "chapter_01", from_ns="v1", output_ns="v2")

    # Wrong logical_job_key fails closed
    ledger_p.write_text(json.dumps({
        art_obj.job_id: {"status": "COMPLETED", "provider": "modal", "logical_job_key": "wrong/key"}
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="logical_job_key"):
        run_reuse_vision_stage(sdir, "chapter_01", from_ns="v1", output_ns="v2")

    # Bad vision_meta.json fails closed
    ledger_p.write_text(json.dumps({
        art_obj.job_id: {"status": "COMPLETED", "provider": "modal", "logical_job_key": snap_raw["logical_job_key"]}
    }), encoding="utf-8")
    vmeta_p.write_text(json.dumps({"job_id": "wrong-job", "artifact_sha256": art_obj.artifact_sha256, "provider": "modal"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="vision_meta.json job_id"):
        run_reuse_vision_stage(sdir, "chapter_01", from_ns="v1", output_ns="v2")

    # TR07-R2-A03: Declared mask traversal ('../unrelated.txt') with valid SHA-256 and missing mask_sha256 -> rejected!
    unrelated = raw_src / "unrelated.txt"
    unrelated.write_text("not a mask", encoding="utf-8")
    unrel_sha = compute_sha256(unrelated)
    vmeta_p.write_text(json.dumps({"job_id": art_obj.job_id, "artifact_sha256": art_obj.artifact_sha256, "provider": "modal"}), encoding="utf-8")
    art_obj.pages[0].mask_filename = "../unrelated.txt"
    art_obj.pages[0].mask_sha256 = unrel_sha
    art_obj = art_obj.model_copy(update={"artifact_sha256": compute_artifact_sha256(art_obj)})
    art_path.write_text(art_obj.model_dump_json(indent=2), encoding="utf-8")
    snap_raw["artifact_sha256"] = art_obj.artifact_sha256
    snap_path.write_text(json.dumps(snap_raw), encoding="utf-8")
    vmeta_p.write_text(json.dumps({"job_id": art_obj.job_id, "artifact_sha256": art_obj.artifact_sha256, "provider": "modal"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe path characters|Invalid"):
        run_reuse_vision_stage(sdir, "chapter_01", from_ns="v1", output_ns="v2")

    art_obj.pages[0].mask_filename = "p001_mask.png"
    art_obj.pages[0].mask_sha256 = None
    art_obj = art_obj.model_copy(update={"artifact_sha256": compute_artifact_sha256(art_obj)})
    art_path.write_text(art_obj.model_dump_json(indent=2), encoding="utf-8")
    snap_raw["artifact_sha256"] = art_obj.artifact_sha256
    snap_path.write_text(json.dumps(snap_raw), encoding="utf-8")
    vmeta_p.write_text(json.dumps({"job_id": art_obj.job_id, "artifact_sha256": art_obj.artifact_sha256, "provider": "modal"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="without valid mask_sha256"):
        run_reuse_vision_stage(sdir, "chapter_01", from_ns="v1", output_ns="v2")

    # Valid vision_meta.json (omitting output_namespace like historical schema) + declared mask integrity check
    mask_dir = raw_src / "masks"
    mask_dir.mkdir(exist_ok=True)
    mfile = mask_dir / "p001_mask.png"
    Image.new("L", (240, 320), 0).save(mfile, format="PNG")
    good_msha = compute_sha256(mfile)
    art_obj.pages[0].mask_filename = "p001_mask.png"
    art_obj.pages[0].mask_sha256 = "0" * 64
    art_obj = art_obj.model_copy(update={"artifact_sha256": compute_artifact_sha256(art_obj)})
    art_path.write_text(art_obj.model_dump_json(indent=2), encoding="utf-8")
    snap_raw["artifact_sha256"] = art_obj.artifact_sha256
    snap_path.write_text(json.dumps(snap_raw), encoding="utf-8")
    vmeta_p.write_text(json.dumps({"job_id": art_obj.job_id, "artifact_sha256": art_obj.artifact_sha256, "provider": "modal"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="mask SHA-256 mismatch"):
        run_reuse_vision_stage(sdir, "chapter_01", from_ns="v1", output_ns="v2")

    # Fix mask hash -> inject copy failure -> temp staging dir cleaned & destination untouched
    art_obj.pages[0].mask_sha256 = good_msha
    art_obj = art_obj.model_copy(update={"artifact_sha256": compute_artifact_sha256(art_obj)})
    art_path.write_text(art_obj.model_dump_json(indent=2), encoding="utf-8")
    snap_raw["artifact_sha256"] = art_obj.artifact_sha256
    snap_path.write_text(json.dumps(snap_raw), encoding="utf-8")
    vmeta_p.write_text(json.dumps({"job_id": art_obj.job_id, "artifact_sha256": art_obj.artifact_sha256, "provider": "modal"}), encoding="utf-8")

    orig_copy = shutil.copyfile
    calls = {"n": 0}
    def flaky_copy(src, dst):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("injected copy failure")
        return orig_copy(src, dst)
    monkeypatch.setattr(shutil, "copyfile", flaky_copy)
    with pytest.raises(OSError, match="injected copy failure"):
        run_reuse_vision_stage(sdir, "chapter_01", from_ns="v1", output_ns="v2")
    monkeypatch.setattr(shutil, "copyfile", orig_copy)
    assert not (sdir / "output" / "chapter_01" / "v2").exists()
    assert not list((sdir / "output" / "chapter_01").glob(".reuse_tmp_*"))

    # Clean run now succeeds with non-mock ledger + mask copied & verified
    res = run_reuse_vision_stage(sdir, "chapter_01", from_ns="v1", output_ns="v2")
    assert res["status"] == "REUSED"
    assert (sdir / "output" / "chapter_01" / "v2" / "masks" / "p001_mask.png").is_file()
