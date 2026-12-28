"""Rare comic punctuation borrowing and .env KANNIMY_DEFAULT_FONT precedence tests."""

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
from font_test_helpers import _blank_glyph_keep_cmap, _bundled_regular_ttf, _strip_cmap_chars


def test_borrow_rare_comic_punctuation_verify_add_list_and_render_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("fontTools")
    from PIL import ImageDraw, ImageFont
    from kannimy.rendering.font_registry import BORROWABLE_COMIC_PUNCT, verify_font_vietnamese_coverage
    from kannimy.rendering.layout import (
        draw_text_runs,
        render_compact_ink_aware_layer,
        split_text_font_runs,
    )

    uf_dir = tmp_path / "uf_borrow"
    monkeypatch.delenv("KANNIMY_DEFAULT_FONT", raising=False)

    two_missing = tmp_path / "ComicTwoMissing.ttf"
    _strip_cmap_chars(_bundled_regular_ttf(), two_missing, "—–", rename_family="ComicTwoMissing")

    all_seven_missing = tmp_path / "ComicSevenMissing.ttf"
    _strip_cmap_chars(
        _bundled_regular_ttf(), all_seven_missing, "".join(BORROWABLE_COMIC_PUNCT), rename_family="ComicSevenMissing"
    )

    # Strict 218-char report stays False, while accepted_with_fallback is True.
    cov2 = verify_font_vietnamese_coverage(two_missing)
    assert cov2.passed is False
    assert cov2.accepted_with_fallback is True
    assert cov2.required_missing == []
    assert cov2.borrowed_punct == ["—", "–"]

    # Read-only verify accepts all 7 missing rare punctuation glyphs without creating storage.
    v7 = validate_custom_font_file(all_seven_missing)
    assert v7["ok"] is True
    assert v7["required_coverage_ratio"] == 1.0
    assert v7["borrowed_chars"] == list(BORROWABLE_COMIC_PUNCT)
    assert v7["borrowed_from_font_id"] == "be_vietnam_pro"
    assert v7["warnings"]
    assert not uf_dir.exists()

    # Install font missing '—' and '–'; confirm registry pins be_vietnam_pro as fallback.
    added = add_user_font(two_missing, font_id="comic_two", user_fonts_dir=uf_dir)
    assert added["status"] == "OK"
    assert added["borrowed_chars"] == ["—", "–"]
    assert added["borrowed_from_font_id"] == "be_vietnam_pro"
    assert added["required_coverage_ratio"] == 1.0
    assert added["coverage_ratio"] < 1.0
    assert added["warnings"]

    saved_reg = json.loads((uf_dir / "registry.json").read_text(encoding="utf-8"))
    assert saved_reg["fonts"]["comic_two"]["fallback_ids"] == ["be_vietnam_pro"]
    assert saved_reg["fonts"]["comic_two"]["borrowed_chars"] == {"regular": ["—", "–"]}

    listed = list_fonts(user_fonts_dir=uf_dir)
    item = next(x for x in listed["fonts"] if x["font_id"] == "comic_two")
    assert item["borrowed_chars"] == {"regular": ["—", "–"]}
    assert item["fallback_ids"] == ["be_vietnam_pro"]

    # Confirm per-run plan borrows ONLY missing punctuation and preserves primary font elsewhere.
    reg = FontRegistry(user_fonts_dir=uf_dir)
    pid, overrides, used = reg.resolve_text_font_plan("Xin chào — bạn khỏe – nhé!", font_id="comic_two")
    assert pid == "comic_two"
    assert overrides == {"—": "be_vietnam_pro", "–": "be_vietnam_pro"}
    assert used == ("—", "–")
    runs = split_text_font_runs("Xin chào — bạn", pid, overrides)
    assert runs == [("Xin chào ", "comic_two"), ("—", "be_vietnam_pro"), (" bạn", "comic_two")]

    # Confirm non-borrowable missing glyph still fails closed even with fallback_ids=['be_vietnam_pro'].
    with pytest.raises(FontRegistryError, match="Unsupported glyph"):
        reg.resolve_text_font_plan("Xin chào あ", font_id="comic_two")

    # Confirm baseline alignment + 2-pass stroke drawing produce crisp non-empty pixels.
    f_primary, _, _ = reg.load_pillow_font(28, font_id="comic_two")
    f_bvp, _, _ = reg.load_pillow_font(28, font_id="be_vietnam_pro")
    img_multi = Image.new("RGBA", (280, 72), (0, 0, 0, 0))
    draw_text_runs(
        ImageDraw.Draw(img_multi),
        (10, 12),
        "A—B",
        "comic_two",
        {"comic_two": f_primary, "be_vietnam_pro": f_bvp},
        {"—": "be_vietnam_pro"},
        fill=(250, 250, 250, 255),
        stroke_width=2,
        stroke_fill=(15, 15, 15, 255),
    )
    arr = np.asarray(img_multi)
    assert (arr[..., 3] > 0).any()
    # Both fill (bright) and stroke (dark) pixels must exist on the rendered line.
    assert np.any((arr[..., 0] >= 240) & (arr[..., 3] == 255))
    assert np.any((arr[..., 0] <= 25) & (arr[..., 3] == 255))

    # End-to-end render across straight, tilted OBB, vertical 90°, and overlapping safe_rect.
    clean = Image.new("RGB", (520, 420), (255, 255, 255))
    regions = [
        RegionRecord(
            region_id="p001-r001", page_id="p001", page_index=0, reading_order=0,
            bbox_xyxy=(20, 20, 260, 110), source_text="Hello", font_size_hint=24,
        ),
        RegionRecord(
            region_id="p001-r002", page_id="p001", page_index=0, reading_order=1,
            bbox_xyxy=(280, 30, 490, 130), source_text="Tilted", angle=12.0,
            polygons=[[[285, 50], [480, 30], [485, 105], [290, 125]]],
        ),
        RegionRecord(
            region_id="p001-r003", page_id="p001", page_index=0, reading_order=2,
            bbox_xyxy=(25, 150, 58, 360), source_text="Vert", direction="v",
        ),
        RegionRecord(
            region_id="p001-r004", page_id="p001", page_index=0, reading_order=3,
            bbox_xyxy=(120, 180, 330, 260), source_text="A",
        ),
        RegionRecord(
            region_id="p001-r005", page_id="p001", page_index=0, reading_order=4,
            bbox_xyxy=(300, 210, 490, 300), source_text="B",
        ),
    ]
    tx = {
        "p001-r001": "Thật sự — không thể tin!",
        "p001-r002": "Này – đợi chút!",
        "p001-r003": "Khoan — đã!",
        "p001-r004": "Được rồi — đi thôi!",
        "p001-r005": "Ừ – nhớ cẩn thận!",
    }
    meta: dict[str, object] = {}
    out_img, count = render_page_regions(clean, regions, tx, reg, config=RenderConfig(font_id="comic_two", min_font_size=10), render_meta_out=meta)
    assert count == 5
    assert meta["font_borrowed_chars"] == ["–", "—"]
    assert (np.asarray(out_img)[20:110, 20:260] < 240).any()

    # Compact ink-aware path also handles borrowed punctuation cleanly.
    compact = render_compact_ink_aware_layer(
        "Đi — về!",
        90,
        24,
        reg,
        font_id="comic_two",
        preferred_size=16,
        min_font_size=10,
        padding_px=2,
        char_font_overrides={"—": "be_vietnam_pro"},
    )
    assert compact is not None
    assert (np.asarray(compact[0])[..., 3] > 0).any()

    # Verify shifted primary font metrics align baseline strictly to primary_ascent.
    class _ShiftedFont:
        def __init__(self, inner: ImageFont.FreeTypeFont, delta: int) -> None:
            self._inner = inner
            self._delta = delta

        def getmetrics(self) -> tuple[int, int]:
            a, d = self._inner.getmetrics()
            return (a - self._delta, d)

        def getlength(self, text: str) -> float:
            return self._inner.getlength(text)

    class _SpyDraw:
        def __init__(self) -> None:
            self.calls: list[tuple[tuple[int, int], str]] = []

        def text(self, xy, text, **kwargs):
            self.calls.append((xy, text))

    spy = _SpyDraw()
    draw_text_runs(
        spy,  # type: ignore[arg-type]
        (10, 20),
        "A—",
        "comic_two",
        {"comic_two": _ShiftedFont(f_primary, 4), "be_vietnam_pro": f_bvp},  # type: ignore[dict-item]
        {"—": "be_vietnam_pro"},
        fill=(0, 0, 0, 255),
    )
    # Primary ascent is 4px lower than BVP ascent -> borrowed run shifts up by 4px to match baseline.
    assert spy.calls[0][0][1] == 20
    assert spy.calls[1][0][1] == 16


def test_borrow_still_rejects_missing_vietnamese_or_ascii_and_handles_broken_cmap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("fontTools")
    uf_dir = tmp_path / "uf_strict"
    monkeypatch.delenv("KANNIMY_DEFAULT_FONT", raising=False)

    # Missing Vietnamese letter 'đ' -> MUST still be rejected.
    miss_vi = tmp_path / "MissingD.ttf"
    _strip_cmap_chars(_bundled_regular_ttf(), miss_vi, "đ—", rename_family="MissingD")
    res_vi = add_user_font(miss_vi, user_fonts_dir=uf_dir)
    assert res_vi["status"] == "REJECTED"
    assert res_vi["reason_code"] == "missing_vietnamese_glyphs"
    assert "đ" in res_vi["required_missing_chars"]
    assert "—" in res_vi["borrowed_chars"]
    assert res_vi["active_default_font_id"] == "be_vietnam_pro"
    assert not uf_dir.exists()

    # Missing basic ASCII hyphen '-' -> MUST still be rejected.
    miss_ascii = tmp_path / "MissingHyphen.ttf"
    _strip_cmap_chars(_bundled_regular_ttf(), miss_ascii, "-", rename_family="MissingHyphen")
    res_ascii = add_user_font(miss_ascii, user_fonts_dir=uf_dir)
    assert res_ascii["status"] == "REJECTED"
    assert res_ascii["reason_code"] == "missing_vietnamese_glyphs"
    assert "-" in res_ascii["required_missing_chars"]

    # Blank outline kept in cmap for '—' -> detected by render check during add AND runtime.
    blank_em = tmp_path / "BlankEmDash.ttf"
    _blank_glyph_keep_cmap(_bundled_regular_ttf(), blank_em, "—", rename_family="BlankEmDash")
    added = add_user_font(blank_em, font_id="blank_em", user_fonts_dir=uf_dir)
    assert added["status"] == "OK"
    assert added["borrowed_chars"] == ["—"]

    # Even if a legacy registry entry omits fallback_ids & borrowed_chars, runtime still borrows safely.
    reg_path = uf_dir / "registry.json"
    raw = json.loads(reg_path.read_text(encoding="utf-8"))
    raw["fonts"]["blank_em"]["fallback_ids"] = []
    raw["fonts"]["blank_em"].pop("borrowed_chars", None)
    reg_path.write_text(json.dumps(raw), encoding="utf-8")
    legacy_reg = FontRegistry(user_fonts_dir=uf_dir)
    pid, ov, used = legacy_reg.resolve_text_font_plan("Khoan — nhé!", font_id="blank_em")
    assert pid == "blank_em"
    assert ov == {"—": "be_vietnam_pro"}
    assert used == ("—",)


def test_borrow_malformed_registry_and_unavailable_builtin_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("fontTools")
    uf_dir = tmp_path / "uf_bad_borrow"
    monkeypatch.delenv("KANNIMY_DEFAULT_FONT", raising=False)
    src = tmp_path / "Good.ttf"
    shutil.copyfile(_bundled_regular_ttf(), src)
    added = add_user_font(src, font_id="good_font", user_fonts_dir=uf_dir)
    assert added["status"] == "OK"

    # Malformed borrowed_chars containing non-borrowable Vietnamese letter 'đ'.
    reg_path = uf_dir / "registry.json"
    raw = json.loads(reg_path.read_text(encoding="utf-8"))
    raw["fonts"]["good_font"]["borrowed_chars"] = {"regular": ["đ"]}
    reg_path.write_text(json.dumps(raw), encoding="utf-8")

    safe_reg = FontRegistry(user_fonts_dir=uf_dir)
    assert safe_reg.default_font_id == "be_vietnam_pro"
    assert safe_reg.default_fallback_notice is not None

    refused = add_user_font(src, font_id="good_font", user_fonts_dir=uf_dir)
    assert refused["status"] == "REJECTED"
    assert refused["reason_code"] == "registry_corrupt"

    # Simulated built-in fallback missing '—' -> verify and add reject cleanly with builtin_fallback_unavailable.
    broken_builtin_ttf = tmp_path / "BrokenBuiltin.ttf"
    _strip_cmap_chars(_bundled_regular_ttf(), broken_builtin_ttf, "—", rename_family="BrokenBuiltin")
    broken_sha = hashlib.sha256(broken_builtin_ttf.read_bytes()).hexdigest()
    broken_builtin_reg = tmp_path / "broken_builtin_registry.json"
    broken_builtin_reg.write_text(
        json.dumps(
            {
                "schema_version": "kannimy-font-registry/1.0",
                "default_font_id": "be_vietnam_pro",
                "fonts": {
                    "be_vietnam_pro": {
                        "family": "Be Vietnam Pro",
                        "license": "SIL OFL 1.1",
                        "weights": {"regular": broken_builtin_ttf.name},
                        "sha256": {"regular": broken_sha},
                        "fallback_ids": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    v_res = validate_custom_font_file(broken_builtin_ttf, builtin_registry_path=broken_builtin_reg)
    assert v_res["ok"] is False
    assert v_res["reason_code"] == "builtin_fallback_unavailable"
    a_res = add_user_font(
        broken_builtin_ttf,
        font_id="cand_fb",
        user_fonts_dir=tmp_path / "uf_fb_fail",
        builtin_registry_path=broken_builtin_reg,
    )
    assert a_res["status"] == "REJECTED"
    assert a_res["reason_code"] == "builtin_fallback_unavailable"
    # Tampered built-in file during render with borrowed glyph must fail closed.
    tampered_dir = tmp_path / "uf_tampered_bvp"
    ok_added = add_user_font(broken_builtin_ttf, font_id="cand_ok", user_fonts_dir=tampered_dir)
    assert ok_added["status"] == "OK"
    good_bvp_copy = tmp_path / "GoodBvpCopy.ttf"
    shutil.copyfile(_bundled_regular_ttf(), good_bvp_copy)
    tampered_reg_json = tmp_path / "tampered_builtin_registry.json"
    good_sha = hashlib.sha256(good_bvp_copy.read_bytes()).hexdigest()
    good_bvp_copy.write_bytes(good_bvp_copy.read_bytes() + b"\x00")
    tampered_reg_json.write_text(
        json.dumps(
            {
                "schema_version": "kannimy-font-registry/1.0",
                "default_font_id": "be_vietnam_pro",
                "fonts": {
                    "be_vietnam_pro": {
                        "family": "Be Vietnam Pro",
                        "license": "SIL OFL 1.1",
                        "weights": {"regular": good_bvp_copy.name},
                        "sha256": {"regular": good_sha},
                        "fallback_ids": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    t_reg = FontRegistry(registry_path=tampered_reg_json, user_fonts_dir=tampered_dir)
    with pytest.raises(FontRegistryError, match="SHA-256 mismatch"):
        render_page_regions(
            Image.new("RGB", (260, 100), (255, 255, 255)),
            [
                RegionRecord(
                    region_id="p001-r001", page_id="p001", page_index=0, reading_order=0,
                    bbox_xyxy=(10, 10, 240, 90), source_text="Hi",
                )
            ],
            {"p001-r001": "Xin chào — bạn!"},
            t_reg,
            config=RenderConfig(font_id="cand_ok", min_font_size=10, verify_sha256=True),
        )


def test_borrow_r1_integrity_bypasses_and_two_pass_stroke_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("fontTools")
    from kannimy.rendering.layout import draw_text_runs

    monkeypatch.delenv("KANNIMY_DEFAULT_FONT", raising=False)
    uf_dir = tmp_path / "uf_r1_fixes"

    # Real TTF missing '—' and '–' (needs borrowing from built-in fallback).
    ww_like = tmp_path / "TwoMissing.ttf"
    _strip_cmap_chars(_bundled_regular_ttf(), ww_like, "—–", rename_family="TwoMissing")

    # Install a valid working custom font first to confirm rejected adds preserve it.
    prior_ttf = tmp_path / "PriorGood.ttf"
    shutil.copyfile(_bundled_regular_ttf(), prior_ttf)
    prior_added = add_user_font(prior_ttf, font_id="prior_ok", user_fonts_dir=uf_dir)
    assert prior_added["status"] == "OK"
    reg_before = (uf_dir / "registry.json").read_text(encoding="utf-8")

    # 1) Built-in fallback with 1 extra byte appended (still opens/renders fine, SHA-256 wrong).
    bvp_appended = tmp_path / "BvpAppended.ttf"
    orig_bytes = _bundled_regular_ttf().read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()
    bvp_appended.write_bytes(orig_bytes + b"\x00")
    bad_sha_builtin_reg = tmp_path / "bad_sha_builtin.json"
    bad_sha_builtin_reg.write_text(
        json.dumps(
            {
                "schema_version": "kannimy-font-registry/1.0",
                "default_font_id": "be_vietnam_pro",
                "fonts": {
                    "be_vietnam_pro": {
                        "family": "Be Vietnam Pro",
                        "license": "SIL OFL 1.1",
                        "weights": {"regular": bvp_appended.name},
                        "sha256": {"regular": orig_sha},
                        "fallback_ids": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    v_bad = validate_custom_font_file(ww_like, builtin_registry_path=bad_sha_builtin_reg)
    assert v_bad["ok"] is False
    assert v_bad["reason_code"] == "builtin_fallback_unavailable"
    assert v_bad["warnings"] == []
    assert v_bad["borrowed_from_font_id"] is None

    a_bad = add_user_font(
        ww_like,
        font_id="should_not_add",
        user_fonts_dir=uf_dir,
        builtin_registry_path=bad_sha_builtin_reg,
    )
    assert a_bad["status"] == "REJECTED"
    assert a_bad["reason_code"] == "builtin_fallback_unavailable"
    assert (uf_dir / "registry.json").read_text(encoding="utf-8") == reg_before
    assert not (uf_dir / "files" / "should_not_add").exists()

    # bold -> regular fallback on tampered built-in fallback MUST also reject at add.
    a_bold_bad = add_user_font(
        ww_like,
        font_id="should_not_add_bold",
        weight="bold",
        user_fonts_dir=uf_dir,
        builtin_registry_path=bad_sha_builtin_reg,
    )
    assert a_bold_bad["status"] == "REJECTED"
    assert a_bold_bad["reason_code"] == "builtin_fallback_unavailable"
    assert (uf_dir / "registry.json").read_text(encoding="utf-8") == reg_before

    # 2) Built-in fallback missing valid 64-hex SHA-256 (empty/omitted).
    no_sha_builtin_reg = tmp_path / "no_sha_builtin.json"
    no_sha_builtin_reg.write_text(
        json.dumps(
            {
                "schema_version": "kannimy-font-registry/1.0",
                "default_font_id": "be_vietnam_pro",
                "fonts": {
                    "be_vietnam_pro": {
                        "family": "Be Vietnam Pro",
                        "license": "SIL OFL 1.1",
                        "weights": {"regular": bvp_appended.name},
                        "sha256": {},
                        "fallback_ids": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    v_nosha = validate_custom_font_file(ww_like, builtin_registry_path=no_sha_builtin_reg)
    assert v_nosha["ok"] is False
    assert v_nosha["reason_code"] == "builtin_fallback_unavailable"
    a_nosha = add_user_font(
        ww_like,
        font_id="should_not_add_nosha",
        user_fonts_dir=uf_dir,
        builtin_registry_path=no_sha_builtin_reg,
    )
    assert a_nosha["status"] == "REJECTED"
    assert a_nosha["reason_code"] == "builtin_fallback_unavailable"

    # 3) Primary user font tampered to lose non-borrowable 'A' -> MUST fail SHA-256 BEFORE whole-region fallback.
    uf_tamper = tmp_path / "uf_primary_tamper"
    ok_pri = add_user_font(ww_like, font_id="pri_font", user_fonts_dir=uf_tamper)
    assert ok_pri["status"] == "OK"
    stored_pri = Path(ok_pri["stored_path"])
    _strip_cmap_chars(stored_pri, stored_pri, "A", rename_family="TamperedNoA")
    tamper_reg = FontRegistry(user_fonts_dir=uf_tamper)
    with pytest.raises(FontRegistryError, match="SHA-256 mismatch"):
        tamper_reg.resolve_text_font_plan("A — B", font_id="pri_font", weight="regular")
    # Also covers bold -> regular fallback on the tampered primary font.
    with pytest.raises(FontRegistryError, match="SHA-256 mismatch"):
        tamper_reg.resolve_text_font_plan("A — B", font_id="pri_font", weight="bold")
    with pytest.raises(FontRegistryError, match="SHA-256 mismatch"):
        render_page_regions(
            Image.new("RGB", (260, 100), (255, 255, 255)),
            [
                RegionRecord(
                    region_id="p001-r001", page_id="p001", page_index=0, reading_order=0,
                    bbox_xyxy=(10, 10, 240, 90), source_text="A",
                )
            ],
            {"p001-r001": "A — B"},
            tamper_reg,
            config=RenderConfig(font_id="pri_font", min_font_size=10, verify_sha256=True),
        )

    # 4) Whole-region fallback candidate with blank-outline '—' kept in cmap MUST be rejected.
    blank_fb = tmp_path / "BlankFb.ttf"
    _blank_glyph_keep_cmap(_bundled_regular_ttf(), blank_fb, "—", rename_family="BlankFb")
    no_a_pri = tmp_path / "NoAPri.ttf"
    _strip_cmap_chars(_bundled_regular_ttf(), no_a_pri, "A", rename_family="NoAPri")
    from kannimy.rendering.font_registry import FontEntry

    chain_reg = FontRegistry(include_user_fonts=False)
    chain_reg.register(
        FontEntry(
            font_id="blank_fb",
            family="BlankFb",
            license="TEST",
            weights={"regular": blank_fb},
            sha256={"regular": hashlib.sha256(blank_fb.read_bytes()).hexdigest()},
            source="runtime",
        )
    )
    chain_reg.register(
        FontEntry(
            font_id="no_a_pri",
            family="NoAPri",
            license="TEST",
            weights={"regular": no_a_pri},
            sha256={"regular": hashlib.sha256(no_a_pri.read_bytes()).hexdigest()},
            fallback_ids=("blank_fb",),
            source="runtime",
        )
    )
    with pytest.raises(FontRegistryError, match="Unsupported glyph"):
        chain_reg.resolve_text_font_plan("A —", font_id="no_a_pri")

    # 5) O01: Verify strict 2-pass stroke order (ALL stroke calls strictly precede ALL fill calls).
    ok_reg = FontRegistry(user_fonts_dir=uf_dir)
    f_p, _, _ = ok_reg.load_pillow_font(28, font_id="be_vietnam_pro")
    recorded_calls: list[tuple[int, str]] = []

    class _StrokeOrderSpy:
        def text(self, xy, text, **kwargs):
            recorded_calls.append((int(kwargs.get("stroke_width", 0)), str(text)))

    draw_text_runs(
        _StrokeOrderSpy(),  # type: ignore[arg-type]
        (10, 12),
        "A—B",
        "prior_ok",
        {"prior_ok": f_p, "be_vietnam_pro": f_p},
        {"—": "be_vietnam_pro"},
        fill=(250, 250, 250, 255),
        stroke_width=2,
        stroke_fill=(15, 15, 15, 255),
    )
    assert recorded_calls == [
        (2, "A"), (2, "—"), (2, "B"),
        (0, "A"), (0, "—"), (0, "B"),
    ]


def test_borrow_r2_unconditional_sha_and_unreadable_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("fontTools")
    monkeypatch.delenv("KANNIMY_DEFAULT_FONT", raising=False)
    uf_dir = tmp_path / "uf_r2_fixes"

    ww_like = tmp_path / "TwoMissingR2.ttf"
    _strip_cmap_chars(_bundled_regular_ttf(), ww_like, "—–", rename_family="TwoMissingR2")
    prior_ttf = tmp_path / "PriorR2.ttf"
    shutil.copyfile(_bundled_regular_ttf(), prior_ttf)
    prior_added = add_user_font(prior_ttf, font_id="prior_r2", user_fonts_dir=uf_dir)
    assert prior_added["status"] == "OK"
    reg_before = (uf_dir / "registry.json").read_text(encoding="utf-8")

    # 1) Fallback with 1 extra byte appended -> MUST fail even when verify_sha256=False.
    bvp_appended = tmp_path / "BvpAppendedR2.ttf"
    orig_bytes = _bundled_regular_ttf().read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()
    bvp_appended.write_bytes(orig_bytes + b"\x00")
    bad_fb_reg_json = tmp_path / "bad_fb_r2.json"
    bad_fb_reg_json.write_text(
        json.dumps(
            {
                "schema_version": "kannimy-font-registry/1.0",
                "default_font_id": "be_vietnam_pro",
                "fonts": {
                    "be_vietnam_pro": {
                        "family": "Be Vietnam Pro",
                        "license": "SIL OFL 1.1",
                        "weights": {"regular": bvp_appended.name},
                        "sha256": {"regular": orig_sha},
                        "fallback_ids": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    uf_ok = tmp_path / "uf_ok_r2"
    ok_added = add_user_font(ww_like, font_id="ww_r2", user_fonts_dir=uf_ok)
    assert ok_added["status"] == "OK"
    bad_fb_reg = FontRegistry(registry_path=bad_fb_reg_json, user_fonts_dir=uf_ok)
    with pytest.raises(FontRegistryError, match="SHA-256 mismatch"):
        bad_fb_reg.resolve_text_font_plan("Xin chào — bạn!", font_id="ww_r2", verify_sha256=False)

    # 2) Primary user font tampered to lose non-borrowable 'A' -> MUST fail even with verify_sha256=False.
    stored_ww = Path(ok_added["stored_path"])
    _strip_cmap_chars(stored_ww, stored_ww, "A", rename_family="TamperedNoAR2")
    tamper_reg = FontRegistry(user_fonts_dir=uf_ok)
    with pytest.raises(FontRegistryError, match="SHA-256 mismatch"):
        tamper_reg.resolve_text_font_plan("A — B", font_id="ww_r2", verify_sha256=False)

    # 3) load_pillow_font() MUST reject be_vietnam_pro lacking SHA-256 (for both verify_sha256=True and False).
    no_sha_bvp_json = tmp_path / "no_sha_bvp_r2.json"
    no_sha_bvp_json.write_text(
        json.dumps(
            {
                "schema_version": "kannimy-font-registry/1.0",
                "default_font_id": "be_vietnam_pro",
                "fonts": {
                    "be_vietnam_pro": {
                        "family": "Be Vietnam Pro",
                        "license": "SIL OFL 1.1",
                        "weights": {"regular": bvp_appended.name},
                        "sha256": {},
                        "fallback_ids": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    no_sha_reg = FontRegistry(registry_path=no_sha_bvp_json, include_user_fonts=False)
    for flag in (True, False):
        with pytest.raises(FontRegistryError, match="Missing or invalid SHA-256"):
            no_sha_reg.load_pillow_font(18, font_id="be_vietnam_pro", verify_sha256=flag)

    # 4) PermissionError reading built-in fallback -> verify/add return builtin_fallback_unavailable cleanly.
    bvp_target = FontRegistry(include_user_fonts=False).get("be_vietnam_pro").resolve_path("regular").resolve()
    orig_read_bytes = Path.read_bytes

    def _deny_bvp(self: Path) -> bytes:
        if self.resolve() == bvp_target:
            raise PermissionError("simulated access denied")
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _deny_bvp)
    v_perm = validate_custom_font_file(ww_like)
    assert v_perm["ok"] is False
    assert v_perm["reason_code"] == "builtin_fallback_unavailable"
    assert v_perm["warnings"] == []
    assert v_perm["borrowed_from_font_id"] is None

    a_perm = add_user_font(ww_like, font_id="perm_denied_font", user_fonts_dir=uf_dir)
    assert a_perm["status"] == "REJECTED"
    assert a_perm["reason_code"] == "builtin_fallback_unavailable"
    assert a_perm["warnings"] == []
    assert a_perm["borrowed_from_font_id"] is None
    assert (uf_dir / "registry.json").read_text(encoding="utf-8") == reg_before
    assert not (uf_dir / "files" / "perm_denied_font").exists()


def test_load_kannimy_env_ignores_dotenv_default_font_but_keeps_shell_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kannimy.config import load_kannimy_env

    uf_dir = tmp_path / "uf_env_ignore"
    custom_ttf = tmp_path / "EnvIgnore.ttf"
    shutil.copyfile(_bundled_regular_ttf(), custom_ttf)
    added = add_user_font(custom_ttf, font_id="env_ignore_font", user_fonts_dir=uf_dir)
    assert added["status"] == "OK"

    env_file = tmp_path / ".env"
    env_file.write_text(
        "KANNIMY_DEFAULT_FONT=be_vietnam_pro\n"
        "KANNIMY_TARGET_LANG=VIN\n",
        encoding="utf-8",
    )

    # 1) No shell env var -> .env KANNIMY_DEFAULT_FONT is ignored; active custom font wins.
    monkeypatch.delenv("KANNIMY_DEFAULT_FONT", raising=False)
    monkeypatch.delenv("KANNIMY_TARGET_LANG", raising=False)
    flags = load_kannimy_env(env_file, override=True)
    assert flags["KANNIMY_DEFAULT_FONT"] is False
    assert flags["KANNIMY_TARGET_LANG"] is True
    assert FontRegistry(user_fonts_dir=uf_dir).default_font_id == "env_ignore_font"

    # 2) Explicit shell env var -> preserved even with override=True, and overrides active custom font.
    monkeypatch.setenv("KANNIMY_DEFAULT_FONT", "be_vietnam_pro")
    flags2 = load_kannimy_env(env_file, override=True)
    assert flags2["KANNIMY_DEFAULT_FONT"] is True
    assert FontRegistry(user_fonts_dir=uf_dir).default_font_id == "be_vietnam_pro"
