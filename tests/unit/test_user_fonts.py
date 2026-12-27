"""Unit and CLI tests for per-user custom font validation, storage, and fallback."""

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


def _bundled_regular_ttf() -> Path:
    return resolve_resource_path("assets", "fonts", "be-vietnam-pro", "BeVietnamPro-Regular.ttf")


def _bundled_bold_ttf() -> Path:
    return resolve_resource_path("assets", "fonts", "be-vietnam-pro", "BeVietnamPro-Bold.ttf")


def test_add_valid_ttf_copies_independently_and_renders_vietnamese(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uf_dir = tmp_path / "user_fonts"
    monkeypatch.setenv("KANNIMY_USER_FONTS_DIR", str(uf_dir))
    monkeypatch.delenv("KANNIMY_DEFAULT_FONT", raising=False)

    builtin_reg_path = resolve_resource_path("assets", "fonts", "registry.json")
    builtin_before = builtin_reg_path.read_bytes()

    src_ttf = tmp_path / "MyComicFont.ttf"
    shutil.copyfile(_bundled_regular_ttf(), src_ttf)

    res = add_user_font(src_ttf, user_fonts_dir=uf_dir)
    assert res["status"] == "OK"
    assert res["added"] is True
    assert res["font_id"] == "be_vietnam_pro_custom"
    assert res["family"] == "Be Vietnam Pro"
    assert res["set_as_default"] is True
    assert res["active_default_font_id"] == "be_vietnam_pro_custom"
    assert res["builtin_default_font_id"] == "be_vietnam_pro"
    assert res["coverage_ratio"] == 1.0
    assert res["env_override_active"] is False
    stored = Path(res["stored_path"])
    assert stored.is_file()
    assert stored.parent.parent.parent == uf_dir

    # Deleting original user file MUST NOT break installed custom font.
    src_ttf.unlink()

    reg = FontRegistry()
    assert reg.default_font_id == "be_vietnam_pro_custom"
    entry = reg.get()
    assert entry.source == "user"
    assert entry.font_id == "be_vietnam_pro_custom"

    # Render Vietnamese NFC text with stacked diacritics using the newly added default font.
    clean = Image.new("RGB", (300, 120), (255, 255, 255))
    regions = [
        RegionRecord(
            region_id="p001-r001",
            page_id="p001",
            page_index=0,
            reading_order=0,
            bbox_xyxy=(10, 10, 290, 110),
            source_text="Hello",
            font_size_hint=24,
        )
    ]
    _, count = render_page_regions(
        clean,
        regions,
        {"p001-r001": "Được rồi, thử hết sức nhé! ế ộ ử ữ ậ đ Đ"},
        reg,
        config=RenderConfig(min_font_size=10),
    )
    assert count == 1

    # Built-in repo registry must never be modified.
    assert builtin_reg_path.read_bytes() == builtin_before


@pytest.mark.parametrize(
    ("filename", "payload", "expected_reason"),
    [
        ("font.woff", b"wOFF" + b"\x00" * 64, "unsupported_extension"),
        ("font.woff2", b"wOF2" + b"\x00" * 64, "unsupported_extension"),
        ("font.ttc", b"ttcf" + b"\x00" * 64, "unsupported_extension"),
        ("notes.txt", b"not a font", "unsupported_extension"),
        ("image.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, "unsupported_extension"),
        ("noext", b"\x00\x01\x00\x00" + b"\x00" * 64, "unsupported_extension"),
        ("empty.ttf", b"", "empty_file"),
        ("fake_png.ttf", b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, "unsupported_format_magic"),
        ("fake_woff.ttf", b"wOFF" + b"\x00" * 64, "unsupported_format_magic"),
        ("fake_woff2.otf", b"wOF2" + b"\x00" * 64, "unsupported_format_magic"),
        ("fake_ttc.ttf", b"ttcf" + b"\x00" * 64, "unsupported_format_magic"),
        ("fake_zip.ttf", b"PK\x03\x04" + b"\x00" * 64, "unsupported_format_magic"),
        ("garbage.ttf", b"JUNK" + b"\x00" * 64, "invalid_font_structure"),
        ("short.otf", b"OTTO\x00\x01", "invalid_font_structure"),
        ("no_cmap.ttf", struct.pack(">IHHHH", 0x00010000, 1, 16, 0, 0) + b"head" + struct.pack(">III", 0, 28, 4) + b"\x00\x00\x00\x00", "invalid_font_structure"),
    ],
)
def test_reject_invalid_formats_and_keep_default_font(
    tmp_path: Path, filename: str, payload: bytes, expected_reason: str
) -> None:
    uf_dir = tmp_path / "user_fonts"
    bad_file = tmp_path / filename
    bad_file.write_bytes(payload)

    res = add_user_font(bad_file, user_fonts_dir=uf_dir)
    assert res["status"] == "REJECTED"
    assert res["added"] is False
    assert res["fallback_used"] is True
    assert res["reason_code"] == expected_reason
    assert res["accepted_formats"] == [".ttf", ".otf"]
    assert res["builtin_default_font_id"] == "be_vietnam_pro"
    assert res["active_default_font_id"] == "be_vietnam_pro"
    assert not uf_dir.exists()


def test_reject_missing_path_directory_and_incomplete_vietnamese(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uf_dir = tmp_path / "user_fonts"

    missing_res = add_user_font(tmp_path / "does_not_exist.ttf", user_fonts_dir=uf_dir)
    assert missing_res["status"] == "REJECTED"
    assert missing_res["reason_code"] == "file_not_found"
    assert missing_res["active_default_font_id"] == "be_vietnam_pro"

    dir_res = add_user_font(tmp_path, user_fonts_dir=uf_dir)
    assert dir_res["status"] == "REJECTED"
    assert dir_res["reason_code"] == "not_a_file"

    # Simulate a structurally valid TTF that misses Vietnamese diacritics.
    src_ttf = tmp_path / "LatinOnly.ttf"
    shutil.copyfile(_bundled_regular_ttf(), src_ttf)
    monkeypatch.setattr(
        "kannimy.rendering.user_fonts.verify_font_vietnamese_coverage_bytes",
        lambda data, label="<font>": FontCoverageReport(
            font_path=label,
            total_chars=200,
            cmap_covered=198,
            render_covered=198,
            missing_cmap=["ắ", "ử"],
            missing_render=["ắ", "ử"],
            coverage_ratio=0.99,
            passed=False,
        ),
    )
    incomp = add_user_font(src_ttf, user_fonts_dir=uf_dir)
    assert incomp["status"] == "REJECTED"
    assert incomp["reason_code"] == "missing_vietnamese_glyphs"
    assert incomp["missing_chars"] == ["ắ", "ử"]
    assert incomp["fallback_used"] is True
    assert incomp["active_default_font_id"] == "be_vietnam_pro"
    assert not uf_dir.exists()


def test_reject_symlink_font_path(tmp_path: Path) -> None:
    uf_dir = tmp_path / "user_fonts"
    target = tmp_path / "real.ttf"
    shutil.copyfile(_bundled_regular_ttf(), target)
    link = tmp_path / "link.ttf"
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("OS does not permit creating symlinks without elevated privilege.")

    res = add_user_font(link, user_fonts_dir=uf_dir)
    assert res["status"] == "REJECTED"
    assert res["reason_code"] == "symlink_rejected"
    assert not uf_dir.exists()


def test_id_validation_multi_weight_use_reset_remove_and_missing_file_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uf_dir = tmp_path / "user_fonts"
    monkeypatch.delenv("KANNIMY_DEFAULT_FONT", raising=False)

    reg_ttf = tmp_path / "ComicReg.ttf"
    bold_ttf = tmp_path / "ComicBold.ttf"
    shutil.copyfile(_bundled_regular_ttf(), reg_ttf)
    shutil.copyfile(_bundled_bold_ttf(), bold_ttf)

    # Conflict with built-in font ID must fail cleanly.
    conflict = add_user_font(reg_ttf, font_id="be_vietnam_pro", user_fonts_dir=uf_dir)
    assert conflict["status"] == "REJECTED"
    assert conflict["reason_code"] == "builtin_id_conflict"

    # Traversal / reserved device names rejected.
    bad_id = add_user_font(reg_ttf, font_id="../evil", user_fonts_dir=uf_dir)
    assert bad_id["status"] == "REJECTED"
    assert bad_id["reason_code"] == "invalid_font_id"
    reserved_id = add_user_font(reg_ttf, font_id="CON", user_fonts_dir=uf_dir)
    assert reserved_id["status"] == "REJECTED"
    assert reserved_id["reason_code"] == "invalid_font_id"

    # Add regular + bold under same custom ID.
    r1 = add_user_font(reg_ttf, font_id="comic_main", family="Comic Main", user_fonts_dir=uf_dir)
    assert r1["status"] == "OK"
    r2 = add_user_font(bold_ttf, font_id="comic_main", weight="bold", set_default=False, user_fonts_dir=uf_dir)
    assert r2["status"] == "OK"
    assert r2["active_default_font_id"] == "comic_main"

    # Adding another distinct font with auto-ID gets _2 suffix instead of overwriting.
    r3 = add_user_font(bold_ttf, family="Comic Main", set_default=False, user_fonts_dir=uf_dir)
    assert r3["status"] == "OK"
    assert r3["font_id"] == "comic_main_2"

    # List fonts shows both built-in and user fonts.
    listing = list_fonts(user_fonts_dir=uf_dir)
    ids = {f["font_id"] for f in listing["fonts"]}
    assert {"be_vietnam_pro", "comic_main", "comic_main_2"} <= ids
    assert listing["active_default_font_id"] == "comic_main"

    # Reset back to built-in default (keeps installed user fonts).
    reset_res = reset_active_default_font(user_fonts_dir=uf_dir)
    assert reset_res["active_default_font_id"] == "be_vietnam_pro"
    assert len(list_fonts(user_fonts_dir=uf_dir)["fonts"]) == 3

    # Switch back to comic_main with `use`.
    use_res = set_active_default_font("comic_main", user_fonts_dir=uf_dir)
    assert use_res["active_default_font_id"] == "comic_main"

    # If user deletes the stored font file manually, FontRegistry.default_font_id falls back safely.
    Path(r1["stored_path"]).unlink()
    fallback_reg = FontRegistry(user_fonts_dir=uf_dir)
    assert fallback_reg.default_font_id == "be_vietnam_pro"

    # Cannot remove built-in font.
    with pytest.raises(FontRegistryError, match="built-in"):
        remove_user_font("be_vietnam_pro", user_fonts_dir=uf_dir)

    # Removing active custom font resets default back to built-in.
    rm_res = remove_user_font("comic_main", user_fonts_dir=uf_dir)
    assert rm_res["status"] == "OK"
    assert rm_res["was_default"] is True
    assert rm_res["active_default_font_id"] == "be_vietnam_pro"


def test_corrupt_user_registry_falls_back_safely_and_refuses_overwrite(tmp_path: Path) -> None:
    uf_dir = tmp_path / "user_fonts"
    uf_dir.mkdir(parents=True)
    reg_file = uf_dir / "registry.json"
    reg_file.write_text("{broken json", encoding="utf-8")

    reg = FontRegistry(user_fonts_dir=uf_dir)
    assert reg.default_font_id == "be_vietnam_pro"
    assert reg.user_registry_error is not None

    src_ttf = tmp_path / "Good.ttf"
    shutil.copyfile(_bundled_regular_ttf(), src_ttf)
    res = add_user_font(src_ttf, user_fonts_dir=uf_dir)
    assert res["status"] == "REJECTED"
    assert res["reason_code"] == "registry_corrupt"
    assert reg_file.read_text(encoding="utf-8") == "{broken json"


def test_env_override_warning_and_slugify_vietnamese(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert slugify_font_id("Phông Truyện Đẹp!") == "phong_truyen_dep"
    assert slugify_font_id("CON") == "con_font"

    uf_dir = tmp_path / "user_fonts"
    src_ttf = tmp_path / "Font.ttf"
    shutil.copyfile(_bundled_regular_ttf(), src_ttf)
    monkeypatch.setenv("KANNIMY_DEFAULT_FONT", "be_vietnam_pro")

    res = add_user_font(src_ttf, font_id="my_font", user_fonts_dir=uf_dir)
    assert res["status"] == "OK"
    assert res["env_override_active"] is True
    assert res["env_override_font_id"] == "be_vietnam_pro"
    assert res["active_default_font_id"] == "be_vietnam_pro"


def test_cli_fonts_end_to_end_and_malformed_cmap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    uf_dir = tmp_path / "cli_user_fonts"
    monkeypatch.setenv("KANNIMY_USER_FONTS_DIR", str(uf_dir))
    monkeypatch.delenv("KANNIMY_DEFAULT_FONT", raising=False)

    # Bad extension returns exit 1 with structured JSON fallback notice.
    bad = tmp_path / "bad.woff2"
    bad.write_bytes(b"wOF2" + b"\x00" * 32)
    rc_bad = cli_main(["fonts", "add", str(bad)])
    assert rc_bad == 1
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["status"] == "REJECTED"
    assert bad_out["fallback_used"] is True
    assert bad_out["builtin_default_font_id"] == "be_vietnam_pro"

    # Good TTF verify + add + list + reset + remove via CLI.
    good = tmp_path / "TruyenFont.ttf"
    shutil.copyfile(_bundled_regular_ttf(), good)
    assert cli_main(["fonts", "verify", str(good)]) == 0
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["ok"] is True

    assert cli_main(["fonts", "add", str(good), "--id", "truyen_font"]) == 0
    add_out = json.loads(capsys.readouterr().out)
    assert add_out["status"] == "OK"
    assert add_out["active_default_font_id"] == "truyen_font"

    assert cli_main(["fonts", "list"]) == 0
    list_out = json.loads(capsys.readouterr().out)
    assert list_out["active_default_font_id"] == "truyen_font"
    assert (uf_dir / "registry.json").is_file()
    raw_reg = json.loads((uf_dir / "registry.json").read_text(encoding="utf-8"))
    assert raw_reg["schema_version"] == USER_FONT_REGISTRY_SCHEMA

    assert cli_main(["fonts", "reset"]) == 0
    assert json.loads(capsys.readouterr().out)["active_default_font_id"] == "be_vietnam_pro"

    assert cli_main(["fonts", "use", "truyen_font"]) == 0
    assert json.loads(capsys.readouterr().out)["active_default_font_id"] == "truyen_font"

    assert cli_main(["fonts", "remove", "truyen_font"]) == 0
    assert json.loads(capsys.readouterr().out)["active_default_font_id"] == "be_vietnam_pro"

    # Hardened cmap parser raises FontRegistryError (not struct.error) on truncated cmap table.
    bad_sfnt = (
        struct.pack(">IHHHH", 0x00010000, 1, 16, 0, 0)
        + b"cmap"
        + struct.pack(">III", 0, 28, 2)
        + b"\x00\x00"
    )
    with pytest.raises(FontRegistryError, match="Truncated 'cmap'"):
        parse_ttf_cmap_codepoints_bytes(bad_sfnt, label="bad_cmap.ttf")


def test_validate_accepts_otf_header_path_and_rejects_corrupt_otf(tmp_path: Path) -> None:
    # A valid .otf must pass extension check and fail only on corrupt SFNT payload.
    fake_otf = tmp_path / "broken.otf"
    fake_otf.write_bytes(b"OTTO" + struct.pack(">HHHH", 1, 16, 0, 0) + b"cmap" + struct.pack(">III", 0, 999, 4))
    res = validate_custom_font_file(fake_otf)
    assert res["ok"] is False
    assert res["extension"] == ".otf"
    assert res["reason_code"] == "invalid_font_structure"


def test_reject_extension_magic_mismatch_and_variable_font(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uf_dir = tmp_path / "user_fonts"

    # Valid TTF renamed to .otf MUST be rejected (missing CFF/CFF2 + magic mismatch).
    ttf_as_otf = tmp_path / "renamed.otf"
    shutil.copyfile(_bundled_regular_ttf(), ttf_as_otf)
    mismatch = add_user_font(ttf_as_otf, user_fonts_dir=uf_dir)
    assert mismatch["status"] == "REJECTED"
    assert mismatch["reason_code"] == "extension_format_mismatch"
    assert not uf_dir.exists()

    # Valid SFNT containing 'fvar' (variable font) MUST be rejected.
    var_ttf = tmp_path / "variable.ttf"
    shutil.copyfile(_bundled_regular_ttf(), var_ttf)
    monkeypatch.setattr(
        "kannimy.rendering.user_fonts.inspect_sfnt_tables",
        lambda data, label="<font>": ("truetype", {b"cmap": (12, 4), b"glyf": (16, 4), b"fvar": (20, 4)}),
    )
    var_res = add_user_font(var_ttf, user_fonts_dir=uf_dir)
    assert var_res["status"] == "REJECTED"
    assert var_res["reason_code"] == "variable_font_unsupported"
    assert var_res["fallback_used"] is True
    assert not uf_dir.exists()


def test_keep_working_custom_font_on_invalid_add_and_fallback_on_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uf_dir = tmp_path / "user_fonts"
    monkeypatch.setenv("KANNIMY_USER_FONTS_DIR", str(uf_dir))
    monkeypatch.delenv("KANNIMY_DEFAULT_FONT", raising=False)

    good_ttf = tmp_path / "GoodComic.ttf"
    shutil.copyfile(_bundled_regular_ttf(), good_ttf)
    bad_file = tmp_path / "wrong.woff"
    bad_file.write_bytes(b"wOFF" + b"\x00" * 32)

    # 1) Add valid custom font -> becomes active.
    r_ok = add_user_font(good_ttf, font_id="good_comic", user_fonts_dir=uf_dir)
    assert r_ok["status"] == "OK"
    assert r_ok["active_default_font_id"] == "good_comic"

    # 2) Attempt to add invalid font -> MUST keep good_comic active (user-approved rule).
    r_bad = add_user_font(bad_file, user_fonts_dir=uf_dir)
    assert r_bad["status"] == "REJECTED"
    assert r_bad["active_default_font_id"] == "good_comic"
    assert r_bad["builtin_default_font_id"] == "be_vietnam_pro"
    assert list_fonts(user_fonts_dir=uf_dir)["active_default_font_id"] == "good_comic"

    # 3) Tamper stored font bytes -> implicit default falls back to be_vietnam_pro WITH notice;
    #    explicit request still fails closed with SHA-256 mismatch.
    stored = Path(r_ok["stored_path"])
    stored.write_bytes(stored.read_bytes()[:-1] + b"\xff")
    tampered_reg = FontRegistry(user_fonts_dir=uf_dir)
    assert tampered_reg.default_font_id == "be_vietnam_pro"
    assert tampered_reg.default_fallback_notice is not None
    assert "SHA-256 mismatch" in tampered_reg.default_fallback_notice
    with pytest.raises(FontRegistryError, match="SHA-256 mismatch"):
        tampered_reg.load_pillow_font(16, font_id="good_comic", verify_sha256=True)

    # 4) resume (no --font) succeeds using be_vietnam_pro and records font_fallback_notice.
    sdir = tmp_path / "series"
    cdir = sdir / "chapters" / "chapter_1"
    cdir.mkdir(parents=True)
    img_path = cdir / "001.png"
    Image.new("RGB", (240, 180), (255, 255, 255)).save(img_path)
    (sdir / "series.json").write_text(
        json.dumps({
            "schema_version": "kannimy-series/1.0",
            "slug": "font-fallback-smoke",
            "title": "Font Fallback Smoke",
            "source_language": "ENG",
            "target_language": "VIN",
            "reading_direction": "ltr",
        }),
        encoding="utf-8",
    )
    (cdir / "chapter.json").write_text(
        json.dumps({
            "schema_version": "kannimy-chapter/1.0",
            "chapter_number": "1",
            "language": "ENG",
            "page_count": 1,
            "assets": [{
                "index": 0,
                "filename": "001.png",
                "sha256": compute_sha256(img_path),
                "size_bytes": img_path.stat().st_size,
                "width": 240,
                "height": 180,
            }],
        }),
        encoding="utf-8",
    )
    run_vision_stage(sdir, "chapter_1", provider="mock", output_ns="mock")
    reqs = run_prepare_stage(sdir, "chapter_1", output_ns="mock")
    assert len(reqs) == 1
    resp = {
        "schema_version": "kannimy-translation-response/1.0",
        "request_id": reqs[0].request_id,
        "artifact_sha256": reqs[0].artifact_sha256,
        "translations": [
            {"region_id": it.region_id, "translation": "Xin chào!"} for it in reqs[0].regions
        ],
    }
    run_submit_stage(sdir, "chapter_1", resp, request_id=reqs[0].request_id, output_ns="mock")
    report = run_resume_stage(sdir, "chapter_1", output_ns="mock", font_registry=tampered_reg)
    assert report.metadata["font_id"] == "be_vietnam_pro"
    assert report.metadata["font_fallback_notice"] is not None
    assert "good_comic" in report.metadata["font_fallback_notice"]

    # 5) Reset returns active default cleanly to be_vietnam_pro.
    rst = reset_active_default_font(user_fonts_dir=uf_dir)
    assert rst["active_default_font_id"] == "be_vietnam_pro"


def test_concurrent_add_user_fonts_and_verify_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    uf_dir = tmp_path / "concurrent_fonts"
    f1 = tmp_path / "FontOne.ttf"
    f2 = tmp_path / "FontTwo.ttf"
    shutil.copyfile(_bundled_regular_ttf(), f1)
    shutil.copyfile(_bundled_bold_ttf(), f2)

    # verify MUST be strictly read-only (never creates user_fonts_dir).
    monkeypatch.setenv("KANNIMY_USER_FONTS_DIR", str(uf_dir))
    assert cli_main(["fonts", "verify", str(f1)]) == 0
    _ = capsys.readouterr()
    assert not uf_dir.exists()

    # Two concurrent adds must both persist via registry.lock without lost updates.
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut1 = pool.submit(add_user_font, f1, font_id="font_one", set_default=False, user_fonts_dir=uf_dir)
        fut2 = pool.submit(add_user_font, f2, font_id="font_two", set_default=False, user_fonts_dir=uf_dir)
        res1, res2 = fut1.result(), fut2.result()
    assert res1["status"] == "OK" and res2["status"] == "OK"
    listing = list_fonts(user_fonts_dir=uf_dir)
    assert {"font_one", "font_two"} <= {f["font_id"] for f in listing["fonts"]}
    assert not (uf_dir / "registry.lock").exists()


def test_cli_fonts_skips_corrupt_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    uf_dir = tmp_path / "fonts_no_env"
    monkeypatch.setenv("KANNIMY_USER_FONTS_DIR", str(uf_dir))
    # Even if load_kannimy_env would fail with CredentialError, `kannimy fonts` MUST NOT call it.
    monkeypatch.setattr(
        "kannimy.cli.load_kannimy_env",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("load_kannimy_env must not be called for fonts")),
    )
    assert cli_main(["fonts", "list"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "OK"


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


def _make_minimal_sfnt_with_cmap(cmap_payload: bytes) -> bytes:
    header = struct.pack(">IHHHH", 0x00010000, 1, 16, 0, 0)
    record = b"cmap" + struct.pack(">III", 0, 28, len(cmap_payload))
    return header + record + cmap_payload


def test_r1_a01_cmap_subtable_declared_length_and_ordering_guards(tmp_path: Path) -> None:
    # 1) Mutate real BeVietnamPro-Regular.ttf format 4 subtable declared length -> 4 bytes.
    raw = bytearray(_bundled_regular_ttf().read_bytes())
    _, num_tables = struct.unpack_from(">IH", raw, 0)
    cmap_off = None
    for i in range(num_tables):
        off = 12 + i * 16
        if raw[off : off + 4] == b"cmap":
            _, cmap_off, _ = struct.unpack_from(">III", raw, off + 4)
            break
    assert cmap_off is not None
    _, num_sub = struct.unpack_from(">HH", raw, cmap_off)
    mutated = False
    for i in range(num_sub):
        plat, enc, rel = struct.unpack_from(">HHI", raw, cmap_off + 4 + i * 8)
        sub_off = cmap_off + rel
        if (plat == 0 or (plat == 3 and enc in (1, 10))) and struct.unpack_from(">H", raw, sub_off)[0] == 4:
            struct.pack_into(">H", raw, sub_off + 2, 4)
            mutated = True
            break
    assert mutated
    bad_ttf = tmp_path / "bad_fmt4_len.ttf"
    bad_ttf.write_bytes(bytes(raw))
    with pytest.raises(FontRegistryError, match="format 4 subtable length"):
        parse_ttf_cmap_codepoints_bytes(bytes(raw), label="bad_fmt4_len.ttf")
    assert validate_custom_font_file(bad_ttf)["ok"] is False

    # 2) Format 12 length too short for declared numGroups (even though whole cmap table is larger).
    fmt12 = struct.pack(">HHIII", 12, 0, 20, 0, 2) + b"\x00" * 24
    cmap_12 = struct.pack(">HH", 0, 1) + struct.pack(">HHI", 3, 10, 12) + fmt12
    with pytest.raises(FontRegistryError, match="format 12 groups beyond subtable length"):
        parse_ttf_cmap_codepoints_bytes(_make_minimal_sfnt_with_cmap(cmap_12), label="bad_fmt12.ttf")

    # 3) Format 4 glyphIdArray pointer extending beyond subtable length (inside outer cmap table).
    fmt4_header = struct.pack(">HHHHHHH", 4, 32, 0, 4, 4, 1, 0)
    end_codes = struct.pack(">HH", 0x0041, 0xFFFF)
    reserved = struct.pack(">H", 0)
    start_codes = struct.pack(">HH", 0x0041, 0xFFFF)
    id_deltas = struct.pack(">hh", 0, 1)
    id_ranges = struct.pack(">HH", 100, 0)  # points past subtable length 32!
    trailing = b"\x00" * 128
    cmap_ptr = struct.pack(">HH", 0, 1) + struct.pack(">HHI", 3, 1, 12) + fmt4_header + end_codes + reserved + start_codes + id_deltas + id_ranges + trailing
    with pytest.raises(FontRegistryError, match="glyphIdArray address outside valid range"):
        parse_ttf_cmap_codepoints_bytes(_make_minimal_sfnt_with_cmap(cmap_ptr), label="bad_ptr.ttf")

    # 4) Overlapping format 4 segments rejected.
    id_ranges_ok = struct.pack(">HH", 0, 0)
    end_codes_ov = struct.pack(">HHH", 0x0045, 0x0046, 0xFFFF)
    start_codes_ov = struct.pack(">HHH", 0x0041, 0x0044, 0xFFFF)
    id_deltas_ov = struct.pack(">hhh", 0, 0, 1)
    id_ranges_ov = struct.pack(">HHH", 0, 0, 0)
    fmt4_ov = struct.pack(">HHHHHHH", 4, 40, 0, 6, 4, 1, 2) + end_codes_ov + reserved + start_codes_ov + id_deltas_ov + id_ranges_ov
    cmap_ov = struct.pack(">HH", 0, 1) + struct.pack(">HHI", 3, 1, 12) + fmt4_ov
    with pytest.raises(FontRegistryError, match="Overlapping or unsorted"):
        parse_ttf_cmap_codepoints_bytes(_make_minimal_sfnt_with_cmap(cmap_ov), label="overlap.ttf")


def test_r1_a02_ancestor_junction_rejected_and_bounded_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_dir = tmp_path / "real_fonts"
    real_dir.mkdir()
    src_ttf = real_dir / "Source.ttf"
    shutil.copyfile(_bundled_regular_ttf(), src_ttf)

    # Create a real NTFS junction (Windows) or symlink (POSIX) as parent directory.
    junc_dir = tmp_path / "parent_link"
    created = False
    if os.name == "nt":
        proc = subprocess.run(["cmd", "/c", "mklink", "/J", str(junc_dir), str(real_dir)], capture_output=True)
        created = proc.returncode == 0
    else:
        try:
            os.symlink(real_dir, junc_dir)
            created = True
        except OSError:
            pass
    if not created:
        pytest.skip("OS does not permit creating directory junction/symlink.")

    try:
        # Source file under junction parent MUST be rejected.
        res_src = add_user_font(junc_dir / "Source.ttf", user_fonts_dir=tmp_path / "uf_clean")
        assert res_src["status"] == "REJECTED"
        assert res_src["reason_code"] == "symlink_rejected"

        # Storage directory under junction parent MUST be rejected.
        res_dst = add_user_font(src_ttf, user_fonts_dir=junc_dir / "uf_under_junc")
        assert res_dst["status"] == "REJECTED"
        assert res_dst["reason_code"] == "storage_error"

        # remove_user_font with junction inside font folder MUST refuse before editing registry.json.
        uf_ok = tmp_path / "uf_ok"
        added = add_user_font(src_ttf, font_id="junc_rm", user_fonts_dir=uf_ok)
        assert added["status"] == "OK"
        inner_target = tmp_path / "outside_keep"
        inner_target.mkdir()
        inner_link = uf_ok / "files" / "junc_rm" / "trap"
        if os.name == "nt":
            subprocess.run(["cmd", "/c", "mklink", "/J", str(inner_link), str(inner_target)], check=True, capture_output=True)
        else:
            os.symlink(inner_target, inner_link)
        try:
            reg_before = (uf_ok / "registry.json").read_bytes()
            with pytest.raises(FontRegistryError, match="symlink/junction"):
                remove_user_font("junc_rm", user_fonts_dir=uf_ok)
            assert (uf_ok / "registry.json").read_bytes() == reg_before
        finally:
            if inner_link.exists() or inner_link.is_symlink():
                if os.name == "nt":
                    subprocess.run(["cmd", "/c", "rmdir", str(inner_link)], capture_output=True)
                else:
                    inner_link.unlink()
    finally:
        if junc_dir.exists() or junc_dir.is_symlink():
            if os.name == "nt":
                subprocess.run(["cmd", "/c", "rmdir", str(junc_dir)], capture_output=True)
            else:
                junc_dir.unlink()

    # Bounded read rejects oversized stream even if file stat isn't trusted.
    monkeypatch.setattr(
        "kannimy.rendering.user_fonts._read_bounded_bytes",
        lambda path, max_bytes: b"\x00" * (max_bytes + 1),
    )
    over = validate_custom_font_file(src_ttf)
    assert over["ok"] is False
    assert over["reason_code"] == "file_too_large"


def test_r1_a03_atomic_add_replacement_preserves_old_font_on_registry_commit_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uf_dir = tmp_path / "uf_atomic"
    reg_ttf = tmp_path / "Regular.ttf"
    bold_ttf = tmp_path / "BoldReplacement.ttf"
    shutil.copyfile(_bundled_regular_ttf(), reg_ttf)
    shutil.copyfile(_bundled_bold_ttf(), bold_ttf)

    first = add_user_font(reg_ttf, font_id="comic_atomic", family="Comic Atomic", user_fonts_dir=uf_dir)
    assert first["status"] == "OK"
    old_reg_bytes = (uf_dir / "registry.json").read_bytes()
    old_bin_path = Path(first["stored_path"])
    old_bin_bytes = old_bin_path.read_bytes()
    files_before = set(p.name for p in old_bin_path.parent.iterdir())

    # Inject OSError at registry.json commit during explicit replacement on same ID & weight.
    def _boom_write_json(dest: Path, payload: dict) -> None:
        raise OSError("Simulated disk full during registry commit")

    monkeypatch.setattr("kannimy.rendering.user_fonts._atomic_write_json", _boom_write_json)
    failed = add_user_font(bold_ttf, font_id="comic_atomic", weight="regular", user_fonts_dir=uf_dir)
    assert failed["status"] == "REJECTED"
    assert failed["reason_code"] == "storage_error"

    # Old registry, old binary, active ID, and newly cleaned temp file MUST all be intact.
    assert (uf_dir / "registry.json").read_bytes() == old_reg_bytes
    assert old_bin_path.read_bytes() == old_bin_bytes
    assert set(p.name for p in old_bin_path.parent.iterdir()) == files_before
    reg = FontRegistry(user_fonts_dir=uf_dir)
    assert reg.default_font_id == "comic_atomic"
    assert reg.default_fallback_notice is None
    reg.load_pillow_font(16, font_id="comic_atomic", verify_sha256=True)

    # Auto-ID must NOT overwrite an existing bold slot with different bytes.
    monkeypatch.undo()
    b1 = add_user_font(bold_ttf, family="Comic Atomic", weight="bold", set_default=False, user_fonts_dir=uf_dir)
    assert b1["status"] == "OK" and b1["font_id"] == "comic_atomic"
    b2 = add_user_font(reg_ttf, family="Comic Atomic", weight="bold", set_default=False, user_fonts_dir=uf_dir)
    assert b2["status"] == "OK" and b2["font_id"] == "comic_atomic_2"


def test_r1_a04_concurrent_use_and_remove_never_dangles_active_id(tmp_path: Path) -> None:
    uf_dir = tmp_path / "uf_race"
    src_ttf = tmp_path / "Race.ttf"
    shutil.copyfile(_bundled_regular_ttf(), src_ttf)
    assert add_user_font(src_ttf, font_id="race_font", set_default=False, user_fonts_dir=uf_dir)["status"] == "OK"

    def _do_use():
        try:
            return ("use_ok", set_active_default_font("race_font", user_fonts_dir=uf_dir))
        except FontRegistryError as exc:
            return ("use_err", str(exc))

    def _do_remove():
        return ("rm_ok", remove_user_font("race_font", user_fonts_dir=uf_dir))

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_use = pool.submit(_do_use)
        f_rm = pool.submit(_do_remove)
        _ = f_use.result(), f_rm.result()

    listing = list_fonts(user_fonts_dir=uf_dir)
    assert "race_font" not in {f["font_id"] for f in listing["fonts"]}
    assert listing["active_default_font_id"] == "be_vietnam_pro"
    assert listing["fallback_notice"] is None


def test_r1_a05_strict_sha256_bold_fallback_malformed_types_utf8_and_dangling_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uf_dir = tmp_path / "uf_integrity"
    monkeypatch.delenv("KANNIMY_DEFAULT_FONT", raising=False)
    src_ttf = tmp_path / "Main.ttf"
    shutil.copyfile(_bundled_regular_ttf(), src_ttf)
    r = add_user_font(src_ttf, font_id="main_only_reg", user_fonts_dir=uf_dir)
    assert r["status"] == "OK"

    # 1) Tampered regular accessed through bold fallback MUST still raise SHA-256 mismatch.
    stored = Path(r["stored_path"])
    orig_bytes = stored.read_bytes()
    stored.write_bytes(orig_bytes[:-1] + b"\xaa")
    reg_t = FontRegistry(user_fonts_dir=uf_dir)
    with pytest.raises(FontRegistryError, match="SHA-256 mismatch"):
        reg_t.load_pillow_font(16, font_id="main_only_reg", weight="bold", verify_sha256=True)
    stored.write_bytes(orig_bytes)

    # 2) Deleting sha256 from registry MUST disable entry & emit fallback notice (never bypass check).
    reg_path = uf_dir / "registry.json"
    raw_reg = json.loads(reg_path.read_text(encoding="utf-8"))
    raw_reg["fonts"]["main_only_reg"]["sha256"] = {}
    reg_path.write_text(json.dumps(raw_reg), encoding="utf-8")
    reg_no_sha = FontRegistry(user_fonts_dir=uf_dir)
    assert "main_only_reg" not in reg_no_sha.available_fonts()
    assert reg_no_sha.default_font_id == "be_vietnam_pro"
    assert reg_no_sha.default_fallback_notice is not None

    # 3) fallback_ids = 7 MUST NOT crash with TypeError; falls back cleanly with notice.
    raw_reg = json.loads(reg_path.read_text(encoding="utf-8"))
    raw_reg["fonts"]["main_only_reg"]["sha256"] = {"regular": r["sha256"]}
    raw_reg["fonts"]["main_only_reg"]["fallback_ids"] = 7
    reg_path.write_text(json.dumps(raw_reg), encoding="utf-8")
    reg_bad_fb = FontRegistry(user_fonts_dir=uf_dir)
    assert reg_bad_fb.default_font_id == "be_vietnam_pro"
    assert reg_bad_fb.default_fallback_notice is not None

    # 4) Dangling active_default_font_id MUST emit fallback notice.
    raw_reg["active_default_font_id"] = "ghost_font"
    raw_reg["fonts"]["main_only_reg"]["fallback_ids"] = []
    reg_path.write_text(json.dumps(raw_reg), encoding="utf-8")
    reg_dangling = FontRegistry(user_fonts_dir=uf_dir)
    assert reg_dangling.default_font_id == "be_vietnam_pro"
    assert reg_dangling.default_fallback_notice is not None
    assert "ghost_font" in reg_dangling.default_fallback_notice

    # 5) Invalid UTF-8 bytes in registry.json -> clean fallback & refuses overwrite.
    reg_path.write_bytes(b"\xff\xfe\x00broken")
    reg_utf8 = FontRegistry(user_fonts_dir=uf_dir)
    assert reg_utf8.default_font_id == "be_vietnam_pro"
    assert reg_utf8.user_registry_error is not None
    assert reg_utf8.default_fallback_notice is not None
    add_bad = add_user_font(src_ttf, user_fonts_dir=uf_dir)
    assert add_bad["status"] == "REJECTED"
    assert add_bad["reason_code"] == "registry_corrupt"
    assert reg_path.read_bytes() == b"\xff\xfe\x00broken"


def test_r1_a06_real_otf_cff_positive_and_real_fvar_variable_negative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uf_dir = tmp_path / "uf_real_fonts"
    monkeypatch.delenv("KANNIMY_DEFAULT_FONT", raising=False)

    # Real static OpenType CFF (.otf) with full Vietnamese NFC glyphs.
    otf_path = tmp_path / "BeVietnamPro-StaticCFF.otf"
    _build_real_cff_otf_from_ttf(_bundled_regular_ttf(), otf_path)
    assert otf_path.read_bytes()[:4] == b"OTTO"

    ver = validate_custom_font_file(otf_path)
    assert ver["ok"] is True, f"Real CFF OTF validation failed: {ver}"
    assert ver["detected_format"] == "opentype_cff"
    assert ver["coverage_ratio"] == 1.0

    added = add_user_font(otf_path, font_id="real_cff_otf", user_fonts_dir=uf_dir)
    assert added["status"] == "OK"
    assert added["active_default_font_id"] == "real_cff_otf"

    reg = FontRegistry(user_fonts_dir=uf_dir)
    clean = Image.new("RGB", (320, 120), (255, 255, 255))
    regions = [
        RegionRecord(
            region_id="p001-r001",
            page_id="p001",
            page_index=0,
            reading_order=0,
            bbox_xyxy=(10, 10, 310, 110),
            source_text="Hello",
            font_size_hint=24,
        )
    ]
    rendered, count = render_page_regions(
        clean,
        regions,
        {"p001-r001": "Được rồi, thử hết sức nhé! ế ộ ử ữ ậ đ Đ"},
        reg,
        config=RenderConfig(min_font_size=10),
    )
    assert count == 1
    assert rendered.size == (320, 120)

    # Real variable TTF containing genuine 'fvar' table (no monkeypatching).
    fvar_ttf = tmp_path / "BeVietnamPro-Variable.ttf"
    _build_real_fvar_ttf_from_ttf(_bundled_regular_ttf(), fvar_ttf)
    var_res = add_user_font(fvar_ttf, user_fonts_dir=uf_dir)
    assert var_res["status"] == "REJECTED"
    assert var_res["reason_code"] == "variable_font_unsupported"
    assert var_res["active_default_font_id"] == "real_cff_otf"


def test_r2_a01_duplicate_sfnt_tag_and_idrange_pointer_rejected(tmp_path: Path) -> None:
    # 1) Mutate bundled TTF SFNT table directory so two table records carry tag b"cmap".
    raw = bytearray(_bundled_regular_ttf().read_bytes())
    _, num_tables = struct.unpack_from(">IH", raw, 0)
    assert num_tables >= 2
    first_tag_replaced = False
    for i in range(num_tables):
        off = 12 + i * 16
        if raw[off : off + 4] != b"cmap":
            raw[off : off + 4] = b"cmap"
            first_tag_replaced = True
            break
    assert first_tag_replaced
    dup_ttf = tmp_path / "dup_cmap.ttf"
    dup_ttf.write_bytes(bytes(raw))
    with pytest.raises(FontRegistryError, match="Duplicate SFNT table tag"):
        parse_ttf_cmap_codepoints_bytes(bytes(raw), label="dup_cmap.ttf")
    assert validate_custom_font_file(dup_ttf)["ok"] is False

    # 2) Format 4 idRangeOffset pointing into the idRangeOffset array itself (ptr < glyph_array_start).
    end_codes = struct.pack(">HH", 0x0041, 0xFFFF)
    reserved = struct.pack(">H", 0)
    start_codes = struct.pack(">HH", 0x0041, 0xFFFF)
    id_deltas = struct.pack(">hh", 0, 1)
    # id_range_off + seg*2 == id_range_off; range_val == 2 points to id_range_off + 2 (< id_range_off + 4 = glyph_array_start).
    id_ranges_self = struct.pack(">HH", 2, 0)
    fmt4_self = struct.pack(">HHHHHHH", 4, 34, 0, 4, 4, 1, 0) + end_codes + reserved + start_codes + id_deltas + id_ranges_self + b"\x00\x00"
    cmap_self = struct.pack(">HH", 0, 1) + struct.pack(">HHI", 3, 1, 12) + fmt4_self
    with pytest.raises(FontRegistryError, match="glyphIdArray address outside valid range"):
        parse_ttf_cmap_codepoints_bytes(_make_minimal_sfnt_with_cmap(cmap_self), label="self_ptr.ttf")

    # 3) Misaligned odd glyphIdArray pointer rejected.
    id_ranges_odd = struct.pack(">HH", 5, 0)  # points to glyph_array_start + 1 (not 2-byte aligned)
    fmt4_odd = struct.pack(">HHHHHHH", 4, 36, 0, 4, 4, 1, 0) + end_codes + reserved + start_codes + id_deltas + id_ranges_odd + b"\x00\x00\x00\x00"
    cmap_odd = struct.pack(">HH", 0, 1) + struct.pack(">HHI", 3, 1, 12) + fmt4_odd
    with pytest.raises(FontRegistryError, match="glyphIdArray address outside valid range"):
        parse_ttf_cmap_codepoints_bytes(_make_minimal_sfnt_with_cmap(cmap_odd), label="odd_ptr.ttf")


def test_r2_a02_relative_link_dotdot_rejected_and_ordinary_dotdot_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_dir = tmp_path / "ordinary_dir"
    real_dir.mkdir()
    src_ttf = real_dir / "Source.ttf"
    shutil.copyfile(_bundled_regular_ttf(), src_ttf)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    link_dir = work_dir / "link"

    created = False
    if os.name == "nt":
        proc = subprocess.run(["cmd", "/c", "mklink", "/J", str(link_dir), str(real_dir)], capture_output=True)
        created = proc.returncode == 0
    else:
        try:
            os.symlink(real_dir, link_dir)
            created = True
        except OSError:
            pass
    if not created:
        pytest.skip("OS does not permit creating directory junction/symlink.")

    try:
        monkeypatch.chdir(work_dir)
        # Relative path containing link/.. MUST be rejected BEFORE collapsing '..'.
        res_src = add_user_font(Path("link") / ".." / "ordinary_dir" / "Source.ttf", user_fonts_dir=tmp_path / "uf_rel_clean")
        assert res_src["status"] == "REJECTED"
        assert res_src["reason_code"] == "symlink_rejected"

        # Relative storage dir containing link/.. MUST also be rejected.
        res_dst = add_user_font(
            Path("..") / "ordinary_dir" / "Source.ttf",
            user_fonts_dir=Path("link") / ".." / "uf_rel_bad",
        )
        assert res_dst["status"] == "REJECTED"
        assert res_dst["reason_code"] == "storage_error"

        # Ordinary '../ordinary_dir/Source.ttf' without any symlink/junction MUST succeed.
        res_ok = add_user_font(
            Path("..") / "ordinary_dir" / "Source.ttf",
            font_id="rel_ok_font",
            user_fonts_dir=Path("..") / "uf_rel_ok",
        )
        assert res_ok["status"] == "OK"
        assert res_ok["active_default_font_id"] == "rel_ok_font"
    finally:
        monkeypatch.chdir(tmp_path)
        if link_dir.exists() or link_dir.is_symlink():
            if os.name == "nt":
                subprocess.run(["cmd", "/c", "rmdir", str(link_dir)], capture_output=True)
            else:
                link_dir.unlink()


def test_r2_a03_rollback_runs_under_lock_and_dest_hash_collision_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uf_dir = tmp_path / "uf_lock_rb"
    src_ttf = tmp_path / "Same.ttf"
    shutil.copyfile(_bundled_regular_ttf(), src_ttf)

    observed_lock_during_unlink: list[bool] = []
    real_unlink = Path.unlink

    def _spy_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.suffix == ".ttf" and "files" in self.parts:
            observed_lock_during_unlink.append((uf_dir / "registry.lock").exists())
        return real_unlink(self, missing_ok=missing_ok)

    def _boom_commit(dest: Path, payload: dict) -> None:
        raise OSError("Simulated commit error for A")

    monkeypatch.setattr(Path, "unlink", _spy_unlink)
    monkeypatch.setattr("kannimy.rendering.user_fonts._atomic_write_json", _boom_commit)

    # Attempt A writes new binary, fails commit, and MUST unlink while holding registry.lock.
    res_a = add_user_font(src_ttf, font_id="same_id", user_fonts_dir=uf_dir)
    assert res_a["status"] == "REJECTED"
    assert res_a["reason_code"] == "storage_error"
    assert observed_lock_during_unlink == [True]
    assert not (uf_dir / "registry.lock").exists()

    # Attempt B runs immediately after A releases lock and commits same ID/weight/content cleanly.
    monkeypatch.undo()
    res_b = add_user_font(src_ttf, font_id="same_id", user_fonts_dir=uf_dir)
    assert res_b["status"] == "OK"
    stored_b = Path(res_b["stored_path"])
    assert stored_b.is_file()
    reg = FontRegistry(user_fonts_dir=uf_dir)
    assert reg.default_font_id == "same_id"
    reg.load_pillow_font(16, font_id="same_id", verify_sha256=True)

    # Pre-existing content-addressed destination with mismatched bytes MUST fail closed (no overwrite).
    tampered_bytes = b"CORRUPTED_COLLISION"
    stored_b.write_bytes(tampered_bytes)
    res_col = add_user_font(src_ttf, font_id="same_id", user_fonts_dir=uf_dir)
    assert res_col["status"] == "REJECTED"
    assert res_col["reason_code"] == "storage_error"
    assert stored_b.read_bytes() == tampered_bytes


def test_r2_a04_malformed_nested_weights_or_sha256_rejected_without_orphan(tmp_path: Path) -> None:
    src_ttf = tmp_path / "Valid.ttf"
    shutil.copyfile(_bundled_regular_ttf(), src_ttf)

    for bad_field in ("weights", "sha256"):
        uf_dir = tmp_path / f"uf_bad_{bad_field}"
        uf_dir.mkdir(parents=True)
        payload = {
            "schema_version": USER_FONT_REGISTRY_SCHEMA,
            "active_default_font_id": None,
            "fonts": {
                "bad_entry": {
                    "family": "Bad Entry",
                    "weights": 7 if bad_field == "weights" else {},
                    "sha256": 7 if bad_field == "sha256" else {},
                }
            },
        }
        reg_path = uf_dir / "registry.json"
        reg_text = json.dumps(payload)
        reg_path.write_text(reg_text, encoding="utf-8")

        res = add_user_font(src_ttf, font_id="bad_entry", user_fonts_dir=uf_dir)
        assert res["status"] == "REJECTED"
        assert res["reason_code"] == "registry_corrupt"
        assert reg_path.read_text(encoding="utf-8") == reg_text
        assert not (uf_dir / "files").exists()


def test_r2_a05_entry_default_usable_checks_all_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uf_dir = tmp_path / "uf_all_weights"
    monkeypatch.delenv("KANNIMY_DEFAULT_FONT", raising=False)
    reg_ttf = tmp_path / "Reg.ttf"
    bold_ttf = tmp_path / "Bold.ttf"
    shutil.copyfile(_bundled_regular_ttf(), reg_ttf)
    shutil.copyfile(_bundled_bold_ttf(), bold_ttf)

    r1 = add_user_font(reg_ttf, font_id="dual_font", user_fonts_dir=uf_dir)
    r2 = add_user_font(bold_ttf, font_id="dual_font", weight="bold", user_fonts_dir=uf_dir)
    assert r1["status"] == "OK" and r2["status"] == "OK"

    # Both weights valid -> custom default active without notice.
    ok_reg = FontRegistry(user_fonts_dir=uf_dir)
    assert ok_reg.default_font_id == "dual_font"
    assert ok_reg.default_fallback_notice is None

    # Deleting bold binary -> default resolution falls back safely to be_vietnam_pro WITH notice.
    bold_stored = Path(r2["stored_path"])
    bold_bytes = bold_stored.read_bytes()
    bold_stored.unlink()
    miss_reg = FontRegistry(user_fonts_dir=uf_dir)
    assert miss_reg.default_font_id == "be_vietnam_pro"
    assert miss_reg.default_fallback_notice is not None
    assert "bold" in miss_reg.default_fallback_notice

    # Tampering bold binary -> falls back WITH SHA-256 notice; explicit request still raises.
    bold_stored.write_bytes(bold_bytes[:-1] + b"\x01")
    tamp_reg = FontRegistry(user_fonts_dir=uf_dir)
    assert tamp_reg.default_font_id == "be_vietnam_pro"
    assert tamp_reg.default_fallback_notice is not None
    assert "SHA-256 mismatch" in tamp_reg.default_fallback_notice and "bold" in tamp_reg.default_fallback_notice
    with pytest.raises(FontRegistryError, match="SHA-256 mismatch"):
        tamp_reg.load_pillow_font(16, font_id="dual_font", weight="bold", verify_sha256=True)


def test_r3_a01_nested_null_maps_and_malformed_alt_auto_id(tmp_path: Path) -> None:
    src_ttf = tmp_path / "Valid.ttf"
    shutil.copyfile(_bundled_regular_ttf(), src_ttf)

    # 1) Nested maps explicitly set to JSON null MUST return REJECTED/registry_corrupt (no AttributeError/TypeError).
    for null_field in ("weights", "sha256", "original_filenames"):
        uf_dir = tmp_path / f"uf_null_{null_field}"
        uf_dir.mkdir(parents=True)
        entry = {
            "family": "Null Field",
            "weights": {},
            "sha256": {},
            "original_filenames": {},
        }
        entry[null_field] = None
        payload = {
            "schema_version": USER_FONT_REGISTRY_SCHEMA,
            "active_default_font_id": None,
            "fonts": {"null_entry": entry},
        }
        reg_path = uf_dir / "registry.json"
        reg_text = json.dumps(payload)
        reg_path.write_text(reg_text, encoding="utf-8")

        res = add_user_font(src_ttf, font_id="null_entry", user_fonts_dir=uf_dir)
        assert res["status"] == "REJECTED"
        assert res["reason_code"] == "registry_corrupt"
        assert reg_path.read_text(encoding="utf-8") == reg_text
        assert not (uf_dir / "files").exists()

    # 2) Malformed alternate auto-ID entry (comic_2.sha256 = 7) MUST NOT raise AttributeError.
    uf_alt = tmp_path / "uf_malformed_alt"
    uf_alt.mkdir(parents=True)
    alt_payload = {
        "schema_version": USER_FONT_REGISTRY_SCHEMA,
        "active_default_font_id": None,
        "fonts": {
            "comic": {"family": "Comic", "weights": {"regular": "files/comic/a.ttf"}, "sha256": {"regular": "0" * 64}},
            "comic_2": {"family": "Comic", "weights": {}, "sha256": 7},
        },
    }
    (uf_alt / "registry.json").write_text(json.dumps(alt_payload), encoding="utf-8")
    res_alt = add_user_font(src_ttf, family="Comic", set_default=False, user_fonts_dir=uf_alt)
    assert res_alt["status"] == "OK"
    assert res_alt["font_id"] == "comic_3"


def test_r3_a02_integrity_cache_bound_to_expected_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uf_dir = tmp_path / "uf_shared_path"
    monkeypatch.delenv("KANNIMY_DEFAULT_FONT", raising=False)
    src_ttf = tmp_path / "Shared.ttf"
    shutil.copyfile(_bundled_regular_ttf(), src_ttf)

    added = add_user_font(src_ttf, font_id="shared_font", user_fonts_dir=uf_dir)
    assert added["status"] == "OK"
    rel = Path(added["stored_path"]).relative_to(uf_dir).as_posix()
    good_sha = added["sha256"]

    # Positive case: regular and bold share the same file AND the same valid SHA-256.
    reg_path = uf_dir / "registry.json"
    raw = json.loads(reg_path.read_text(encoding="utf-8"))
    raw["fonts"]["shared_font"]["weights"] = {"regular": rel, "bold": rel}
    raw["fonts"]["shared_font"]["sha256"] = {"regular": good_sha, "bold": good_sha}
    reg_path.write_text(json.dumps(raw), encoding="utf-8")
    ok_reg = FontRegistry(user_fonts_dir=uf_dir)
    assert ok_reg.default_font_id == "shared_font"
    assert ok_reg.default_fallback_notice is None

    # Negative case: bold checked first (valid) and regular shares the same file with a DIFFERENT SHA-256.
    # Cache MUST NOT mask regular's mismatch; default_font_id must fall back to be_vietnam_pro with notice.
    raw["fonts"]["shared_font"]["sha256"] = {"regular": "a" * 64, "bold": good_sha}
    reg_path.write_text(json.dumps(raw), encoding="utf-8")
    bad_reg = FontRegistry(user_fonts_dir=uf_dir)
    assert bad_reg.default_font_id == "be_vietnam_pro"
    assert bad_reg.default_fallback_notice is not None
    assert "SHA-256 mismatch" in bad_reg.default_fallback_notice
    assert "regular" in bad_reg.default_fallback_notice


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







