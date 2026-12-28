"""Core unit and CLI tests for per-user custom font validation, storage, and fallback."""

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
from font_test_helpers import _bundled_bold_ttf, _bundled_regular_ttf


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
