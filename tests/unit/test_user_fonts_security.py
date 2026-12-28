"""Security, SFNT/cmap parsing, junction, rollback, and integrity-cache tests for custom user fonts."""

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
from font_test_helpers import _build_real_cff_otf_from_ttf, _build_real_fvar_ttf_from_ttf, _bundled_bold_ttf, _bundled_regular_ttf, _make_minimal_sfnt_with_cmap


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
