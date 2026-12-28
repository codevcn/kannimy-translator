"""Standalone tests for .agents/skills/kannimy-series-check/scripts/check_series_completeness.py."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from kannimy.config import find_project_root

SCRIPT_PATH = (
    find_project_root()
    / ".agents"
    / "skills"
    / "kannimy-series-check"
    / "scripts"
    / "check_series_completeness.py"
)

_COMPLETE_LORE = """# Lore notes
## 1. Tổng quan bộ truyện
- Thể loại / Tags: Comedy, Slice of Life
- Tóm tắt: Truyện kiểm thử độc lập với tiếng Việt đầy đủ dấu.

## 2. Nhân vật chính & Vai vế
-

## 3. Cặp xưng hô đã chốt
-

## 4. Thuật ngữ / Tên riêng
-

## 5. Văn phong & Lưu ý khác
- Phong cách hội thoại:
- Lưu ý khác:
"""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _create_series(
    root: Path,
    *,
    folder_name: str = "demo-series",
    chapter_id: str = "chapter_01",
    language: str = "en",
    include_cover: bool = True,
    include_enrichment: bool = True,
    description: str | None = "Mô tả truyện kiểm thử.",
    tags: list[str] | None = None,
    lore_text: str | None = _COMPLETE_LORE,
    spoof_png_as_jpeg: bool = False,
) -> Path:
    sdir = root / folder_name
    cdir = sdir / "chapters" / chapter_id
    cdir.mkdir(parents=True)

    img_path = cdir / "001.png"
    img = Image.new("RGB", (64, 96), color=(250, 250, 250))
    img.save(img_path, format="JPEG" if spoof_png_as_jpeg else "PNG")

    ch_payload = {
        "schema_version": "kannimy-chapter/1.0",
        "chapter_number": "1",
        "language": language,
        "page_count": 1,
        "assets": [
            {
                "index": 0,
                "filename": "001.png",
                "width": 64,
                "height": 96,
                "size_bytes": img_path.stat().st_size,
                "sha256": _sha256(img_path),
            }
        ],
    }
    (cdir / "chapter.json").write_text(json.dumps(ch_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    s_payload: dict[str, object] = {
        "schema_version": "kannimy-series/1.0",
        "title": "Truyện Kiểm Thử",
        "slug": "demo-series",
        "provider": "mangadex",
        "reading_direction": "rtl",
        "target_language": "vi",
        "source_language": "en",
        "tags": ["Comedy"] if tags is None else tags,
    }
    if description is not None:
        s_payload["description"] = description
    if include_enrichment:
        s_payload.update(
            {
                "original_title": "Original Demo",
                "authors": ["Author A"],
                "artists": ["Artist A"],
                "status": "ongoing",
                "original_language": "ja",
            }
        )
    if include_cover:
        cov = sdir / "cover.jpg"
        Image.new("RGB", (48, 64), color=(100, 120, 140)).save(cov, format="JPEG")
        s_payload["cover_filename"] = "cover.jpg"
        s_payload["cover_sha256"] = _sha256(cov)

    (sdir / "series.json").write_text(json.dumps(s_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if lore_text is not None:
        (sdir / "lore.txt").write_text(lore_text, encoding="utf-8")
    return sdir


def _run_check(*args: str) -> tuple[int, dict[str, object]]:
    env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args, "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert proc.stdout.strip(), f"Empty stdout; stderr={proc.stderr!r}"
    return proc.returncode, json.loads(proc.stdout)


def _snapshot_tree(root: Path) -> dict[str, tuple[int, str]]:
    snap: dict[str, tuple[int, str]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            snap[rel] = (p.stat().st_size, _sha256(p))
    return snap


def test_series_check_ready_and_read_only_invariant(tmp_path: Path):
    sdir = _create_series(tmp_path, folder_name="Truyện Tiếng Việt (Có dấu cách)")
    before = _snapshot_tree(sdir)

    code, report = _run_check(str(sdir), "--chapter", "chapter_01")
    after = _snapshot_tree(sdir)

    assert code == 0
    assert report["schema_version"] == "kannimy-series-check/1.0"
    assert report["status"] == "READY"
    assert report["exit_code"] == 0
    assert report["hashes_verified"] is True
    assert report["checked_chapters"] == ["chapter_01"]
    assert report["summary"]["technical_errors"] == 0
    assert report["summary"]["missing_context_critical"] == 0
    assert report["summary"]["missing_metadata_enrichment"] == 0
    assert report["summary"]["optional_notes"] >= 4
    assert after == before


def test_series_check_incomplete_and_strict_lore(tmp_path: Path):
    sdir = _create_series(tmp_path, include_cover=False, include_enrichment=False, description="", tags=[])
    code, report = _run_check(str(sdir))
    assert code == 1
    assert report["status"] == "INCOMPLETE"
    crit_codes = {it["code"] for it in report["checks"]["missing_context_critical"]}
    enrich_codes = {it["code"] for it in report["checks"]["missing_metadata_enrichment"]}
    assert {"MISSING_DESCRIPTION", "MISSING_TAGS"} <= crit_codes
    assert {"MISSING_COVER_FILE", "MISSING_AUTHORS", "MISSING_ARTISTS", "MISSING_ORIGINAL_TITLE"} <= enrich_codes

    sdir_strict = _create_series(tmp_path / "strict")
    code_s, rep_s = _run_check(str(sdir_strict), "--strict-lore")
    assert code_s == 1
    assert rep_s["status"] == "INCOMPLETE"
    strict_codes = {it["code"] for it in rep_s["checks"]["missing_context_critical"]}
    assert {"LORE_SECTION_2_EMPTY", "LORE_SECTION_3_EMPTY", "LORE_SECTION_4_EMPTY", "LORE_SECTION_5_EMPTY"} <= strict_codes


def test_series_check_invalid_cases_and_skip_hash(tmp_path: Path):
    # 1. SHA-256 mismatch
    s_bad_sha = _create_series(tmp_path / "bad_sha")
    img = s_bad_sha / "chapters" / "chapter_01" / "001.png"
    raw = bytearray(img.read_bytes())
    raw[-1] ^= 0x01
    img.write_bytes(bytes(raw))
    code, rep = _run_check(str(s_bad_sha))
    assert code == 2
    assert rep["status"] == "INVALID"
    assert any(it["code"] == "ASSET_SHA256_MISMATCH" for it in rep["checks"]["technical_errors"])

    # --skip-hash must honestly report hashes_verified=False
    code_sh, rep_sh = _run_check(str(s_bad_sha), "--skip-hash")
    assert rep_sh["hashes_verified"] is False
    assert not any(it["code"] == "ASSET_SHA256_MISMATCH" for it in rep_sh["checks"]["technical_errors"])

    # 2. Extension/format spoof (.png containing JPEG)
    s_spoof = _create_series(tmp_path / "spoof", spoof_png_as_jpeg=True)
    code_sp, rep_sp = _run_check(str(s_spoof))
    assert code_sp == 2
    assert rep_sp["status"] == "INVALID"
    assert any(it["code"] == "CORRUPT_ASSET_IMAGE" for it in rep_sp["checks"]["technical_errors"])

    # 3. Unsupported language outside v1
    s_lang = _create_series(tmp_path / "bad_lang", language="fra")
    code_lg, rep_lg = _run_check(str(s_lang))
    assert code_lg == 2
    assert any(it["code"] == "UNSUPPORTED_CHAPTER_LANGUAGE" for it in rep_lg["checks"]["technical_errors"])

    # 4. Malformed series.json
    s_json = _create_series(tmp_path / "bad_json")
    (s_json / "series.json").write_text("{broken json", encoding="utf-8")
    code_js, rep_js = _run_check(str(s_json))
    assert code_js == 2
    assert any(it["code"] == "MALFORMED_SERIES_JSON" for it in rep_js["checks"]["technical_errors"])


def test_series_check_blocks_lore_symlink_escape(tmp_path: Path):
    sdir = _create_series(tmp_path / "sym", lore_text=None)
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("SECRET_OUTSIDE", encoding="utf-8")
    link = sdir / "lore.txt"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("OS does not permit creating symlinks without elevated privilege.")

    code, rep = _run_check(str(sdir))
    assert code == 2
    assert rep["status"] == "INVALID"
    assert any(it["code"] == "UNSAFE_LORE_PATH" for it in rep["checks"]["technical_errors"])
