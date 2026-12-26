"""Offline Mock E2E integration tests for Milestone 4 (C16): 20 slices + 5 languages."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from kannimy.config import find_project_root
from kannimy.contracts import SUPPORTED_SOURCE_LANGS
from kannimy.pipeline import (
    run_prepare_stage,
    run_resume_stage,
    run_submit_stage,
    run_vision_stage,
)
from kannimy.workspace import compute_sha256, load_and_validate_chapter, verify_source_immutability


def _build_series(root: Path, *, lang: str = "en", pages: int = 20, reading_dir: str = "rtl") -> tuple[Path, str]:
    series_dir = root / f"series_{lang}_{pages}"
    ch_id = "chapter_1"
    ch_dir = series_dir / "chapters" / ch_id
    ch_dir.mkdir(parents=True)

    assets = []
    for i in range(pages):
        fname = f"{i + 1:03d}.png"
        p = ch_dir / fname
        Image.new("RGB", (480, 680), color=(248, 248, 250)).save(p, format="PNG")
        assets.append({
            "index": i,
            "filename": fname,
            "width": 480,
            "height": 680,
            "size_bytes": p.stat().st_size,
            "sha256": compute_sha256(p),
        })

    (series_dir / "series.json").write_text(
        json.dumps({
            "schema_version": "kannimy-series/1.0",
            "title": f"Mock {lang.upper()}",
            "slug": f"mock-{lang}",
            "reading_direction": reading_dir,
            "target_language": "vi",
            "tags": ["Romance", "Comedy", "School Life"],
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (series_dir / "lore.txt").write_text("Tsukushi -> tớ/cậu với Hinoka", encoding="utf-8")
    (ch_dir / "chapter.json").write_text(
        json.dumps({
            "schema_version": "kannimy-chapter/1.0",
            "chapter_number": "1",
            "language": lang,
            "page_count": pages,
            "assets": assets,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return series_dir, ch_id


def test_c16_mock_e2e_20_slices_with_compare_and_immutability(tmp_path: Path):
    series_dir, ch_id = _build_series(tmp_path, lang="en", pages=20, reading_dir="rtl")
    before = load_and_validate_chapter(series_dir, ch_id, verify_hashes=True)

    # 1. vision (mock, one-pass)
    vis_res = run_vision_stage(series_dir, ch_id, provider="mock")
    assert len(vis_res.artifact.pages) == 20
    assert len(vis_res.artifact.regions) == 40

    # 2. prepare
    reqs = run_prepare_stage(series_dir, ch_id, agent_name="antigravity_handoff")
    assert len(reqs) >= 1

    # 3. submit (simulate Antigravity translating every region_id in Vietnamese)
    for req in reqs:
        resp_payload = {
            "schema_version": "kannimy-translation-response/1.0",
            "request_id": req.request_id,
            "artifact_sha256": req.artifact_sha256,
            "translations": [
                {
                    "region_id": r.region_id,
                    "translation": "Được rồi! Cố lên nhé!" if r.reading_order % 2 == 0 else "Hinoka",
                }
                for r in req.regions
            ],
        }
        run_submit_stage(series_dir, ch_id, json.dumps(resp_payload, ensure_ascii=False), request_id=req.request_id)

    # 4. resume (CPU-only render + 3-column comparison images)
    report = run_resume_stage(series_dir, ch_id, emit_compare=True)
    assert report.page_count == 20
    assert report.region_count == 40
    assert report.source_integrity_verified is True
    assert len(report.comparisons) == 20
    assert (series_dir / "output" / ch_id / "test_report.json").is_file()
    assert len(list((series_dir / "output" / ch_id / "translated").glob("*.png"))) == 20
    assert len(list((series_dir / "output" / ch_id / "compare").glob("*.png"))) == 20

    # Verify original chapters/ is 100% untouched byte-for-byte
    assert verify_source_immutability(before) is True

    # Verify 3-column comparison width = 3 * 480 + 2 * 12
    comp0 = series_dir / "output" / ch_id / "compare" / "p001.png"
    with Image.open(comp0) as im:
        assert im.size == (480 * 3 + 24, 680 + 44)


@pytest.mark.parametrize("lang_code", SUPPORTED_SOURCE_LANGS)
def test_c16_contract_supports_all_five_source_languages(tmp_path: Path, lang_code: str):
    series_dir, ch_id = _build_series(tmp_path, lang=lang_code.lower(), pages=2, reading_dir="rtl" if lang_code == "JPN" else "ltr")
    vis_res = run_vision_stage(series_dir, ch_id, provider="mock")
    assert vis_res.artifact.source_language == lang_code
    reqs = run_prepare_stage(series_dir, ch_id)
    assert reqs[0].source_language == lang_code
    assert reqs[0].target_language == "VIN"
    resp = {
        "schema_version": "kannimy-translation-response/1.0",
        "request_id": reqs[0].request_id,
        "artifact_sha256": reqs[0].artifact_sha256,
        "translations": [{"region_id": r.region_id, "translation": "Thử nghiệm tiếng Việt!"} for r in reqs[0].regions],
    }
    run_submit_stage(series_dir, ch_id, resp, request_id=reqs[0].request_id)
    report = run_resume_stage(series_dir, ch_id)
    assert report.source_language == lang_code
    assert report.source_integrity_verified is True


def test_c16_cli_end_to_end_subprocess(tmp_path: Path):
    series_dir, ch_id = _build_series(tmp_path, lang="en", pages=2)
    root = find_project_root()
    env = {**os.environ, "PYTHONPATH": str(root / "src"), "PYTHONUTF8": "1"}

    def run_cli(*args: str) -> dict:
        proc = subprocess.run(
            [sys.executable, "-m", "kannimy.cli", *args],
            capture_output=True, text=True, encoding="utf-8", env=env, check=False,
        )
        assert proc.returncode == 0, f"cmd={args} stderr={proc.stderr} stdout={proc.stdout}"
        return json.loads(proc.stdout)

    v = run_cli("vision", str(series_dir), "--chapter", ch_id, "--provider", "mock", "--output-ns", "mock")
    assert v["status"] == "OK" and v["pages"] == 2 and v["output_ns"] == "mock"
    p = run_cli("prepare", str(series_dir), "--chapter", ch_id, "--output-ns", "mock")
    assert p["chunks"] == 1
    req_file = series_dir / "output" / ch_id / "mock" / "handoff" / f"{p['request_ids'][0]}_request.json"
    req_data = json.loads(req_file.read_text(encoding="utf-8"))
    resp_file = tmp_path / "resp.json"
    resp_file.write_text(
        json.dumps({
            "schema_version": "kannimy-translation-response/1.0",
            "request_id": req_data["request_id"],
            "artifact_sha256": req_data["artifact_sha256"],
            "translations": [{"region_id": r["region_id"], "translation": "Xin chào!"} for r in req_data["regions"]],
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    s = run_cli("submit", str(series_dir), "--chapter", ch_id, "--output-ns", "mock", "--response", str(resp_file))
    assert s["status"] == "OK"
    r = run_cli("resume", str(series_dir), "--chapter", ch_id, "--output-ns", "mock", "--compare")
    assert r["page_count"] == 2 and r["source_integrity_verified"] is True
