"""Regression tests for CONSULT-TIER1-R3 blockers (R3-B01 through R3-B05)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kannimy.pipeline import (
    run_prepare_stage,
    run_resume_stage,
    run_submit_stage,
    run_vision_stage,
)
from kannimy.providers.gpu.base import (
    GpuDuplicateJobError,
    GpuJobFailedError,
    GpuUncertainStateError,
    VisionJobRequest,
    verify_artifact_matches_request,
)
from kannimy.providers.gpu.mock_provider import MockGpuProvider
from kannimy.providers.gpu.registry import GpuProviderRegistry
from kannimy.vision.pipeline_worker import (
    WorkerJobSpec,
    _extract_candidates,
    _safe_atomic_write_bytes,
    execute_shared_vision_pipeline,
)
from kannimy.vision.precision import GpuCapability
from kannimy.vision.regions import ArtifactIntegrityError, stamp_artifact_sha256
from kannimy.workspace import compute_sha256


def _make_series(tmp_path: Path, *, pages: int = 2) -> tuple[Path, list[Path], dict[str, str]]:
    sdir = tmp_path / "series_r3"
    ch_dir = sdir / "chapters" / "chapter_1"
    ch_dir.mkdir(parents=True)
    paths: list[Path] = []
    hashes: dict[str, str] = {}
    assets = []
    for i in range(pages):
        fname = f"{i + 1:03d}.png"
        p = ch_dir / fname
        Image.new("RGB", (300, 400), (255, 255, 255)).save(p, format="PNG")
        h = compute_sha256(p)
        paths.append(p)
        hashes[fname] = h
        assets.append({
            "index": i,
            "filename": fname,
            "width": 300,
            "height": 400,
            "size_bytes": p.stat().st_size,
            "sha256": h,
        })
    (sdir / "series.json").write_text(
        json.dumps({
            "schema_version": "kannimy-series/1.0",
            "title": "R3 Reg",
            "slug": "r3-reg",
            "reading_direction": "rtl",
            "target_language": "vi",
        }),
        encoding="utf-8",
    )
    (sdir / "lore.txt").write_text("", encoding="utf-8")
    (ch_dir / "chapter.json").write_text(
        json.dumps({
            "schema_version": "kannimy-chapter/1.0",
            "chapter_number": "1",
            "language": "en",
            "page_count": pages,
            "assets": assets,
        }),
        encoding="utf-8",
    )
    return sdir, paths, hashes


def test_r3_b01_logical_job_key_blocks_second_run_after_uncertain(tmp_path: Path):
    sdir, paths, hashes = _make_series(tmp_path, pages=1)
    calls = {"n": 0}

    class UncertainProvider:
        capabilities = MockGpuProvider().capabilities

        def run_vision_job(self, r):
            calls["n"] += 1
            raise GpuUncertainStateError("timeout")

    reg1 = GpuProviderRegistry()
    reg1.register("modal", UncertainProvider)
    req1 = VisionJobRequest(
        job_id="exec-1",
        logical_job_key="r3-reg/chapter_1/modal",
        series_dir=sdir,
        series_slug="r3-reg",
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="rtl",
        image_paths=paths,
        source_hashes=hashes,
        output_dir=sdir / "output" / "chapter_1" / "modal",
        output_namespace="modal",
    )
    with pytest.raises(GpuUncertainStateError):
        reg1.dispatch_with_policy(req1, primary="modal")
    assert calls["n"] == 1

    # Brand new execution ID, SAME logical_job_key -> MUST be blocked with only 1 ledger entry!
    reg2 = GpuProviderRegistry()
    reg2.register("modal", UncertainProvider)
    req2 = VisionJobRequest(**{**req1.__dict__, "job_id": "exec-2-different-id"})
    with pytest.raises(GpuDuplicateJobError, match="logical_job"):
        reg2.dispatch_with_policy(req2, primary="modal")
    assert calls["n"] == 1

    ledger = json.loads((sdir / "output" / "chapter_1" / "modal" / "_jobs_ledger.json").read_text(encoding="utf-8"))
    assert len(ledger) == 1
    assert ledger["exec-1"]["status"] == "UNCERTAIN"


def test_r3_b02_failed_rerun_cannot_reuse_old_artifact_with_new_snapshot(tmp_path: Path):
    sdir, paths, _ = _make_series(tmp_path, pages=1)

    # 1. Vision run #1 succeeds
    run_vision_stage(sdir, "chapter_1", provider="mock", output_ns="mock")
    reqs = run_prepare_stage(sdir, "chapter_1", output_ns="mock")

    # 2. Mutate source image AND update chapter.json metadata cleanly
    Image.new("RGB", (300, 400), (200, 220, 240)).save(paths[0], format="PNG")
    ch_json = sdir / "chapters" / "chapter_1" / "chapter.json"
    ch_data = json.loads(ch_json.read_text(encoding="utf-8"))
    ch_data["assets"][0]["size_bytes"] = paths[0].stat().st_size
    ch_data["assets"][0]["sha256"] = compute_sha256(paths[0])
    ch_json.write_text(json.dumps(ch_data, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3. Vision run #2 fails
    class BoomProvider:
        capabilities = MockGpuProvider().capabilities

        def run_vision_job(self, r):
            raise RuntimeError("simulated rerun failure")

    with pytest.raises(RuntimeError, match="simulated rerun failure"):
        run_vision_stage(sdir, "chapter_1", provider="mock", output_ns="mock", gpu_provider_instance=BoomProvider())

    # 4. Downstream stages MUST refuse stale artifact from run #1!
    with pytest.raises(RuntimeError, match="not COMPLETED"):
        run_prepare_stage(sdir, "chapter_1", output_ns="mock")
    resp = {
        "schema_version": "kannimy-translation-response/1.0",
        "request_id": reqs[0].request_id,
        "artifact_sha256": reqs[0].artifact_sha256,
        "translations": [{"region_id": r.region_id, "translation": "Xin chào!"} for r in reqs[0].regions],
    }
    with pytest.raises(RuntimeError, match="not COMPLETED"):
        run_submit_stage(sdir, "chapter_1", resp, request_id=reqs[0].request_id, output_ns="mock")
    with pytest.raises(RuntimeError, match="not COMPLETED"):
        run_resume_stage(sdir, "chapter_1", output_ns="mock")


def test_r3_b03_safe_atomic_write_blocks_parent_reparse_point_before_resolve(tmp_path: Path):
    target_dir = tmp_path / "protected_chapters"
    target_dir.mkdir()
    secret_file = target_dir / "chapter.json"
    secret_file.write_text('{"ok": true}', encoding="utf-8")

    if os.name == "nt":
        parent_link = tmp_path / "link_parent"
        res = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(parent_link), str(target_dir)],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0
        # Even though output_root itself is a nested subdir under the junction, unresolved ancestor check blocks it!
        output_root = parent_link / "nested_out"
        with pytest.raises(ValueError, match="symlink/junction"):
            _safe_atomic_write_bytes(output_root, parent_link / "chapter.json", b'{"evil": true}')
        assert secret_file.read_text(encoding="utf-8") == '{"ok": true}'
    else:
        parent_link = tmp_path / "link_parent"
        parent_link.symlink_to(target_dir)
        with pytest.raises(ValueError, match="symlink/junction"):
            _safe_atomic_write_bytes(parent_link / "nested_out", parent_link / "chapter.json", b'{"evil": true}')
        assert secret_file.read_text(encoding="utf-8") == '{"ok": true}'


def test_r3_b04_reconciliation_checks_order_dimensions_provider_and_pass2_config(tmp_path: Path):
    sdir, paths, hashes = _make_series(tmp_path, pages=2)
    req = VisionJobRequest(
        job_id="prov-01",
        series_dir=sdir,
        series_slug="r3-reg",
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="rtl",
        image_paths=paths,
        source_hashes=hashes,
        output_dir=sdir / "output" / "chapter_1" / "mock",
        output_namespace="mock",
    )
    res = MockGpuProvider().run_vision_job(req)

    # 1. Wrong provider rejected
    with pytest.raises(GpuJobFailedError, match="provider mismatch"):
        verify_artifact_matches_request(res.artifact, req, expected_provider="modal")

    # 2. Reversed page order rejected
    rev_art = stamp_artifact_sha256(res.artifact.model_copy(update={"pages": list(reversed(res.artifact.pages))}))
    with pytest.raises(GpuJobFailedError, match="order"):
        verify_artifact_matches_request(rev_art, req, expected_provider="mock")

    # 3. Wrong page dimensions rejected
    bad_dim_p0 = res.artifact.pages[0].model_copy(update={"width": 999})
    dim_art = stamp_artifact_sha256(res.artifact.model_copy(update={"pages": [bad_dim_p0, res.artifact.pages[1]]}))
    with pytest.raises(GpuJobFailedError, match="dimension mismatch"):
        verify_artifact_matches_request(dim_art, req, expected_provider="mock")

    # 4. Pass 2 rejects mismatched request_fingerprint or detection_size
    out_dir = tmp_path / "tp_r3"
    cap = GpuCapability("CPU", False, None, False, 0.0, "cpu")
    p1 = WorkerJobSpec(
        job_id="tp-prov-01",
        series_slug="r3-reg",
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="rtl",
        provider_name="mock",
        image_paths=[paths[0]],
        source_hashes={paths[0].name: hashes[paths[0].name]},
        output_dir=out_dir,
        model_dir=tmp_path / "models",
        mode="detect_ocr_only",
        detection_size=2048,
        request_fingerprint="a" * 64,
    )
    asyncio.run(
        execute_shared_vision_pipeline(
            p1, capability_override=cap, skip_checkpoint_verify=True,
            detect_fn=lambda *a: asyncio.sleep(0, result=([], None, None)),
            ocr_fn=lambda *a: asyncio.sleep(0, result=[]),
            lama_fn=lambda img, *a: asyncio.sleep(0, result=img),
        )
    )
    p2_bad_fp = WorkerJobSpec(**{**p1.__dict__, "mode": "inpaint_only", "request_fingerprint": "b" * 64})
    with pytest.raises(ArtifactIntegrityError, match="config/request_fingerprint mismatch"):
        asyncio.run(
            execute_shared_vision_pipeline(
                p2_bad_fp, capability_override=cap, skip_checkpoint_verify=True,
                detect_fn=lambda *a: asyncio.sleep(0, result=([], None, None)),
                ocr_fn=lambda *a: asyncio.sleep(0, result=[]),
                lama_fn=lambda img, *a: asyncio.sleep(0, result=img),
            )
        )
    p2_bad_det = WorkerJobSpec(**{**p1.__dict__, "mode": "inpaint_only", "detection_size": 1024})
    with pytest.raises(ArtifactIntegrityError, match="config/request_fingerprint mismatch"):
        asyncio.run(
            execute_shared_vision_pipeline(
                p2_bad_det, capability_override=cap, skip_checkpoint_verify=True,
                detect_fn=lambda *a: asyncio.sleep(0, result=([], None, None)),
                ocr_fn=lambda *a: asyncio.sleep(0, result=[]),
                lama_fn=lambda img, *a: asyncio.sleep(0, result=img),
            )
        )


def test_r3_b05_missed_textline_inside_merged_bbox_is_preserved_as_empty():
    class FakeTL:
        def __init__(self, x1, y1, x2, y2):
            self.pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)

    class FakeMergedRegion:
        def __init__(self, lines, text):
            self.lines = [tl.pts for tl in lines]
            xs = [p[0] for tl in lines for p in tl.pts]
            ys = [p[1] for tl in lines for p in tl.pts]
            self.xyxy = (min(xs), min(ys), max(xs), max(ys))
            self.text = text
            self.prob = 0.96
            self.vertical = False
            self.angle = 0.0
            self.font_size = 18

        def get_font_colors(self):
            return (0, 0, 0), (255, 255, 255)

    # Merged region covers two widely spaced lines: y=[20..40] and y=[120..140] -> bbox y=[20..140]
    line_top = FakeTL(40, 20, 220, 40)
    line_bot = FakeTL(40, 120, 220, 140)
    # Omitted textline sits RIGHT IN THE MIDDLE inside the merged bbox y=[70..90]!
    missed_inside_bbox = FakeTL(60, 70, 200, 90)
    merged = FakeMergedRegion([line_top, line_bot], "Top Bottom")

    # Valid merged lines produce 0 false ocr_empty entries
    c_ok = _extract_candidates([merged], raw_textlines=[line_top, line_bot])
    assert len(c_ok) == 1 and c_ok[0].source_text == "Top Bottom"

    # Missed textline inside merged bbox MUST be preserved as ocr_empty!
    c_missed = _extract_candidates([merged], raw_textlines=[line_top, line_bot, missed_inside_bbox])
    assert len(c_missed) == 2
    assert c_missed[1].source_text == ""
