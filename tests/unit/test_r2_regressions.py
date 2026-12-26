"""Regression tests for CONSULT-TIER1-R2 blockers (R2-B01 through R2-B06)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kannimy.config import find_project_root
from kannimy.contracts import RegionsArtifact
from kannimy.pipeline import run_prepare_stage, run_resume_stage, run_submit_stage, run_vision_stage
from kannimy.providers.gpu.base import (
    GpuDuplicateJobError,
    GpuJobFailedError,
    VisionJobRequest,
    compute_request_fingerprint,
)
from kannimy.providers.gpu.kaggle_provider import KaggleGpuProvider, _build_allowlisted_code_bundle
from kannimy.providers.gpu.mock_provider import MockGpuProvider
from kannimy.providers.gpu.registry import GpuProviderRegistry
from kannimy.vision.pipeline_worker import (
    WorkerJobSpec,
    _extract_candidates,
    _safe_atomic_write_bytes,
    execute_shared_vision_pipeline,
)
from kannimy.vision.precision import GpuCapability
from kannimy.vision.regions import ArtifactIntegrityError, stamp_artifact_sha256, verify_artifact_integrity
from kannimy.workspace import compute_sha256


def _make_series(tmp_path: Path, *, pages: int = 2) -> tuple[Path, list[Path], dict[str, str]]:
    sdir = tmp_path / "series_r2"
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
            "title": "R2 Reg",
            "slug": "r2-reg",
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


def _run_isolated_bundle_probe(bundle_root: Path, cwd: Path) -> None:
    env = {
        k: v for k, v in os.environ.items()
        if k.upper() in ("PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE")
    }
    env["PYTHONPATH"] = str(bundle_root / "src")
    env["PYTHONUTF8"] = "1"
    code = (
        "from kannimy.config import find_project_root; "
        "from kannimy.vision.pipeline_worker import load_flat_bg_config_from_toml; "
        "from kannimy.vision.upstream_bridge import load_models_lock; "
        "root = find_project_root(); "
        "cfg = load_flat_bg_config_from_toml(); "
        "lock = load_models_lock(); "
        "assert 'detect_default' in lock and cfg.ring_flat_ratio_min > 0; "
        "print(str(root))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"Isolated bundle probe failed: stdout={proc.stdout} stderr={proc.stderr}"
    assert Path(proc.stdout.strip()).resolve() == bundle_root.resolve()


def test_r2_b01_isolated_kaggle_and_modal_bundles_load_config_and_lock(tmp_path: Path):
    repo = find_project_root()
    empty_cwd = tmp_path / "empty_cwd"
    empty_cwd.mkdir()

    # 1. Real Kaggle bundle produced by _build_allowlisted_code_bundle
    bundle_zip = tmp_path / "kannimy_bundle.zip"
    _build_allowlisted_code_bundle(repo, bundle_zip)
    k_extract = tmp_path / "kaggle_code"
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        zf.extractall(k_extract)
    assert (k_extract / "pyproject.toml").is_file()
    _run_isolated_bundle_probe(k_extract, empty_cwd)

    # 2. Mirror Modal /app layout: pyproject.toml + configs/ + src/kannimy/
    m_root = tmp_path / "modal_app"
    m_root.mkdir()
    shutil.copy2(repo / "pyproject.toml", m_root / "pyproject.toml")
    shutil.copytree(repo / "configs", m_root / "configs")
    shutil.copytree(repo / "src" / "kannimy", m_root / "src" / "kannimy")
    _run_isolated_bundle_probe(m_root, empty_cwd)

    # 3. Verify modal_worker.py source explicitly bundles pyproject.toml
    mw_text = (repo / "workers" / "modal_worker.py").read_text(encoding="utf-8")
    assert 'remote_path=f"{APP_ROOT}/pyproject.toml"' in mw_text


def test_r2_b02_input_snapshot_enforced_across_stages_and_worker_blocks_junction(tmp_path: Path):
    sdir, _, _ = _make_series(tmp_path, pages=1)
    vis = run_vision_stage(sdir, "chapter_1", provider="mock", output_ns="mock")
    reqs = run_prepare_stage(sdir, "chapter_1", output_ns="mock")

    # Mutate chapter.json metadata (image bytes untouched!) after vision stage.
    ch_json = sdir / "chapters" / "chapter_1" / "chapter.json"
    data = json.loads(ch_json.read_text(encoding="utf-8"))
    data["chapter_title"] = "Tampered After Vision"
    ch_json.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    with pytest.raises(RuntimeError, match="Source immutability violation"):
        run_prepare_stage(sdir, "chapter_1", output_ns="mock")

    resp = {
        "schema_version": "kannimy-translation-response/1.0",
        "request_id": reqs[0].request_id,
        "artifact_sha256": reqs[0].artifact_sha256,
        "translations": [{"region_id": r.region_id, "translation": "Xin chào!"} for r in reqs[0].regions],
    }
    with pytest.raises(RuntimeError, match="Source immutability violation"):
        run_submit_stage(sdir, "chapter_1", resp, request_id=reqs[0].request_id, output_ns="mock")
    with pytest.raises(RuntimeError, match="Source immutability violation"):
        run_resume_stage(sdir, "chapter_1", output_ns="mock")

    # Worker _safe_atomic_write_bytes must block Windows NTFS junction output_dir (or symlink if allowed)
    ch_dir = sdir / "chapters" / "chapter_1"
    if os.name == "nt":
        junc = tmp_path / "junc_out"
        res = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junc), str(ch_dir)],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0
        with pytest.raises(ValueError, match="symlink/junction"):
            _safe_atomic_write_bytes(junc, junc / "regions.json", b"{}")


def test_r2_b03_page_mismatch_missing_clean_sha_and_bad_source_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sdir, paths, hashes = _make_series(tmp_path, pages=2)

    # 1. Two runs produce distinct job_ids
    v1 = run_vision_stage(sdir, "chapter_1", provider="mock", output_ns="m1")
    v2 = run_vision_stage(sdir, "chapter_1", provider="mock", output_ns="m2")
    assert v1.job_id != v2.job_id

    # 2. Fake Kaggle runner returns stale 001.png artifact for a 002.png request WITH identical job_id!
    monkeypatch.setenv("KAGGLE_USERNAME", "hipbiquang")
    monkeypatch.setenv("KAGGLE_KEY", "KGAT_" + "MOCK_1234567890123456")
    stale_stage = tmp_path / "stale_001"
    req_001 = VisionJobRequest(
        job_id="same-job-id",
        series_dir=stale_stage,
        series_slug="r2-reg",
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="rtl",
        image_paths=paths,
        source_hashes=hashes,
        output_dir=stale_stage / "output" / "chapter_1",
        selected_pages=["001.png"],
    )
    stale_res = MockGpuProvider().run_vision_job(req_001)

    req_002 = VisionJobRequest(
        job_id="same-job-id",
        series_dir=sdir,
        series_slug="r2-reg",
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="rtl",
        image_paths=paths,
        source_hashes=hashes,
        output_dir=sdir / "output" / "chapter_1" / "kaggle",
        output_namespace="kaggle",
        selected_pages=["002.png"],
    )

    def fake_kaggle_stale_001(cmd, env, **kw):
        joined = " ".join(cmd)
        if "datasets" in joined and "status" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="ready", stderr="")
        if "status" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="complete", stderr="")
        if "output" in joined:
            dl_dir = Path(cmd[cmd.index("-p") + 1])
            kaggle_stale = stamp_artifact_sha256(stale_res.artifact.model_copy(update={"provider": "kaggle"}))
            (dl_dir / "regions.json").write_text(
                json.dumps(kaggle_stale.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
            if stale_res.clean_dir:
                (dl_dir / "clean").mkdir(parents=True, exist_ok=True)
                for p in stale_res.clean_dir.glob("*.png"):
                    (dl_dir / "clean" / p.name).write_bytes(p.read_bytes())
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    kp = KaggleGpuProvider(runner=fake_kaggle_stale_001, sleep_fn=lambda _: None)
    with pytest.raises(GpuJobFailedError, match="fingerprint mismatch|pages/order/source hashes mismatch"):
        kp.run_vision_job(req_002)

    # 3. Missing clean_sha256 MUST fail verify_artifact_integrity even if re-stamped!
    tampered_art = stamp_artifact_sha256(
        stale_res.artifact.model_copy(
            update={"pages": [stale_res.artifact.pages[0].model_copy(update={"clean_sha256": None})]}
        )
    )
    with pytest.raises(ArtifactIntegrityError, match="Missing required clean_sha256"):
        verify_artifact_integrity(tampered_art, clean_dir=stale_res.clean_dir, verify_clean_files=True)

    # 4. Worker MUST verify actual disk input SHA-256 before calling detect_fn!
    called = {"det": 0}

    async def boom_detect(img, cfg, dev):
        called["det"] += 1
        return [], None, None

    bad_job = WorkerJobSpec(
        job_id="bad-src-sha",
        series_slug="r2-reg",
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="rtl",
        provider_name="mock",
        image_paths=[paths[0]],
        source_hashes={paths[0].name: "0" * 64},
        output_dir=tmp_path / "bad_sha_out",
        model_dir=tmp_path / "models",
    )
    with pytest.raises(ValueError, match="Input image SHA-256 mismatch"):
        asyncio.run(
            execute_shared_vision_pipeline(
                bad_job,
                capability_override=GpuCapability("CPU", False, None, False, 0.0, "cpu"),
                skip_checkpoint_verify=True,
                detect_fn=boom_detect,
                ocr_fn=lambda *a: asyncio.sleep(0, result=[]),
                lama_fn=lambda img, *a: asyncio.sleep(0, result=img),
            )
        )
    assert called["det"] == 0


def test_r2_b04_multiline_ocr_region_not_marked_empty():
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
            self.prob = 0.95
            self.vertical = False
            self.angle = 0.0
            self.font_size = 18

        def get_font_colors(self):
            return (0, 0, 0), (255, 255, 255)

    # 5 small lines stacked vertically inside ONE merged speech bubble (each line IoU < 0.25!)
    five_lines = [FakeTL(50, 20 + i * 25, 210, 40 + i * 25) for i in range(5)]
    merged = FakeMergedRegion(five_lines, "L1 L2 L3 L4 L5")
    dropped = FakeTL(300, 300, 380, 330)

    cands_no_drop = _extract_candidates([merged], raw_textlines=five_lines)
    assert len(cands_no_drop) == 1
    assert cands_no_drop[0].source_text == "L1 L2 L3 L4 L5"

    cands_with_drop = _extract_candidates([merged], raw_textlines=[*five_lines, dropped])
    assert len(cands_with_drop) == 2
    assert cands_with_drop[1].source_text == ""


def test_r2_b05_concurrent_registry_dispatch_and_terminal_failed_status(tmp_path: Path):
    sdir, paths, hashes = _make_series(tmp_path, pages=1)
    req = VisionJobRequest(
        job_id="concurrent-job-01",
        series_dir=sdir,
        series_slug="r2-reg",
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="rtl",
        image_paths=paths,
        source_hashes=hashes,
        output_dir=sdir / "output" / "chapter_1" / "modal",
        output_namespace="modal",
    )

    barrier = threading.Barrier(2)
    results: list[str] = []
    res_lock = threading.Lock()

    class SlowMock(MockGpuProvider):
        def run_vision_job(self, r):
            time.sleep(0.1)
            return super().run_vision_job(r)

    def worker_call():
        reg = GpuProviderRegistry()
        reg.register("modal", SlowMock)
        barrier.wait()
        try:
            reg.dispatch_with_policy(req, primary="modal")
            with res_lock:
                results.append("OK")
        except GpuDuplicateJobError:
            with res_lock:
                results.append("DUP")

    t1 = threading.Thread(target=worker_call)
    t2 = threading.Thread(target=worker_call)
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)
    assert sorted(results) == ["DUP", "OK"]

    # Terminal GpuJobFailedError MUST transition ledger to FAILED (NOT stuck at RUNNING) with NO retry/fallback.
    req_fail = VisionJobRequest(
        job_id="terminal-fail-01",
        series_dir=sdir,
        series_slug="r2-reg",
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="rtl",
        image_paths=paths,
        source_hashes=hashes,
        output_dir=sdir / "output" / "chapter_1" / "modal",
        output_namespace="modal",
    )
    calls = {"primary": 0, "fallback": 0}

    class HardFail:
        capabilities = MockGpuProvider().capabilities

        def run_vision_job(self, r):
            calls["primary"] += 1
            raise GpuJobFailedError("invalid artifact")

    class CountingFallback(MockGpuProvider):
        def run_vision_job(self, r):
            calls["fallback"] += 1
            return super().run_vision_job(r)

    reg_f = GpuProviderRegistry()
    reg_f.register("modal", HardFail)
    reg_f.register("kaggle", CountingFallback)
    with pytest.raises(GpuJobFailedError):
        reg_f.dispatch_with_policy(
            req_fail, primary="modal", fallback="kaggle", allow_auto_fallback=True, max_primary_retries=2
        )
    assert calls == {"primary": 1, "fallback": 0}
    ledger = json.loads((sdir / "output" / "chapter_1" / "modal" / "_jobs_ledger.json").read_text(encoding="utf-8"))
    assert ledger["terminal-fail-01"]["status"] == "FAILED"


def test_r2_b06_two_pass_rejects_missing_or_tampered_mask(tmp_path: Path):
    _, paths, hashes = _make_series(tmp_path, pages=1)
    out_dir = tmp_path / "twopass_out"

    class FakeTL:
        def __init__(self):
            self.pts = np.array([[40, 40], [160, 40], [160, 80], [40, 80]], dtype=np.int32)

    class FakeReg:
        def __init__(self):
            self.xyxy = (40, 40, 160, 80)
            self.lines = [FakeTL().pts]
            self.text = "Hello"
            self.prob = 0.99
            self.vertical = False
            self.angle = 0.0
            self.font_size = 18

        def get_font_colors(self):
            return (0, 0, 0), (255, 255, 255)

    mask = np.zeros((400, 300), dtype=np.uint8)
    mask[40:80, 40:160] = 255

    async def fake_det(img, cfg, dev):
        return [FakeTL()], None, mask

    async def fake_ocr(img, tls, cfg, dev):
        return [FakeReg()]

    async def fake_lama(img, m, cfg, dev):
        return img.copy()

    cap = GpuCapability("CPU", False, None, False, 0.0, "cpu")
    p1 = WorkerJobSpec(
        job_id="tp-r2-01",
        series_slug="r2-reg",
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="rtl",
        provider_name="mock",
        image_paths=paths,
        source_hashes=hashes,
        output_dir=out_dir,
        model_dir=tmp_path / "models",
        mode="detect_ocr_only",
    )
    asyncio.run(
        execute_shared_vision_pipeline(
            p1, capability_override=cap, skip_checkpoint_verify=True,
            detect_fn=fake_det, ocr_fn=fake_ocr, lama_fn=fake_lama,
        )
    )

    mask_file = out_dir / "masks" / "p001_mask.png"
    assert mask_file.is_file()
    saved_bytes = mask_file.read_bytes()

    p2 = WorkerJobSpec(**{**p1.__dict__, "mode": "inpaint_only"})

    # 1. Deleted mask -> MUST fail!
    mask_file.unlink()
    with pytest.raises(ArtifactIntegrityError, match="missing"):
        asyncio.run(
            execute_shared_vision_pipeline(
                p2, capability_override=cap, skip_checkpoint_verify=True,
                detect_fn=fake_det, ocr_fn=fake_ocr, lama_fn=fake_lama,
            )
        )

    # 2. Tampered mask -> MUST fail!
    Image.new("L", (300, 400), 123).save(mask_file, format="PNG")
    with pytest.raises(ArtifactIntegrityError, match="mask SHA-256 mismatch"):
        asyncio.run(
            execute_shared_vision_pipeline(
                p2, capability_override=cap, skip_checkpoint_verify=True,
                detect_fn=fake_det, ocr_fn=fake_ocr, lama_fn=fake_lama,
            )
        )

    # 3. Restored exact mask -> MUST succeed!
    mask_file.write_bytes(saved_bytes)
    art = asyncio.run(
        execute_shared_vision_pipeline(
            p2, capability_override=cap, skip_checkpoint_verify=True,
            detect_fn=fake_det, ocr_fn=fake_ocr, lama_fn=fake_lama,
        )
    )
    assert art.pages[0].clean_sha256 is not None
