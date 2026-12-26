"""Regression tests for every issue reproduced in CONSULT-TIER1 (T1-B01..T1-B09)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from kannimy.config import find_project_root
from kannimy.contracts import RegionRecord
from kannimy.local_agent.adapters.antigravity_handoff import AntigravityHandoffAdapter
from kannimy.local_agent.chunking import DialogueBoundaryChunker
from kannimy.local_agent.strict_validator import (
    InvalidTranslationTypeError,
    StrictTranslationValidator,
)
from kannimy.pipeline import run_prepare_stage, run_resume_stage, run_vision_stage
from kannimy.providers.gpu.base import (
    GpuDuplicateJobError,
    GpuJobFailedError,
    GpuUncertainStateError,
    VisionJobRequest,
)
from kannimy.providers.gpu.kaggle_provider import KaggleGpuProvider
from kannimy.providers.gpu.mock_provider import MockGpuProvider
from kannimy.providers.gpu.modal_provider import ModalGpuProvider
from kannimy.providers.gpu.registry import GpuProviderRegistry
from kannimy.rendering.font_registry import FontEntry, FontRegistry, FontRegistryError
from kannimy.rendering.layout import LayoutOverflowError
from kannimy.rendering.renderer import RenderConfig, render_page_regions
from kannimy.vision.inpainting import inpaint_page_routed
from kannimy.vision.pipeline_worker import WorkerJobSpec, execute_shared_vision_pipeline, load_flat_bg_config_from_toml
from kannimy.vision.precision import GpuCapability
from kannimy.vision.regions import ArtifactIntegrityError, verify_artifact_integrity
from kannimy.vision.upstream_bridge import (
    CheckpointIntegrityError,
    bootstrap_checkpoints,
    verify_required_checkpoints,
)
from kannimy.workspace import PathSecurityError, compute_sha256


def _make_series(root: Path, pages: int = 2) -> tuple[Path, list[Path], dict[str, str]]:
    sdir = root / "series"
    cdir = sdir / "chapters" / "chapter_1"
    cdir.mkdir(parents=True)
    paths: list[Path] = []
    hashes: dict[str, str] = {}
    assets = []
    for i in range(pages):
        fname = f"{i + 1:03d}.png"
        p = cdir / fname
        Image.new("RGB", (240, 320), (255, 255, 255)).save(p, format="PNG")
        sha = compute_sha256(p)
        paths.append(p)
        hashes[fname] = sha
        assets.append({"index": i, "filename": fname, "width": 240, "height": 320, "size_bytes": p.stat().st_size, "sha256": sha})
    (sdir / "series.json").write_text(
        json.dumps({
            "schema_version": "kannimy-series/1.0",
            "title": "RegTest",
            "slug": "regtest",
            "reading_direction": "rtl",
            "target_language": "vi",
            "tags": ["Romance", "School Life"],
        }),
        encoding="utf-8",
    )
    (cdir / "chapter.json").write_text(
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


def test_t1_b01_mock_provider_blocks_symlink_output_attack(tmp_path: Path):
    sdir, paths, hashes = _make_series(tmp_path, pages=1)
    orig_sha = hashes["001.png"]
    clean_dir = sdir / "output" / "chapter_1" / "clean"
    clean_dir.mkdir(parents=True)
    link_path = clean_dir / "p001.png"
    try:
        link_path.symlink_to(paths[0])
    except OSError:
        # Windows without Developer Mode / Admin may deny file symlinks; test directory junction instead.
        out_clean_dir = sdir / "output" / "chapter_1"
        import shutil
        shutil.rmtree(clean_dir)
        subprocess.run(["cmd", "/c", "mklink", "/J", str(clean_dir), str(paths[0].parent)], check=True, capture_output=True)
    req = VisionJobRequest(
        job_id="b01-job",
        series_dir=sdir,
        series_slug="regtest",
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="rtl",
        image_paths=paths,
        source_hashes=hashes,
        output_dir=sdir / "output" / "chapter_1",
    )
    with pytest.raises(PathSecurityError):
        MockGpuProvider().run_vision_job(req)
    assert compute_sha256(paths[0]) == orig_sha


def test_t1_b02_cli_fails_closed_on_conflicting_env(tmp_path: Path):
    root = find_project_root()
    fake_a = "hf_" + "AAA111111111111111111111"
    fake_b = "hf_" + "BBB222222222222222222222"
    env = {
        **os.environ,
        "PYTHONPATH": str(root / "src"),
        "PYTHONUTF8": "1",
        "HF_" + "TOKEN": fake_a,
        "HUGGING_FACE_ACCESS_" + "TOKEN": fake_b,
    }
    proc = subprocess.run(
        [sys.executable, "-m", "kannimy.cli", "vision", str(tmp_path), "--chapter", "chapter_1", "--provider", "mock"],
        capture_output=True, text=True, encoding="utf-8", env=env, check=False,
    )
    assert proc.returncode == 2
    assert "CREDENTIAL_ERROR" in proc.stderr


def test_t1_b03_model_allowlist_and_tampered_artifact_detection(tmp_path: Path):
    # Invalid model ID MUST raise (never return {})
    with pytest.raises(CheckpointIntegrityError, match="Unsupported detector"):
        verify_required_checkpoints(tmp_path, detector="invalid_det")
    with pytest.raises(CheckpointIntegrityError, match="Unsupported OCR"):
        verify_required_checkpoints(tmp_path, ocr="unknown_ocr")
    with pytest.raises(CheckpointIntegrityError, match="Unsupported inpainter"):
        verify_required_checkpoints(tmp_path, inpainter="sd_not_allowed")

    # Tampering font_size_hint or clean PNG MUST invalidate artifact hash / verify_artifact_integrity
    sdir, _, _ = _make_series(tmp_path, pages=1)
    vis = run_vision_stage(sdir, "chapter_1", provider="mock", output_ns="mock")
    art = vis.artifact
    verify_artifact_integrity(art, clean_dir=vis.clean_dir, verify_clean_files=True)

    tampered = art.model_copy(update={"regions": [art.regions[0].model_copy(update={"font_size_hint": 99}), *art.regions[1:]]})
    with pytest.raises(ArtifactIntegrityError, match="hash mismatch"):
        verify_artifact_integrity(tampered)

    # Tamper clean PNG on disk -> resume MUST reject
    run_prepare_stage(sdir, "chapter_1", output_ns="mock")
    clean_p = vis.clean_dir / "p001.png"
    clean_p.write_bytes(clean_p.read_bytes() + b"\x00")
    with pytest.raises(ArtifactIntegrityError, match="Clean image SHA-256 mismatch"):
        verify_artifact_integrity(art, clean_dir=vis.clean_dir, verify_clean_files=True)


def test_t1_b04_overlapping_empty_ocr_mask_is_protected_and_toml_loaded():
    cfg = load_flat_bg_config_from_toml()
    assert cfg.ring_width_px == 4 and cfg.color_std_max == 8.0

    # Two overlapping masks: region 0 non-empty complex (routes to LaMa), region 1 empty OCR (MUST stay byte-exact!)
    img = np.full((120, 120, 3), 255, dtype=np.uint8)
    img[::2, ::2] = (50, 50, 50)  # textured so region 0 routes to LaMa
    img[50:70, 50:70] = (12, 34, 56)  # unique pixels inside empty-OCR region
    mask = np.zeros((120, 120), dtype=np.uint8)
    cv2.rectangle(mask, (20, 20), (80, 80), 255, -1)

    async def aggressive_lama(im: np.ndarray, m: np.ndarray) -> np.ndarray:
        return np.zeros_like(im)  # tries to zero EVERYTHING inside mask

    entries = [
        {"bbox_xyxy": (20, 20, 75, 75), "polygons": [[[20, 20], [75, 20], [75, 75], [20, 75]]], "source_text": "Hello", "ocr_empty": False},
        {"bbox_xyxy": (45, 45, 80, 80), "polygons": [[[45, 45], [80, 45], [80, 80], [45, 80]]], "source_text": "", "ocr_empty": True},
    ]
    out, decisions = asyncio.run(inpaint_page_routed(img, mask, entries, flat_cfg=cfg, lama_runner=aggressive_lama))
    assert decisions[0].method == "lama_large"
    assert decisions[1].method == "skipped_empty_ocr"
    # Empty-OCR pixels MUST remain 100% byte-exact even though region 0 overlapped them!
    assert np.array_equal(out[50:70, 50:70], img[50:70, 50:70])

    # Invalid mask shape raises explicitly
    with pytest.raises(ValueError, match="Invalid page mask shape"):
        asyncio.run(inpaint_page_routed(img, np.zeros((10, 10), dtype=np.uint8), entries, lama_runner=aggressive_lama))


def test_t1_b05_shared_vision_pipeline_two_pass_and_mocked_dispatch(tmp_path: Path):
    sdir, paths, hashes = _make_series(tmp_path, pages=2)
    counts = {"detect": 0, "ocr": 0, "lama": 0}

    class FakeQuad:
        def __init__(self, pts):
            self.pts = np.asarray(pts, dtype=np.int32)

    class FakeRegion:
        def __init__(self, text, bbox):
            x1, y1, x2, y2 = bbox
            self.xyxy = bbox
            self.lines = [np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)]
            self.text = text
            self.prob = 0.95
            self.vertical = False
            self.font_size = 20
            self.angle = 0.0

        def get_font_colors(self):
            return (0, 0, 0), (255, 255, 255)

    async def fake_detect(img, cfg, dev):
        counts["detect"] += 1
        m = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.rectangle(m, (20, 20), (100, 70), 255, -1)
        # Emit TWO detected boxes; OCR returns only 1 -> second MUST be preserved as ocr_empty!
        return [FakeQuad([[20, 20], [100, 20], [100, 70], [20, 70]]), FakeQuad([[120, 150], [200, 150], [200, 210], [120, 210]])], m, m

    async def fake_ocr(img, tls, cfg, dev):
        counts["ocr"] += 1
        return [FakeRegion("Hello!", (20, 20, 100, 70))]

    async def fake_lama(img, m, cfg, dev):
        counts["lama"] += 1
        return img.copy()

    out_dir = tmp_path / "shared_out"
    job = WorkerJobSpec(
        job_id="shared-2pass",
        series_slug="regtest",
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="rtl",
        provider_name="kaggle",
        image_paths=paths,
        source_hashes=hashes,
        output_dir=out_dir,
        model_dir=tmp_path / "models",
        mode="two_pass",
        requested_lama_precision="fp16",  # T4 MUST coerce to fp32!
    )
    t4_cap = GpuCapability("Tesla T4", True, (7, 5), False, 15.0, "sm_75")
    art = asyncio.run(
        execute_shared_vision_pipeline(
            job,
            capability_override=t4_cap,
            skip_checkpoint_verify=True,
            detect_fn=fake_detect,
            ocr_fn=fake_ocr,
            lama_fn=fake_lama,
        )
    )
    # Pass 1 ran detect+ocr ONCE per page (2 pages); Pass 2 (inpaint_only) did NOT re-run detect/ocr!
    assert counts["detect"] == 2
    assert counts["ocr"] == 2
    assert art.precision["lama"] == "fp32"
    assert art.precision["lama_runtime_dtype"] == "fp32"
    # Second detection box dropped by OCR was preserved as ocr_empty=True!
    assert any(r.ocr_empty and r.needs_review for r in art.regions)
    assert all(p.clean_sha256 is not None for p in art.pages)


def test_t1_b05_persistent_duplicate_guard_and_uncertain_no_retry(tmp_path: Path):
    sdir, paths, hashes = _make_series(tmp_path, pages=1)
    req = VisionJobRequest(
        job_id="dup-disk-01",
        series_dir=sdir,
        series_slug="regtest",
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="rtl",
        image_paths=paths,
        source_hashes=hashes,
        output_dir=sdir / "output" / "chapter_1" / "modal",
        output_namespace="modal",
    )
    calls = {"n": 0}

    class UncertainProvider:
        capabilities = MockGpuProvider().capabilities

        def run_vision_job(self, r):
            calls["n"] += 1
            raise GpuUncertainStateError("timeout")

    reg1 = GpuProviderRegistry()
    reg1.register("modal", UncertainProvider)
    reg1.register("kaggle", MockGpuProvider)
    with pytest.raises(GpuUncertainStateError):
        reg1.dispatch_with_policy(req, primary="modal", fallback="kaggle", allow_auto_fallback=True, max_primary_retries=2)
    assert calls["n"] == 1  # NO retry, NO fallback on uncertain state!

    # Fresh registry instance reads on-disk ledger and blocks duplicate job_id!
    reg2 = GpuProviderRegistry()
    reg2.register("modal", MockGpuProvider)
    with pytest.raises(GpuDuplicateJobError, match="UNCERTAIN"):
        reg2.dispatch_with_policy(req, primary="modal")


def test_t1_b06_sequential_chunk_order_pronoun_reload_and_whitespace_reject(tmp_path: Path):
    sdir, _, _ = _make_series(tmp_path, pages=4)
    vis = run_vision_stage(sdir, "chapter_1", provider="mock", output_ns="mock")
    adapter1 = AntigravityHandoffAdapter(chunker=DialogueBoundaryChunker(target_size=4, min_size=2, max_size=4))
    reqs = adapter1.prepare_handoff(
        vis.artifact,
        series_dir=sdir,
        chapter_id="chapter_1",
        series_reference={"title": "RegTest", "tags": ["Romance"]},
        output_ns="mock",
    )
    assert len(reqs) == 2

    # Submitting chunk 2 BEFORE chunk 1 MUST fail!
    c2_payload = {
        "schema_version": "kannimy-translation-response/1.0",
        "request_id": reqs[1].request_id,
        "artifact_sha256": reqs[1].artifact_sha256,
        "translations": [{"region_id": r.region_id, "translation": "Xin chào!"} for r in reqs[1].regions],
    }
    with pytest.raises(ValueError, match="Out-of-order"):
        adapter1.submit_response(sdir, "chapter_1", c2_payload, request_id=reqs[1].request_id, output_ns="mock")

    # Whitespace-only translation MUST be rejected!
    ws_payload = {
        "schema_version": "kannimy-translation-response/1.0",
        "request_id": reqs[0].request_id,
        "artifact_sha256": reqs[0].artifact_sha256,
        "translations": [{"region_id": r.region_id, "translation": "   \t  "} for r in reqs[0].regions],
    }
    with pytest.raises(InvalidTranslationTypeError, match="empty or whitespace"):
        StrictTranslationValidator.parse_and_validate(reqs[0], ws_payload)

    # Submit chunk 1 with a guarded pronoun_updates proposal
    c1_payload = {
        "schema_version": "kannimy-translation-response/1.0",
        "request_id": reqs[0].request_id,
        "artifact_sha256": reqs[0].artifact_sha256,
        "translations": [{"region_id": r.region_id, "translation": "Được rồi!"} for r in reqs[0].regions],
        "pronoun_updates": [
            {
                "speaker": "Tsukushi",
                "listener": "Hinoka",
                "pronoun_pair": "tớ / cậu",
                "reason": "intimacy_escalation",
                "at_region_id": reqs[0].regions[0].region_id,
                "confidence": 0.9,
            }
        ],
    }
    adapter1.submit_response(sdir, "chapter_1", c1_payload, request_id=reqs[0].request_id, output_ns="mock")

    # NEW adapter instance MUST reload persisted pronoun state!
    adapter2 = AntigravityHandoffAdapter()
    adapter2.submit_response(sdir, "chapter_1", c2_payload, request_id=reqs[1].request_id, output_ns="mock")
    state_after = json.loads((sdir / "output" / "chapter_1" / "mock" / "handoff" / "state.json").read_text(encoding="utf-8"))
    assert "tsukushi -> hinoka" in state_after["pronoun_state"]


def test_t1_b07_renderer_rejects_out_of_bounds_bbox_and_missing_glyph():
    reg = FontRegistry()
    clean = Image.new("RGB", (200, 200), (255, 255, 255))

    oob = [
        RegionRecord(
            region_id="p001-r001",
            page_id="p001",
            page_index=0,
            reading_order=0,
            bbox_xyxy=(180, 180, 260, 260),  # partially outside 200x200!
            source_text="Hello",
        )
    ]
    with pytest.raises(LayoutOverflowError, match="outside image bounds"):
        render_page_regions(clean, oob, {"p001-r001": "Xin chào"}, reg)

    # Unsupported glyph (e.g. CJK ideograph absent from Be Vietnam Pro with no fallback) raises FontRegistryError
    ok_box = [
        RegionRecord(
            region_id="p001-r001",
            page_id="p001",
            page_index=0,
            reading_order=0,
            bbox_xyxy=(20, 20, 180, 120),
            source_text="test",
        )
    ]
    with pytest.raises(FontRegistryError, match="Unsupported glyph"):
        render_page_regions(clean, ok_box, {"p001-r001": "夢"}, reg)


def test_t1_b08_b09_modal_bootstrap_and_kaggle_no_stale_artifact(tmp_path: Path):
    # Test T1-B08: bootstrap_checkpoints verifies SHA-256 and cleans temp on mismatch
    def bad_dl(url: str, dest: Path):
        dest.write_bytes(b"corrupted weights")

    with pytest.raises(CheckpointIntegrityError, match="SHA-256 mismatch"):
        bootstrap_checkpoints(tmp_path / "m_bad", downloader=bad_dl)
    assert not list((tmp_path / "m_bad").rglob("*.tmp"))

    # Modal worker module exposes app cleanly when modal is installed
    sys.path.insert(0, str(find_project_root()))
    import workers.modal_worker as mw
    assert mw.APP_NAME == "kannimy-vision"
    assert mw.app is not None

    # Test T1-B09: Kaggle provider MUST NOT accept pre-existing local regions.json after push!
    sdir, paths, hashes = _make_series(tmp_path, pages=1)
    stale_regions = sdir / "output" / "chapter_1" / "kaggle" / "regions.json"
    stale_regions.parent.mkdir(parents=True, exist_ok=True)
    stale_regions.write_text('{"stale": true}', encoding="utf-8")

    os.environ["KAGGLE_USERNAME"] = "hipbiquang"
    os.environ["KAGGLE_KEY"] = "KGAT_" + "MOCK_1234567890123456"

    def fake_kaggle_cli(cmd, env, **kw):
        joined = " ".join(cmd)
        if "datasets" in joined and "status" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="ready", stderr="")
        if "status" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="complete", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    req = VisionJobRequest(
        job_id="kaggle-no-stale",
        series_dir=sdir,
        series_slug="regtest",
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="rtl",
        image_paths=paths,
        source_hashes=hashes,
        output_dir=sdir / "output" / "chapter_1" / "kaggle",
        output_namespace="kaggle",
    )
    kp = KaggleGpuProvider(runner=fake_kaggle_cli, sleep_fn=lambda _: None)
    with pytest.raises(GpuJobFailedError, match="did not download regions.json"):
        kp.run_vision_job(req)
