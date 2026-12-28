"""Contract tests for Milestone 2 (C9): GPU provider adapters, fallback policy, one-pass/two-pass."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from kannimy.providers.gpu.base import (
    GpuDuplicateJobError,
    GpuProviderError,
    GpuUnavailableError,
    VisionJobRequest,
)
from kannimy.providers.gpu.kaggle_provider import KaggleGpuProvider
from kannimy.providers.gpu.mock_provider import MockGpuProvider
from kannimy.providers.gpu.modal_provider import ModalGpuProvider
from kannimy.providers.gpu.registry import GpuProviderRegistry
from kannimy.workspace import compute_sha256


def _make_job_req(tmp_path: Path, *, mode: str = "one_pass", pages: int = 2) -> VisionJobRequest:
    series_dir = tmp_path / "series"
    ch_dir = series_dir / "chapters" / "chapter_1"
    ch_dir.mkdir(parents=True)
    paths: list[Path] = []
    hashes: dict[str, str] = {}
    for i in range(pages):
        p = ch_dir / f"{i + 1:03d}.png"
        Image.new("RGB", (240, 320), (255, 255, 255)).save(p, format="PNG")
        paths.append(p)
        hashes[p.name] = compute_sha256(p)
    return VisionJobRequest(
        job_id="job-001",
        series_dir=series_dir,
        series_slug="series",
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="rtl",
        image_paths=paths,
        source_hashes=hashes,
        output_dir=series_dir / "output" / "chapter_1",
        mode=mode,  # type: ignore[arg-type]
    )


def test_c9_mock_one_pass_and_two_pass(tmp_path: Path):
    req1 = _make_job_req(tmp_path / "one", mode="one_pass", pages=2)
    res1 = MockGpuProvider(emit_empty_ocr=True).run_vision_job(req1)
    assert res1.regions_path.is_file()
    assert res1.clean_dir is not None and len(list(res1.clean_dir.glob("*.png"))) == 2
    assert res1.artifact.artifact_sha256 is not None
    assert any(r.ocr_empty and r.needs_review for r in res1.artifact.regions)

    req2 = _make_job_req(tmp_path / "two", mode="two_pass", pages=2)
    res2 = MockGpuProvider().run_vision_job(req2)
    assert res2.regions_path.is_file()
    assert res2.clean_dir is None


def test_c9_registry_fallback_policy_and_duplicate_guard(tmp_path: Path):
    req = _make_job_req(tmp_path, mode="one_pass", pages=1)
    calls: list[str] = []

    class FailingProvider:
        capabilities = MockGpuProvider().capabilities

        def run_vision_job(self, r: VisionJobRequest):
            calls.append("modal")
            raise GpuUnavailableError("simulated outage")

    class FallbackProvider(MockGpuProvider):
        def run_vision_job(self, r: VisionJobRequest):
            calls.append("kaggle")
            return super().run_vision_job(r)

    reg = GpuProviderRegistry()
    reg.register("modal", FailingProvider)
    reg.register("kaggle", FallbackProvider)

    # Disabled fallback must NOT invoke kaggle
    with pytest.raises(GpuProviderError, match="disabled"):
        reg.dispatch_with_policy(req, primary="modal", fallback="kaggle", allow_auto_fallback=False, max_primary_retries=1)
    assert calls == ["modal", "modal"]

    # Enabled fallback invokes kaggle once after bounded retries
    calls.clear()
    res = reg.dispatch_with_policy(req, primary="modal", fallback="kaggle", allow_auto_fallback=True, max_primary_retries=1)
    assert calls == ["modal", "modal", "kaggle"]
    assert res.provider == "mock"

    # Persistent on-disk duplicate job ID guard across fresh registry instances (T1-B05)
    ledger_path = reg._ledger_path(req)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps({req.job_id: {"status": "RUNNING", "primary": "modal"}}), encoding="utf-8")
    reg2 = GpuProviderRegistry()
    reg2.register("modal", FailingProvider)
    with pytest.raises(GpuDuplicateJobError):
        reg2.dispatch_with_policy(req, primary="modal")
    ledger_path.unlink()


def test_c9_modal_and_kaggle_providers_mock_payloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    req = _make_job_req(tmp_path, mode="one_pass", pages=1)
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-MOCK_1234567890")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-MOCK_1234567890")
    monkeypatch.setenv("KAGGLE_USERNAME", "hipbiquang")
    monkeypatch.setenv("KAGGLE_KEY", "KGAT_MOCK_1234567890123456")

    captured_modal_env: dict[str, str] = {}

    def fake_modal_runner(cmd, env, **kwargs):
        captured_modal_env.update(env)
        # Simulate worker downloading valid regions.json + clean/p001.png into Modal's isolated --output-dir
        dl_dir = Path(cmd[cmd.index("--output-dir") + 1])
        fake_stage = tmp_path / "_modal_fake_stage"
        tmp_req = VisionJobRequest(
            job_id=req.job_id,
            series_dir=fake_stage,
            series_slug=req.series_slug,
            chapter_id=req.chapter_id,
            source_language=req.source_language,
            reading_direction=req.reading_direction,
            image_paths=req.image_paths,
            source_hashes=req.source_hashes,
            output_dir=fake_stage / "output" / req.chapter_id,
            mode=req.mode,
        )
        mock_res = MockGpuProvider().run_vision_job(tmp_req)
        from kannimy.vision.regions import stamp_artifact_sha256
        modal_art = stamp_artifact_sha256(mock_res.artifact.model_copy(update={"provider": "modal"}))
        (dl_dir / "regions.json").write_text(
            json.dumps(modal_art.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if mock_res.clean_dir and mock_res.clean_dir.is_dir():
            (dl_dir / "clean").mkdir(parents=True, exist_ok=True)
            for p in mock_res.clean_dir.glob("*.png"):
                (dl_dir / "clean" / p.name).write_bytes(p.read_bytes())
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    mp = ModalGpuProvider(runner=fake_modal_runner)
    assert mp.capabilities.supports_native_bf16 is True
    res_m = mp.run_vision_job(req)
    assert res_m.provider == "modal"
    assert "KAGGLE_KEY" not in captured_modal_env
    assert "HF_TOKEN" not in captured_modal_env
    # Confirm job manifest contains no secrets
    m_manifest = (req.output_dir / "_modal_job" / "job_manifest.json").read_text(encoding="utf-8")
    assert "as-MOCK" not in m_manifest

    # Kaggle provider enforces FP32 and omits .env/secrets from staged kernel
    kp = KaggleGpuProvider(runner=lambda cmd, env, **kw: subprocess.CompletedProcess(cmd, 0, stdout="pushed", stderr=""))
    assert kp.capabilities.supports_native_bf16 is False
    assert kp.capabilities.default_lama_precision == "fp32"
    stage_dir = tmp_path / "k_stage"
    meta_path = kp.stage_kernel_metadata(req, stage_dir=stage_dir)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["id"] == "hipbiquang/kannimy-gpu-worker"
    assert meta["enable_gpu"] is True
    assert not (stage_dir / ".env").exists()
    k_manifest = json.loads((stage_dir / "job_manifest.json").read_text(encoding="utf-8"))
    assert k_manifest["precision"]["lama"] == "fp32"
