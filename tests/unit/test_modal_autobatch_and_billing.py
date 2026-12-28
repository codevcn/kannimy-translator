"""Modal auto-batching, merge rollback, billing validation, namespace, and mask traversal tests."""

from __future__ import annotations
import asyncio
import json
import os
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image, ImageDraw
from kannimy.config import load_default_render_min_font_size
from kannimy.contracts import (
    PageVisionResult,
    PronounUpdateProposal,
    RegionRecord,
    RegionsArtifact,
)
from kannimy.local_agent.adapters.antigravity_handoff import AntigravityHandoffAdapter
from kannimy.providers.gpu.base import (
    GpuDuplicateJobError,
    GpuJobFailedError,
    GpuUncertainStateError,
    VisionJobRequest,
    compute_request_fingerprint,
)
from kannimy.providers.gpu.modal_provider import ModalGpuProvider, plan_modal_batches
from kannimy.providers.gpu.registry import GpuProviderRegistry
from kannimy.rendering.font_registry import FontRegistry
from kannimy.rendering.layout import LayoutOverflowError
from kannimy.rendering.renderer import RenderConfig, _pick_colors, render_page_regions
from kannimy.vision.ocr import is_valid_ocr_text_for_language, recover_empty_ocr_regions
from kannimy.vision.reading_layout import is_margin_page_number
from kannimy.vision.regions import stamp_artifact_sha256
from kannimy.workspace import compute_sha256
from layout_test_helpers import _reg, _resp_payload, _write_dummy_png


def test_c7_plan_batches_page_and_byte_caps_and_oversized_single(tmp_path: Path):
    imgs = []
    for i in range(5):
        p = tmp_path / f"{i + 1:03d}.png"
        p.write_bytes(b"x" * 1000)
        imgs.append(p)
    assert [len(b) for b in plan_modal_batches(imgs, max_batch_pages=2, max_batch_bytes=10000)] == [2, 2, 1]
    assert [len(b) for b in plan_modal_batches(imgs, max_batch_pages=24, max_batch_bytes=2500)] == [2, 2, 1]
    with pytest.raises(GpuJobFailedError, match="exceeds modal max_batch_bytes"):
        plan_modal_batches(imgs, max_batch_pages=24, max_batch_bytes=500)


def test_c7_modal_autobatch_merges_47_pages_atomically_and_preserves_c5_timing(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test-1234567890")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test-1234567890")
    series_dir = tmp_path / "series"
    ch_dir = series_dir / "chapters" / "chapter_01"
    ch_dir.mkdir(parents=True)
    imgs = []
    hashes = {}
    for i in range(47):
        p = ch_dir / f"{i + 1:03d}.png"
        hashes[p.name] = _write_dummy_png(p, w=60, h=80)
        imgs.append(p)

    cfg = tmp_path / "modal.toml"
    cfg.write_text(
        '[provider]\nname="modal"\napp_name="kannimy-vision"\nvolume_name="kannimy-models"\ngpu="L4"\n'
        '[lifecycle]\ntimeout_s=60\n[precision]\nlama="bf16"\ndetector="fp16"\nocr="fp16"\nfallback="fp32"\n'
        '[modal]\nmax_batch_pages=24\nmax_batch_bytes=41943040\n',
        encoding="utf-8",
    )

    calls = []

    def fake_runner(cmd, **kwargs):
        manifest_path = Path(cmd[cmd.index("--manifest") + 1])
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        calls.append(len(manifest["pages"]))
        (out_dir / "clean").mkdir(parents=True, exist_ok=True)
        pages = []
        regions = []
        for idx, item in enumerate(manifest["pages"]):
            pid = f"p{idx + 1:03d}"
            c_sha = _write_dummy_png(out_dir / "clean" / f"{pid}.png", w=60, h=80, color=(255, 255, 255))
            pages.append(PageVisionResult(
                page_id=pid, page_index=idx, source_filename=item["filename"], source_sha256=item["sha256"],
                width=60, height=80, clean_filename=f"{pid}.png", clean_sha256=c_sha,
                region_count=1, flat_bg_regions=1, timing_ms={"total_ms": 1000.0},
            ))
            regions.append(_reg(f"{pid}-r001", (5, 5, 50, 25), page_id=pid, page_index=idx, reading_order=idx, source_text=f"T-{item['filename']}"))
        art = stamp_artifact_sha256(RegionsArtifact(
            job_id=manifest["job_id"],
            upstream_commit="35bb0de1effe55e795188c072655808dad1b14c7",
            effective_config={"detector": "default", "ocr": "48px", "inpainter": "lama_large", "detection_size": 2048, "inpainting_size": 2048, "request_fingerprint": manifest["request_fingerprint"]},
            series_slug="dakaretai", chapter_id="chapter_01", source_language="ENG", reading_direction="rtl",
            provider="modal", detector="default", ocr="48px", inpainter="lama_large",
            precision={"detector_runtime_dtype": "fp32", "ocr_runtime_dtype": "fp32", "lama_runtime_dtype": "bf16", "gpu_name": "NVIDIA L4"},
            pages=pages, regions=regions,
        ))
        (out_dir / "regions.json").write_text(json.dumps(art.model_dump()), encoding="utf-8")
        (out_dir / "modal_pip_freeze.txt").write_text("torch==2.5.0\n", encoding="utf-8")
        (out_dir / "modal_provider_meta.json").write_text(json.dumps({"provider_gpu_time_s": 12.5}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    req = VisionJobRequest(
        job_id="parent-47", logical_job_key="dakaretai/chapter_01/modal",
        series_dir=series_dir, series_slug="dakaretai", chapter_id="chapter_01",
        source_language="ENG", reading_direction="rtl", image_paths=imgs, source_hashes=hashes,
        output_dir=series_dir / "output" / "chapter_01" / "modal", output_namespace="modal",
    )
    reg = GpuProviderRegistry()
    reg.register("modal", lambda: ModalGpuProvider(config_path=cfg, runner=fake_runner))
    res = reg.dispatch_with_policy(req, primary="modal", allow_auto_fallback=False)
    assert calls == [24, 23]
    assert len(res.artifact.pages) == 47
    assert [p.page_id for p in res.artifact.pages] == [f"p{i + 1:03d}" for i in range(47)]
    assert [r.region_id for r in res.artifact.regions] == [f"p{i + 1:03d}-r001" for i in range(47)]
    assert [r.reading_order for r in res.artifact.regions] == list(range(47))
    assert res.gpu_time_s == 25.0  # 12.5 + 12.5 across 2 sub-jobs
    assert res.estimated_cost_usd is None  # no billing rate configured -> never fabricated (C5)
    assert res.metadata["batch_count"] == 2
    assert (series_dir / "output" / "chapter_01" / "modal" / "modal_pip_freeze.txt").is_file()


def test_c7_modal_autobatch_timeout_on_batch2_leaves_no_partial_artifact(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test-1234567890")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test-1234567890")
    series_dir = tmp_path / "series"
    ch_dir = series_dir / "chapters" / "chapter_01"
    ch_dir.mkdir(parents=True)
    imgs = []
    hashes = {}
    for i in range(3):
        p = ch_dir / f"{i + 1:03d}.png"
        hashes[p.name] = _write_dummy_png(p, w=60, h=80)
        imgs.append(p)
    cfg = tmp_path / "modal.toml"
    cfg.write_text(
        '[provider]\nname="modal"\napp_name="kannimy-vision"\nvolume_name="kannimy-models"\ngpu="L4"\n'
        '[lifecycle]\ntimeout_s=60\n[precision]\nlama="bf16"\ndetector="fp16"\nocr="fp16"\nfallback="fp32"\n'
        '[modal]\nmax_batch_pages=2\nmax_batch_bytes=41943040\n',
        encoding="utf-8",
    )
    count = 0

    def timeout_on_second(cmd, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=60)
        manifest_path = Path(cmd[cmd.index("--manifest") + 1])
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        (out_dir / "clean").mkdir(parents=True, exist_ok=True)
        pages = []
        for idx, item in enumerate(manifest["pages"]):
            pid = f"p{idx + 1:03d}"
            c_sha = _write_dummy_png(out_dir / "clean" / f"{pid}.png", w=60, h=80)
            pages.append(PageVisionResult(page_id=pid, page_index=idx, source_filename=item["filename"], source_sha256=item["sha256"], width=60, height=80, clean_filename=f"{pid}.png", clean_sha256=c_sha, region_count=0))
        art = stamp_artifact_sha256(RegionsArtifact(
            job_id=manifest["job_id"], upstream_commit="35bb0de1effe55e795188c072655808dad1b14c7",
            effective_config={"detector": "default", "ocr": "48px", "inpainter": "lama_large", "detection_size": 2048, "inpainting_size": 2048, "request_fingerprint": manifest["request_fingerprint"]},
            series_slug="demo", chapter_id="chapter_01", source_language="ENG", reading_direction="rtl",
            provider="modal", detector="default", ocr="48px", inpainter="lama_large",
            precision={"detector_runtime_dtype": "fp32", "ocr_runtime_dtype": "fp32", "lama_runtime_dtype": "bf16", "gpu_name": "NVIDIA L4"},
            pages=pages, regions=[],
        ))
        (out_dir / "regions.json").write_text(json.dumps(art.model_dump()), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    req = VisionJobRequest(
        job_id="parent-timeout", logical_job_key="demo/chapter_01/modal",
        series_dir=series_dir, series_slug="demo", chapter_id="chapter_01",
        source_language="ENG", reading_direction="rtl", image_paths=imgs, source_hashes=hashes,
        output_dir=series_dir / "output" / "chapter_01" / "modal", output_namespace="modal",
    )
    reg = GpuProviderRegistry()
    reg.register("modal", lambda: ModalGpuProvider(config_path=cfg, runner=timeout_on_second))
    with pytest.raises(GpuUncertainStateError):
        reg.dispatch_with_policy(req, primary="modal", allow_auto_fallback=False)

    assert count == 2  # NEVER auto-retried after UNCERTAIN
    assert not (series_dir / "output" / "chapter_01" / "modal" / "regions.json").exists()
    # Parent ledger entry MUST block duplicate retry while UNCERTAIN!
    req_dup = VisionJobRequest(**{**req.__dict__, "job_id": "parent-dup"})
    with pytest.raises(GpuDuplicateJobError):
        reg.dispatch_with_policy(req_dup, primary="modal", allow_auto_fallback=False)


def test_c5_cpu_resume_preserves_vision_meta_without_double_counting(tmp_path: Path):
    from kannimy.pipeline import run_prepare_stage, run_resume_stage, run_submit_stage, run_vision_stage
    from kannimy.providers.gpu.base import VisionJobResult
    from kannimy.providers.gpu.mock_provider import MockGpuProvider

    sdir = tmp_path / "c5_series"
    ch_dir = sdir / "chapters" / "chapter_01"
    ch_dir.mkdir(parents=True)
    p = ch_dir / "001.png"
    sha = _write_dummy_png(p, w=200, h=200)
    (sdir / "series.json").write_text(json.dumps({
        "schema_version": "kannimy-series/1.0", "title": "C5", "slug": "c5-series",
        "source_language": "en", "target_language": "vi", "reading_direction": "rtl",
    }), encoding="utf-8")
    (sdir / "lore.txt").write_text("C5 lore", encoding="utf-8")
    (ch_dir / "chapter.json").write_text(json.dumps({
        "schema_version": "kannimy-chapter/1.0", "chapter_number": "1", "language": "en",
        "page_count": 1,
        "assets": [{"index": 0, "filename": "001.png", "width": 200, "height": 200, "size_bytes": p.stat().st_size, "sha256": sha}],
    }), encoding="utf-8")

    class TimedMockProvider(MockGpuProvider):
        def run_vision_job(self, req):
            res = super().run_vision_job(req)
            return VisionJobResult(
                job_id=res.job_id, provider=res.provider, mode=res.mode,
                artifact=res.artifact, regions_path=res.regions_path, clean_dir=res.clean_dir,
                gpu_time_s=0.0, estimated_cost_usd=None,
                metadata={"provider_gpu_time_s": 14.25, "provider_wall_time_s": 21.5, "batch_count": 2},
            )

    run_vision_stage(sdir, "chapter_01", provider="mock", output_ns="c5", gpu_provider_instance=TimedMockProvider())
    reqs = run_prepare_stage(sdir, "chapter_01", output_ns="c5")
    run_submit_stage(sdir, "chapter_01", _resp_payload(reqs[0]), output_ns="c5")

    rep1 = run_resume_stage(sdir, "chapter_01", output_ns="c5")
    rep2 = run_resume_stage(sdir, "chapter_01", output_ns="c5")
    assert rep1.gpu_time_s == 14.25
    assert rep2.gpu_time_s == 14.25  # never doubled across repeated CPU resumes
    assert rep1.estimated_cost_usd is None
    assert rep1.metadata["provider_wall_time_s"] == 21.5
    assert rep1.metadata["batch_count"] == 2
    assert isinstance(rep1.metadata["gpu_page_time_s"], float)
    assert rep1.metadata["min_font_size"] == 10


def test_r2_a04_billing_rate_validation_fail_closed(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test-1234567890")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test-1234567890")
    base = '[provider]\nname="modal"\napp_name="kannimy-vision"\nvolume_name="kannimy-models"\ngpu="L4"\n[lifecycle]\ntimeout_s=60\n[precision]\nlama="bf16"\ndetector="fp16"\nocr="fp16"\nfallback="fp32"\n'

    # Negative, NaN, Inf, bool MUST fail closed!
    for bad_val in ("-0.01", "nan", "inf", "true"):
        cfg = tmp_path / f"bad_{bad_val}.toml"
        cfg.write_text(base + f"[billing]\ngpu_rate_usd_per_s = {bad_val}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="gpu_rate_usd_per_s"):
            ModalGpuProvider(config_path=cfg)

    # Zero & positive rates succeed and record rate value + provenance.
    for val, expected in (("0.0", 0.0), ("0.0002", 0.008)):
        cfg = tmp_path / f"ok_{val}.toml"
        cfg.write_text(base + f'[billing]\ngpu_rate_usd_per_s = {val}\nrate_provenance = "test-rate"\n', encoding="utf-8")
        sdir = tmp_path / f"s_{val}"
        ch = sdir / "chapters" / "chapter_01"
        ch.mkdir(parents=True)
        p = ch / "001.png"
        sha = _write_dummy_png(p, w=60, h=80)

        def ok_runner(cmd, **kw):
            manifest = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text(encoding="utf-8"))
            out_dir = Path(cmd[cmd.index("--output-dir") + 1])
            (out_dir / "clean").mkdir(parents=True, exist_ok=True)
            c_sha = _write_dummy_png(out_dir / "clean" / "p001.png", w=60, h=80)
            art = stamp_artifact_sha256(RegionsArtifact(
                job_id=manifest["job_id"], upstream_commit="35bb0de1effe55e795188c072655808dad1b14c7",
                effective_config={"detector": "default", "ocr": "48px", "inpainter": "lama_large", "detection_size": 2048, "inpainting_size": 2048, "request_fingerprint": manifest["request_fingerprint"]},
                series_slug="demo", chapter_id="chapter_01", source_language="ENG", reading_direction="rtl",
                provider="modal", detector="default", ocr="48px", inpainter="lama_large",
                precision={"detector_runtime_dtype": "fp32", "ocr_runtime_dtype": "fp32", "lama_runtime_dtype": "bf16", "gpu_name": "NVIDIA L4"},
                pages=[PageVisionResult(page_id="p001", page_index=0, source_filename="001.png", source_sha256=sha, width=60, height=80, clean_filename="p001.png", clean_sha256=c_sha, region_count=0)],
                regions=[],
            ))
            (out_dir / "regions.json").write_text(json.dumps(art.model_dump()), encoding="utf-8")
            (out_dir / "modal_provider_meta.json").write_text(json.dumps({"provider_gpu_time_s": 40.0}), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        req = VisionJobRequest(
            job_id=f"j-{val}", series_dir=sdir, series_slug="demo", chapter_id="chapter_01",
            source_language="ENG", reading_direction="rtl", image_paths=[p], source_hashes={p.name: sha},
            output_dir=sdir / "output" / "chapter_01" / "modal", output_namespace="modal",
        )
        res = ModalGpuProvider(config_path=cfg, runner=ok_runner).run_vision_job(req)
        assert res.estimated_cost_usd == expected
        assert res.metadata["cost_rate_usd_per_s"] == float(val)
        assert res.metadata["cost_rate_provenance"] == "test-rate"


def test_r2_a06_a07_a08_publish_rollback_masks_and_no_fallback_after_batch1(tmp_path: Path, monkeypatch):
    import kannimy.providers.gpu.modal_provider as mp

    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test-1234567890")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test-1234567890")
    cfg = tmp_path / "modal.toml"
    cfg.write_text(
        '[provider]\nname="modal"\napp_name="kannimy-vision"\nvolume_name="kannimy-models"\ngpu="L4"\n'
        '[lifecycle]\ntimeout_s=60\n[precision]\nlama="bf16"\ndetector="fp16"\nocr="fp16"\nfallback="fp32"\n'
        '[modal]\nmax_batch_pages=1\nmax_batch_bytes=41943040\n',
        encoding="utf-8",
    )

    def _setup(name: str, n: int):
        sdir = tmp_path / name
        ch = sdir / "chapters" / "chapter_01"
        ch.mkdir(parents=True)
        imgs = []
        hashes = {}
        for i in range(n):
            p = ch / f"{i + 1:03d}.png"
            hashes[p.name] = _write_dummy_png(p, w=60, h=80)
            imgs.append(p)
        req = VisionJobRequest(
            job_id=f"j-{name}", logical_job_key=f"{name}/chapter_01/modal",
            series_dir=sdir, series_slug=name, chapter_id="chapter_01", source_language="ENG",
            reading_direction="rtl", image_paths=imgs, source_hashes=hashes,
            output_dir=sdir / "output" / "chapter_01" / "modal", output_namespace="modal",
        )
        return sdir, req

    def _emit_batch(cmd, *, emit_mask=True, bad_mask=False, freeze_text="a==1\n"):
        manifest = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text(encoding="utf-8"))
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        (out_dir / "clean").mkdir(parents=True, exist_ok=True)
        (out_dir / "masks").mkdir(parents=True, exist_ok=True)
        pages = []
        for idx, item in enumerate(manifest["pages"]):
            pid = f"p{idx + 1:03d}"
            c_sha = _write_dummy_png(out_dir / "clean" / f"{pid}.png", w=60, h=80)
            m_sha = _write_dummy_png(out_dir / "masks" / f"{pid}_mask.png", w=60, h=80, color=(0, 0, 0)) if emit_mask else "0" * 64
            pages.append(PageVisionResult(
                page_id=pid, page_index=idx, source_filename=item["filename"], source_sha256=item["sha256"],
                width=60, height=80, clean_filename=f"{pid}.png", clean_sha256=c_sha,
                mask_filename=f"{pid}_mask.png", mask_sha256=("f" * 64 if bad_mask else m_sha), region_count=0,
            ))
        art = stamp_artifact_sha256(RegionsArtifact(
            job_id=manifest["job_id"], upstream_commit="35bb0de1effe55e795188c072655808dad1b14c7",
            effective_config={"detector": "default", "ocr": "48px", "inpainter": "lama_large", "detection_size": 2048, "inpainting_size": 2048, "request_fingerprint": manifest["request_fingerprint"]},
            series_slug=manifest["series_slug"], chapter_id="chapter_01", source_language="ENG", reading_direction="rtl",
            provider="modal", detector="default", ocr="48px", inpainter="lama_large",
            precision={"detector_runtime_dtype": "fp32", "ocr_runtime_dtype": "fp32", "lama_runtime_dtype": "bf16", "gpu_name": "NVIDIA L4"},
            pages=pages, regions=[],
        ))
        (out_dir / "regions.json").write_text(json.dumps(art.model_dump()), encoding="utf-8")
        if freeze_text is not None:
            (out_dir / "modal_pip_freeze.txt").write_text(freeze_text, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    # A07: Single-batch publishes mask + refuses missing/corrupted mask.
    s1, req1 = _setup("mask_ok", 1)
    ModalGpuProvider(config_path=cfg, runner=lambda cmd, **kw: _emit_batch(cmd, emit_mask=True)).run_vision_job(req1)
    assert (s1 / "output" / "chapter_01" / "modal" / "masks" / "p001_mask.png").is_file()

    # A06: Existing completed namespace MUST be refused without modifying prior regions.json!
    old_reg_bytes = (s1 / "output" / "chapter_01" / "modal" / "regions.json").read_bytes()
    with pytest.raises(GpuJobFailedError, match="already contains completed artifact"):
        ModalGpuProvider(config_path=cfg, runner=lambda cmd, **kw: _emit_batch(cmd)).run_vision_job(req1)
    assert (s1 / "output" / "chapter_01" / "modal" / "regions.json").read_bytes() == old_reg_bytes

    # A07: Missing / wrong-hash mask rejected cleanly.
    _, req_bm = _setup("bad_mask", 1)
    with pytest.raises(GpuJobFailedError, match="(?i)mask"):
        ModalGpuProvider(config_path=cfg, runner=lambda cmd, **kw: _emit_batch(cmd, emit_mask=False)).run_vision_job(req_bm)
    with pytest.raises(GpuJobFailedError, match="Mask SHA-256 mismatch"):
        ModalGpuProvider(config_path=cfg, runner=lambda cmd, **kw: _emit_batch(cmd, emit_mask=True, bad_mask=True)).run_vision_job(req_bm)

    # A07: Multi-batch divergent pip-freeze preserves exact batch identity & refuses config mismatch.
    s_mb, req_mb = _setup("mb_freeze", 2)
    mb_calls = 0

    def runner_div_freeze(cmd, **kw):
        nonlocal mb_calls
        mb_calls += 1
        return _emit_batch(cmd, freeze_text=f"pkg=={mb_calls}.0\n")

    res_mb = ModalGpuProvider(config_path=cfg, runner=runner_div_freeze).run_vision_job(req_mb)
    assert res_mb.metadata["pip_freeze_by_batch"] == {
        "b01": "modal_pip_freeze_b01.txt",
        "b02": "modal_pip_freeze_b02.txt",
    }
    mb_out = s_mb / "output" / "chapter_01" / "modal"
    assert (mb_out / "modal_pip_freeze_b01.txt").read_text(encoding="utf-8") == "pkg==1.0\n"
    assert (mb_out / "modal_pip_freeze_b02.txt").read_text(encoding="utf-8") == "pkg==2.0\n"
    assert (mb_out / "masks" / "p001_mask.png").is_file()
    assert (mb_out / "masks" / "p002_mask.png").is_file()

    # A07: Multi-batch missing freeze on batch 2 preserves b01 file and marks b02=None.
    s_mb2, req_mb2 = _setup("mb_miss_fz", 2)
    mb2_calls = 0

    def runner_miss_freeze(cmd, **kw):
        nonlocal mb2_calls
        mb2_calls += 1
        return _emit_batch(cmd, freeze_text=("pkg==1.0\n" if mb2_calls == 1 else None))

    res_mb2 = ModalGpuProvider(config_path=cfg, runner=runner_miss_freeze).run_vision_job(req_mb2)
    assert res_mb2.metadata["pip_freeze_by_batch"] == {"b01": "modal_pip_freeze_b01.txt", "b02": None}

    # A06: Mid-publish failure rolls back clean/masks/freeze so namespace stays empty.
    s_rb, req_rb = _setup("rollback", 1)
    real_write_json = mp.atomic_write_json

    def fail_regions_publish(sd, dest, payload):
        if Path(dest).name == "regions.json":
            raise OSError("injected publish failure")
        return real_write_json(sd, dest, payload)

    monkeypatch.setattr(mp, "atomic_write_json", fail_regions_publish)
    with pytest.raises(OSError, match="publish failure"):
        ModalGpuProvider(config_path=cfg, runner=lambda cmd, **kw: _emit_batch(cmd)).run_vision_job(req_rb)
    monkeypatch.setattr(mp, "atomic_write_json", real_write_json)
    out_rb = s_rb / "output" / "chapter_01" / "modal"
    assert not (out_rb / "regions.json").exists()
    assert not (out_rb / "clean" / "p001.png").exists()
    assert not (out_rb / "masks" / "p001_mask.png").exists()

    # A08: Batch 1 succeeds, batch 2 raises OSError -> auto-fallback MUST NOT dispatch fallback provider!
    _, req_fb = _setup("no_fb", 2)
    b_cnt = 0
    fb_called = {"flag": False}

    def runner_b2_oserr(cmd, **kw):
        nonlocal b_cnt
        b_cnt += 1
        if b_cnt == 2:
            raise OSError("CLI disappeared on batch 2")
        return _emit_batch(cmd)

    class FakeFallback:
        def run_vision_job(self, r):
            fb_called["flag"] = True
            raise AssertionError("Fallback MUST NOT run after batch 1 executed GPU!")

    reg = GpuProviderRegistry()
    reg.register("modal", lambda: ModalGpuProvider(config_path=cfg, runner=runner_b2_oserr))
    reg.register("kaggle", FakeFallback)
    with pytest.raises(GpuJobFailedError, match="auto-fallback blocked"):
        reg.dispatch_with_policy(req_fb, primary="modal", fallback="kaggle", allow_auto_fallback=True, max_primary_retries=0)
    assert fb_called["flag"] is False


def test_r3_a02_run_vision_stage_refuses_completed_modal_ns_without_clobbering_snapshot(tmp_path: Path, monkeypatch):
    from kannimy.pipeline import run_vision_stage, verify_input_snapshot_against_disk
    from kannimy.workspace import load_and_validate_chapter

    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test-1234567890")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test-1234567890")
    sdir = tmp_path / "series"
    ch = sdir / "chapters" / "chapter_01"
    ch.mkdir(parents=True)
    img_p = ch / "001.png"
    sha = _write_dummy_png(img_p, w=60, h=80)
    (sdir / "series.json").write_text(
        json.dumps({
            "schema_version": "kannimy-series/1.0", "title": "Demo", "slug": "demo",
            "source_language": "en", "target_language": "vi", "reading_direction": "rtl",
        }),
        encoding="utf-8",
    )
    (sdir / "lore.txt").write_text("Demo lore", encoding="utf-8")
    (ch / "chapter.json").write_text(
        json.dumps({
            "schema_version": "kannimy-chapter/1.0", "chapter_number": "1", "language": "en",
            "page_count": 1,
            "assets": [{"index": 0, "filename": "001.png", "width": 60, "height": 80, "size_bytes": img_p.stat().st_size, "sha256": sha}],
        }),
        encoding="utf-8",
    )
    cfg = tmp_path / "modal.toml"
    cfg.write_text(
        '[provider]\nname="modal"\napp_name="kannimy-vision"\nvolume_name="kannimy-models"\ngpu="L4"\n'
        '[lifecycle]\ntimeout_s=60\n[precision]\nlama="bf16"\ndetector="fp16"\nocr="fp16"\nfallback="fp32"\n',
        encoding="utf-8",
    )

    def ok_runner(cmd, **kw):
        manifest = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text(encoding="utf-8"))
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        (out_dir / "clean").mkdir(parents=True, exist_ok=True)
        c_sha = _write_dummy_png(out_dir / "clean" / "p001.png", w=60, h=80)
        art = stamp_artifact_sha256(RegionsArtifact(
            job_id=manifest["job_id"], upstream_commit="35bb0de1effe55e795188c072655808dad1b14c7",
            effective_config={"detector": "default", "ocr": "48px", "inpainter": "lama_large", "detection_size": 2048, "inpainting_size": 2048, "request_fingerprint": manifest["request_fingerprint"]},
            series_slug="demo", chapter_id="chapter_01", source_language="ENG", reading_direction="rtl",
            provider="modal", detector="default", ocr="48px", inpainter="lama_large",
            precision={"detector_runtime_dtype": "fp32", "ocr_runtime_dtype": "fp32", "lama_runtime_dtype": "bf16", "gpu_name": "NVIDIA L4"},
            pages=[PageVisionResult(page_id="p001", page_index=0, source_filename="001.png", source_sha256=sha, width=60, height=80, clean_filename="p001.png", clean_sha256=c_sha, region_count=0)],
            regions=[],
        ))
        (out_dir / "regions.json").write_text(json.dumps(art.model_dump()), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    prov = ModalGpuProvider(config_path=cfg, runner=ok_runner)
    res1 = run_vision_stage(sdir, "chapter_01", provider="modal", output_ns="modal", gpu_provider_instance=prov)
    ns_dir = sdir / "output" / "chapter_01" / "modal"
    old_reg = (ns_dir / "regions.json").read_bytes()
    old_snap = (ns_dir / "input_snapshot.json").read_bytes()
    old_meta = (ns_dir / "vision_meta.json").read_bytes()

    # Second run on same completed namespace MUST fail WITHOUT overwriting snapshot/meta/regions!
    with pytest.raises(GpuJobFailedError, match="already contains completed artifact"):
        run_vision_stage(sdir, "chapter_01", provider="modal", output_ns="modal", gpu_provider_instance=prov)

    assert (ns_dir / "regions.json").read_bytes() == old_reg
    assert (ns_dir / "input_snapshot.json").read_bytes() == old_snap
    assert (ns_dir / "vision_meta.json").read_bytes() == old_meta
    loaded = load_and_validate_chapter(sdir, "chapter_01", verify_hashes=False)
    verify_input_snapshot_against_disk(loaded, output_ns="modal", artifact=res1.artifact)

    # Fresh namespace failure MUST still write FAILED snapshot.
    def fail_runner(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom")

    with pytest.raises(GpuJobFailedError, match="boom"):
        run_vision_stage(sdir, "chapter_01", provider="modal", output_ns="modal_fail", gpu_provider_instance=ModalGpuProvider(config_path=cfg, runner=fail_runner))
    fail_snap = json.loads((sdir / "output" / "chapter_01" / "modal_fail" / "input_snapshot.json").read_text(encoding="utf-8"))
    assert fail_snap["status"] == "FAILED"


def test_r3_a03_verify_batch_masks_rejects_traversal_and_existing_dest_guard(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test-1234567890")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test-1234567890")
    cfg = tmp_path / "modal.toml"
    cfg.write_text(
        '[provider]\nname="modal"\napp_name="kannimy-vision"\nvolume_name="kannimy-models"\ngpu="L4"\n'
        '[lifecycle]\ntimeout_s=60\n[precision]\nlama="bf16"\ndetector="fp16"\nocr="fp16"\nfallback="fp32"\n',
        encoding="utf-8",
    )

    def _mk_req(name: str):
        sdir = tmp_path / name
        ch = sdir / "chapters" / "chapter_01"
        ch.mkdir(parents=True)
        p = ch / "001.png"
        sha = _write_dummy_png(p, w=60, h=80)
        return sdir, VisionJobRequest(
            job_id=f"j-{name}", logical_job_key=f"{name}/chapter_01/modal",
            series_dir=sdir, series_slug=name, chapter_id="chapter_01", source_language="ENG",
            reading_direction="rtl", image_paths=[p], source_hashes={p.name: sha},
            output_dir=sdir / "output" / "chapter_01" / "modal", output_namespace="modal",
        )

    for idx, bad_name in enumerate(["../outside.png", "sub/p001_mask.png", r"C:\outside.png", "/abs/p001_mask.png"]):
        _, req = _mk_req(f"trav_{idx}")

        def trav_runner(cmd, _bad=bad_name, **kw):
            manifest = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text(encoding="utf-8"))
            out_dir = Path(cmd[cmd.index("--output-dir") + 1])
            (out_dir / "clean").mkdir(parents=True, exist_ok=True)
            (out_dir / "masks").mkdir(parents=True, exist_ok=True)
            c_sha = _write_dummy_png(out_dir / "clean" / "p001.png", w=60, h=80)
            outside_sha = _write_dummy_png(out_dir / "outside.png", w=60, h=80, color=(0, 0, 0))
            page = manifest["pages"][0]
            art = stamp_artifact_sha256(RegionsArtifact(
                job_id=manifest["job_id"], upstream_commit="35bb0de1effe55e795188c072655808dad1b14c7",
                effective_config={"detector": "default", "ocr": "48px", "inpainter": "lama_large", "detection_size": 2048, "inpainting_size": 2048, "request_fingerprint": manifest["request_fingerprint"]},
                series_slug=manifest["series_slug"], chapter_id="chapter_01", source_language="ENG", reading_direction="rtl",
                provider="modal", detector="default", ocr="48px", inpainter="lama_large",
                precision={"detector_runtime_dtype": "fp32", "ocr_runtime_dtype": "fp32", "lama_runtime_dtype": "bf16", "gpu_name": "NVIDIA L4"},
                pages=[PageVisionResult(
                    page_id="p001", page_index=0, source_filename=page["filename"], source_sha256=page["sha256"],
                    width=60, height=80, clean_filename="p001.png", clean_sha256=c_sha,
                    mask_filename=_bad, mask_sha256=outside_sha, region_count=0,
                )],
                regions=[],
            ))
            (out_dir / "regions.json").write_text(json.dumps(art.model_dump()), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with pytest.raises(GpuJobFailedError, match="Invalid mask_filename"):
            ModalGpuProvider(config_path=cfg, runner=trav_runner).run_vision_job(req)

    # O02: Incomplete namespace with pre-existing clean/p001.png must NOT be overwritten or deleted!
    s_o2, req_o2 = _mk_req("preexist")
    pre_clean = s_o2 / "output" / "chapter_01" / "modal" / "clean" / "p001.png"
    pre_clean.parent.mkdir(parents=True, exist_ok=True)
    pre_clean.write_bytes(b"KEEP_ME")

    def ok_pre(cmd, **kw):
        manifest = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text(encoding="utf-8"))
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        (out_dir / "clean").mkdir(parents=True, exist_ok=True)
        c_sha = _write_dummy_png(out_dir / "clean" / "p001.png", w=60, h=80)
        page = manifest["pages"][0]
        art = stamp_artifact_sha256(RegionsArtifact(
            job_id=manifest["job_id"], upstream_commit="35bb0de1effe55e795188c072655808dad1b14c7",
            effective_config={"detector": "default", "ocr": "48px", "inpainter": "lama_large", "detection_size": 2048, "inpainting_size": 2048, "request_fingerprint": manifest["request_fingerprint"]},
            series_slug=manifest["series_slug"], chapter_id="chapter_01", source_language="ENG", reading_direction="rtl",
            provider="modal", detector="default", ocr="48px", inpainter="lama_large",
            precision={"detector_runtime_dtype": "fp32", "ocr_runtime_dtype": "fp32", "lama_runtime_dtype": "bf16", "gpu_name": "NVIDIA L4"},
            pages=[PageVisionResult(page_id="p001", page_index=0, source_filename=page["filename"], source_sha256=page["sha256"], width=60, height=80, clean_filename="p001.png", clean_sha256=c_sha, region_count=0)],
            regions=[],
        ))
        (out_dir / "regions.json").write_text(json.dumps(art.model_dump()), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with pytest.raises(GpuJobFailedError, match="pre-existing destination"):
        ModalGpuProvider(config_path=cfg, runner=ok_pre).run_vision_job(req_o2)
    assert pre_clean.read_bytes() == b"KEEP_ME"
