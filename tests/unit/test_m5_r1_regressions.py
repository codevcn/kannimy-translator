"""Regression tests for formal Review Round 1 findings (R1-A01, R1-A02, R1-O01)."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kannimy.config import find_project_root
from kannimy.contracts import RegionRecord
from kannimy.providers.gpu.base import GpuJobFailedError, VisionJobRequest
from kannimy.providers.gpu.kaggle_provider import KaggleGpuProvider, _parse_dataset_status
from kannimy.providers.gpu.mock_provider import MockGpuProvider
from kannimy.rendering.font_registry import FontRegistry
from kannimy.rendering.renderer import RenderConfig, render_page_regions
from kannimy.vision.pipeline_worker import WorkerJobSpec, execute_shared_vision_pipeline
from kannimy.vision.precision import GpuCapability
from kannimy.workspace import compute_sha256


def _make_req(tmp_path: Path) -> VisionJobRequest:
    sdir = tmp_path / "series_r1"
    ch_dir = sdir / "chapters" / "chapter_1"
    ch_dir.mkdir(parents=True)
    p = ch_dir / "001.png"
    Image.new("RGB", (200, 300), (255, 255, 255)).save(p, format="PNG")
    return VisionJobRequest(
        job_id="r1-kaggle-ready-test",
        series_dir=sdir,
        series_slug="r1-series",
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="rtl",
        image_paths=[p],
        source_hashes={p.name: compute_sha256(p)},
        output_dir=sdir / "output" / "chapter_1" / "kaggle",
        output_namespace="kaggle",
    )


def test_r1_a01_lockfiles_and_kaggle_worker_strictly_pinned():
    repo = find_project_root()
    pin_re = re.compile(r"^[A-Za-z0-9_.\-\[\]]+==[^\s]+$")
    git_pin_re = re.compile(r"^[A-Za-z0-9_.\-]+\s+@\s+git\+https://[^\s]+@[0-9a-f]{40}$")

    for lock_name in ("modal.lock.txt", "kaggle.lock.txt"):
        lines = [
            ln.strip()
            for ln in (repo / "requirements" / lock_name).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#") and not ln.strip().startswith("--")
        ]
        assert lines, f"{lock_name} is empty"
        for ln in lines:
            assert pin_re.match(ln) or git_pin_re.match(ln), f"Unpinned dependency in {lock_name}: {ln!r}"

    # Verify workers/kaggle_worker.py _EXTRA_PIP_PKGS are ALL strictly pinned.
    sys.path.insert(0, str(repo))
    import workers.kaggle_worker as kw

    pkgs = [p for p in kw._EXTRA_PIP_PKGS if not p.startswith("--") and not p.startswith("https://")]
    assert len(pkgs) >= 20
    for p in pkgs:
        assert pin_re.match(p) or git_pin_re.match(p), f"Unpinned Kaggle worker package: {p!r}"


def test_r1_a02_kaggle_dataset_status_fail_closed_and_positive_ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "hipbiquang")
    monkeypatch.setenv("KAGGLE_KEY", "KGAT_" + "MOCK_1234567890123456")

    # Unit parser checks
    assert _parse_dataset_status(subprocess.CompletedProcess([], 1, stdout="Dataset is not ready", stderr="")) == "cli_error"
    assert _parse_dataset_status(subprocess.CompletedProcess([], 0, stdout="Dataset is not ready", stderr="")) == "pending"
    assert _parse_dataset_status(subprocess.CompletedProcess([], 0, stdout="Warning: outdated\nready\n", stderr="")) == "ready"
    assert _parse_dataset_status(subprocess.CompletedProcess([], 0, stdout="unknown status\n", stderr="")) == "unknown"

    # Negative probe: exit 1 + stdout='Dataset is not ready' MUST abort BEFORE `kernels push`!
    req = _make_req(tmp_path)
    seen_cmds_neg: list[list[str]] = []

    def fake_not_ready(cmd, env, **kw):
        seen_cmds_neg.append(cmd)
        if cmd[:3] == ["kaggle", "datasets", "status"]:
            return subprocess.CompletedProcess(cmd, 1, stdout="Dataset is not ready", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    kp_neg = KaggleGpuProvider(runner=fake_not_ready, sleep_fn=lambda _: None)
    with pytest.raises(GpuJobFailedError, match="cli_error"):
        kp_neg.run_vision_job(req)
    assert not any("push" in c for c in seen_cmds_neg), f"kernels push MUST NOT run: {seen_cmds_neg}"

    # Positive probe: exit 0 + warning + 'ready' proceeds to `kernels push` and succeeds!
    seen_cmds_pos: list[list[str]] = []
    mock_stage = tmp_path / "mock_out"
    mock_res = MockGpuProvider().run_vision_job(
        VisionJobRequest(**{**req.__dict__, "series_dir": mock_stage, "output_dir": mock_stage / "output" / "chapter_1"})
    )
    from kannimy.vision.regions import stamp_artifact_sha256

    kaggle_art = stamp_artifact_sha256(mock_res.artifact.model_copy(update={"provider": "kaggle"}))

    def fake_ready(cmd, env, **kw):
        seen_cmds_pos.append(cmd)
        if cmd[:3] == ["kaggle", "datasets", "status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="Warning: outdated kaggle\nready\n", stderr="")
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="complete", stderr="")
        if cmd[:3] == ["kaggle", "kernels", "output"]:
            dl_dir = Path(cmd[cmd.index("-p") + 1])
            (dl_dir / "regions.json").write_text(
                json.dumps(kaggle_art.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
            (dl_dir / "clean").mkdir(parents=True, exist_ok=True)
            for png in mock_res.clean_dir.glob("*.png"):
                (dl_dir / "clean" / png.name).write_bytes(png.read_bytes())
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    kp_pos = KaggleGpuProvider(runner=fake_ready, sleep_fn=lambda _: None)
    res = kp_pos.run_vision_job(req)
    assert any(c[:3] == ["kaggle", "kernels", "push"] for c in seen_cmds_pos)
    assert res.provider == "kaggle"
    assert res.artifact.job_id == req.job_id


def test_r2_a02_kaggle_dataset_status_rejects_ambiguous_pending_and_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("KAGGLE_USERNAME", "hipbiquang")
    monkeypatch.setenv("KAGGLE_KEY", "KGAT_" + "MOCK_1234567890123456")

    # Exact R2 review probes MUST fail-closed (never return 'ready'!).
    assert (
        _parse_dataset_status(subprocess.CompletedProcess([], 0, stdout="Dataset status: pending (not yet ready)\n", stderr=""))
        == "pending"
    )
    assert (
        _parse_dataset_status(subprocess.CompletedProcess([], 0, stdout="Dataset status: failed to become ready\n", stderr=""))
        == "error"
    )
    assert _parse_dataset_status(subprocess.CompletedProcess([], 0, stdout="Dataset status: ready\n", stderr="")) == "ready"
    assert _parse_dataset_status(subprocess.CompletedProcess([], 0, stdout="ready (partial)\n", stderr="")) == "unknown"
    assert _parse_dataset_status(subprocess.CompletedProcess([], 0, stdout="error\nready\n", stderr="")) == "error"

    # End-to-end negative probes: kernels push MUST NOT run!
    from kannimy.providers.gpu.base import GpuUncertainStateError

    for idx, (msg, is_pending) in enumerate(
        (
            ("Dataset status: pending (not yet ready)\n", True),
            ("Dataset status: failed to become ready\n", False),
        )
    ):
        req = _make_req(tmp_path / f"case_{idx}")
        seen: list[list[str]] = []

        def fake_status(cmd, env, _msg=msg, _seen=seen, **kw):
            _seen.append(cmd)
            if cmd[:3] == ["kaggle", "datasets", "status"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=_msg, stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        kp = KaggleGpuProvider(runner=fake_status, sleep_fn=lambda _: None)
        if is_pending:
            kp._cfg["lifecycle"]["dataset_ready_timeout_s"] = 0
            with pytest.raises(GpuUncertainStateError, match="pending"):
                kp.run_vision_job(req)
        else:
            with pytest.raises(GpuJobFailedError, match="error"):
                kp.run_vision_job(req)
        assert not any("push" in c for c in seen), f"kernels push MUST NOT run for {msg!r}: {seen}"


def test_r2_a01_modal_pip_freeze_persisted_after_tmpdir_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from kannimy.providers.gpu.modal_provider import ModalGpuProvider
    from kannimy.vision.regions import stamp_artifact_sha256

    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-mock-12345")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-mock-secret-67890")

    repo = find_project_root()
    sys.path.insert(0, str(repo))
    import workers.modal_worker as mw

    # 1. Verify workers/modal_worker.py::main persists pip_freeze atomically when returned by run_vision.
    src_in = tmp_path / "in"
    src_out = tmp_path / "out"
    src_in.mkdir()
    src_out.mkdir()
    img = src_in / "001.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(img, format="PNG")
    manifest = tmp_path / "job_manifest.json"
    manifest.write_text(json.dumps({"pages": [{"filename": "001.png"}]}), encoding="utf-8")
    fake_freeze = "Pillow==13.0.0\ntorch==2.14.1\n"

    class FakeRemote:
        def remote(self, payload, page_bytes):
            return {
                "artifact": {"job_id": "freeze-test"},
                "clean_pngs": {"001.png": img.read_bytes()},
                "mask_pngs": {},
                "pip_freeze": fake_freeze,
            }

    if mw.main is not None:
        monkeypatch.setattr(mw, "run_vision", FakeRemote())
        # Modal local_entrypoint wrapper calls local() or raw func depending on modal version.
        raw_main = getattr(mw.main, "local", mw.main)
        raw_main(str(manifest), str(src_in), str(src_out))
        assert (src_out / "modal_pip_freeze.txt").read_text(encoding="utf-8") == fake_freeze
    else:
        assert "modal_pip_freeze.txt" in (repo / "workers" / "modal_worker.py").read_text(encoding="utf-8")

    # 2. Verify ModalGpuProvider persists modal_pip_freeze.txt outside TemporaryDirectory into output namespace.
    sdir = tmp_path / "series_m"
    ch_dir = sdir / "chapters" / "chapter_1"
    ch_dir.mkdir(parents=True)
    p = ch_dir / "001.png"
    Image.new("RGB", (100, 120), (255, 255, 255)).save(p, format="PNG")
    req = VisionJobRequest(
        job_id="modal-freeze-persist",
        series_dir=sdir,
        series_slug="m-series",
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="rtl",
        image_paths=[p],
        source_hashes={p.name: compute_sha256(p)},
        output_dir=sdir / "output" / "chapter_1" / "modal",
        output_namespace="modal",
    )
    mock_stage = tmp_path / "mock_m"
    mock_res = MockGpuProvider().run_vision_job(
        VisionJobRequest(**{**req.__dict__, "series_dir": mock_stage, "output_dir": mock_stage / "output" / "chapter_1"})
    )
    modal_art = stamp_artifact_sha256(mock_res.artifact.model_copy(update={"provider": "modal"}))
    captured_dl: dict[str, Path] = {}

    def fake_modal_run(cmd, env, **kw):
        dl_dir = Path(cmd[cmd.index("--output-dir") + 1])
        captured_dl["dir"] = dl_dir
        (dl_dir / "regions.json").write_text(
            json.dumps(modal_art.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (dl_dir / "clean").mkdir(parents=True, exist_ok=True)
        for png in mock_res.clean_dir.glob("*.png"):
            (dl_dir / "clean" / png.name).write_bytes(png.read_bytes())
        (dl_dir / "modal_pip_freeze.txt").write_text(fake_freeze, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    mp = ModalGpuProvider(runner=fake_modal_run)
    res = mp.run_vision_job(req)
    assert not captured_dl["dir"].exists(), "Temporary download dir must be cleaned up"
    persisted = sdir / "output" / "chapter_1" / "modal" / "modal_pip_freeze.txt"
    assert persisted.is_file()
    assert persisted.read_text(encoding="utf-8") == fake_freeze
    assert res.metadata.get("pip_freeze_path") == str(persisted)


def test_r1_o01_fit_text_refinement_and_adaptive_tiny_bbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 1. Adaptive padding allows p004's 27x22 bbox (19x14 w/ 4px pad) to fit 'Không' at min_font_size=7 without touching outside pixels.
    canvas = Image.new("RGB", (80, 60), (255, 255, 255))
    reg = RegionRecord(
        region_id="p001-r001",
        page_id="p001",
        page_index=0,
        reading_order=0,
        bbox_xyxy=(20, 20, 47, 42),  # 27x22 px (matches p004-r001)
        source_text="No",
    )
    before = np.asarray(canvas, dtype=np.uint8)
    out_im, count = render_page_regions(
        canvas, [reg], {"p001-r001": "Không"}, FontRegistry(), config=RenderConfig(min_font_size=7)
    )
    after = np.asarray(out_im, dtype=np.uint8)
    assert count == 1
    assert not np.array_equal(before[20:42, 20:47], after[20:42, 20:47])
    # Outside bbox strictly unchanged
    after_copy = after.copy()
    after_copy[20:42, 20:47] = before[20:42, 20:47]
    assert np.array_equal(before, after_copy)

    # 2. Mismatched raw mask shape triggers upstream dispatch_mask_refinement('fit_text') cleanly.
    sdir = tmp_path / "m_ref"
    sdir.mkdir()
    img_p = sdir / "001.png"
    Image.new("RGB", (100, 120), (255, 255, 255)).save(img_p, format="PNG")
    ref_called = {"flag": False}

    fake_mod = types.ModuleType("manga_translator.mask_refinement")

    async def fake_dispatch(regions, rgb, raw_mask, method, *args):
        ref_called["flag"] = True
        assert method == "fit_text"
        assert raw_mask.shape == (200, 180)
        return np.zeros((rgb.shape[0], rgb.shape[1]), dtype=np.uint8)

    fake_mod.dispatch = fake_dispatch
    fake_parent = types.ModuleType("manga_translator")
    fake_utils = types.ModuleType("manga_translator.utils")
    fake_utils.ModelWrapper = type("ModelWrapper", (), {"_MODEL_DIR": ""})
    monkeypatch.setitem(sys.modules, "manga_translator", fake_parent)
    monkeypatch.setitem(sys.modules, "manga_translator.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "manga_translator.mask_refinement", fake_mod)

    class FakeTL:
        pts = np.array([[10, 10], [60, 10], [60, 30], [10, 30]], dtype=np.int32)

    class FakeReg:
        xyxy = (10, 10, 60, 30)
        lines = [FakeTL.pts]
        text = "Hi"
        prob = 0.99
        vertical = False
        angle = 0.0
        font_size = 14

        def get_font_colors(self):
            return (0, 0, 0), (255, 255, 255)

    async def det_fn(img, cfg, device="cpu", upstream_path=None):
        return [FakeTL()], np.full((200, 180), 255, dtype=np.uint8), None

    async def ocr_fn(img, tls, cfg, device="cpu", upstream_path=None):
        return [FakeReg()]

    async def lama_fn(img, m, cfg, dev):
        return img.copy()

    job = WorkerJobSpec(
        job_id="fit-text-test",
        series_slug="s",
        chapter_id="c",
        source_language="ENG",
        reading_direction="rtl",
        provider_name="modal",
        image_paths=[img_p],
        source_hashes={img_p.name: compute_sha256(img_p)},
        output_dir=tmp_path / "out_ref",
        model_dir=tmp_path / "models",
    )
    # Provide non-None up_cfg by stubbing build_upstream_vision_config via monkeypatch
    monkeypatch.setattr(
        "kannimy.vision.pipeline_worker.build_upstream_vision_config",
        lambda **kw: types.SimpleNamespace(
            mask_dilation_offset=20,
            ocr=types.SimpleNamespace(ignore_bubble=0),
            kernel_size=3,
        ),
    )
    # Stub run_detection and run_ocr_and_merge while leaving detect_fn=None so up_cfg IS built
    # and execute_shared_vision_pipeline truly invokes dispatch_mask_refinement('fit_text')!
    monkeypatch.setattr("kannimy.vision.pipeline_worker.run_detection", det_fn)
    monkeypatch.setattr("kannimy.vision.pipeline_worker.run_ocr_and_merge", ocr_fn)
    out_art = asyncio.run(
        execute_shared_vision_pipeline(
            job,
            torch_module=types.SimpleNamespace(),
            capability_override=GpuCapability("CPU", False, None, False, 0.0, "cpu"),
            skip_checkpoint_verify=True,
            lama_fn=lama_fn,
        )
    )
    assert ref_called["flag"] is True
    assert out_art.pages[0].region_count == 1
