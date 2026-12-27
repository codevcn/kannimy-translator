"""Tests for Kaggle two-phase timeout, strict status parsing, preflight guard, ledger error/last_status, and kaggle-collect."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from kannimy.config import find_project_root
from kannimy.pipeline import run_kaggle_collect, run_prepare_stage
from kannimy.providers.gpu.base import GpuJobFailedError, GpuUncertainStateError, VisionJobRequest
from kannimy.providers.gpu.kaggle_provider import (
    KaggleGpuProvider,
    _parse_kernel_status,
)
from kannimy.providers.gpu.mock_provider import MockGpuProvider
from kannimy.providers.gpu.registry import GpuProviderRegistry
from kannimy.vision.regions import stamp_artifact_sha256
from kannimy.workspace import compute_sha256


def _make_series(tmp_path: Path, *, slug: str = "kg-series", pages: int = 1) -> tuple[Path, list[Path], dict[str, str], dict[str, str]]:
    sdir = tmp_path / slug
    cdir = sdir / "chapters" / "chapter_1"
    cdir.mkdir(parents=True)
    paths: list[Path] = []
    hashes: dict[str, str] = {}
    assets = []
    for i in range(pages):
        fname = f"{i + 1:03d}.png"
        p = cdir / fname
        Image.new("RGB", (200, 300), (255, 255, 255)).save(p, format="PNG")
        h = compute_sha256(p)
        paths.append(p)
        hashes[fname] = h
        assets.append({
            "index": i,
            "filename": fname,
            "width": 200,
            "height": 300,
            "size_bytes": p.stat().st_size,
            "sha256": h,
        })
    (sdir / "series.json").write_text(
        json.dumps({
            "schema_version": "kannimy-series/1.0",
            "title": "Kaggle Test",
            "slug": slug,
            "reading_direction": "ltr",
            "target_language": "vi",
        }),
        encoding="utf-8",
    )
    (sdir / "lore.txt").write_text("", encoding="utf-8")
    ch_json = {
        "schema_version": "kannimy-chapter/1.0",
        "chapter_number": "1",
        "language": "en",
        "page_count": pages,
        "assets": assets,
    }
    ch_path = cdir / "chapter.json"
    ch_path.write_text(json.dumps(ch_json, ensure_ascii=False, indent=2), encoding="utf-8")
    chapter_snapshot = {**hashes, "chapter.json": compute_sha256(ch_path)}
    return sdir, paths, hashes, chapter_snapshot


def _make_req(sdir: Path, paths: list[Path], hashes: dict[str, str], *, job_id: str, output_ns: str = "kaggle") -> VisionJobRequest:
    return VisionJobRequest(
        job_id=job_id,
        logical_job_key=f"{sdir.name}/chapter_1/{output_ns}",
        series_dir=sdir,
        series_slug=sdir.name,
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="ltr",
        image_paths=paths,
        source_hashes=hashes,
        output_dir=sdir / "output" / "chapter_1" / output_ns,
        output_namespace=output_ns,
    )


def _mock_kaggle_artifact(tmp_path: Path, req: VisionJobRequest):
    stage = tmp_path / f"_mock_{req.job_id}"
    mock_res = MockGpuProvider().run_vision_job(
        VisionJobRequest(**{**req.__dict__, "series_dir": stage, "output_dir": stage / "output" / req.chapter_id})
    )
    art = stamp_artifact_sha256(mock_res.artifact.model_copy(update={"provider": "kaggle"}))
    return art, mock_res.clean_dir


def test_parse_kernel_status_strict():
    assert _parse_kernel_status(
        subprocess.CompletedProcess([], 0, stdout='Warning: outdated\nu/k has status "KernelWorkerStatus.QUEUED"\n', stderr="")
    ) == "queued"
    assert _parse_kernel_status(
        subprocess.CompletedProcess([], 0, stdout='u/k has status "KernelWorkerStatus.RUNNING"\n', stderr="")
    ) == "running"
    assert _parse_kernel_status(
        subprocess.CompletedProcess([], 0, stdout='u/k has status "KernelWorkerStatus.COMPLETE"\n', stderr="")
    ) == "complete"
    assert _parse_kernel_status(
        subprocess.CompletedProcess(
            [], 0, stdout='u/k has status "KernelWorkerStatus.ERROR"\nFailure message: "complete crash"\n', stderr=""
        )
    ) == "error"
    assert _parse_kernel_status(
        subprocess.CompletedProcess([], 0, stdout='u/k has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"\n', stderr="")
    ) == "cancel_acknowledged"
    assert _parse_kernel_status(
        subprocess.CompletedProcess([], 0, stdout='u/k has status "KernelWorkerStatus.CANCEL_REQUESTED"\n', stderr="")
    ) == "cancel_requested"
    assert _parse_kernel_status(
        subprocess.CompletedProcess([], 0, stdout='u/k has status "KernelWorkerStatus.NEW_SCRIPT"\n', stderr="")
    ) == "new_script"
    # Non-zero exit fails closed even when stdout mentions complete
    assert _parse_kernel_status(
        subprocess.CompletedProcess([], 1, stdout='u/k has status "KernelWorkerStatus.COMPLETE"\n', stderr="")
    ) == "cli_error"
    assert _parse_kernel_status(subprocess.CompletedProcess([], 0, stdout="ok\n", stderr="")) == "unknown"
    assert _parse_kernel_status(subprocess.CompletedProcess([], 0, stdout="status: maybe complete\n", stderr="")) == "unknown"


def test_preflight_blocks_push_when_shared_kernel_active(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "hipbiquang")
    monkeypatch.setenv("KAGGLE_KEY", "KGAT_MOCK_1234567890")
    sdir, paths, hashes, _ = _make_series(tmp_path)
    req = _make_req(sdir, paths, hashes, job_id="job-active-guard")
    seen: list[list[str]] = []

    def fake_cli(cmd, env, **kw):
        seen.append(cmd)
        if cmd[:3] == ["kaggle", "datasets", "status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="ready\n", stderr="")
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout='hipbiquang/kannimy-gpu-worker has status "KernelWorkerStatus.QUEUED"\n', stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    kp = KaggleGpuProvider(runner=fake_cli, sleep_fn=lambda _: None)
    with pytest.raises(GpuUncertainStateError, match="last_status=QUEUED") as exc_info:
        kp.run_vision_job(req)
    assert getattr(exc_info.value, "last_status", None) == "QUEUED"
    assert not any(c[:3] == ["kaggle", "kernels", "push"] for c in seen)


def test_preflight_allows_first_push_on_404(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "hipbiquang")
    monkeypatch.setenv("KAGGLE_KEY", "KGAT_MOCK_1234567890")
    sdir, paths, hashes, _ = _make_series(tmp_path)
    req = _make_req(sdir, paths, hashes, job_id="job-first-push")
    art, clean_dir = _mock_kaggle_artifact(tmp_path, req)
    calls = {"status": 0, "pushed": False}

    def fake_cli(cmd, env, **kw):
        if cmd[:3] == ["kaggle", "datasets", "status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="ready\n", stderr="")
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            calls["status"] += 1
            if calls["status"] == 1:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="404 - Not Found")
            return subprocess.CompletedProcess(
                cmd, 0, stdout='hipbiquang/kannimy-gpu-worker has status "KernelWorkerStatus.COMPLETE"\n', stderr=""
            )
        if cmd[:3] == ["kaggle", "kernels", "push"]:
            calls["pushed"] = True
            return subprocess.CompletedProcess(cmd, 0, stdout="pushed\n", stderr="")
        if cmd[:3] == ["kaggle", "kernels", "output"]:
            dl_dir = Path(cmd[cmd.index("-p") + 1])
            (dl_dir / "regions.json").write_text(json.dumps(art.model_dump()), encoding="utf-8")
            (dl_dir / "clean").mkdir(parents=True, exist_ok=True)
            for png in clean_dir.glob("*.png"):
                (dl_dir / "clean" / png.name).write_bytes(png.read_bytes())
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    kp = KaggleGpuProvider(runner=fake_cli, sleep_fn=lambda _: None)
    res = kp.run_vision_job(req)
    assert calls["pushed"] is True
    assert res.artifact.job_id == req.job_id


def test_two_phase_queue_vs_run_timeout_and_ledger_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setenv("KAGGLE_USERNAME", "hipbiquang")
    monkeypatch.setenv("KAGGLE_KEY", "KGAT_MOCK_1234567890")
    sdir, paths, hashes, _ = _make_series(tmp_path)
    req = _make_req(sdir, paths, hashes, job_id="job-queued-timeout")

    # Simulate monotonic clock advancing cleanly per poll.
    clock = {"t": 0.0}
    monkeypatch.setattr("kannimy.providers.gpu.kaggle_provider.time.monotonic", lambda: clock["t"])

    def fake_sleep(sec: float):
        clock["t"] += sec

    state = {"status_calls": 0}

    def fake_cli_queued(cmd, env, **kw):
        if cmd[:3] == ["kaggle", "datasets", "status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="ready\n", stderr="")
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            state["status_calls"] += 1
            if state["status_calls"] == 1:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout='hipbiquang/kannimy-gpu-worker has status "KernelWorkerStatus.COMPLETE"\n', stderr=""
                )
            return subprocess.CompletedProcess(
                cmd, 0, stdout='hipbiquang/kannimy-gpu-worker has status "KernelWorkerStatus.QUEUED"\n', stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    def make_kp():
        kp = KaggleGpuProvider(runner=fake_cli_queued, sleep_fn=fake_sleep)
        kp._cfg["lifecycle"]["queue_timeout_s"] = 40
        kp._cfg["lifecycle"]["run_timeout_s"] = 600
        kp._cfg["lifecycle"]["poll_interval_s"] = 20
        return kp

    reg = GpuProviderRegistry()
    reg.register("kaggle", make_kp)
    with pytest.raises(GpuUncertainStateError, match="last_status=QUEUED"):
        reg.dispatch_with_policy(req, primary="kaggle")

    err_out = capsys.readouterr().err
    assert "[kaggle]" in err_out and "status=QUEUED" in err_out

    ledger = json.loads((req.output_dir / "_jobs_ledger.json").read_text(encoding="utf-8"))
    rec = ledger[req.job_id]
    assert rec["status"] == "UNCERTAIN"
    assert rec["last_status"] == "QUEUED"
    assert "queued_s=40.0" in rec["error"]
    assert "kaggle-collect" in rec["error"]


def test_running_succeeds_after_short_queue_and_cli_error_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "hipbiquang")
    monkeypatch.setenv("KAGGLE_KEY", "KGAT_MOCK_1234567890")
    sdir, paths, hashes, _ = _make_series(tmp_path)
    req = _make_req(sdir, paths, hashes, job_id="job-run-after-queue")
    art, clean_dir = _mock_kaggle_artifact(tmp_path, req)

    clock = {"t": 0.0}
    monkeypatch.setattr("kannimy.providers.gpu.kaggle_provider.time.monotonic", lambda: clock["t"])

    statuses = iter([
        subprocess.CompletedProcess([], 0, stdout='u/k has status "KernelWorkerStatus.COMPLETE"\n', stderr=""),  # preflight
        subprocess.CompletedProcess([], 0, stdout='u/k has status "KernelWorkerStatus.QUEUED"\n', stderr=""),
        subprocess.CompletedProcess([], 0, stdout='u/k has status "KernelWorkerStatus.RUNNING"\n', stderr=""),
        subprocess.CompletedProcess([], 1, stdout="", stderr="transient 502"),
        subprocess.CompletedProcess([], 0, stdout='u/k has status "KernelWorkerStatus.COMPLETE"\n', stderr=""),
    ])

    def fake_cli(cmd, env, **kw):
        if cmd[:3] == ["kaggle", "datasets", "status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="ready\n", stderr="")
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            return next(statuses)
        if cmd[:3] == ["kaggle", "kernels", "output"]:
            dl_dir = Path(cmd[cmd.index("-p") + 1])
            (dl_dir / "regions.json").write_text(json.dumps(art.model_dump()), encoding="utf-8")
            (dl_dir / "clean").mkdir(parents=True, exist_ok=True)
            for png in clean_dir.glob("*.png"):
                (dl_dir / "clean" / png.name).write_bytes(png.read_bytes())
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    kp = KaggleGpuProvider(runner=fake_cli, sleep_fn=lambda s: clock.__setitem__("t", clock["t"] + s))
    kp._cfg["lifecycle"]["queue_timeout_s"] = 40
    kp._cfg["lifecycle"]["run_timeout_s"] = 200
    kp._cfg["lifecycle"]["poll_interval_s"] = 20
    kp._cfg["lifecycle"]["status_cli_error_retries"] = 3

    res = kp.run_vision_job(req)
    assert res.metadata["queued_s"] == "20.0"
    assert res.metadata["running_s"] == "40.0"


def test_kaggle_status_cli_errors_exhaust_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "hipbiquang")
    monkeypatch.setenv("KAGGLE_KEY", "KGAT_MOCK_1234567890")
    sdir, paths, hashes, _ = _make_series(tmp_path)
    req = _make_req(sdir, paths, hashes, job_id="job-cli-err-limit")
    calls = {"k": 0}

    def fake_cli(cmd, env, **kw):
        if cmd[:3] == ["kaggle", "datasets", "status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="ready\n", stderr="")
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            calls["k"] += 1
            if calls["k"] == 1:
                return subprocess.CompletedProcess(cmd, 0, stdout='u/k has status "KernelWorkerStatus.COMPLETE"\n', stderr="")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="503 Service Unavailable")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    kp = KaggleGpuProvider(runner=fake_cli, sleep_fn=lambda _: None)
    kp._cfg["lifecycle"]["status_cli_error_retries"] = 2
    with pytest.raises(GpuUncertainStateError, match="CLI_ERROR") as exc_info:
        kp.run_vision_job(req)
    assert getattr(exc_info.value, "last_status", None) == "CLI_ERROR"
    assert calls["k"] == 3  # 1 preflight + 2 failed polls


def test_kaggle_collect_lifecycle_and_prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "hipbiquang")
    monkeypatch.setenv("KAGGLE_KEY", "KGAT_MOCK_1234567890")
    sdir, paths, hashes, chapter_snapshot = _make_series(tmp_path)
    job_id = "kg-series-chapter_1-kaggle-123-deadbeef"
    out_dir = sdir / "output" / "chapter_1" / "kaggle"
    out_dir.mkdir(parents=True)
    snap_path = out_dir / "input_snapshot.json"
    ledger_path = out_dir / "_jobs_ledger.json"

    snap_path.write_text(
        json.dumps({
            "schema_version": "kannimy-input-snapshot/1.0",
            "job_id": job_id,
            "logical_job_key": "kg-series/chapter_1/kaggle",
            "status": "FAILED",
            "artifact_sha256": None,
            "files": chapter_snapshot,
        }),
        encoding="utf-8",
    )
    ledger_path.write_text(
        json.dumps({
            job_id: {
                "execution_id": job_id,
                "logical_job_key": "kg-series/chapter_1/kaggle",
                "status": "UNCERTAIN",
                "provider": "kaggle",
                "error": "timed out in queue",
                "last_status": "QUEUED",
            }
        }),
        encoding="utf-8",
    )
    req = _make_req(sdir, paths, hashes, job_id=job_id)

    # 1. STILL_ACTIVE does not mutate files
    kp_queued = KaggleGpuProvider(
        runner=lambda cmd, env, **kw: subprocess.CompletedProcess(
            cmd, 0, stdout='hipbiquang/kannimy-gpu-worker has status "KernelWorkerStatus.QUEUED"\n', stderr=""
        )
    )
    res_q = run_kaggle_collect(sdir, "chapter_1", output_ns="kaggle", kaggle_provider_instance=kp_queued)
    assert res_q["status"] == "STILL_ACTIVE"
    assert not (out_dir / "regions.json").exists()

    # 2. REMOTE_TERMINATED without mark_failed leaves ledger untouched
    kp_cancel = KaggleGpuProvider(
        runner=lambda cmd, env, **kw: subprocess.CompletedProcess(
            cmd, 0, stdout='hipbiquang/kannimy-gpu-worker has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"\n', stderr=""
        )
    )
    res_c = run_kaggle_collect(sdir, "chapter_1", output_ns="kaggle", kaggle_provider_instance=kp_cancel)
    assert res_c["status"] == "REMOTE_TERMINATED"
    assert res_c["ledger_updated"] is False
    assert json.loads(ledger_path.read_text(encoding="utf-8"))[job_id]["status"] == "UNCERTAIN"

    # 3. Mismatched job_id on shared kernel MUST fail closed
    wrong_art, wrong_clean = _mock_kaggle_artifact(tmp_path, _make_req(sdir, paths, hashes, job_id="other-job-id"))

    def fake_wrong(cmd, env, **kw):
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout='u/k has status "KernelWorkerStatus.COMPLETE"\n', stderr="")
        if cmd[:3] == ["kaggle", "kernels", "output"]:
            dl_dir = Path(cmd[cmd.index("-p") + 1])
            (dl_dir / "regions.json").write_text(json.dumps(wrong_art.model_dump()), encoding="utf-8")
            (dl_dir / "clean").mkdir(parents=True, exist_ok=True)
            for png in wrong_clean.glob("*.png"):
                (dl_dir / "clean" / png.name).write_bytes(png.read_bytes())
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    with pytest.raises(GpuJobFailedError, match="wrong job_id"):
        run_kaggle_collect(sdir, "chapter_1", output_ns="kaggle", kaggle_provider_instance=KaggleGpuProvider(runner=fake_wrong))
    assert not (out_dir / "regions.json").exists()

    # 4. Exact matching artifact collects cleanly, updates ledger & snapshot, and enables prepare
    good_art, good_clean = _mock_kaggle_artifact(tmp_path, req)

    def fake_good(cmd, env, **kw):
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout='u/k has status "KernelWorkerStatus.COMPLETE"\n', stderr="")
        if cmd[:3] == ["kaggle", "kernels", "output"]:
            dl_dir = Path(cmd[cmd.index("-p") + 1])
            (dl_dir / "regions.json").write_text(json.dumps(good_art.model_dump()), encoding="utf-8")
            (dl_dir / "clean").mkdir(parents=True, exist_ok=True)
            for png in good_clean.glob("*.png"):
                (dl_dir / "clean" / png.name).write_bytes(png.read_bytes())
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    res_ok = run_kaggle_collect(sdir, "chapter_1", output_ns="kaggle", kaggle_provider_instance=KaggleGpuProvider(runner=fake_good))
    assert res_ok["status"] == "COLLECTED"
    assert (out_dir / "regions.json").is_file()
    assert (out_dir / "vision_meta.json").is_file()
    ledger_after = json.loads(ledger_path.read_text(encoding="utf-8"))[job_id]
    assert ledger_after["status"] == "COMPLETED"
    assert ledger_after["previous_last_status"] == "QUEUED"
    assert ledger_after["previous_error"] == "timed out in queue"
    assert json.loads(snap_path.read_text(encoding="utf-8"))["status"] == "COMPLETED"
    run_prepare_stage(sdir, "chapter_1", output_ns="kaggle")


def test_kaggle_collect_mark_failed_reconciles_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "hipbiquang")
    monkeypatch.setenv("KAGGLE_KEY", "KGAT_MOCK_1234567890")
    sdir, _, _, chapter_snapshot = _make_series(tmp_path, slug="kg-fail")
    job_id = "kg-fail-chapter_1-kaggle-456-abcd1234"
    out_dir = sdir / "output" / "chapter_1" / "kaggle"
    out_dir.mkdir(parents=True)
    snap_path = out_dir / "input_snapshot.json"
    ledger_path = out_dir / "_jobs_ledger.json"
    snap_path.write_text(
        json.dumps({
            "schema_version": "kannimy-input-snapshot/1.0",
            "job_id": job_id,
            "logical_job_key": "kg-fail/chapter_1/kaggle",
            "status": "FAILED",
            "artifact_sha256": None,
            "files": chapter_snapshot,
        }),
        encoding="utf-8",
    )
    ledger_path.write_text(
        json.dumps({
            job_id: {
                "execution_id": job_id,
                "logical_job_key": "kg-fail/chapter_1/kaggle",
                "status": "UNCERTAIN",
                "provider": "kaggle",
                "error": "timed out",
                "last_status": "QUEUED",
            }
        }),
        encoding="utf-8",
    )
    kp_err = KaggleGpuProvider(
        runner=lambda cmd, env, **kw: subprocess.CompletedProcess(
            cmd, 0, stdout='u/k has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"\n', stderr=""
        )
    )
    res = run_kaggle_collect(sdir, "chapter_1", output_ns="kaggle", mark_failed=True, kaggle_provider_instance=kp_err)
    assert res["status"] == "RECONCILED_FAILED"
    rec = json.loads(ledger_path.read_text(encoding="utf-8"))[job_id]
    assert rec["status"] == "FAILED"
    assert rec["previous_last_status"] == "QUEUED"
    assert rec["previous_error"] == "timed out"


def test_kaggle_worker_find_wheelhouse_dir(tmp_path: Path):
    sys.path.insert(0, str(find_project_root()))
    import workers.kaggle_worker as kw

    assert kw._find_wheelhouse_dir(tmp_path) is None
    wheels = tmp_path / "kannimy-vision-cache" / "wheels"
    wheels.mkdir(parents=True)
    (wheels / "einops-0.8.2-py3-none-any.whl").write_bytes(b"whl")
    assert kw._find_wheelhouse_dir(tmp_path) == wheels
