"""Opt-in live cloud provider API contract tests (Modal L4 + Kaggle CLI).

Safety policy:
- Never runs in default pytest (marked `gpu` / `live_cloud_readonly`).
- Modal live paid GPU round-trip requires KANNIMY_ALLOW_LIVE_MODAL_GPU=1.
- Kaggle read-only CLI check ($0, no GPU push) requires KANNIMY_ALLOW_LIVE_KAGGLE_READONLY=1.
- Kaggle live GPU round-trip enforces tight queue_timeout_s=240 / run_timeout_s=600 and
  requires explicit KANNIMY_ALLOW_LIVE_KAGGLE_GPU=1.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from kannimy.config import build_provider_env, find_project_root, load_kannimy_env, load_toml_config
from kannimy.contracts import RegionsArtifact
from kannimy.pipeline import run_vision_stage
from kannimy.providers.gpu.base import GpuUncertainStateError, VisionJobRequest
from kannimy.providers.gpu.kaggle_provider import (
    KaggleGpuProvider,
    _is_kernel_not_found,
    _parse_dataset_status,
    _parse_kernel_status,
)
from kannimy.vision.regions import verify_artifact_integrity
from kannimy.workspace import compute_sha256

_SECRET_LEAK_RE = re.compile(
    r"(?:\bak-[A-Za-z0-9_\-]{12,}\b|\bas-[A-Za-z0-9_\-]{12,}\b|\bhf_[A-Za-z0-9]{16,}\b|\bKGAT_[A-Za-z0-9]{16,}\b)"
)
_ALLOWED_KAGGLE_KERNEL_STATUSES = frozenset(
    {"queued", "running", "complete", "error", "cancel_requested", "cancel_acknowledged", "new_script"}
)
_MODAL_GPU_RATE_USD_PER_S = 0.000206


def _build_tiny_eng_series(root: Path, *, slug: str = "live-api-smoke") -> tuple[Path, str, Path, str]:
    sdir = root / slug
    ch_id = "chapter_01"
    cdir = sdir / "chapters" / ch_id
    cdir.mkdir(parents=True)

    img_path = cdir / "001.png"
    im = Image.new("RGB", (480, 680), color=(255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle([90, 180, 390, 320], radius=36, fill=(255, 255, 255), outline=(0, 0, 0), width=4)
    font_path = find_project_root() / "assets" / "fonts" / "be-vietnam-pro" / "BeVietnamPro-Bold.ttf"
    font = ImageFont.truetype(str(font_path), size=44)
    draw.text((145, 222), "HELLO!", fill=(0, 0, 0), font=font)
    im.save(img_path, format="PNG")
    src_sha = compute_sha256(img_path)

    (sdir / "series.json").write_text(
        json.dumps(
            {
                "schema_version": "kannimy-series/1.0",
                "title": "Live API Smoke",
                "slug": slug,
                "reading_direction": "rtl",
                "target_language": "vi",
                "tags": ["Comedy"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (sdir / "lore.txt").write_text("Synthetic 1-page API contract smoke test.", encoding="utf-8")
    (cdir / "chapter.json").write_text(
        json.dumps(
            {
                "schema_version": "kannimy-chapter/1.0",
                "chapter_number": "1",
                "language": "en",
                "page_count": 1,
                "assets": [
                    {
                        "index": 0,
                        "filename": "001.png",
                        "width": 480,
                        "height": 680,
                        "size_bytes": img_path.stat().st_size,
                        "sha256": src_sha,
                    }
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return sdir, ch_id, img_path, src_sha


def _write_sanitized_summary(env_var: str, payload: dict[str, object]) -> None:
    dest = os.environ.get(env_var, "").strip()
    if not dest:
        return
    p = Path(dest)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    assert not _SECRET_LEAK_RE.search(text), f"Refusing to write summary containing secret-like pattern to {env_var}"
    p.write_text(text, encoding="utf-8")


@pytest.mark.gpu
def test_tc01_modal_live_api_roundtrip(tmp_path: Path):
    if os.environ.get("KANNIMY_ALLOW_LIVE_MODAL_GPU") != "1":
        pytest.skip("Set KANNIMY_ALLOW_LIVE_MODAL_GPU=1 (with explicit cost approval) to run live Modal L4 test.")

    load_kannimy_env()
    sdir, ch_id, img_path, src_sha = _build_tiny_eng_series(tmp_path, slug="live-modal-smoke")
    ns = "live_smoke_v1"

    res = run_vision_stage(sdir, ch_id, provider="modal", output_ns=ns)
    assert res.provider == "modal"
    assert res.artifact.provider == "modal"
    assert len(res.artifact.pages) == 1
    assert res.artifact.source_language == "ENG"

    out_dir = sdir / "output" / ch_id / ns
    regions_path = out_dir / "regions.json"
    vision_meta_path = out_dir / "vision_meta.json"
    freeze_path = out_dir / "modal_pip_freeze.txt"
    clean_dir = out_dir / "clean"

    assert regions_path.is_file()
    assert vision_meta_path.is_file()
    assert freeze_path.is_file() and freeze_path.stat().st_size > 0
    assert (clean_dir / "p001.png").is_file()

    # Independent schema + SHA-256 integrity verification from disk.
    raw_regions = regions_path.read_text(encoding="utf-8")
    raw_meta = vision_meta_path.read_text(encoding="utf-8")
    raw_freeze = freeze_path.read_text(encoding="utf-8")
    disk_art = RegionsArtifact.model_validate_json(raw_regions)
    verify_artifact_integrity(disk_art, clean_dir=clean_dir, verify_clean_files=True)
    assert disk_art.artifact_sha256 == res.artifact.artifact_sha256

    # Independent GPU-only billing calculation check.
    meta = json.loads(raw_meta)
    assert res.gpu_time_s is not None and res.gpu_time_s > 0.0
    assert meta["gpu_time_s"] is not None and meta["gpu_time_s"] > 0.0
    assert meta["provider_wall_time_s"] is not None and meta["provider_wall_time_s"] > 0.0
    expected_cost = round(float(res.gpu_time_s) * _MODAL_GPU_RATE_USD_PER_S, 6)
    assert meta["estimated_cost_usd"] is not None
    assert abs(float(meta["estimated_cost_usd"]) - expected_cost) <= 1e-6

    # Source immutability invariant.
    assert compute_sha256(img_path) == src_sha

    # Secret-leak invariant across all persisted outputs.
    for label, blob in (("regions.json", raw_regions), ("vision_meta.json", raw_meta), ("modal_pip_freeze.txt", raw_freeze)):
        assert not _SECRET_LEAK_RE.search(blob), f"Secret-like token leaked into {label}"

    _write_sanitized_summary(
        "KANNIMY_LIVE_MODAL_SUMMARY_PATH",
        {
            "test_case": "TC-01",
            "provider": res.provider,
            "job_id": res.job_id,
            "artifact_sha256": disk_art.artifact_sha256,
            "page_count": len(disk_art.pages),
            "region_count": len(disk_art.regions),
            "detected_texts": [r.source_text for r in disk_art.regions],
            "clean_png_sha256": compute_sha256(clean_dir / "p001.png"),
            "freeze_size_bytes": freeze_path.stat().st_size,
            "gpu_time_s": meta["gpu_time_s"],
            "gpu_page_time_s": meta["gpu_page_time_s"],
            "provider_wall_time_s": meta["provider_wall_time_s"],
            "estimated_cost_usd": meta["estimated_cost_usd"],
            "expected_cost_usd": expected_cost,
            "precision": dict(disk_art.precision or {}),
            "source_unchanged": True,
            "secret_leak_matches": 0,
        },
    )


@pytest.mark.live_cloud_readonly
def test_tc02_kaggle_cli_readonly_status_contract():
    if os.environ.get("KANNIMY_ALLOW_LIVE_KAGGLE_READONLY") != "1":
        pytest.skip("Set KANNIMY_ALLOW_LIVE_KAGGLE_READONLY=1 to run $0 read-only Kaggle CLI contract check.")

    load_kannimy_env()
    env = build_provider_env("kaggle", os.environ)
    username = env.get("KAGGLE_USERNAME", "").strip()
    raw_key = env.get("KAGGLE_KEY", "").strip()
    assert username and raw_key, "Kaggle credentials missing for read-only CLI check."

    cfg = load_toml_config(find_project_root() / "configs" / "kaggle.toml")
    cache_ref = f"{username}/{cfg['provider']['cache_dataset_slug']}"
    kernel_ref = f"{username}/{cfg['provider']['worker_kernel_slug']}"

    ds_proc = subprocess.run(
        ["kaggle", "datasets", "status", cache_ref],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    ds_status = _parse_dataset_status(ds_proc)

    k_proc = subprocess.run(
        ["kaggle", "kernels", "status", kernel_ref],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    k_status = _parse_kernel_status(k_proc)
    k_not_found = _is_kernel_not_found(k_proc)

    for label, blob in (
        ("ds_stdout", ds_proc.stdout or ""),
        ("ds_stderr", ds_proc.stderr or ""),
        ("k_stdout", k_proc.stdout or ""),
        ("k_stderr", k_proc.stderr or ""),
    ):
        assert raw_key not in blob, f"Raw KAGGLE_KEY leaked in {label}"
        assert not _SECRET_LEAK_RE.search(blob), f"Token-like pattern leaked in {label}"

    _write_sanitized_summary(
        "KANNIMY_LIVE_KAGGLE_RO_SUMMARY_PATH",
        {
            "test_case": "TC-02",
            "dataset_returncode": ds_proc.returncode,
            "parsed_dataset_status": ds_status,
            "kernel_returncode": k_proc.returncode,
            "parsed_kernel_status": k_status,
            "kernel_not_found_404": k_not_found,
            "secret_leak_matches": 0,
        },
    )

    assert ds_status == "ready", f"Unexpected Kaggle cache dataset status: {ds_status} (rc={ds_proc.returncode})"
    assert (k_status in _ALLOWED_KAGGLE_KERNEL_STATUSES) or k_not_found, (
        f"Unexpected Kaggle kernel status: {k_status} (rc={k_proc.returncode}, 404={k_not_found})"
    )


@pytest.mark.gpu
def test_tc03_kaggle_live_gpu_roundtrip_with_tight_timeout(tmp_path: Path):
    if os.environ.get("KANNIMY_ALLOW_LIVE_KAGGLE_GPU") != "1":
        pytest.skip("Set KANNIMY_ALLOW_LIVE_KAGGLE_GPU=1 (with explicit Kaggle GPU quota approval) to run live Kaggle test.")

    load_kannimy_env()
    sdir, ch_id, img_path, src_sha = _build_tiny_eng_series(tmp_path, slug="live-kaggle-smoke")

    # Tight temporary config override prevents hanging in Kaggle's GPU queue without editing configs/kaggle.toml.
    base_cfg_text = (find_project_root() / "configs" / "kaggle.toml").read_text(encoding="utf-8")
    tight_cfg = re.sub(r"queue_timeout_s\s*=\s*\d+", "queue_timeout_s = 240", base_cfg_text)
    tight_cfg = re.sub(r"run_timeout_s\s*=\s*\d+", "run_timeout_s = 600", tight_cfg)
    tight_cfg = re.sub(r"poll_interval_s\s*=\s*\d+", "poll_interval_s = 15", tight_cfg)
    cfg_path = tmp_path / "kaggle_smoke.toml"
    cfg_path.write_text(tight_cfg, encoding="utf-8")

    out_dir = sdir / "output" / ch_id / "live_kaggle_smoke_v1"
    provider = KaggleGpuProvider(config_path=cfg_path)
    req = VisionJobRequest(
        job_id="live-kaggle-smoke-001",
        series_dir=sdir,
        series_slug="live-kaggle-smoke",
        chapter_id=ch_id,
        source_language="ENG",
        reading_direction="rtl",
        image_paths=[img_path],
        source_hashes={img_path.name: src_sha},
        output_dir=out_dir,
        output_namespace="live_kaggle_smoke_v1",
    )

    try:
        res = provider.run_vision_job(req)
    except GpuUncertainStateError as exc:
        last_status = getattr(exc, "last_status", "")
        assert last_status, "GpuUncertainStateError must expose non-empty last_status for reconciliation."
        assert compute_sha256(img_path) == src_sha
        _write_sanitized_summary(
            "KANNIMY_LIVE_KAGGLE_GPU_SUMMARY_PATH",
            {
                "test_case": "TC-03",
                "outcome": "BOUNDED_TIMEOUT_UNCERTAIN",
                "last_status": str(last_status),
                "source_unchanged": True,
                "secret_leak_matches": 0,
            },
        )
        return

    verify_artifact_integrity(res.artifact, clean_dir=res.clean_dir, verify_clean_files=True)
    assert res.artifact.precision.get("lama", "").lower() == "fp32"
    assert compute_sha256(img_path) == src_sha
    raw_regions = res.regions_path.read_text(encoding="utf-8")
    assert not _SECRET_LEAK_RE.search(raw_regions), "Secret-like token leaked into Kaggle regions.json"
    _write_sanitized_summary(
        "KANNIMY_LIVE_KAGGLE_GPU_SUMMARY_PATH",
        {
            "test_case": "TC-03",
            "outcome": "COMPLETED",
            "job_id": res.job_id,
            "artifact_sha256": res.artifact.artifact_sha256,
            "page_count": len(res.artifact.pages),
            "region_count": len(res.artifact.regions),
            "detected_texts": [r.source_text for r in res.artifact.regions],
            "precision": dict(res.artifact.precision or {}),
            "metadata": dict(res.metadata or {}),
            "source_unchanged": True,
            "secret_leak_matches": 0,
        },
    )
