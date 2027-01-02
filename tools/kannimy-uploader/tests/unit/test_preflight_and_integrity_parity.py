"""Pre-Upload Gate tests and golden digest parity against kannimy HEAD (C3, C7)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from kannimy_uploader.errors import IntegrityError, NeedsReviewError, PathSecurityError
from kannimy_uploader.integrity import (
    build_restoration_mask,
    compute_artifact_sha256,
    compute_handoff_revision_sha256,
    compute_legacy_artifact_sha256,
    compute_sha256,
)
from kannimy_uploader.preflight import validate_chapter_for_upload

from conftest import add_complete_chapter, build_series_root, write_json

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_golden_digest_parity_with_kannimy_engine(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    info = add_complete_chapter(sdir, chapter_id="chapter_01", chapter_number="1", with_preserve_override=True)

    up_art_sha = compute_artifact_sha256(info["artifact"])
    up_leg_sha = compute_legacy_artifact_sha256(info["artifact"])
    up_rev_sha = compute_handoff_revision_sha256(sdir, "chapter_01", "modal_v1")
    reg = info["artifact"]["regions"][0]
    up_mask = build_restoration_mask(reg, 160, 120, expand_px=2)
    up_mask_sha = hashlib.sha256(np.packbits(up_mask.astype(np.uint8)).tobytes()).hexdigest()

    code = f"""
import hashlib, json, numpy as np
from pathlib import Path
from kannimy.contracts import RegionsArtifact, RegionRecord
from kannimy.vision.regions import compute_artifact_sha256, compute_legacy_artifact_sha256
from kannimy.local_agent.continuity import compute_handoff_revision_sha256
from kannimy.rendering.overrides import build_restoration_mask

sdir = Path({str(sdir)!r})
art = RegionsArtifact.model_validate_json((sdir / "output/chapter_01/modal_v1/regions.json").read_text(encoding="utf-8"))
m = build_restoration_mask(art.regions[0], 160, 120, expand_px=2)
print(json.dumps({{
    "art_sha": compute_artifact_sha256(art),
    "leg_sha": compute_legacy_artifact_sha256(art),
    "rev_sha": compute_handoff_revision_sha256(sdir, "chapter_01", output_ns="modal_v1"),
    "mask_sha": hashlib.sha256(np.packbits(m.astype(np.uint8)).tobytes()).hexdigest(),
}}))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    eng = json.loads(res.stdout)
    assert up_art_sha == eng["art_sha"]
    assert up_leg_sha == eng["leg_sha"]
    assert up_rev_sha == eng["rev_sha"]
    assert up_mask_sha == eng["mask_sha"]


def test_preflight_passes_valid_with_mask_and_preserve_overrides(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    add_complete_chapter(sdir, with_mask=True, with_preserve_override=True)
    vc = validate_chapter_for_upload(sdir, "chapter_01", "modal_v1")
    assert vc.page_count == 2
    assert vc.has_cover is True
    assert vc.preserved_region_count == 1
    assert any("PRESERVED_REGIONS" in w for w in vc.warnings)


@pytest.mark.parametrize("tamper", [
    "mock_provider",
    "partial_pages",
    "stale_report_rev",
    "wrong_png_dims_rehashed",
    "fake_png_bytes",
    "extra_translated_file",
    "tampered_source_chapter",
    "orphan_render_overrides",
    "bad_cover_sha",
    "cover_traversal",
    "missing_mask_file",
])
def test_preflight_rejects_integrity_violations(tmp_path: Path, tamper: str) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    info = add_complete_chapter(
        sdir,
        with_mask=(tamper == "missing_mask_file"),
        with_preserve_override=False,
    )
    ns_dir = info["ns_dir"]
    report_path = ns_dir / "test_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    if tamper == "mock_provider":
        art = dict(info["artifact"], provider="mock")
        art["artifact_sha256"] = compute_artifact_sha256(art)
        write_json(ns_dir / "regions.json", art)
        snap = json.loads((ns_dir / "input_snapshot.json").read_text(encoding="utf-8"))
        snap["provider"] = "mock"
        snap["artifact_sha256"] = art["artifact_sha256"]
        write_json(ns_dir / "input_snapshot.json", snap)
        state = json.loads((ns_dir / "handoff/state.json").read_text(encoding="utf-8"))
        state["artifact_sha256"] = art["artifact_sha256"]
        write_json(ns_dir / "handoff/state.json", state)
        rev = compute_handoff_revision_sha256(sdir, "chapter_01", "modal_v1", state=state)
        report["provider"] = "mock"
        report["metadata"]["handoff_revision_sha256"] = rev
        write_json(report_path, report)
    elif tamper == "partial_pages":
        report["page_count"] = 1
        write_json(report_path, report)
    elif tamper == "stale_report_rev":
        write_json(ns_dir / "handoff/responses/chunk_01.json", {"request_id": "chapter_01-chunk_01", "translations": [{"region_id": "p001-r001", "translation": "new"}]})
    elif tamper == "wrong_png_dims_rehashed":
        bad_png = ns_dir / "translated/p001.png"
        Image.new("RGB", (60, 80), (10, 20, 30)).save(bad_png, format="PNG")
        report["metadata"]["translated_sha256"]["p001.png"] = compute_sha256(bad_png)
        write_json(report_path, report)
    elif tamper == "fake_png_bytes":
        bad_png = ns_dir / "translated/p001.png"
        bad_png.write_bytes(b"not a png at all")
        report["metadata"]["translated_sha256"]["p001.png"] = compute_sha256(bad_png)
        write_json(report_path, report)
    elif tamper == "extra_translated_file":
        Image.new("RGB", (120, 160), (0, 0, 0)).save(ns_dir / "translated/extra.png", format="PNG")
    elif tamper == "tampered_source_chapter":
        (info["chapter_dir"] / "extra.txt").write_text("tamper", encoding="utf-8")
    elif tamper == "orphan_render_overrides":
        write_json(ns_dir / "render_overrides.json", {"schema_version": "kannimy-render-overrides/1.0"})
    elif tamper == "bad_cover_sha":
        smeta = json.loads((sdir / "series.json").read_text(encoding="utf-8"))
        smeta["cover_sha256"] = "0" * 64
        write_json(sdir / "series.json", smeta)
    elif tamper == "cover_traversal":
        smeta = json.loads((sdir / "series.json").read_text(encoding="utf-8"))
        smeta["cover_filename"] = "../outside.png"
        write_json(sdir / "series.json", smeta)
    elif tamper == "missing_mask_file":
        (ns_dir / "masks/p001_mask.png").unlink()

    expected_exc = PathSecurityError if tamper == "cover_traversal" else IntegrityError
    with pytest.raises(expected_exc):
        validate_chapter_for_upload(sdir, "chapter_01", "modal_v1", allow_needs_review=True)


def test_needs_review_policy_and_checkpoint_namespace_scoping(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    build_series_root(sdir)
    info = add_complete_chapter(sdir, empty_ocr=True)

    with pytest.raises(NeedsReviewError):
        validate_chapter_for_upload(sdir, "chapter_01", "modal_v1")

    vc = validate_chapter_for_upload(sdir, "chapter_01", "modal_v1", allow_needs_review=True)
    assert vc.needs_review_count == 1
    assert any("NEEDS_REVIEW_ALLOWED" in w for w in vc.warnings)

    # Matching batch checkpoint with NEEDS_REVIEW triggers rejection; stale namespace does not.
    sdir2 = tmp_path / "series2"
    build_series_root(sdir2)
    info2 = add_complete_chapter(sdir2)
    write_json(
        sdir2 / "output/chapter_01/batchctl_b1/checkpoint.json",
        {"chapters": [{"chapter_id": "chapter_01", "output_ns": "other_ns", "status": "NEEDS_REVIEW"}]},
    )
    assert validate_chapter_for_upload(sdir2, "chapter_01", "modal_v1").needs_review_count == 0

    write_json(
        sdir2 / "output/chapter_01/batchctl_b2/checkpoint.json",
        {
            "chapters": [{
                "chapter_id": "chapter_01",
                "output_ns": "modal_v1",
                "artifact_sha256": info2["artifact"]["artifact_sha256"],
                "status": "NEEDS_REVIEW",
            }]
        },
    )
    with pytest.raises(NeedsReviewError):
        validate_chapter_for_upload(sdir2, "chapter_01", "modal_v1")


def _setup_reused_chapter(sdir: Path, *, src_ns: str = "modal_v1", dst_ns: str = "modal_v2") -> dict:
    build_series_root(sdir)
    info = add_complete_chapter(sdir, output_ns=dst_ns, with_mask=True, with_preserve_override=False)
    ns_dir = info["ns_dir"]
    art = info["artifact"]

    snap = json.loads((ns_dir / "input_snapshot.json").read_text(encoding="utf-8"))
    snap["logical_job_key"] = f"demo-series/chapter_01/{src_ns}"
    if "output_namespace" in snap:
        snap["output_namespace"] = src_ns
    write_json(ns_dir / "input_snapshot.json", snap)

    vm = {
        "schema_version": "kannimy-vision-meta/1.0",
        "job_id": art["job_id"],
        "artifact_sha256": art["artifact_sha256"],
        "provider": art["provider"],
    }
    write_json(ns_dir / "vision_meta.json", vm)

    copied = {
        "regions.json": compute_sha256(ns_dir / "regions.json"),
        "input_snapshot.json": compute_sha256(ns_dir / "input_snapshot.json"),
        "vision_meta.json": compute_sha256(ns_dir / "vision_meta.json"),
    }
    for pg in art["pages"]:
        copied[f"clean/{pg['clean_filename']}"] = compute_sha256(ns_dir / "clean" / pg["clean_filename"])
        if pg.get("mask_filename"):
            copied[f"masks/{pg['mask_filename']}"] = compute_sha256(ns_dir / "masks" / pg["mask_filename"])

    vr = {
        "schema_version": "kannimy-vision-reuse/1.0",
        "series_slug": "demo-series",
        "chapter_id": "chapter_01",
        "source_output_ns": src_ns,
        "target_output_ns": dst_ns,
        "source_job_id": art["job_id"],
        "logical_job_key": snap["logical_job_key"],
        "source_provider": art["provider"],
        "artifact_sha256": art["artifact_sha256"],
        "incremental_gpu_cost_usd": 0.0,
        "copied_files_sha256": copied,
        "reused_at": "2027-01-02T00:00:00+00:00",
    }
    write_json(ns_dir / "vision_reuse.json", vr)

    report = json.loads((ns_dir / "test_report.json").read_text(encoding="utf-8"))
    report["metadata"]["reused_vision"] = vr
    write_json(ns_dir / "test_report.json", report)
    return {"ns_dir": ns_dir, "vr": vr, "report": report}


def test_preflight_passes_valid_reused_vision_namespace(tmp_path: Path) -> None:
    sdir = tmp_path / "series"
    _setup_reused_chapter(sdir)
    vc = validate_chapter_for_upload(sdir, "chapter_01", "modal_v2")
    assert vc.output_ns == "modal_v2"
    assert vc.page_count == 2


@pytest.mark.parametrize("tamper", [
    "missing_vision_reuse",
    "same_source_and_target_ns",
    "source_ns_traversal",
    "copied_sha_mismatch",
    "unexpected_copied_key",
    "missing_required_copied_key",
    "report_missing_reused_vision",
    "report_unexpected_reused_vision",
    "corrupt_reuse_with_matching_key",
])
def test_preflight_rejects_invalid_vision_reuse(tmp_path: Path, tamper: str) -> None:
    sdir = tmp_path / "series"
    setup = _setup_reused_chapter(sdir)
    ns_dir = setup["ns_dir"]
    vr = dict(setup["vr"])
    report = dict(setup["report"])

    if tamper == "missing_vision_reuse":
        (ns_dir / "vision_reuse.json").unlink()
    elif tamper == "same_source_and_target_ns":
        vr["source_output_ns"] = "modal_v2"
        vr["logical_job_key"] = "demo-series/chapter_01/modal_v2"
        write_json(ns_dir / "vision_reuse.json", vr)
    elif tamper == "source_ns_traversal":
        vr["source_output_ns"] = "../evil"
        write_json(ns_dir / "vision_reuse.json", vr)
    elif tamper == "copied_sha_mismatch":
        vr["copied_files_sha256"] = dict(vr["copied_files_sha256"], **{"vision_meta.json": "0" * 64})
        write_json(ns_dir / "vision_reuse.json", vr)
    elif tamper == "unexpected_copied_key":
        vr["copied_files_sha256"] = dict(
            vr["copied_files_sha256"],
            **{"handoff/state.json": compute_sha256(ns_dir / "handoff/state.json")},
        )
        write_json(ns_dir / "vision_reuse.json", vr)
    elif tamper == "missing_required_copied_key":
        copied = dict(vr["copied_files_sha256"])
        copied.pop("vision_meta.json")
        vr["copied_files_sha256"] = copied
        write_json(ns_dir / "vision_reuse.json", vr)
    elif tamper == "report_missing_reused_vision":
        report["metadata"] = dict(report["metadata"], reused_vision=None)
        write_json(ns_dir / "test_report.json", report)
    elif tamper == "report_unexpected_reused_vision":
        (ns_dir / "vision_reuse.json").unlink()
        snap = json.loads((ns_dir / "input_snapshot.json").read_text(encoding="utf-8"))
        snap["logical_job_key"] = "demo-series/chapter_01/modal_v2"
        write_json(ns_dir / "input_snapshot.json", snap)
    elif tamper == "corrupt_reuse_with_matching_key":
        snap = json.loads((ns_dir / "input_snapshot.json").read_text(encoding="utf-8"))
        snap["logical_job_key"] = "demo-series/chapter_01/modal_v2"
        write_json(ns_dir / "input_snapshot.json", snap)
        write_json(ns_dir / "vision_reuse.json", {"schema_version": "bad"})

    expected_exc = PathSecurityError if tamper == "source_ns_traversal" else IntegrityError
    with pytest.raises(expected_exc):
        validate_chapter_for_upload(sdir, "chapter_01", "modal_v2")
