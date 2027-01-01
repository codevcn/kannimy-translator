"""Unit tests for Milestone 2 (C5-C8): checkpoints, region IDs, OpenCV routing, precision policy."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from kannimy.vision.flat_background import (
    FlatBgConfig,
    apply_flat_background_fill,
    classify_region_background,
    clean_balloon_residue_explicit,
)
from kannimy.vision.inpainting import inpaint_page_routed
from kannimy.vision.precision import (
    GpuCapability,
    detect_gpu_capability,
    resolve_vision_precision,
)
from kannimy.vision.regions import (
    RawRegionCandidate,
    assign_page_region_ids,
    compute_artifact_sha256,
    sort_region_candidates,
    stamp_artifact_sha256,
)
from kannimy.vision.upstream_bridge import (
    CheckpointIntegrityError,
    build_upstream_vision_config,
    load_models_lock,
    verify_checkpoint_file,
)
from kannimy.contracts import RegionsArtifact


def test_c5_models_lock_and_checkpoint_sha_verify(tmp_path: Path):
    specs = load_models_lock()
    assert specs["detect_default"].filename == "detect-20241225.ckpt"
    assert specs["ocr_48px_model"].filename == "ocr_ar_48px.ckpt"
    assert specs["inpaint_lama_large"].filename == "lama_large_512px.ckpt"

    fake = tmp_path / "dummy.ckpt"
    fake.write_bytes(b"hello kannimy")
    import hashlib

    good_sha = hashlib.sha256(b"hello kannimy").hexdigest()
    assert verify_checkpoint_file(fake, good_sha) == good_sha
    with pytest.raises(CheckpointIntegrityError, match="SHA-256 mismatch"):
        verify_checkpoint_file(fake, "0" * 64)

    # Guard against passing fp16 to upstream LaMa
    with pytest.raises(ValueError, match="Refusing to pass 'fp16' to upstream LaMa"):
        build_upstream_vision_config(inpainting_precision="fp16", inpainter="lama_large")


def test_c6_deterministic_rtl_ltr_and_region_ids():
    cands = [
        RawRegionCandidate(bbox_xyxy=(50, 50, 150, 120), polygons=[[[50, 50], [150, 50], [150, 120], [50, 120]]], source_text="Left top"),
        RawRegionCandidate(bbox_xyxy=(500, 55, 620, 125), polygons=[[[500, 55], [620, 55], [620, 125], [500, 125]]], source_text="Right top"),
        RawRegionCandidate(bbox_xyxy=(480, 400, 600, 480), polygons=[[[480, 400], [600, 400], [600, 480], [480, 480]]], source_text="Right bottom"),
        RawRegionCandidate(bbox_xyxy=(60, 405, 180, 485), polygons=[[[60, 405], [180, 405], [180, 485], [60, 485]]], source_text="Left bottom"),
    ]
    rtl_recs = assign_page_region_ids(0, cands, direction="rtl")
    assert [r.region_id for r in rtl_recs] == ["p001-r001", "p001-r002", "p001-r003", "p001-r004"]
    assert [r.source_text for r in rtl_recs] == ["Right top", "Left top", "Right bottom", "Left bottom"]

    ltr_recs = assign_page_region_ids(0, cands, direction="ltr")
    assert [r.source_text for r in ltr_recs] == ["Left top", "Right top", "Left bottom", "Right bottom"]

    # Stability check
    assert [r.region_id for r in assign_page_region_ids(0, list(reversed(cands)), direction="rtl")] == [r.region_id for r in rtl_recs]
    assert [c.source_text for c in sort_region_candidates(cands, "ttb")] == ["Left top", "Right top", "Right bottom", "Left bottom"]

    # Empty OCR marked needs_review and skipped_empty_ocr
    empty_recs = assign_page_region_ids(0, [RawRegionCandidate(bbox_xyxy=(10, 10, 40, 40), polygons=[], source_text="  ")], direction="rtl")
    assert empty_recs[0].ocr_empty is True
    assert empty_recs[0].needs_review is True
    assert empty_recs[0].inpaint_method == "skipped_empty_ocr"

    # Canonical artifact_sha256 excludes volatile fields
    art = RegionsArtifact(
        series_slug="demo", chapter_id="chapter_1", source_language="ENG",
        reading_direction="rtl", provider="mock", detector="default", ocr="48px", inpainter="lama_large",
        regions=rtl_recs,
    )
    stamped = stamp_artifact_sha256(art)
    assert len(stamped.artifact_sha256 or "") == 64
    assert compute_artifact_sha256(stamped) == stamped.artifact_sha256


def test_c7_flat_background_fixtures_and_mask_only_guarantee():
    # 1. Pure white flat balloon with black text inside mask -> opencv_flat
    white = np.full((200, 200, 3), 255, dtype=np.uint8)
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(white, (60, 60), (140, 120), (0, 0, 0), 2)
    cv2.rectangle(mask, (58, 58), (142, 122), 255, -1)
    dec_white = classify_region_background(white, mask, (58, 58, 142, 122))
    assert dec_white.is_flat is True
    assert dec_white.method == "opencv_flat"
    assert dec_white.fill_color_rgb == (255, 255, 255)

    # Pixel-exact mask-only fill check
    sentinel = white.copy()
    sentinel[10, 10] = (12, 34, 56)
    filled = apply_flat_background_fill(sentinel, mask, (255, 255, 255))
    assert tuple(filled[10, 10]) == (12, 34, 56)
    assert tuple(filled[80, 80]) == (255, 255, 255)

    # 2. Solid non-white color balloon -> opencv_flat
    pink = np.full((200, 200, 3), (240, 200, 210), dtype=np.uint8)
    dec_pink = classify_region_background(pink, mask, (58, 58, 142, 122))
    assert dec_pink.is_flat is True
    assert dec_pink.fill_color_rgb == (240, 200, 210)

    # 3. Gradient background -> routes to lama_large
    grad = np.zeros((200, 200, 3), dtype=np.uint8)
    grad[:, :, 0] = np.tile(np.linspace(0, 255, 200, dtype=np.uint8), (200, 1))
    grad[:, :, 1] = grad[:, :, 0]
    grad[:, :, 2] = grad[:, :, 0]
    dec_grad = classify_region_background(grad, mask, (58, 58, 142, 122))
    assert dec_grad.is_flat is False
    assert dec_grad.method == "lama_large"

    # 4. Textured / checkerboard background -> routes to lama_large
    tex = np.full((200, 200, 3), 250, dtype=np.uint8)
    tex[::4, ::4] = (40, 40, 40)
    dec_tex = classify_region_background(tex, mask, (58, 58, 142, 122))
    assert dec_tex.is_flat is False
    assert dec_tex.method == "lama_large"

    # 5. Text touching balloon rim -> routes to lama_large
    rim = np.full((200, 200, 3), 255, dtype=np.uint8)
    cv2.line(rim, (56, 56), (144, 56), (0, 0, 0), 3)
    dec_rim = classify_region_background(rim, mask, (58, 58, 142, 122))
    assert dec_rim.is_flat is False
    assert dec_rim.method == "lama_large"

    # 6. Overlapping neighbor mask -> routes to lama_large
    neighbor = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(neighbor, (50, 60), (57, 120), 255, -1)
    dec_ov = classify_region_background(white, mask, (58, 58, 142, 122), neighbor_masks=neighbor)
    assert dec_ov.is_flat is False
    assert dec_ov.reason == "overlapping_neighbor_mask"

    # 7. Explicit residue cleanup removes small dark specks inside white balloon mask WITHOUT translation placeholder
    dirty = np.full((120, 120, 3), 255, dtype=np.uint8)
    dirty_mask = np.zeros((120, 120), dtype=np.uint8)
    cv2.rectangle(dirty_mask, (30, 30), (90, 90), 255, -1)
    dirty[55:59, 55:59] = (210, 210, 210)  # small LaMa artifact speck
    dirty[10:14, 10:14] = (20, 20, 20)     # untouched artwork outside mask
    cleaned, count = clean_balloon_residue_explicit(
        dirty,
        dirty_mask,
        [[[30, 30], [90, 30], [90, 90], [30, 90]]],
        config=FlatBgConfig(),
    )
    assert count == 1
    assert tuple(cleaned[56, 56]) == (255, 255, 255)
    assert tuple(cleaned[12, 12]) == (20, 20, 20)


def test_inpaint_confirms_white_background_despite_narrow_ring_gradient():
    image = np.full((170, 200, 3), 255, dtype=np.uint8)
    image[55:60, 55:145] = 0
    image[38, 50:150] = 250  # A faint edge close to the polygon.
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[50:110, 50:150] = 255
    bbox = (40, 40, 160, 120)
    entries = [{
        "bbox_xyxy": bbox,
        "polygons": [[[40, 40], [160, 40], [160, 120], [40, 120]]],
        "source_text": "A line of text",
    }]

    cleaned, decisions = asyncio.run(inpaint_page_routed(image, mask, entries))

    assert decisions[0].method == "opencv_flat"
    assert np.all(cleaned[mask > 0] == 255)
    assert np.array_equal(cleaned[mask == 0], image[mask == 0])

    # A rim and a nearby text mask outside the narrow ring both block confirmation.
    rim = image.copy()
    rim[31, 42:158] = 0
    neighbors = np.zeros_like(mask)
    neighbors[31, 65:135] = 255
    assert classify_region_background(rim, mask, bbox).method == "lama_large"
    assert classify_region_background(image, mask, bbox, neighbor_masks=neighbors).method == "lama_large"


def test_c7_inpaint_page_routed_preserves_empty_ocr_and_outside_mask():
    img = np.full((160, 160, 3), 255, dtype=np.uint8)
    img[10, 10] = (1, 2, 3)  # outside all masks
    img[120, 120] = (9, 9, 9)  # inside empty-OCR region — must NOT be erased
    page_mask = np.zeros((160, 160), dtype=np.uint8)
    cv2.rectangle(page_mask, (20, 20), (60, 60), 255, -1)
    cv2.rectangle(page_mask, (100, 100), (140, 140), 255, -1)

    called = {"lama": False}

    async def fake_lama(im: np.ndarray, m: np.ndarray) -> np.ndarray:
        called["lama"] = True
        return np.zeros_like(im)

    entries = [
        {
            "bbox_xyxy": (20, 20, 60, 60),
            "polygons": [[[20, 20], [60, 20], [60, 60], [20, 60]]],
            "source_text": "Hi!",
            "ocr_empty": False,
        },
        {
            "bbox_xyxy": (100, 100, 140, 140),
            "polygons": [[[100, 100], [140, 100], [140, 140], [100, 140]]],
            "source_text": "",
            "ocr_empty": True,
        },
    ]
    out, decisions = asyncio.run(inpaint_page_routed(img, page_mask, entries, lama_runner=fake_lama))
    assert called["lama"] is False  # flat white region handled by OpenCV, empty OCR skipped
    assert decisions[0].method == "opencv_flat"
    assert decisions[1].method == "skipped_empty_ocr"
    assert tuple(out[10, 10]) == (1, 2, 3)
    assert tuple(out[120, 120]) == (9, 9, 9)


def test_c8_precision_policy_for_l4_and_t4_and_emulation_guard():
    # Modal L4 (SM 8.9, native BF16)
    l4 = GpuCapability("NVIDIA L4", True, (8, 9), True, 24.0, "sm_89")
    res_l4 = resolve_vision_precision(l4, requested_lama="bf16", requested_detector="fp16", requested_ocr="fp16")
    assert res_l4.lama == "bf16"
    assert res_l4.detector == "fp32"  # unverified fp16 stays safe fp32
    assert res_l4.ocr == "fp32"

    # Kaggle T4 (SM 7.5, NO native BF16) — even if caller requests bf16 OR fp16!
    t4 = GpuCapability("Tesla T4", True, (7, 5), False, 15.0, "sm_75")
    for req in ("bf16", "fp16", "fp32"):
        res_t4 = resolve_vision_precision(t4, requested_lama=req)  # type: ignore[arg-type]
        assert res_t4.lama == "fp32", f"T4 LaMa must be fp32 when requesting {req}, got {res_t4.lama}"

    # Fake torch returning emulated BF16=True on SM 7.5 MUST still report native_bf16_supported=False
    fake_torch_t4 = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda idx: SimpleNamespace(major=7, minor=5, name="Tesla T4", total_memory=15 * 1024**3),
            is_bf16_supported=lambda including_emulation=True: bool(including_emulation),
        )
    )
    cap_t4 = detect_gpu_capability(fake_torch_t4)
    assert cap_t4.native_bf16_supported is False

    # CPU fallback
    cap_cpu = detect_gpu_capability(None)
    res_cpu = resolve_vision_precision(cap_cpu)
    assert res_cpu.lama == "fp32" and res_cpu.detector == "fp32" and res_cpu.ocr == "fp32"


def test_extract_candidates_clamps_out_of_bounds_bbox_and_polygons():
    from kannimy.vision.pipeline_worker import _extract_candidates

    reg_oob = SimpleNamespace(
        xyxy=(686, -4, 903, 379),
        lines=[[[689, -4], [902, 193], [903, 296], [690, 297]]],
        angle=0.0,
        text="STOP WITH THE BUTS ALREADY!!",
        prob=0.90,
        vertical=False,
        font_size=32,
        get_font_colors=lambda: ((0, 0, 0), (255, 255, 255)),
    )
    reg_outside = SimpleNamespace(
        xyxy=(910, 10, 950, 40),
        lines=[[[910, 10], [950, 10], [950, 40], [910, 40]]],
        angle=0.0,
        text="NOISE",
        prob=0.5,
        vertical=False,
        font_size=12,
        get_font_colors=lambda: ((0, 0, 0), (255, 255, 255)),
    )
    tl_oob = SimpleNamespace(pts=np.array([[-5, 1270], [30, 1270], [30, 1290], [-5, 1290]], dtype=np.int32))
    tl_outside = SimpleNamespace(pts=np.array([[905, 5], [920, 5], [920, 20], [905, 20]], dtype=np.int32))

    cands = _extract_candidates([reg_oob, reg_outside], raw_textlines=[tl_oob, tl_outside], image_shape=(1280, 900))
    assert len(cands) == 2
    assert cands[0].bbox_xyxy == (686, 0, 900, 379)
    assert cands[0].polygons == [[[689, 0], [900, 193], [900, 296], [690, 297]]]
    assert cands[1].bbox_xyxy == (0, 1270, 30, 1280)
    assert cands[1].polygons == [[[0, 1270], [30, 1270], [30, 1280], [0, 1280]]]

    # Legacy callers omitting image_shape retain raw coordinates unchanged.
    raw_cands = _extract_candidates([reg_oob])
    assert raw_cands[0].bbox_xyxy == (686, -4, 903, 379)
