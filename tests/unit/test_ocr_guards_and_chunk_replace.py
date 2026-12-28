"""Page-number guard, chunk --replace, multilingual OCR validators, and ENG OCR recovery tests."""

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
from layout_test_helpers import _make_handoff_fixture, _reg, _resp_payload, _write_dummy_png


def test_c3_page_number_guard_clamped_pad_and_single_digit_vertical():
    # White page with dark panel ending at y=2016 and page number at y=2033..2075 (17px below panel).
    arr = np.full((2160, 1518, 3), 255, dtype=np.uint8)
    arr[150:2016, 100:1418] = 200
    arr[2010:2016, 100:1418] = 10  # thick black panel bottom border
    arr[2033:2075, 1345:1390] = 30  # page number '22'
    assert is_margin_page_number("22", (1338, 2033, 1396, 2075), direction="h", rgb_image=arr) is True

    # Single ASCII digit '8' labeled direction='v' outside envelope in separate clean margin spot passes.
    assert is_margin_page_number("8", (200, 2039, 226, 2071), direction="v", rgb_image=arr) is True

    # Multi-digit labeled direction='v' MUST still be rejected.
    assert is_margin_page_number("12", (1366, 2039, 1392, 2071), direction="v", rgb_image=arr) is False

    # Number inside panel MUST NEVER be suppressed.
    assert is_margin_page_number("42", (500, 1960, 560, 2000), direction="h", rgb_image=arr) is False

    # Real fixture read-only check when KANNIMY_REAL_TEST_SERIES_ROOT is configured.
    real_root = os.environ.get("KANNIMY_REAL_TEST_SERIES_ROOT")
    real_dir = (
        Path(real_root) / "dakaretai-hito-jd-dakedo-arasa-joshi-ni-kawarete-imasu" / "chapters" / "chapter_01"
        if real_root
        else None
    )
    if real_dir is not None and real_dir.is_dir():
        for fn, txt, bb, dr, expected in [
            ("022.png", "22", (1338, 2033, 1396, 2075), "h", True),
            ("026.png", "26", (1338, 2033, 1397, 2075), "h", True),
            ("008.png", "8", (1366, 2039, 1392, 2071), "v", False),  # full-bleed artwork pushes env_y2=2158
            ("019.png", "19", (123, 2033, 179, 2075), "h", False),  # full-bleed artwork pushes env_y2=2158
            ("014.png", "12", (94, 1982, 124, 2009), "h", False),   # touches artwork
        ]:
            with Image.open(real_dir / fn) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            assert is_margin_page_number(txt, bb, direction=dr, rgb_image=rgb) is expected, fn


def test_c4_replace_chunk_after_all_submitted_and_negative_guards(tmp_path: Path):
    series_dir, art, adapter, reqs = _make_handoff_fixture(tmp_path, n_regions=70)
    assert len(reqs) >= 2
    for r in reqs:
        adapter.submit_response(series_dir, "chapter_01", _resp_payload(r), output_ns="ns")

    last_req = reqs[-1]
    target_rid = last_req.regions[0].region_id

    # Without --replace must still fail closed.
    with pytest.raises(ValueError, match="already been submitted"):
        adapter.submit_response(series_dir, "chapter_01", _resp_payload(last_req), request_id=last_req.request_id, output_ns="ns")

    # Wrong request_id rejected.
    with pytest.raises(ValueError, match="Unknown chunk"):
        adapter.submit_response(series_dir, "chapter_01", _resp_payload(last_req), request_id="nope", output_ns="ns", replace=True)

    # Pronoun transition mutation rejected without losing old response.
    bad_pronoun = [{
        "speaker": "A", "listener": "B", "pronoun_pair": "tao/mày",
        "reason": "test", "at_region_id": target_rid, "confidence": 0.9, "evidence": "ev", "symmetric": True,
    }]
    with pytest.raises(ValueError, match="pronoun_state"):
        adapter.submit_response(
            series_dir, "chapter_01", _resp_payload(last_req, pronoun_updates=bad_pronoun),
            request_id=last_req.request_id, output_ns="ns", replace=True,
        )

    # Semantic continuation mutation rejected.
    with pytest.raises(ValueError, match="semantic_continuations"):
        adapter.submit_response(
            series_dir, "chapter_01",
            _resp_payload(last_req, continues_map={last_req.regions[1].region_id: target_rid}),
            request_id=last_req.request_id, output_ns="ns", replace=True,
        )

    # Missing region rejected by unchanged StrictTranslationValidator.
    bad_missing = json.loads(_resp_payload(last_req))
    bad_missing["translations"].pop()
    with pytest.raises(Exception):
        adapter.submit_response(
            series_dir, "chapter_01", json.dumps(bad_missing),
            request_id=last_req.request_id, output_ns="ns", replace=True,
        )

    # Valid replace succeeds, writes revision backup, leaves other chunks untouched.
    adapter.submit_response(
        series_dir, "chapter_01", _resp_payload(last_req, {target_rid: "Bản sửa ngắn"}),
        request_id=last_req.request_id, output_ns="ns", replace=True,
    )
    merged = adapter.load_merged_translations(series_dir, "chapter_01", art, output_ns="ns")
    assert merged[target_rid] == "Bản sửa ngắn"
    assert merged[reqs[0].regions[0].region_id] == f"Dịch {reqs[0].regions[0].region_id}"
    st = json.loads((series_dir / "output" / "chapter_01" / "ns" / "handoff" / "state.json").read_text(encoding="utf-8"))
    target_state = next(c for c in st["chunks"] if c["request_id"] == last_req.request_id)
    prev_rel = target_state["last_revision_backup"]
    new_rel = target_state["response_file"]
    assert prev_rel != new_rel
    rev_file = series_dir / "output" / "chapter_01" / "ns" / "handoff" / prev_rel
    assert rev_file.is_file()
    assert f"Dịch {target_rid}" in rev_file.read_text(encoding="utf-8")
    assert (series_dir / "output" / "chapter_01" / "ns" / "handoff" / new_rel).is_file()


def test_c4_replace_updates_pending_next_chunk_tail(tmp_path: Path):
    series_dir, _, adapter, reqs = _make_handoff_fixture(tmp_path, n_regions=70)
    r1 = reqs[0]
    r2 = reqs[1]
    adapter.submit_response(series_dir, "chapter_01", _resp_payload(r1), output_ns="ns")
    tail_rid = r1.regions[-1].region_id
    adapter.submit_response(
        series_dir, "chapter_01", _resp_payload(r1, {tail_rid: "Câu đuôi mới"}),
        request_id=r1.request_id, output_ns="ns", replace=True,
    )
    st = json.loads((series_dir / "output" / "chapter_01" / "ns" / "handoff" / "state.json").read_text(encoding="utf-8"))
    orig_r2_path = series_dir / "output" / "chapter_01" / "ns" / "handoff" / f"{r2.request_id}_request.json"
    orig_r2 = json.loads(orig_r2_path.read_text(encoding="utf-8"))
    assert not any(item["known_translation"] == "Câu đuôi mới" for item in orig_r2["previous_chunk_tail"])
    r2_entry = next(c for c in st["chunks"] if c["request_id"] == r2.request_id)
    r2_path = series_dir / "output" / "chapter_01" / "ns" / "handoff" / r2_entry["request_file"]
    r2_updated = json.loads(r2_path.read_text(encoding="utf-8"))
    assert any(item["known_translation"] == "Câu đuôi mới" for item in r2_updated["previous_chunk_tail"])
    r2_prompt_path = series_dir / "output" / "chapter_01" / "ns" / "handoff" / r2_entry["prompt_file"]
    assert r2_prompt_path.is_file() and "Câu đuôi mới" in r2_prompt_path.read_text(encoding="utf-8")


def test_c6_multilingual_script_validators_and_recovery_budget():
    assert is_valid_ocr_text_for_language("Hello 123", "ENG") is True
    assert is_valid_ocr_text_for_language("!!! ...", "ENG") is False
    assert is_valid_ocr_text_for_language("こんにちは", "JPN") is True
    assert is_valid_ocr_text_for_language("你好", "CHS") is True
    assert is_valid_ocr_text_for_language("안녕", "KOR") is True
    assert is_valid_ocr_text_for_language("Hello", "KOR") is False

    img = np.full((300, 300, 3), 255, dtype=np.uint8)
    calls = []

    async def fake_ocr(crop, box):
        calls.append(box)
        return ("Recovered text", 0.85)

    # 7 empty regions + 1 tiny speck + 1 outer margin page number -> max 5 retries executed, speck/pnum skipped.
    regs = [
        SimpleNamespace(xyxy=(20, 20 + i * 25, 120, 40 + i * 25), text="", prob=None, needs_review=True)
        for i in range(7)
    ]
    regs.append(SimpleNamespace(xyxy=(10, 250, 20, 258), text="", prob=None))  # tiny 10x8 speck
    regs.append(SimpleNamespace(xyxy=(20, 280, 50, 288), text="12", prob=0.1))  # margin page number
    asyncio.run(recover_empty_ocr_regions(img, regs, source_language="ENG", ocr_crop_fn=fake_ocr, max_retries=5, allow_low_conf_retry=True))
    assert len(calls) == 5
    # Verify non-KOR retry actually expands rel_box by 4px per side (bbox 100x20 -> 108x28).
    assert (calls[0][2] - calls[0][0]) == 108 and (calls[0][3] - calls[0][1]) == 28
    assert regs[0].text == "Recovered text"
    assert regs[5].text == "" and regs[6].text == ""  # beyond budget
    assert regs[8].text == "12"  # page number untouched

    # Existing valid low-conf ENG text MUST NOT be overwritten merely because retry is longer.
    reg_lc = SimpleNamespace(xyxy=(20, 20, 120, 45), text="Hi", prob=0.15, needs_review=False)

    async def fake_longer(crop, box):
        return ("Hello much longer", 0.16)

    asyncio.run(recover_empty_ocr_regions(img, [reg_lc], source_language="ENG", ocr_crop_fn=fake_longer, allow_low_conf_retry=True))
    assert reg_lc.text == "Hi" and reg_lc.needs_review is True


def test_r2_a02_page_number_guard_fail_closed_when_zones_empty():
    # Exact ChatGPT R1 probe: 600x1000 sparse bottom region -> zones=[] MUST return False!
    arr = np.full((1000, 600, 3), 255, dtype=np.uint8)
    arr[915:940, 275:305] = 20  # '12'
    arr[960:970, 50:120] = 20   # sparse mark near bottom margin
    assert is_margin_page_number("12", (275, 915, 305, 940), direction="h", rgb_image=arr) is False
    # Out-of-bounds bbox also fails closed.
    assert is_margin_page_number("12", (-5, 915, 30, 940), direction="h", rgb_image=arr) is False


def test_r2_a03_replace_all_or_nothing_state_write_and_pending_prompt_failures(tmp_path: Path, monkeypatch):
    import kannimy.local_agent.adapters.antigravity_handoff as ah

    series_dir, art, adapter, reqs = _make_handoff_fixture(tmp_path, n_regions=70)
    r1, r2 = reqs[0], reqs[1]
    adapter.submit_response(series_dir, "chapter_01", _resp_payload(r1), output_ns="ns")
    adapter.submit_response(series_dir, "chapter_01", _resp_payload(r2), output_ns="ns")
    target_rid = r2.regions[0].region_id

    # Inject OSError strictly on final state.json write -> committed response MUST stay unchanged!
    real_write_json = ah.atomic_write_json

    def fail_on_state(sdir, dest, payload):
        if Path(dest).name == "state.json":
            raise OSError("injected disk error on state.json")
        return real_write_json(sdir, dest, payload)

    monkeypatch.setattr(ah, "atomic_write_json", fail_on_state)
    with pytest.raises(OSError, match="state.json"):
        adapter.submit_response(
            series_dir, "chapter_01", _resp_payload(r2, {target_rid: "BẢN MỚI LỖI"}),
            request_id=r2.request_id, output_ns="ns", replace=True,
        )
    monkeypatch.setattr(ah, "atomic_write_json", real_write_json)
    merged = adapter.load_merged_translations(series_dir, "chapter_01", art, output_ns="ns")
    assert merged[target_rid] == f"Dịch {target_rid}"

    # Verify two consecutive replacements keep BOTH previous immutable revision files.
    adapter.submit_response(
        series_dir, "chapter_01", _resp_payload(r2, {target_rid: "Bản sửa 1"}),
        request_id=r2.request_id, output_ns="ns", replace=True,
    )
    adapter.submit_response(
        series_dir, "chapter_01", _resp_payload(r2, {target_rid: "Bản sửa 2"}),
        request_id=r2.request_id, output_ns="ns", replace=True,
    )
    st = json.loads((series_dir / "output" / "chapter_01" / "ns" / "handoff" / "state.json").read_text(encoding="utf-8"))
    hist = st["chunks"][1]["revision_history"]
    assert len(hist) == 2
    assert hist[0]["previous_response_file"] != hist[1]["previous_response_file"]
    for h in hist:
        assert (series_dir / "output" / "chapter_01" / "ns" / "handoff" / h["previous_response_file"]).is_file()
        assert (series_dir / "output" / "chapter_01" / "ns" / "handoff" / h["new_response_file"]).is_file()

    # Failure during pending next prompt write preserves prior pending pointer & state.
    s2, art2, ad2, rq2 = _make_handoff_fixture(tmp_path / "p2", n_regions=70)
    ad2.submit_response(s2, "chapter_01", _resp_payload(rq2[0]), output_ns="ns")
    old_state_bytes = (s2 / "output" / "chapter_01" / "ns" / "handoff" / "state.json").read_bytes()
    real_write_text = ah.atomic_write_text

    def fail_prompt(sdir, dest, text):
        if "prompt" in Path(dest).name:
            raise OSError("injected prompt failure")
        return real_write_text(sdir, dest, text)

    monkeypatch.setattr(ah, "atomic_write_text", fail_prompt)
    with pytest.raises(OSError, match="prompt failure"):
        ad2.submit_response(
            s2, "chapter_01", _resp_payload(rq2[0], {rq2[0].regions[-1].region_id: "Đuôi lỗi"}),
            request_id=rq2[0].request_id, output_ns="ns", replace=True,
        )
    monkeypatch.setattr(ah, "atomic_write_text", real_write_text)
    assert (s2 / "output" / "chapter_01" / "ns" / "handoff" / "state.json").read_bytes() == old_state_bytes


def test_r2_a05_low_conf_needs_review_propagates_through_pipeline_worker(tmp_path: Path):
    from kannimy.vision.pipeline_worker import WorkerJobSpec, execute_shared_vision_pipeline
    from kannimy.vision.precision import GpuCapability

    img_p = tmp_path / "001.png"
    sha = _write_dummy_png(img_p, w=200, h=120)

    # Deliberately omit any `needs_review` attribute on FakeReg (mirrors upstream TextBlock).
    class UpstreamLikeTextBlock:
        def __init__(self):
            self.xyxy = (20, 20, 140, 50)
            self.lines = [np.array([[20, 20], [140, 20], [140, 50], [20, 50]], dtype=np.int32)]
            self.text = "Hmm"
            self.prob = 0.12
            self.vertical = False
            self.angle = 0.0
            self.font_size = 14

        def get_font_colors(self):
            return (0, 0, 0), (255, 255, 255)

    async def det_fn(img, cfg, dev):
        return [], np.zeros((120, 200), dtype=np.uint8), np.zeros((120, 200), dtype=np.uint8)

    async def ocr_fn(img, tls, cfg, dev):
        return [UpstreamLikeTextBlock()]

    async def lama_fn(img, m, cfg, dev):
        return img.copy()

    job = WorkerJobSpec(
        job_id="a05-test", series_slug="s", chapter_id="chapter_01", source_language="ENG",
        reading_direction="rtl", provider_name="mock", image_paths=[img_p], source_hashes={img_p.name: sha},
        output_dir=tmp_path / "out", model_dir=tmp_path / "models",
    )
    # Call det_fn returning one dummy textline so ocr_fn executes.
    async def det_with_tl(img, cfg, dev):
        return [SimpleNamespace(pts=np.array([[20, 20], [140, 20], [140, 50], [20, 50]], dtype=np.int32))], None, np.zeros((120, 200), dtype=np.uint8)

    art = asyncio.run(execute_shared_vision_pipeline(
        job,
        torch_module=SimpleNamespace(),
        capability_override=GpuCapability("CPU", False, None, False, 0.0, "cpu"),
        skip_checkpoint_verify=True,
        detect_fn=det_with_tl,
        ocr_fn=ocr_fn,
        lama_fn=lama_fn,
    ))
    assert len(art.regions) == 1
    assert art.regions[0].ocr_empty is False
    assert art.regions[0].needs_review is True


def test_fix1_eng_narrow_tall_single_letter_forced_horizontal_and_non_eng_unchanged():
    img = np.full((120, 120, 3), 255, dtype=np.uint8)
    # Paint dark neighbor ink right below the box (mimics p028-r001 touching 'WON\'T')
    img[47:60, 30:80] = 0
    # Paint narrow tall 'I' inside (40, 30, 53, 46) -> 13x16 (< 14px width!)
    img[32:44, 45:48] = 0

    seen_calls = []

    async def fake_ocr(canvas, box):
        seen_calls.append((canvas.copy(), box))
        return ("I", 0.999)

    # ENG 13x16 MUST retry with horizontal rel_box (rw > rh) so upstream sets dir='h'.
    reg_eng = SimpleNamespace(xyxy=(40, 30, 53, 46), text="", prob=None)
    asyncio.run(recover_empty_ocr_regions(img, [reg_eng], source_language="ENG", ocr_crop_fn=fake_ocr))
    assert len(seen_calls) == 1
    _, (bx1, by1, bx2, by2) = seen_calls[0]
    assert (bx2 - bx1) > (by2 - by1), "ENG narrow tall retry must force horizontal aspect ratio"
    assert reg_eng.text == "I" and reg_eng.prob == 0.999

    # Neighbor ink far below (y=55+) must NOT be copied inside the horizontal canvas.
    canvas0 = seen_calls[0][0]
    assert int((canvas0[-5:, :] < 100).sum()) == 0

    # Non-ENG (KOR/JPN) 13x16 MUST remain skipped (unchanged bw >= 14 guard).
    seen_non = []

    async def fake_non(canvas, box):
        seen_non.append(box)
        return ("あ", 0.95)

    for lang in ("KOR", "JPN"):
        reg_x = SimpleNamespace(xyxy=(40, 30, 53, 46), text="", prob=None)
        asyncio.run(recover_empty_ocr_regions(img, [reg_x], source_language=lang, ocr_crop_fn=fake_non))
        assert reg_x.text == ""
    assert seen_non == []


def test_fix2_eng_edge_border_trim_recovery_and_prob_threshold():
    from kannimy.vision.ocr import _detect_edge_border_trim_x

    # Synthetic white bubble crop (150x50) with words inside + wavy dark border on right edge.
    crop = np.full((50, 150, 3), 255, dtype=np.uint8)
    for x in (12, 34, 56, 78, 100):
        crop[10:44, x : x + 12] = 10  # mock letters
    # Tall wavy border spanning top..bottom touching right edge (x=139..149)
    for y in range(42):
        wx = 143 + int(4 * np.sin(y / 5.0))
        crop[y, wx : min(150, wx + 3)] = 10

    trim = _detect_edge_border_trim_x(crop)
    assert trim is not None
    tx1, tx2 = trim
    assert tx1 == 0 and 112 <= tx2 <= 140

    # Clean crop with NO edge-touching tall border -> None (never trims real text).
    clean_crop = np.full((50, 150, 3), 255, dtype=np.uint8)
    for x in (12, 34, 56, 78, 100):
        clean_crop[10:44, x : x + 12] = 10
    assert _detect_edge_border_trim_x(clean_crop) is None

    # Dark panel crop -> None.
    assert _detect_edge_border_trim_x(np.full((50, 150, 3), 20, dtype=np.uint8)) is None

    # Full recover_empty_ocr_regions flow: normal retry returns invalid/empty, trimmed retry prob=0.45 rejected.
    img = np.full((120, 220, 3), 255, dtype=np.uint8)
    img[20:70, 20:170] = crop
    calls_low = []

    async def ocr_low(canvas, box):
        calls_low.append(canvas.shape[1])
        if len(calls_low) == 1:
            return ("", 0.05)
        return ("WHERE'S", 0.45)  # below 0.5 -> MUST be rejected!

    reg_low = SimpleNamespace(xyxy=(20, 20, 170, 70), text="", prob=None)
    asyncio.run(recover_empty_ocr_regions(img, [reg_low], source_language="ENG", ocr_crop_fn=ocr_low))
    assert len(calls_low) == 2 and reg_low.text == ""

    # Trimmed retry prob=0.95 >= 0.5 -> ACCEPTED!
    calls_ok = []

    async def ocr_ok(canvas, box):
        calls_ok.append(canvas.shape[1])
        if len(calls_ok) == 1:
            return ("", 0.05)
        return ("WHERE'S", 0.95)

    reg_ok = SimpleNamespace(xyxy=(20, 20, 170, 70), text="", prob=None)
    asyncio.run(recover_empty_ocr_regions(img, [reg_ok], source_language="ENG", ocr_crop_fn=ocr_ok))
    assert len(calls_ok) == 2 and reg_ok.text == "WHERE'S" and reg_ok.prob == 0.95

    # Read-only real murcielago 024.png check when KANNIMY_REAL_TEST_SERIES_ROOT is configured.
    real_root = os.environ.get("KANNIMY_REAL_TEST_SERIES_ROOT")
    real_024 = (
        Path(real_root) / "murcielago" / "chapters" / "chapter_09" / "024.png"
        if real_root
        else None
    )
    if real_024 is not None and real_024.is_file():
        with Image.open(real_024) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        tr24 = _detect_edge_border_trim_x(rgb[1160:1211, 10:167])
        assert tr24 == (0, 137), tr24
