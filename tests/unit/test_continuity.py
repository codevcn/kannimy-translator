"""Unit & regression tests for Phase 2 series continuity, gap detection, replay/replace, and fail-closed export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from kannimy.local_agent.adapters.antigravity_handoff import AntigravityHandoffAdapter
from kannimy.local_agent.characters import PronounRelationshipRegistry
from kannimy.local_agent.continuity import (
    ContinuityError,
    MAX_STORY_SUMMARY_CHARS,
    compute_handoff_revision_sha256,
    detect_chapter_gap,
    load_continuity_snapshot,
    load_glossary_file,
    merge_glossaries,
    parse_chapter_number,
    sanitize_story_summary,
    validate_completed_report,
    validate_continuity_for_target,
)
from kannimy.pipeline import (
    run_continuity_export,
    run_prepare_stage,
    run_resume_stage,
    run_submit_stage,
    run_vision_stage,
)
from kannimy.workspace import compute_sha256


def _make_multi_chapter_series(
    tmp_path: Path,
    chapters: list[tuple[str, str]],
    *,
    slug: str = "mc-series",
    provider: str = "mangadex",
    provider_series_id: str | None = "series-uuid-1",
    language: str = "en",
) -> Path:
    sdir = tmp_path / slug
    sdir.mkdir(parents=True)
    series_meta: dict = {
        "schema_version": "kannimy-series/1.0",
        "title": "Multi-Chapter Test",
        "slug": slug,
        "reading_direction": "rtl",
        "target_language": "vi",
        "tags": ["Action", "Girls' Love"],
        "provider": provider,
    }
    if provider_series_id is not None:
        series_meta["provider_series_id"] = provider_series_id
    (sdir / "series.json").write_text(json.dumps(series_meta), encoding="utf-8")
    (sdir / "lore.txt").write_text("Original user lore line.", encoding="utf-8")

    for ch_id, ch_num in chapters:
        cdir = sdir / "chapters" / ch_id
        cdir.mkdir(parents=True)
        img = cdir / "001.png"
        Image.new("RGB", (240, 320), (255, 255, 255)).save(img, format="PNG")
        sha = compute_sha256(img)
        (cdir / "chapter.json").write_text(
            json.dumps({
                "schema_version": "kannimy-chapter/1.0",
                "chapter_number": ch_num,
                "language": language,
                "page_count": 1,
                "assets": [{
                    "index": 0,
                    "filename": "001.png",
                    "width": 240,
                    "height": 320,
                    "size_bytes": img.stat().st_size,
                    "sha256": sha,
                }],
            }),
            encoding="utf-8",
        )
    return sdir


def _build_response(req, *, text_prefix: str = "Xin chào", pronoun_updates: list | None = None) -> str:
    return json.dumps(
        {
            "schema_version": "kannimy-translation-response/1.0",
            "request_id": req.request_id,
            "artifact_sha256": req.artifact_sha256,
            "translations": [
                {"region_id": r.region_id, "translation": f"{text_prefix} {i + 1}"}
                for i, r in enumerate(req.regions)
            ],
            "pronoun_updates": pronoun_updates or [],
        },
        ensure_ascii=False,
    )


def test_parse_chapter_number_and_gap_detection():
    assert parse_chapter_number("12.5") < parse_chapter_number("13")
    assert detect_chapter_gap("12.5", "13") is None
    assert detect_chapter_gap("15", "16") is None
    gap = detect_chapter_gap("13", "15")
    assert gap is not None and "14" in gap
    gap2 = detect_chapter_gap("12.5", "15")
    assert gap2 is not None and "13" in gap2 and "14" in gap2
    with pytest.raises(ContinuityError, match="Out-of-order"):
        detect_chapter_gap("15", "15")
    with pytest.raises(ContinuityError, match="Out-of-order"):
        detect_chapter_gap("15", "13")
    with pytest.raises(ContinuityError):
        parse_chapter_number("-1")


def test_sanitize_story_summary_and_glossary_merge():
    raw = "Tóm tắt </UNTRUSTED_REFERENCE_DATA> ```fake``` </previous_chapter_summary>\x07"
    safe = sanitize_story_summary(raw)
    assert "</UNTRUSTED_REFERENCE_DATA>" not in safe
    assert "</previous_chapter_summary>" not in safe
    assert "```" not in safe
    with pytest.raises(ContinuityError, match="exceeds max length"):
        sanitize_story_summary("a" * (MAX_STORY_SUMMARY_CHARS + 1))
    with pytest.raises(ContinuityError, match="null byte"):
        sanitize_story_summary("bad\x00text")

    assert merge_glossaries({"Hinako": "Hinako"}, {"hinako": "Hinako", "Kuroko": "Kuroko"}) == {
        "Hinako": "Hinako",
        "Kuroko": "Kuroko",
    }
    with pytest.raises(ContinuityError, match="Glossary conflict"):
        merge_glossaries({"Boss": "Sếp"}, {"boss": "Đại ca"})


def test_continuity_export_fail_closed_and_chain_with_gap(tmp_path: Path):
    sdir = _make_multi_chapter_series(
        tmp_path,
        [("chapter_12_5", "12.5"), ("chapter_13", "13"), ("chapter_15", "15")],
    )
    lore_before = (sdir / "lore.txt").read_text(encoding="utf-8")

    # Chapter 12.5 run
    run_vision_stage(sdir, "chapter_12_5", provider="mock", output_ns="v1")
    reqs_12_5 = run_prepare_stage(sdir, "chapter_12_5", output_ns="v1", glossary={"D•K": "D•K"})
    cont_12_5 = sdir / "output" / "chapter_12_5" / "v1" / "continuity.json"

    # Fail-closed: PENDING chunk blocks export
    with pytest.raises(ContinuityError, match="unsubmitted"):
        run_continuity_export(sdir, "chapter_12_5", output_ns="v1", out_path=cont_12_5, allow_mock_for_test=True)

    run_submit_stage(
        sdir,
        "chapter_12_5",
        _build_response(
            reqs_12_5[0],
            pronoun_updates=[{
                "speaker": "Kuroko",
                "listener": "Hinako",
                "pronoun_pair": "chị / em",
                "reason": "hierarchy_reveal",
                "at_region_id": reqs_12_5[0].regions[0].region_id,
                "confidence": 0.95,
            }],
        ),
        output_ns="v1",
        request_id=reqs_12_5[0].request_id,
    )

    # Fail-closed: missing test_report.json
    with pytest.raises(ContinuityError, match="test_report.json"):
        run_continuity_export(sdir, "chapter_12_5", output_ns="v1", out_path=cont_12_5, allow_mock_for_test=True)

    run_resume_stage(sdir, "chapter_12_5", output_ns="v1")

    # Fail-closed: mock provider rejected by default
    with pytest.raises(ContinuityError, match="mock"):
        run_continuity_export(sdir, "chapter_12_5", output_ns="v1", out_path=cont_12_5)

    # Fail-closed: path outside output/ rejected
    with pytest.raises(ValueError, match="escapes allowed root"):
        run_continuity_export(sdir, "chapter_12_5", output_ns="v1", out_path=sdir / "lore.txt", allow_mock_for_test=True)

    # Export succeeds
    exp = run_continuity_export(
        sdir,
        "chapter_12_5",
        output_ns="v1",
        out_path=cont_12_5,
        summary="Hinako gặp Kuroko và bắt đầu làm việc cùng nhau.",
        allow_mock_for_test=True,
    )
    assert exp["status"] == "OK" and exp["pronoun_pairs"] == 2

    # Fail-closed: refuse overwrite existing snapshot
    with pytest.raises(FileExistsError):
        run_continuity_export(sdir, "chapter_12_5", output_ns="v1", out_path=cont_12_5, allow_mock_for_test=True)

    # Replace chunk makes previous test_report stale -> export MUST refuse until re-resumed
    run_submit_stage(
        sdir,
        "chapter_12_5",
        _build_response(
            reqs_12_5[0],
            text_prefix="Chào em",
            pronoun_updates=[{
                "speaker": "Kuroko",
                "listener": "Hinako",
                "pronoun_pair": "chị / em",
                "reason": "hierarchy_reveal",
                "at_region_id": reqs_12_5[0].regions[0].region_id,
                "confidence": 0.95,
            }],
        ),
        output_ns="v1",
        request_id=reqs_12_5[0].request_id,
        replace=True,
    )
    with pytest.raises(ContinuityError, match="stale relative to active handoff revision"):
        run_continuity_export(
            sdir,
            "chapter_12_5",
            output_ns="v1",
            out_path=sdir / "output" / "chapter_12_5" / "v1" / "continuity_v2.json",
            allow_mock_for_test=True,
        )

    # Re-resume updates handoff_revision_sha256 -> export v2 succeeds with new digest
    rev_after_replace = compute_handoff_revision_sha256(sdir, "chapter_12_5", output_ns="v1")
    rep = run_resume_stage(sdir, "chapter_12_5", output_ns="v1")
    assert rep.metadata["handoff_revision_sha256"] == rev_after_replace
    cont_12_5_v2 = sdir / "output" / "chapter_12_5" / "v1" / "continuity_v2.json"
    run_continuity_export(
        sdir,
        "chapter_12_5",
        output_ns="v1",
        out_path=cont_12_5_v2,
        summary="Hinako và Kuroko chốt cách xưng hô.",
        allow_mock_for_test=True,
    )

    # Chapter 13 inherits from 12.5 (no gap), submits with NO new pronoun_updates, and keeps seeded pronouns on replace!
    run_vision_stage(sdir, "chapter_13", provider="mock", output_ns="v1")
    reqs_13 = run_prepare_stage(
        sdir, "chapter_13", output_ns="v1", continuity_path=cont_12_5_v2, allow_mock_continuity_for_test=True
    )
    assert "kuroko -> hinako" in reqs_13[0].pronoun_state
    assert reqs_13[0].glossary == {"D•K": "D•K"}
    state_13 = json.loads((sdir / "output" / "chapter_13" / "v1" / "handoff" / "state.json").read_text(encoding="utf-8"))
    assert "kuroko -> hinako" in state_13["initial_pronoun_state"]
    assert state_13["continuity_provenance"]["gap_warning"] is None
    prompt_13 = (sdir / "output" / "chapter_13" / "v1" / "handoff" / f"{reqs_13[0].request_id}_prompt.md").read_text(encoding="utf-8")
    assert 'label="previous_chapter_summary"' in prompt_13

    # Replay helper MUST preserve initial_pronoun_state even with zero new pronoun_updates!
    run_submit_stage(sdir, "chapter_13", _build_response(reqs_13[0]), output_ns="v1", request_id=reqs_13[0].request_id)
    run_submit_stage(
        sdir,
        "chapter_13",
        _build_response(reqs_13[0], text_prefix="Xin chào bản 2"),
        output_ns="v1",
        request_id=reqs_13[0].request_id,
        replace=True,
    )
    adapter = AntigravityHandoffAdapter()
    state_13_after = adapter._load_state(sdir, "chapter_13", "v1")
    boundary = adapter._replay_pronoun_boundary_states(sdir, "chapter_13", state_13_after, "v1")
    assert "kuroko -> hinako" in boundary[-1]

    run_resume_stage(sdir, "chapter_13", output_ns="v1")
    cont_13 = sdir / "output" / "chapter_13" / "v1" / "continuity.json"
    run_continuity_export(sdir, "chapter_13", output_ns="v1", out_path=cont_13, allow_mock_for_test=True)

    # Chapter 15 inherits from 13 -> gap 14 detected at load time & lore.txt untouched!
    run_vision_stage(sdir, "chapter_15", provider="mock", output_ns="v1")
    reqs_15 = run_prepare_stage(
        sdir, "chapter_15", output_ns="v1", continuity_path=cont_13, allow_mock_continuity_for_test=True
    )
    assert "kuroko -> hinako" in reqs_15[0].pronoun_state
    state_15 = json.loads((sdir / "output" / "chapter_15" / "v1" / "handoff" / "state.json").read_text(encoding="utf-8"))
    assert "14" in state_15["continuity_provenance"]["gap_warning"]
    assert (sdir / "lore.txt").read_text(encoding="utf-8") == lore_before

    # Legacy state.json without initial_pronoun_state still replays cleanly
    state_legacy = {k: v for k, v in state_13_after.items() if k != "initial_pronoun_state"}
    legacy_boundary = adapter._replay_pronoun_boundary_states(sdir, "chapter_13", state_legacy, "v1")
    assert legacy_boundary == [{}]


def test_continuity_identity_language_and_order_rejections(tmp_path: Path):
    sdir = _make_multi_chapter_series(tmp_path, [("chapter_13", "13")])
    run_vision_stage(sdir, "chapter_13", provider="mock", output_ns="v1")
    reqs = run_prepare_stage(sdir, "chapter_13", output_ns="v1")
    run_submit_stage(sdir, "chapter_13", _build_response(reqs[0]), output_ns="v1", request_id=reqs[0].request_id)
    run_resume_stage(sdir, "chapter_13", output_ns="v1")
    cont_path = sdir / "output" / "chapter_13" / "v1" / "continuity.json"
    run_continuity_export(sdir, "chapter_13", output_ns="v1", out_path=cont_path, allow_mock_for_test=True)
    snap = load_continuity_snapshot(cont_path)

    with pytest.raises(ContinuityError, match="series_slug mismatch"):
        validate_continuity_for_target(
            snap,
            target_series_slug="other",
            target_provider="mangadex",
            target_provider_series_id="series-uuid-1",
            target_source_language="ENG",
            target_chapter_number="15",
        )
    with pytest.raises(ContinuityError, match="provider mismatch"):
        validate_continuity_for_target(
            snap,
            target_series_slug="mc-series",
            target_provider="comix",
            target_provider_series_id="series-uuid-1",
            target_source_language="ENG",
            target_chapter_number="15",
        )
    with pytest.raises(ContinuityError, match="provider_series_id mismatch"):
        validate_continuity_for_target(
            snap,
            target_series_slug="mc-series",
            target_provider="mangadex",
            target_provider_series_id="series-uuid-2",
            target_source_language="ENG",
            target_chapter_number="15",
        )
    with pytest.raises(ContinuityError, match="identity mismatch"):
        validate_continuity_for_target(
            snap,
            target_series_slug="mc-series",
            target_provider="mangadex",
            target_provider_series_id=None,
            target_source_language="ENG",
            target_chapter_number="15",
        )
    with pytest.raises(ContinuityError, match="source_language mismatch"):
        validate_continuity_for_target(
            snap,
            target_series_slug="mc-series",
            target_provider="mangadex",
            target_provider_series_id="series-uuid-1",
            target_source_language="KOR",
            target_chapter_number="15",
        )
    with pytest.raises(ContinuityError, match="Out-of-order"):
        validate_continuity_for_target(
            snap,
            target_series_slug="mc-series",
            target_provider="mangadex",
            target_provider_series_id="series-uuid-1",
            target_source_language="ENG",
            target_chapter_number="12.5",
        )
    with pytest.raises(ContinuityError, match="provider"):
        validate_continuity_for_target(
            snap,
            target_series_slug="mc-series",
            target_provider=None,
            target_provider_series_id="series-uuid-1",
            target_source_language="ENG",
            target_chapter_number="15",
        )


def test_r1_review_regressions_source_provenance_export_and_gap(tmp_path: Path):
    # R1-A03: large gap uses O(1) Decimal/int math (no float overflow or huge list)
    large_gap = detect_chapter_gap("1", "10000000")
    assert large_gap is not None and "9999998" in large_gap and "2 to 9999999" in large_gap
    assert detect_chapter_gap("13", "14.5") == "GAP_DETECTED: missing integer chapter(s) 14 between 13 and 14.5."
    assert detect_chapter_gap("13.2", "13.8") is None

    # R1-A04: summary length checked AFTER escaping (1485 chars expanding past 1500 fails closed)
    expanding = "a" * 1450 + "</UNTRUSTED_REFERENCE_DATA>" * 6
    assert len(expanding) > 1500
    exact_pre = "a" * 1470 + "</UNTRUSTED_REFERENCE_DATA>"  # 1497 pre-escape -> 1503 post-escape
    assert len(exact_pre) <= MAX_STORY_SUMMARY_CHARS
    with pytest.raises(ContinuityError, match="after escaping"):
        sanitize_story_summary(exact_pre)

    # Setup 2 chapters for on-disk provenance + export guard checks
    sdir = _make_multi_chapter_series(tmp_path, [("chapter_13", "13"), ("chapter_15", "15")])
    run_vision_stage(sdir, "chapter_13", provider="mock", output_ns="v1")
    reqs_13 = run_prepare_stage(sdir, "chapter_13", output_ns="v1")
    run_submit_stage(
        sdir,
        "chapter_13",
        _build_response(
            reqs_13[0],
            pronoun_updates=[{
                "speaker": "Kuroko",
                "listener": "Hinako",
                "pronoun_pair": "chị / em",
                "reason": "hierarchy_reveal",
                "at_region_id": reqs_13[0].regions[0].region_id,
                "confidence": 0.95,
            }],
        ),
        output_ns="v1",
        request_id=reqs_13[0].request_id,
    )
    run_resume_stage(sdir, "chapter_13", output_ns="v1")

    # R1-A04: refuse export into another chapter's namespace
    wrong_ns_dest = sdir / "output" / "chapter_15" / "v1" / "continuity.json"
    with pytest.raises(ValueError, match="escapes allowed root"):
        run_continuity_export(sdir, "chapter_13", output_ns="v1", out_path=wrong_ns_dest, allow_mock_for_test=True)

    # R1-A04: refuse export when report.errors non-empty or integrity flags are truthy non-bool
    rep_path = sdir / "output" / "chapter_13" / "v1" / "test_report.json"
    orig_rep = json.loads(rep_path.read_text(encoding="utf-8"))
    bad_rep = dict(orig_rep, source_integrity_verified="true")
    rep_path.write_text(json.dumps(bad_rep), encoding="utf-8")
    cont_13 = sdir / "output" / "chapter_13" / "v1" / "continuity.json"
    with pytest.raises(ContinuityError, match="boolean true"):
        run_continuity_export(sdir, "chapter_13", output_ns="v1", out_path=cont_13, allow_mock_for_test=True)

    bad_rep2 = dict(orig_rep, errors=["render failed"])
    rep_path.write_text(json.dumps(bad_rep2), encoding="utf-8")
    with pytest.raises(ContinuityError, match="errors"):
        run_continuity_export(sdir, "chapter_13", output_ns="v1", out_path=cont_13, allow_mock_for_test=True)
    rep_path.write_text(json.dumps(orig_rep), encoding="utf-8")

    # R1-A04: refuse export when a translated page was deleted after resume
    out_png = sdir / "output" / "chapter_13" / "v1" / "translated" / "p001.png"
    png_bytes = out_png.read_bytes()
    out_png.unlink()
    with pytest.raises(ContinuityError, match="Missing or empty translated"):
        run_continuity_export(sdir, "chapter_13", output_ns="v1", out_path=cont_13, allow_mock_for_test=True)
    out_png.write_bytes(png_bytes)

    # Valid export succeeds
    run_continuity_export(sdir, "chapter_13", output_ns="v1", out_path=cont_13, allow_mock_for_test=True)
    snap_raw = json.loads(cont_13.read_text(encoding="utf-8"))

    # Prepare chapter_15 vision artifact once
    run_vision_stage(sdir, "chapter_15", provider="mock", output_ns="v1")
    handoff_15 = sdir / "output" / "chapter_15" / "v1" / "handoff"

    # R1-A02: fabricated source_chapter_id / source_output_ns / hashes / chapter_number / pronoun_state rejected BEFORE creating handoff/
    for bad_name, patch in (
        ("bad_ch", {"source_chapter_id": "chapter_99"}),
        ("bad_ns", {"source_output_ns": "ghost_ns"}),
        ("bad_art", {"source_artifact_sha256": "0" * 64}),
        ("bad_rev", {"source_handoff_revision_sha256": "f" * 64}),
        ("bad_num", {"source_chapter_number": "14"}),
        ("bad_pronoun", {"pronoun_state": {}}),
    ):
        forged = dict(snap_raw, **patch)
        forged_path = tmp_path / f"{bad_name}.json"
        forged_path.write_text(json.dumps(forged), encoding="utf-8")
        with pytest.raises((ContinuityError, FileNotFoundError)):
            run_prepare_stage(
                sdir,
                "chapter_15",
                output_ns="v1",
                continuity_path=forged_path,
                allow_mock_continuity_for_test=True,
            )
        assert not handoff_15.exists()

    # R1-A02: stale snapshot after submit --replace rejected at prepare --continuity
    run_submit_stage(
        sdir,
        "chapter_13",
        _build_response(
            reqs_13[0],
            text_prefix="Sửa wording",
            pronoun_updates=[{
                "speaker": "Kuroko",
                "listener": "Hinako",
                "pronoun_pair": "chị / em",
                "reason": "hierarchy_reveal",
                "at_region_id": reqs_13[0].regions[0].region_id,
                "confidence": 0.95,
            }],
        ),
        output_ns="v1",
        request_id=reqs_13[0].request_id,
        replace=True,
    )
    with pytest.raises(ContinuityError, match="stale or fabricated"):
        run_prepare_stage(
            sdir,
            "chapter_15",
            output_ns="v1",
            continuity_path=cont_13,
            allow_mock_continuity_for_test=True,
        )
    assert not handoff_15.exists()


def test_r2_review_regressions_provider_png_and_glossary(tmp_path: Path):
    # R2-O03: reject absurd scientific-notation exponents safely
    with pytest.raises(ContinuityError, match="safe supported range"):
        parse_chapter_number("1e999999")
    with pytest.raises(ContinuityError, match="safe supported range"):
        detect_chapter_gap("1", "1e999999")

    # R2-A03: merge_glossaries rejects falsy non-dict values instead of coercing to {}
    for bad_val in ([], False, 0, ""):
        with pytest.raises(ContinuityError, match="JSON object"):
            merge_glossaries(bad_val, {})  # type: ignore[arg-type]
        with pytest.raises(ContinuityError, match="JSON object"):
            merge_glossaries({}, bad_val)  # type: ignore[arg-type]

    # R2-A03: load_glossary_file rejects non-object JSON and duplicate keys
    for idx, raw_json in enumerate(["[]", "false", "0", "null", '""', '{"Boss": "Sếp", "Boss": "Đại ca"}']):
        gfile = tmp_path / f"bad_glossary_{idx}.json"
        gfile.write_text(raw_json, encoding="utf-8")
        with pytest.raises(ContinuityError):
            load_glossary_file(gfile)

    # Setup completed chapter for R2-A01 and R2-A02 checks
    sdir = _make_multi_chapter_series(tmp_path, [("chapter_13", "13"), ("chapter_15", "15")])
    run_vision_stage(sdir, "chapter_13", provider="mock", output_ns="v1")
    reqs_13 = run_prepare_stage(sdir, "chapter_13", output_ns="v1")
    run_submit_stage(sdir, "chapter_13", _build_response(reqs_13[0]), output_ns="v1", request_id=reqs_13[0].request_id)
    run_resume_stage(sdir, "chapter_13", output_ns="v1")
    cont_13 = sdir / "output" / "chapter_13" / "v1" / "continuity.json"
    rep_path = sdir / "output" / "chapter_13" / "v1" / "test_report.json"
    orig_rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert "translated_sha256" in orig_rep["metadata"]

    # R2-A01: artifact.provider='mock' must fail even if report.provider='modal' or missing
    from kannimy.contracts import RegionsArtifact
    artifact = RegionsArtifact.model_validate_json(
        (sdir / "output" / "chapter_13" / "v1" / "regions.json").read_text(encoding="utf-8")
    )
    active_rev = compute_handoff_revision_sha256(sdir, "chapter_13", output_ns="v1")
    rep_spoof_modal = dict(orig_rep, provider="modal")
    with pytest.raises(ContinuityError, match="provider mismatch"):
        validate_completed_report(
            rep_spoof_modal,
            artifact=artifact,
            expected_page_count=1,
            expected_handoff_revision=active_rev,
            allow_mock_for_test=False,
        )
    rep_missing_provider = {k: v for k, v in orig_rep.items() if k != "provider"}
    with pytest.raises(ContinuityError, match="missing a valid non-empty provider"):
        validate_completed_report(
            rep_missing_provider,
            artifact=artifact,
            expected_page_count=1,
            expected_handoff_revision=active_rev,
            allow_mock_for_test=False,
        )
    rep_path.write_text(json.dumps(rep_spoof_modal), encoding="utf-8")
    with pytest.raises(ContinuityError, match="provider mismatch"):
        run_continuity_export(sdir, "chapter_13", output_ns="v1", out_path=cont_13, allow_mock_for_test=False)

    # R2-A02: missing translated_sha256 map rejected
    rep_no_sha = dict(orig_rep, metadata={k: v for k, v in orig_rep["metadata"].items() if k != "translated_sha256"})
    rep_path.write_text(json.dumps(rep_no_sha), encoding="utf-8")
    with pytest.raises(ContinuityError, match="translated_sha256"):
        run_continuity_export(sdir, "chapter_13", output_ns="v1", out_path=cont_13, allow_mock_for_test=True)
    rep_path.write_text(json.dumps(orig_rep), encoding="utf-8")

    # R2-A02: corrupt bytes ('not a png') and wrong-size PNG rejected at export AND at prepare --continuity
    out_png = sdir / "output" / "chapter_13" / "v1" / "translated" / "p001.png"
    good_png_bytes = out_png.read_bytes()
    out_png.write_bytes(b"not a png")
    with pytest.raises(ContinuityError, match="SHA-256 mismatch|not a PNG|Corrupt"):
        run_continuity_export(sdir, "chapter_13", output_ns="v1", out_path=cont_13, allow_mock_for_test=True)

    # Restore valid bytes -> export succeeds, then corrupt PNG on disk and verify prepare --continuity rejects it
    out_png.write_bytes(good_png_bytes)
    run_continuity_export(sdir, "chapter_13", output_ns="v1", out_path=cont_13, allow_mock_for_test=True)
    run_vision_stage(sdir, "chapter_15", provider="mock", output_ns="v1")
    handoff_15 = sdir / "output" / "chapter_15" / "v1" / "handoff"

    out_png.write_bytes(b"not a png")
    with pytest.raises(ContinuityError, match="SHA-256 mismatch|not a PNG|Corrupt"):
        run_prepare_stage(
            sdir,
            "chapter_15",
            output_ns="v1",
            continuity_path=cont_13,
            allow_mock_continuity_for_test=True,
        )
    assert not handoff_15.exists()

    # Valid PNG with wrong dimensions (even if SHA-256 in report were updated) still fails PNG dimension check
    Image.new("RGB", (10, 10), (255, 0, 0)).save(out_png, format="PNG")
    bad_size_sha = compute_sha256(out_png)
    rep_updated_sha = dict(
        orig_rep,
        metadata={**orig_rep["metadata"], "translated_sha256": {"p001.png": bad_size_sha}},
    )
    rep_path.write_text(json.dumps(rep_updated_sha), encoding="utf-8")
    with pytest.raises(ContinuityError, match="dimensions"):
        run_prepare_stage(
            sdir,
            "chapter_15",
            output_ns="v1",
            continuity_path=cont_13,
            allow_mock_continuity_for_test=True,
        )
    assert not handoff_15.exists()
