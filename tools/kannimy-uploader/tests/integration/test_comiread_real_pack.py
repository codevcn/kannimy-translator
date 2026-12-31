"""Offline integration test calling real `comiread-cli >= 0.4.2 pack` on temp fixtures (C8)."""

from __future__ import annotations

from pathlib import Path
import pytest

from kannimy_uploader.preflight import resolve_selected_chapters, validate_chapter_for_upload
from kannimy_uploader.contracts import ChapterSelection
from kannimy_uploader.providers.comi_read.provider import ComiReadProvider

from conftest import add_complete_chapter, build_series_root


@pytest.mark.integration
def test_real_comiread_cli_pack_decimal_and_variant_isolation(tmp_path: Path) -> None:
    provider = ComiReadProvider()
    avail = provider.availability()
    if not avail.available or not avail.compatible:
        pytest.skip(f"comiread-cli >= 0.4.2 unavailable: {avail.reason}")

    sdir = tmp_path / "series"
    build_series_root(sdir, title="Demo Decimal Series", with_cover=True)
    add_complete_chapter(sdir, chapter_id="chapter_12", chapter_number="12", output_ns="modal_v1", pages=2)
    add_complete_chapter(sdir, chapter_id="chapter_12_5", chapter_number="12.5", output_ns="modal_v1", pages=2)
    # Alternate namespace should NOT be picked when variant=modal_v1 is requested!
    (sdir / "output" / "chapter_12_5" / "other_ns" / "translated").mkdir(parents=True, exist_ok=True)
    (sdir / "output" / "chapter_12_5" / "other_ns" / "translated" / "p001.png").write_bytes(b"different-variant")

    entries, _ = resolve_selected_chapters(
        ChapterSelection(series_dir=sdir, output_ns="modal_v1", select_all=True)
    )
    assert [cid for cid, _ in entries] == ["chapter_12", "chapter_12_5"]

    vc_12 = validate_chapter_for_upload(sdir, "chapter_12", "modal_v1")
    vc_12_5 = validate_chapter_for_upload(sdir, "chapter_12_5", "modal_v1")

    art_12 = provider.prepare(vc_12, tmp_path / "stage_12")
    art_12_5 = provider.prepare(vc_12_5, tmp_path / "stage_12_5")

    assert art_12.artifact_path.is_file()
    assert art_12_5.artifact_path.is_file()
    assert art_12.archive_sha256 != art_12_5.archive_sha256
    assert art_12_5.page_count == 2
    assert art_12_5.metadata.get("packed_chapter") == "12.5"
    assert art_12.metadata.get("packed_chapter") == "12"
    provider.verify_artifact(vc_12, art_12)
    provider.verify_artifact(vc_12_5, art_12_5)
