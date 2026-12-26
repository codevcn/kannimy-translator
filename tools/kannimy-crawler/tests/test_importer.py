"""Tests for KannimyFolderImporter producing kannimy-series/1.0 and kannimy-chapter/1.0."""

import hashlib
import json
from pathlib import Path
import sys

from PIL import Image

from kannimy_crawler.contracts import (
    ACQUISITION_SCHEMA_VERSION,
    AcquisitionManifest,
    AssetDescriptor,
    ChapterDescriptor,
    CrawlResult,
    ProvenanceDescriptor,
    SeriesDescriptor,
)
from kannimy_crawler.importer import KannimyFolderImporter, slugify_series_title


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _make_crawl_result(staging: Path, chapter_num: str = "1") -> CrawlResult:
    staging.mkdir(parents=True, exist_ok=True)
    assets = []
    for idx, fn in enumerate(("001.png", "002.png")):
        p = staging / fn
        Image.new("RGB", (120, 180), color=(40 * (idx + 1), 60, 80)).save(p, "PNG")
        assets.append(
            AssetDescriptor(
                index=idx,
                filename=fn,
                url=f"https://cdn.example/{fn}",
                sha256=_sha256(p),
                width=120,
                height=180,
                size_bytes=p.stat().st_size,
                mime_type="image/png",
            )
        )
    series = SeriesDescriptor(
        title='My "Test" Yuri Manga',
        original_title="テスト百合",
        authors=["Author X"],
        artists=["Artist X"],
        provider_series_id="series-uuid",
        series_url="https://mangadex.org/title/series-uuid",
        description="Cute story",
        status="ongoing",
        tags=["Romance", "Girls' Love"],
        original_language="ja",
        reading_direction="rtl",
    )
    chapter = ChapterDescriptor(
        provider_id="mangadex",
        provider_chapter_id=f"ch-uuid-{chapter_num}",
        chapter_number=chapter_num,
        volume="1",
        title=f"Chapter {chapter_num}",
        language="en",
        scanlation_groups=["TestScans"],
        source_url=f"https://mangadex.org/chapter/ch-uuid-{chapter_num}",
        page_count=2,
        series=series,
    )
    manifest = AcquisitionManifest(
        schema_version=ACQUISITION_SCHEMA_VERSION,
        provider="mangadex",
        source_url=chapter.source_url,
        series=series,
        chapter=chapter,
        assets=assets,
        provenance=ProvenanceDescriptor(attribution="Acquired via Mangadex Provider"),
    )
    return CrawlResult(
        success=True,
        manifest=manifest,
        staging_dir=str(staging),
        downloaded_pages=2,
        total_pages=2,
        elapsed_time_s=0.4,
    )


def test_slugify_and_chapter_folder_name():
    assert slugify_series_title("Dakaretai Hito: JD Dakedo") == "dakaretai-hito-jd-dakedo"
    assert KannimyFolderImporter.format_chapter_folder_name("1") == "chapter_01"
    assert KannimyFolderImporter.format_chapter_folder_name("56") == "chapter_56"
    assert KannimyFolderImporter.format_chapter_folder_name("1.5") == "chapter_01_5"


def test_importer_creates_clean_kannimy_layout_and_passes_workspace_validator(tmp_path: Path):
    res = KannimyFolderImporter.import_acquisition(
        _make_crawl_result(tmp_path / "staging1", "1"),
        tmp_path / "series_out",
    )
    assert res.success is True
    sdir = Path(res.series_dir)
    assert (sdir / "series.json").is_file()
    assert (sdir / "lore.txt").is_file()
    assert (sdir / "output").is_dir()
    assert (sdir / "chapters" / "chapter_01" / "chapter.json").is_file()
    assert not (sdir / "chapters" / "chapter_01" / "acquisition_manifest.json").exists()
    assert not (sdir / "kannan.yaml").exists()

    series_doc = json.loads((sdir / "series.json").read_text(encoding="utf-8"))
    assert series_doc["schema_version"] == "kannimy-series/1.0"
    assert series_doc["original_language"] == "ja"
    assert series_doc["reading_direction"] == "rtl"

    ch_doc = json.loads((sdir / "chapters" / "chapter_01" / "chapter.json").read_text(encoding="utf-8"))
    assert ch_doc["schema_version"] == "kannimy-chapter/1.0"
    assert ch_doc["page_count"] == 2
    assert set(ch_doc["assets"][0].keys()) == {"index", "filename", "width", "height", "size_bytes", "sha256"}

    # Validate directly against kannimy's strict loader when available
    kannimy_src = Path(__file__).resolve().parents[3] / "src"
    if kannimy_src.is_dir():
        sys.path.insert(0, str(kannimy_src))
        from kannimy.workspace import load_and_validate_chapter

        loaded = load_and_validate_chapter(sdir, "chapter_01", verify_hashes=True)
        assert loaded.chapter.page_count == 2
        assert loaded.series.title == 'My "Test" Yuri Manga'


def test_importer_preserves_lore_series_and_dedupes_chapter(tmp_path: Path):
    sdir = tmp_path / "series_keep"
    sdir.mkdir()
    (sdir / "lore.txt").write_text("CUSTOM LORE", encoding="utf-8")

    cr1 = _make_crawl_result(tmp_path / "st1", "1")
    cover_src = Path(cr1.staging_dir) / "cover.png"
    Image.new("RGB", (100, 140), color=(20, 40, 60)).save(cover_src, "PNG")
    cr1.manifest.cover_asset = AssetDescriptor(
        index=0,
        filename="cover.png",
        url="https://uploads.mangadex.org/covers/series-uuid/x.png",
        sha256=_sha256(cover_src),
        width=100,
        height=140,
        size_bytes=cover_src.stat().st_size,
        mime_type="image/png",
    )
    r1 = KannimyFolderImporter.import_acquisition(cr1, sdir)
    assert r1.duplicate_detected is False
    assert r1.cover_filename == "cover.png"
    assert (sdir / "cover.png").is_file()
    sdoc = json.loads((sdir / "series.json").read_text(encoding="utf-8"))
    assert sdoc["cover_filename"] == "cover.png"
    assert sdoc["cover_sha256"] == r1.cover_sha256
    assert sdoc["cover_url"] == "https://uploads.mangadex.org/covers/series-uuid/x.png"
    assert (sdir / "lore.txt").read_text(encoding="utf-8") == "CUSTOM LORE"

    # Re-import identical chapter -> duplicate_detected=True & cover preserved
    r1_dup = KannimyFolderImporter.import_acquisition(cr1, sdir)
    assert r1_dup.duplicate_detected is True
    assert r1_dup.new_assets_copied == 0
    assert any("Preserved existing cover" in w for w in r1_dup.warnings)

    # Import chapter 2 -> preserves series.json and lore.txt
    r2 = KannimyFolderImporter.import_acquisition(_make_crawl_result(tmp_path / "st2", "2"), sdir)
    assert r2.chapter_name == "chapter_02"
    assert (sdir / "chapters" / "chapter_02" / "001.png").is_file()
    assert (sdir / "lore.txt").read_text(encoding="utf-8") == "CUSTOM LORE"
