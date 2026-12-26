"""Tests for kannimy_crawler contracts and import fence."""

import os
import subprocess
import sys

from kannimy_crawler.contracts import (
    ACQUISITION_SCHEMA_VERSION,
    AcquisitionManifest,
    AssetDescriptor,
    ChapterDescriptor,
    CrawlOptions,
    DownloadPageTask,
    DownloadPlan,
    ProvenanceDescriptor,
    SeriesDescriptor,
)


def test_acquisition_manifest_roundtrip():
    series = SeriesDescriptor(
        title="Frieren: Beyond Journey's End",
        original_title="葬送のフリーレン",
        authors=["Yamada Kanehito"],
        artists=["Abe Tsukasa"],
        provider_series_id="manga-uuid-1234",
        series_url="https://mangadex.org/title/manga-uuid-1234",
        description="After the party of heroes defeated the Demon King...",
        status="ongoing",
        tags=["Fantasy", "Adventure", "Drama"],
        original_language="ja",
        reading_direction="rtl",
    )
    chapter = ChapterDescriptor(
        provider_id="mangadex",
        provider_chapter_id="chap-uuid-5678",
        chapter_number="1",
        volume="1",
        title="The End of the Journey",
        language="en",
        scanlation_groups=["Kirei Cake"],
        source_url="https://mangadex.org/chapter/chap-uuid-5678",
        page_count=2,
        series=series,
    )
    assets = [
        AssetDescriptor(index=0, filename="001.jpg", url="https://example.com/001.jpg", sha256="a" * 64, width=800, height=1200, size_bytes=100000),
        AssetDescriptor(index=1, filename="002.jpg", url="https://example.com/002.jpg", sha256="b" * 64, width=800, height=1200, size_bytes=105000),
    ]
    manifest = AcquisitionManifest(
        schema_version=ACQUISITION_SCHEMA_VERSION,
        provider="mangadex",
        source_url=chapter.source_url,
        series=series,
        chapter=chapter,
        assets=assets,
        provenance=ProvenanceDescriptor(attribution="Acquired via Mangadex Provider"),
    )
    loaded = AcquisitionManifest.from_json(manifest.to_json())
    assert loaded.schema_version == ACQUISITION_SCHEMA_VERSION
    assert loaded.series.original_language == "ja"
    assert loaded.series.reading_direction == "rtl"
    assert len(loaded.assets) == 2


def test_crawl_options_and_plan():
    opts = CrawlOptions(data_saver=True, api_concurrency=3, image_concurrency=5)
    ch = ChapterDescriptor(
        provider_id="test",
        provider_chapter_id="id1",
        chapter_number="1",
        source_url="https://test.example/1",
    )
    plan = DownloadPlan(
        chapter=ch,
        pages=[DownloadPageTask(index=0, filename="001.jpg", remote_url="https://img.example/1.jpg")],
        options=opts,
    )
    assert len(plan.pages) == 1
    assert plan.options.data_saver is True


def test_import_fence_isolation():
    """Ensure kannimy_crawler imports neither kannan.* nor kannimy.*."""
    env = os.environ.copy()
    tool_src = str(__file__)
    from pathlib import Path
    src_dir = Path(tool_src).resolve().parents[1] / "src"
    env["PYTHONPATH"] = str(src_dir)
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, kannimy_crawler; "
                "bad = [m for m in sys.modules if m == 'kannan' or m.startswith('kannan.') or m == 'kannimy' or m.startswith('kannimy.')]; "
                "assert not bad, f'Import fence violation: {bad}'; "
                "print('ISOLATION_OK')"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert "ISOLATION_OK" in res.stdout
