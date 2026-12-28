"""Contract tests for Milestone 1 schemas and CLI commands."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from kannimy.config import find_project_root
from kannimy.contracts import (
    ChapterMeta,
    RegionRecord,
    RegionsArtifact,
    SeriesMeta,
    TranslationResponse,
)

_REAL_ROOT = os.environ.get("KANNIMY_REAL_TEST_SERIES_ROOT")
TEST_SERIES_DIR = Path(_REAL_ROOT) / "yume-de-furarete-hajimaru-yuri" if _REAL_ROOT else None
VALID_SHA = "a" * 64


def test_schema_versions_and_region_id_pattern():
    s = SeriesMeta(schema_version="kannimy-series/1.0", title="Demo", slug="demo")
    assert s.schema_version == "kannimy-series/1.0"

    with pytest.raises(ValidationError):
        SeriesMeta(title="Demo", slug="demo")  # missing schema_version

    c = ChapterMeta(schema_version="kannimy-chapter/1.0", chapter_number="1", language="en", page_count=0, assets=[])
    assert c.schema_version == "kannimy-chapter/1.0"

    with pytest.raises(ValidationError):
        ChapterMeta(chapter_number="1", language="en", page_count=0, assets=[])

    r = RegionRecord(
        region_id="p001-r001",
        page_id="p001",
        page_index=0,
        reading_order=0,
        bbox_xyxy=(10, 20, 100, 80),
        source_text="Hello",
    )
    assert r.inpaint_method == "lama_large"

    with pytest.raises(ValidationError):
        RegionRecord(
            region_id="bad-id",
            page_id="p001",
            page_index=0,
            reading_order=0,
            bbox_xyxy=(0, 0, 10, 10),
        )

    # M1-A04: TranslationResponse requires schema_version + artifact_sha256
    with pytest.raises(ValidationError):
        TranslationResponse(request_id="req1", translations=[])

    with pytest.raises(ValidationError):
        TranslationResponse(
            schema_version="kannimy-translation-response/1.0",
            request_id="req1",
            artifact_sha256="not-a-sha",
            translations=[],
        )

    resp = TranslationResponse(
        schema_version="kannimy-translation-response/1.0",
        request_id="chapter_56-chunk_001",
        artifact_sha256=VALID_SHA,
        translations=[{"region_id": "p001-r001", "translation": "Hinoka"}],
    )
    assert resp.by_region_id()["p001-r001"].translation == "Hinoka"

    # M1-A04: Duplicate region_id rejected in by_region_id()
    dup_resp = TranslationResponse(
        schema_version="kannimy-translation-response/1.0",
        request_id="chapter_56-chunk_001",
        artifact_sha256=VALID_SHA,
        translations=[
            {"region_id": "p001-r001", "translation": "A"},
            {"region_id": "p001-r001", "translation": "B"},
        ],
    )
    with pytest.raises(ValueError, match="Duplicate region_id"):
        dup_resp.by_region_id()

    art = RegionsArtifact(
        series_slug="demo",
        chapter_id="chapter_1",
        source_language="ENG",
        reading_direction="rtl",
        provider="mock",
        detector="default",
        ocr="48px",
        inpainter="lama_large",
        regions=[r],
    )
    assert art.region_ids == ["p001-r001"]


@pytest.mark.live_local_data
def test_cli_validate_and_status_on_chapter_56():
    if TEST_SERIES_DIR is None or not TEST_SERIES_DIR.is_dir():
        pytest.skip("Set KANNIMY_REAL_TEST_SERIES_ROOT to run real local series check.")
    root = find_project_root()
    full_env = {**os.environ, "PYTHONPATH": str(root / "src"), "PYTHONUTF8": "1"}
    proc = subprocess.run(
        [sys.executable, "-m", "kannimy.cli", "validate", str(TEST_SERIES_DIR), "--chapter", "chapter_56"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=full_env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["status"] == "OK"
    assert data["page_count"] == 14
    assert data["reading_direction"] == "rtl"
    assert data["hashes_verified"] is True

    proc_s = subprocess.run(
        [sys.executable, "-m", "kannimy.cli", "status", str(TEST_SERIES_DIR), "--chapter", "chapter_56"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=full_env,
        check=False,
    )
    assert proc_s.returncode == 0, proc_s.stderr
    st = json.loads(proc_s.stdout)
    assert st["chapter_id"] == "chapter_56"
    assert st["has_regions_json"] is False
