"""Unit tests for kannimy-crawler v2 core (M1): routing, staging gate, collision guard, CLI exit codes."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import pytest

from kannimy_crawler import cli
from kannimy_crawler.contracts import (
    ChapterDescriptor,
    CrawlOptions,
    CrawlResult,
    CrawlerProvider,
    ProviderCapabilities,
    SeriesDescriptor,
    UrlMatch,
)
from kannimy_crawler.download import inspect_and_verify_image
from kannimy_crawler.errors import (
    EXIT_AMBIGUOUS,
    EXIT_BLOCKED,
    EXIT_ERROR,
    EXIT_OK,
    AmbiguousTargetError,
    ChallengeBlockedError,
    ChapterCollisionError,
    InvalidArgumentError,
    StagingValidationError,
    UnsupportedCapabilityError,
    UnsupportedUrlError,
)
from kannimy_crawler.importer import KannimyFolderImporter
from kannimy_crawler.registry import ProviderRegistry, validate_url_strict
from kannimy_crawler.staging import (
    load_verified_staging_manifest,
    natural_sort_key,
    normalize_staging_directory,
)


def _save_img(path: Path, size: tuple[int, int] = (100, 140), fmt: str = "PNG", color=(30, 60, 90)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format=fmt)
    return path


class _MockSiteProvider(CrawlerProvider):
    def __init__(self, pid: str, hosts: tuple[str, ...], priority: int = 80, *, block: bool = False):
        self._pid = pid
        self._hosts = hosts
        self._priority = priority
        self._block = block

    @property
    def provider_id(self) -> str:
        return self._pid

    @property
    def priority(self) -> int:
        return self._priority

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            execution_mode="subprocess_cli",
            download_mode="staging_fetch",
            supports_list_chapters=False,
            supports_cover=False,
        )

    def can_handle(self, url: str) -> bool:
        return self.match(url) is not None

    def match(self, url: str) -> UrlMatch | None:
        if validate_url_strict(url, allowed_hosts=self._hosts, require_https=True) is None:
            return None
        return UrlMatch(
            kind="chapter",
            provider_id=self._pid,
            canonical_url=url.strip(),
            chapter_id="ch-1",
            chapter_number="1",
            confidence=100,
        )

    async def acquire_chapter(self, target, options, staging_dir, *, include_cover=True, cover_size="original") -> CrawlResult:
        if self._block:
            raise ChallengeBlockedError("CAPTCHA gate triggered.", provider=self._pid)
        raise UnsupportedCapabilityError("Stub", provider=self._pid)


def test_validate_url_strict_blocks_spoofing_and_injection():
    assert validate_url_strict("https://www.webtoons.com/en/a/b/list?title_no=1", allowed_hosts=("webtoons.com", "www.webtoons.com")) is not None
    assert validate_url_strict("https://comix.li/title/abc/123-chapter-58", allowed_hosts=("comix.li",)) is not None

    for bad in (
        "-o",
        "--help",
        "http://comix.li/title/abc",
        "https://user:pass@comix.li/title/abc",
        "https://evil.example/?next=https://comix.li/title/abc",
        "https://comix.li.evil.example/title/abc",
        "https://subcomix.li/title/abc",
        "https://comix.li/title/abc with space",
        "file:///C:/secret.png",
    ):
        assert validate_url_strict(bad, allowed_hosts=("comix.li",), require_https=True) is None, f"Should reject {bad}"


def test_registry_priority_override_and_tie_break():
    reg = ProviderRegistry()
    native = _MockSiteProvider("site_native", ("example.org",), priority=100)
    alt = _MockSiteProvider("site_alt", ("example.org",), priority=80)
    reg.register(alt)
    reg.register(native)

    p, m = reg.resolve_target("https://example.org/ch/1")
    assert p.provider_id == "site_native"
    assert m.kind == "chapter"

    p2, _ = reg.resolve_target("https://example.org/ch/1", provider_id="site_alt")
    assert p2.provider_id == "site_alt"

    reg2 = ProviderRegistry()
    reg2.register(_MockSiteProvider("a", ("example.org",), priority=80))
    reg2.register(_MockSiteProvider("b", ("example.org",), priority=80))
    with pytest.raises(AmbiguousTargetError):
        reg2.resolve_target("https://example.org/ch/1")

    with pytest.raises(UnsupportedUrlError):
        reg2.resolve_target("https://unknown.example/ch/1")
    with pytest.raises(InvalidArgumentError):
        reg2.resolve_target("--flag")


def test_natural_sort_and_staging_normalize_and_reuse(tmp_path: Path):
    assert sorted(["10.png", "2.png", "1.png"], key=natural_sort_key) == ["1.png", "2.png", "10.png"]

    raw_dir = tmp_path / "raw"
    norm_dir = tmp_path / "normalized"
    _save_img(raw_dir / "Series" / "Ch1" / "10.png", color=(10, 20, 30))
    _save_img(raw_dir / "Series" / "Ch1" / "2.png", color=(40, 50, 60))
    _save_img(raw_dir / "Series" / "Ch1" / "1.png", color=(70, 80, 90))
    _save_img(raw_dir / "Series" / "cover.jpg", fmt="JPEG", color=(100, 110, 120))

    series = SeriesDescriptor(title="Sample Webtoon", provider_series_id="11765", series_url="https://www.webtoons.com/en/a/b/list?title_no=11765", reading_direction="ttb")
    chapter = ChapterDescriptor(provider_id="webtoons", provider_chapter_id="11765:1", chapter_number="1", source_url="https://www.webtoons.com/en/a/b/ep-1/viewer?title_no=11765&episode_no=1", series=series)

    res = normalize_staging_directory(
        raw_dir,
        norm_dir,
        series=series,
        chapter=chapter,
        provider_id="webtoons",
        source_url=chapter.source_url,
        backend_name="manga-downloader",
        backend_version="test-1.0",
        expected_page_count=3,
    )
    assert res.success is True
    assert [a.filename for a in res.manifest.assets] == ["001.png", "002.png", "003.png"]
    assert res.manifest.cover_asset is not None and res.manifest.cover_asset.filename == "cover.jpg"
    assert res.manifest.provenance.backend_name == "manga-downloader"
    assert res.manifest.provenance.backend_version == "test-1.0"
    assert res.manifest.provenance.provider_api_version == "unknown"
    assert any("author" in w.lower() for w in res.warnings)

    # First page corresponds to original "1.png" (color 70,80,90)
    with Image.open(norm_dir / "001.png") as im:
        assert im.getpixel((0, 0)) == (70, 80, 90)
    with Image.open(norm_dir / "002.png") as im:
        assert im.getpixel((0, 0)) == (40, 50, 60)

    # Complete-fetch reuse succeeds when identity and SHA-256 match, fails on mismatch
    reused = load_verified_staging_manifest(norm_dir, expected_provider="webtoons", expected_chapter_id="11765:1")
    assert reused is not None and reused.duplicate_detected is True
    assert load_verified_staging_manifest(norm_dir, expected_provider="webtoons", expected_chapter_id="11765:2") is None

    (norm_dir / "001.png").write_bytes(b"corrupted")
    assert load_verified_staging_manifest(norm_dir, expected_provider="webtoons", expected_chapter_id="11765:1") is None


def test_staging_rejects_archive_spoofed_ext_ambiguous_dirs_and_pixel_limits(tmp_path: Path):
    series = SeriesDescriptor(title="S", provider_series_id="s1")
    chapter = ChapterDescriptor(provider_id="comix", provider_chapter_id="c1", chapter_number="1", source_url="https://comix.li/title/s1/c1-chapter-1")

    # 1. Archive rejected
    raw_arch = tmp_path / "raw_arch"
    raw_arch.mkdir()
    (raw_arch / "ch1.cbz").write_bytes(b"PK\x03\x04")
    with pytest.raises(StagingValidationError, match="archive"):
        normalize_staging_directory(raw_arch, tmp_path / "n1", series=series, chapter=chapter, provider_id="comix", source_url=chapter.source_url)

    # 2. Spoofed extension rejected (JPEG bytes named .png)
    raw_spoof = tmp_path / "raw_spoof"
    _save_img(raw_spoof / "001.png", fmt="JPEG")
    with pytest.raises(StagingValidationError, match="does not match real image format"):
        normalize_staging_directory(raw_spoof, tmp_path / "n2", series=series, chapter=chapter, provider_id="comix", source_url=chapter.source_url)

    # 3. Ambiguous multiple chapter directories rejected
    raw_multi = tmp_path / "raw_multi"
    _save_img(raw_multi / "ch1" / "001.png")
    _save_img(raw_multi / "ch2" / "001.png")
    with pytest.raises(StagingValidationError, match="Ambiguous multiple image directories"):
        normalize_staging_directory(raw_multi, tmp_path / "n3", series=series, chapter=chapter, provider_id="comix", source_url=chapter.source_url)

    # 4. Pixel limit enforced BEFORE full decode without disabling Pillow global limit
    raw_big = tmp_path / "raw_big"
    img_path = _save_img(raw_big / "001.png", size=(100, 100))
    prev_limit = Image.MAX_IMAGE_PIXELS
    info = inspect_and_verify_image(img_path, max_pixels=5000, require_extension_match=True)
    assert info.is_valid is False and "max_pixels" in (info.reason or "")
    assert Image.MAX_IMAGE_PIXELS == prev_limit

    with pytest.raises(StagingValidationError, match="max_pixels"):
        normalize_staging_directory(
            raw_big,
            tmp_path / "n4",
            series=series,
            chapter=chapter,
            provider_id="comix",
            source_url=chapter.source_url,
            options=CrawlOptions(max_image_pixels=5000),
        )


def test_staging_rejects_symlink_escape(tmp_path: Path):
    outside = _save_img(tmp_path / "outside.png")
    raw_dir = tmp_path / "raw_link"
    raw_dir.mkdir()
    link_path = raw_dir / "001.png"
    try:
        os.symlink(outside, link_path)
    except OSError:
        pytest.skip("OS policy does not allow creating symlinks in this test environment.")

    series = SeriesDescriptor(title="S", provider_series_id="s1")
    chapter = ChapterDescriptor(provider_id="comix", provider_chapter_id="c1", chapter_number="1", source_url="https://comix.li/title/s1/c1-chapter-1")
    with pytest.raises(StagingValidationError, match="symlink|reparse"):
        normalize_staging_directory(raw_dir, tmp_path / "n_link", series=series, chapter=chapter, provider_id="comix", source_url=chapter.source_url)


def test_importer_no_mangadex_fallback_and_collision_guard(tmp_path: Path):
    assert KannimyFolderImporter.format_chapter_folder_name("100") == "chapter_100"
    assert KannimyFolderImporter.format_chapter_folder_name("1000") == "chapter_1000"
    assert KannimyFolderImporter.format_chapter_folder_name("58.5") == "chapter_58_5"

    def _build_res(subdir: str, ch_id: str, prov: str = "comix") -> CrawlResult:
        raw = tmp_path / subdir / "raw"
        _save_img(raw / "001.png")
        s = SeriesDescriptor(title="Non MD Series", provider_series_id="em2de", series_url=None)
        c = ChapterDescriptor(provider_id=prov, provider_chapter_id=ch_id, chapter_number="58", source_url=f"https://comix.li/title/em2de/{ch_id}-chapter-58", series=s)
        return normalize_staging_directory(raw, tmp_path / subdir / "norm", series=s, chapter=c, provider_id=prov, source_url=c.source_url)

    sdir = tmp_path / "series"
    KannimyFolderImporter.import_acquisition(_build_res("a", "5080490"), sdir)
    sdoc = json.loads((sdir / "series.json").read_text(encoding="utf-8"))
    assert sdoc["series_url"] is None  # Must NOT fabricate mangadex.org URL

    with pytest.raises(ChapterCollisionError):
        KannimyFolderImporter.import_acquisition(_build_res("b", "9999999"), sdir)

    with pytest.raises(ChapterCollisionError):
        KannimyFolderImporter.import_acquisition(_build_res("c", "5080490", prov="webtoons"), sdir)


def test_cli_exit_codes_and_provider_details(capsys):
    reg = ProviderRegistry()
    reg.register(_MockSiteProvider("comix", ("comix.li",), priority=80, block=True))
    with patch("kannimy_crawler.cli.get_crawler_registry", return_value=reg):
        assert cli.main(["providers", "--details", "--json"]) == EXIT_OK
        out = json.loads(capsys.readouterr().out)
        assert out["providers"] == ["comix"]
        assert out["details"][0]["capabilities"]["download_mode"] == "staging_fetch"

        assert cli.main(["acquire", "https://comix.li/title/s/c-chapter-1", "--out-root", "C:/tmp/out", "--json"]) == EXIT_BLOCKED
        blocked = json.loads(capsys.readouterr().out)
        assert blocked["status"] == "BLOCKED"
        assert blocked["error_type"] == "ChallengeBlockedError"
        assert blocked["retryable"] is False

        assert cli.main(["list-chapters", "https://comix.li/title/s/c-chapter-1", "--json"]) == EXIT_AMBIGUOUS
        unsup = json.loads(capsys.readouterr().out)
        assert unsup["error_type"] == "UnsupportedCapabilityError"

        assert cli.main(["acquire", "https://unknown.example/ch/1", "--out-root", "C:/tmp/out", "--json"]) == EXIT_AMBIGUOUS
        assert json.loads(capsys.readouterr().out)["error_type"] == "UnsupportedUrlError"

        assert cli.main(["providers"]) == EXIT_OK
        _ = capsys.readouterr()

    # UnsupportedCapabilityError exit code check for generic error path sanity
    assert EXIT_ERROR == 1
