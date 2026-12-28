"""Round-4 regression tests closing CRAWLER-R3-B01 (tilde expansion + symlink/../ collapse)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

from PIL import Image
import pytest

from kannimy_crawler import cli
from kannimy_crawler.contracts import ChapterDescriptor, SeriesDescriptor
from kannimy_crawler.errors import EXIT_ERROR, StagingValidationError
from kannimy_crawler.paths import atomic_write_bytes, ensure_no_reparse_ancestors, safe_rmtree
from kannimy_crawler.providers.webtoons.provider import WebtoonsProvider
from kannimy_crawler.registry import ProviderRegistry
from kannimy_crawler.staging import normalize_staging_directory


def _save_png(path: Path, color=(40, 80, 120), size=(60, 90)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="PNG")
    return path


def _setup_symlink_env(tmp_path: Path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    outside = tmp_path / "outside"
    outside_sub = outside / "sub"
    outside_victim = outside / "victim"
    outside_sub.mkdir(parents=True)
    outside_victim.mkdir(parents=True)

    sub_sentinel = outside_sub / "KEEP_SUB.txt"
    victim_sentinel = outside_victim / "KEEP_VICTIM.txt"
    sub_sentinel.write_text("SUB_UNTOUCHED", encoding="utf-8")
    victim_sentinel.write_text("VICTIM_UNTOUCHED", encoding="utf-8")

    link = fake_home / "link"
    try:
        os.symlink(outside_sub, link, target_is_directory=True)
    except OSError:
        pytest.skip("OS policy does not allow creating directory symlinks in this test environment.")

    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("HOME", str(fake_home))
    assert Path("~/link").expanduser() == link
    return fake_home, outside_sub, outside_victim, sub_sentinel, victim_sentinel, link


@pytest.mark.parametrize("flag", ["--series-dir", "--out-root", "--staging-dir"])
def test_r3_b01_cli_blocks_tilde_symlink_and_symlink_dotdot_escape(tmp_path: Path, monkeypatch, capsys, flag: str):
    fake_home, outside_sub, outside_victim, sub_sentinel, victim_sentinel, link = _setup_symlink_env(tmp_path, monkeypatch)

    wt = WebtoonsProvider()
    reg = ProviderRegistry()
    reg.register(wt)

    raw_dir = tmp_path / "fake_raw"
    _save_png(raw_dir / "001.png")
    fake_res = normalize_staging_directory(
        raw_dir,
        tmp_path / "fake_norm",
        series=SeriesDescriptor(title="WT", provider_series_id="1"),
        chapter=ChapterDescriptor(provider_id="webtoons", provider_chapter_id="1:1", chapter_number="1", source_url="x"),
        provider_id="webtoons",
        source_url="x",
    )
    mock_acquire = AsyncMock(return_value=fake_res)

    url = "https://www.webtoons.com/en/action/s/ep-1/viewer?title_no=1&episode_no=1"
    tilde_path = "~/link"
    dotdot_path = f"{fake_home}/link/../victim"

    with (
        patch("kannimy_crawler.cli.get_crawler_registry", return_value=reg),
        patch.object(wt, "acquire_chapter", new=mock_acquire),
    ):
        for candidate in (tilde_path, dotdot_path):
            args = ["acquire", url, flag, candidate]
            if flag == "--staging-dir":
                args += ["--series-dir", str(tmp_path / "safe_dest")]
            args.append("--json")
            rc = cli.main(args)
            payload = json.loads(capsys.readouterr().out)
            assert rc == EXIT_ERROR, f"Expected failure for {flag} {candidate}, got {payload}"
            assert payload["error_type"] == "StagingValidationError", payload

    # Guard must reject before acquisition/writes start
    assert mock_acquire.await_count == 0
    assert sub_sentinel.read_text(encoding="utf-8") == "SUB_UNTOUCHED"
    assert victim_sentinel.read_text(encoding="utf-8") == "VICTIM_UNTOUCHED"
    assert not (outside_sub / "chapters").exists()
    assert not (outside_victim / "chapters").exists()
    assert not (outside_sub / "wt").exists()
    assert not (outside_victim / "wt").exists()
    assert not (tmp_path / "safe_dest").exists()


def test_r3_b01_safe_rmtree_and_atomic_write_bytes_block_tilde_and_dotdot_symlink(tmp_path: Path, monkeypatch):
    fake_home, outside_sub, outside_victim, sub_sentinel, victim_sentinel, _ = _setup_symlink_env(tmp_path, monkeypatch)

    with pytest.raises(StagingValidationError):
        atomic_write_bytes(Path("~/link/escape.txt"), b"BAD")
    with pytest.raises(StagingValidationError):
        atomic_write_bytes(Path(f"{fake_home}/link/../victim/escape.txt"), b"BAD")
    with pytest.raises(StagingValidationError):
        safe_rmtree(Path("~/link"), allowed_parent=fake_home)
    with pytest.raises(StagingValidationError):
        safe_rmtree(Path(f"{fake_home}/link/../victim"), allowed_parent=tmp_path)

    assert not (outside_sub / "escape.txt").exists()
    assert not (outside_victim / "escape.txt").exists()
    assert sub_sentinel.read_text(encoding="utf-8") == "SUB_UNTOUCHED"
    assert victim_sentinel.read_text(encoding="utf-8") == "VICTIM_UNTOUCHED"


def test_r3_b01_benign_relative_dotdot_without_symlink_remains_allowed(tmp_path: Path, monkeypatch):
    base = tmp_path / "a" / "b"
    sibling = tmp_path / "a" / "out"
    base.mkdir(parents=True)
    sibling.mkdir(parents=True)
    monkeypatch.chdir(base)

    # No symlink anywhere along path; benign ../out should pass guard cleanly.
    ensure_no_reparse_ancestors(Path("../out"), label="benign relative out-root")
    out_file = Path("../out/ok.txt")
    atomic_write_bytes(out_file, b"OK", allowed_parent=tmp_path / "a")
    assert (sibling / "ok.txt").read_bytes() == b"OK"
