"""Non-editable wheel build and out-of-repo resource resolution smoke tests."""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from kannimy.config import find_project_root


def _build_wheel(project_dir: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            str(project_dir),
            "--no-build-isolation",
            "--no-deps",
            "-w",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"pip wheel failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    wheels = sorted(out_dir.glob("*.whl"))
    assert len(wheels) == 1, f"Expected 1 wheel in {out_dir}, found {wheels}"
    return wheels[0]


@pytest.mark.slow
def test_kannimy_wheel_bundles_static_resources_and_excludes_secrets(tmp_path: Path):
    root = find_project_root()
    whl = _build_wheel(root, tmp_path / "wheels")

    with zipfile.ZipFile(whl, "r") as zf:
        names = set(zf.namelist())

    expected = {
        "kannimy/_bundled/configs/default.toml",
        "kannimy/_bundled/configs/modal.toml",
        "kannimy/_bundled/configs/kaggle.toml",
        "kannimy/_bundled/configs/models.lock.json",
        "kannimy/_bundled/assets/fonts/registry.json",
        "kannimy/_bundled/assets/vi_pack/master_vi_rules.md",
        "kannimy/_bundled/LICENSE",
        "kannimy/_bundled/THIRD_PARTY_NOTICES.md",
    }
    missing = sorted(expected - names)
    assert not missing, f"Wheel missing bundled resources: {missing}"

    forbidden = [n for n in names if n.endswith(".env") or "/.env" in n or "upstream/" in n or "for-testing/" in n]
    assert not forbidden, f"Wheel must not contain secrets or upstream/data: {forbidden}"


@pytest.mark.slow
def test_kannimy_wheel_bundles_cloud_workers(tmp_path: Path):
    root = find_project_root()
    whl = _build_wheel(root, tmp_path / "wheels_workers")
    with zipfile.ZipFile(whl, "r") as zf:
        names = set(zf.namelist())
    assert any(n.endswith("workers/modal_worker.py") for n in names)
    assert any(n.endswith("workers/kaggle_worker.py") for n in names)


@pytest.mark.slow
def test_non_editable_wheels_run_offline_commands_outside_repo(tmp_path: Path):
    root = find_project_root()
    whl_dir = tmp_path / "wheels"
    eng_whl = _build_wheel(root, whl_dir / "eng")
    crw_whl = _build_wheel(root / "tools" / "kannimy-crawler", whl_dir / "crw")

    eng_site = tmp_path / "site_eng"
    crw_site = tmp_path / "site_crw"
    for whl, site in ((eng_whl, eng_site), (crw_whl, crw_site)):
        proc_inst = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(site), str(whl)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert proc_inst.returncode == 0, proc_inst.stderr

    outside = tmp_path / "outside_cwd"
    outside.mkdir()
    isolated_fonts = tmp_path / "fonts"
    isolated_fonts.mkdir()

    # 1. kannimy resources + fonts list outside repo root
    eng_env = {**os.environ, "PYTHONPATH": str(eng_site), "PYTHONUTF8": "1", "KANNIMY_USER_FONTS_DIR": str(isolated_fonts)}
    proc_fonts = subprocess.run(
        [sys.executable, "-m", "kannimy.cli", "fonts", "list"],
        cwd=str(outside),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=eng_env,
        check=False,
    )
    assert proc_fonts.returncode == 0, f"stderr={proc_fonts.stderr}"
    assert "be_vietnam_pro" in proc_fonts.stdout

    # Also verify importlib.resources resolves bundled config from wheel, not repo root
    code = (
        "from kannimy.resources import as_resource_path, has_bundled_resource\n"
        "assert has_bundled_resource('configs', 'default.toml')\n"
        "with as_resource_path('assets', 'vi_pack', 'master_vi_rules.md') as p:\n"
        "    assert p.is_file() and p.stat().st_size > 100\n"
        "print('RESOURCES_OK')\n"
    )
    proc_res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(outside),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=eng_env,
        check=False,
    )
    assert proc_res.returncode == 0, proc_res.stderr
    assert "RESOURCES_OK" in proc_res.stdout

    # 2. kannimy-crawler runs independently outside repo root
    crw_env = {**os.environ, "PYTHONPATH": str(crw_site), "PYTHONUTF8": "1"}
    proc_crw = subprocess.run(
        [sys.executable, "-m", "kannimy_crawler", "providers", "--json"],
        cwd=str(outside),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=crw_env,
        check=False,
    )
    assert proc_crw.returncode == 0, proc_crw.stderr
    assert "mangadex" in proc_crw.stdout
