"""CLI smoke, secret-redaction, dotenv-isolation, and encoding tests for kannimy.cli."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from kannimy.cli import build_parser
from kannimy.config import find_project_root
from kannimy.workspace import compute_sha256


def _make_fake_repo_root(tmp_path: Path, dotenv_text: str) -> Path:
    fake_root = tmp_path / "fake_repo"
    (fake_root / "configs").mkdir(parents=True)
    (fake_root / "pyproject.toml").write_text("[project]\nname='kannimy'\n", encoding="utf-8")
    (fake_root / "configs" / "default.toml").write_text("[rendering]\nmin_font_size = 10\n", encoding="utf-8")
    (fake_root / ".env").write_text(dotenv_text, encoding="utf-8")
    return fake_root


from factories import make_series


def _make_synthetic_series(root: Path, *, folder_name: str = "Truyện Kiểm Thử (CLI)") -> tuple[Path, str]:
    built = make_series(
        root,
        folder_name=folder_name,
        slug="cli-smoke",
        title="Truyện Kiểm Thử",
        chapter_id="chapter_01",
        tags=("Comedy",),
        lore_text="Nhân vật A xưng tôi với B.",
        pages=2,
        image_size=(480, 680),
        image_color=(248, 248, 250),
    )
    return built.series_dir, built.chapter_id


def _run_cli(
    args: list[str],
    *,
    cwd: Path,
    fonts_dir: Path,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    real_src = find_project_root() / "src"
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() not in ("KANNIMY_DEFAULT_FONT", "HF_TOKEN", "HUGGING_FACE_ACCESS_TOKEN", "HUGGINGFACE_HUB_TOKEN")
    }
    env["PYTHONPATH"] = str(real_src)
    env["KANNIMY_USER_FONTS_DIR"] = str(fonts_dir)
    env["PYTHONUTF8"] = "1"
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-m", "kannimy.cli", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )


def test_build_parser_exposes_expected_commands_without_translate():
    parser = build_parser()
    subparsers_action = next(a for a in parser._actions if a.dest == "command")
    assert set(subparsers_action.choices.keys()) == {
        "validate",
        "status",
        "vision",
        "prepare",
        "continuity-export",
        "submit",
        "resume",
        "reuse-vision",
        "kaggle-collect",
        "fonts",
    }
    assert "translate" not in subparsers_action.choices


def test_cli_offline_end_to_end_and_dotenv_font_priority(tmp_path: Path):
    fake_root = _make_fake_repo_root(tmp_path, "KANNIMY_DEFAULT_FONT=be_vietnam_pro\n")
    sdir, ch_id = _make_synthetic_series(tmp_path)
    fonts_dir = tmp_path / "user_fonts"

    # Register a copy of Be Vietnam Pro as a custom user font and make it active.
    real_ttf = find_project_root() / "assets" / "fonts" / "be-vietnam-pro" / "BeVietnamPro-Regular.ttf"
    custom_ttf = tmp_path / "MySmokeFont.ttf"
    shutil.copy2(real_ttf, custom_ttf)
    p_add = _run_cli(["fonts", "add", str(custom_ttf), "--id", "my_smoke_font"], cwd=fake_root, fonts_dir=fonts_dir)
    assert p_add.returncode == 0, p_add.stderr

    src_before = compute_sha256(sdir / "chapters" / ch_id / "001.png")

    p_val = _run_cli(["validate", str(sdir), "--chapter", ch_id], cwd=fake_root, fonts_dir=fonts_dir)
    assert p_val.returncode == 0, p_val.stderr
    assert json.loads(p_val.stdout)["hashes_verified"] is True

    p_stat = _run_cli(["status", str(sdir), "--chapter", ch_id, "--output-ns", "mock_cli"], cwd=fake_root, fonts_dir=fonts_dir)
    assert p_stat.returncode == 0, p_stat.stderr
    assert json.loads(p_stat.stdout)["has_regions_json"] is False

    p_vis = _run_cli(
        ["vision", str(sdir), "--chapter", ch_id, "--provider", "mock", "--output-ns", "mock_cli"],
        cwd=fake_root,
        fonts_dir=fonts_dir,
    )
    assert p_vis.returncode == 0, p_vis.stderr
    assert json.loads(p_vis.stdout)["status"] == "OK"

    p_prep = _run_cli(["prepare", str(sdir), "--chapter", ch_id, "--output-ns", "mock_cli"], cwd=fake_root, fonts_dir=fonts_dir)
    assert p_prep.returncode == 0, p_prep.stderr
    prep_out = json.loads(p_prep.stdout)
    assert prep_out["chunks"] >= 1

    handoff_dir = sdir / "output" / ch_id / "mock_cli" / "handoff"
    for req_id in prep_out["request_ids"]:
        req_data = json.loads((handoff_dir / f"{req_id}_request.json").read_text(encoding="utf-8"))
        resp_path = tmp_path / f"{req_id}_resp.json"
        resp_path.write_text(
            json.dumps(
                {
                    "schema_version": "kannimy-translation-response/1.0",
                    "request_id": req_id,
                    "artifact_sha256": req_data["artifact_sha256"],
                    "translations": [
                        {"region_id": r["region_id"], "translation": "Xin chào!"}
                        for r in req_data["regions"]
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        p_sub = _run_cli(
            [
                "submit",
                str(sdir),
                "--chapter",
                ch_id,
                "--output-ns",
                "mock_cli",
                "--request-id",
                req_id,
                "--response",
                str(resp_path),
            ],
            cwd=fake_root,
            fonts_dir=fonts_dir,
        )
        assert p_sub.returncode == 0, p_sub.stderr

    # Resume WITHOUT --font must resolve active custom font instead of .env KANNIMY_DEFAULT_FONT.
    p_res = _run_cli(
        ["resume", str(sdir), "--chapter", ch_id, "--output-ns", "mock_cli", "--compare"],
        cwd=fake_root,
        fonts_dir=fonts_dir,
    )
    assert p_res.returncode == 0, p_res.stderr
    report = json.loads(p_res.stdout)
    assert report["errors"] == []
    assert report["metadata"]["font_id"] == "my_smoke_font"
    assert report["source_integrity_verified"] is True
    assert compute_sha256(sdir / "chapters" / ch_id / "001.png") == src_before


def test_cli_credential_conflict_redacts_secrets_and_fonts_skips_dotenv(tmp_path: Path):
    secret_a = "hf_SecretAlphaValue1234567890"
    secret_b = "hf_SecretBetaValue0987654321"
    fake_root = _make_fake_repo_root(
        tmp_path,
        f"HF_TOKEN={secret_a}\nHUGGING_FACE_ACCESS_TOKEN={secret_b}\n",
    )
    fonts_dir = tmp_path / "user_fonts"

    p_err = _run_cli(["status", str(tmp_path / "nonexistent"), "--chapter", "chapter_01"], cwd=fake_root, fonts_dir=fonts_dir)
    assert p_err.returncode == 2
    assert "CREDENTIAL_ERROR" in p_err.stderr
    assert secret_a not in (p_err.stdout + p_err.stderr)
    assert secret_b not in (p_err.stdout + p_err.stderr)

    # `fonts list` must bypass .env completely even with conflicting secrets.
    p_fonts = _run_cli(["fonts", "list"], cwd=fake_root, fonts_dir=fonts_dir)
    assert p_fonts.returncode == 0, p_fonts.stderr
    assert "be_vietnam_pro" in p_fonts.stdout


def test_cli_vietnamese_output_on_cp1252_console(tmp_path: Path):
    fake_root = _make_fake_repo_root(tmp_path, "")
    fonts_dir = tmp_path / "user_fonts"
    real_ttf = find_project_root() / "assets" / "fonts" / "be-vietnam-pro" / "BeVietnamPro-Regular.ttf"
    custom_ttf = tmp_path / "ViFont.ttf"
    shutil.copy2(real_ttf, custom_ttf)
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() not in ("PYTHONUTF8", "PYTHONIOENCODING")
    }
    env["PYTHONPATH"] = str(find_project_root() / "src")
    env["KANNIMY_USER_FONTS_DIR"] = str(fonts_dir)
    env["PYTHONUTF8"] = "0"
    env["PYTHONIOENCODING"] = "cp1252"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "kannimy.cli",
            "fonts",
            "add",
            str(custom_ttf),
            "--id",
            "vi_test",
            "--family",
            "Phông Tiếng Việt",
        ],
        cwd=str(fake_root),
        capture_output=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert b"charmap" not in proc.stderr
