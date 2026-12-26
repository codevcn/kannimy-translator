"""Unit tests for Milestone 1 (C1-C4): provenance, workspace, immutability, credentials."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from kannimy import UPSTREAM_COMMIT
from kannimy.config import (
    KNOWN_ENV_KEYS,
    CredentialError,
    build_provider_env,
    credential_presence_report,
    find_project_root,
    load_kannimy_env,
    load_toml_config,
    redact_mapping,
    redact_secrets,
    resolve_hf_token,
)
from kannimy.workspace import (
    PathSecurityError,
    WorkspaceError,
    atomic_write_text,
    compute_sha256,
    load_and_validate_chapter,
    natural_sort_key,
    resolve_output_path,
    verify_source_immutability,
)

TEST_SERIES_DIR = Path(r"D:\D-Personal\projects-ver-later\comic-translator\for-testing\yume-de-furarete-hajimaru-yuri")


def _make_sample_series(root: Path, *, unicode_name: bool = True) -> tuple[Path, Path]:
    series_dir = root / ("Truyện tiếng Việt (Có dấu cách)" if unicode_name else "sample-series")
    chapter_dir = series_dir / "chapters" / "chapter_1"
    chapter_dir.mkdir(parents=True)

    assets = []
    for idx, fname in enumerate(("001.png", "002.png", "010.png")):
        img_path = chapter_dir / fname
        img = Image.new("RGB", (64, 96), color=(255, 255, 255))
        img.save(img_path, format="PNG")
        assets.append({
            "index": idx,
            "filename": fname,
            "width": 64,
            "height": 96,
            "size_bytes": img_path.stat().st_size,
            "sha256": compute_sha256(img_path),
        })

    (series_dir / "series.json").write_text(
        json.dumps({
            "schema_version": "kannimy-series/1.0",
            "title": "Sample Series",
            "slug": "sample-series",
            "reading_direction": "rtl",
            "target_language": "vi",
            "tags": ["Romance", "School Life"],
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (chapter_dir / "chapter.json").write_text(
        json.dumps({
            "schema_version": "kannimy-chapter/1.0",
            "chapter_number": "1",
            "language": "en",
            "page_count": len(assets),
            "assets": assets,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return series_dir, chapter_dir


def test_c1_project_structure_and_provenance():
    root = find_project_root()
    for rel in (
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        ".gitignore",
        ".env.example",
        "configs/default.toml",
        "configs/modal.toml",
        "configs/kaggle.toml",
        "configs/models.lock.json",
        "requirements/local.lock.txt",
        "requirements/modal.lock.txt",
        "requirements/kaggle.lock.txt",
    ):
        assert (root / rel).is_file(), f"Missing {rel}"

    default_cfg = load_toml_config(root / "configs/default.toml")
    assert default_cfg["project"]["upstream_commit"] == UPSTREAM_COMMIT
    lock = json.loads((root / "configs/models.lock.json").read_text(encoding="utf-8"))
    assert lock["upstream_commit"] == UPSTREAM_COMMIT
    assert set(lock["checkpoints"].keys()) >= {
        "detect_default",
        "detect_ctd_cuda",
        "ocr_48px_model",
        "ocr_48px_dict",
        "inpaint_lama_large",
    }
    for key, ckpt in lock["checkpoints"].items():
        assert len(ckpt["sha256"]) == 64, f"Invalid SHA-256 for {key}"
        assert ckpt["url"].startswith("https://"), f"Invalid URL for {key}"

    gitignore = (root / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".env", "upstream/", "output/", ".playwright-mcp/"):
        assert pattern in gitignore


def test_c2_natural_sort_and_unicode_windows_path(tmp_path: Path):
    names = ["page_10.png", "page_2.png", "page_1.png", "page_100.png"]
    assert sorted(names, key=natural_sort_key) == ["page_1.png", "page_2.png", "page_10.png", "page_100.png"]

    series_dir, _ = _make_sample_series(tmp_path, unicode_name=True)
    loaded = load_and_validate_chapter(series_dir, "chapter_1", verify_hashes=True)
    assert loaded.lore_text == ""
    assert [p.name for p in loaded.image_paths] == ["001.png", "002.png", "010.png"]
    assert verify_source_immutability(loaded) is True

    (series_dir / "lore.txt").write_text("Tsukushi -> cậu/tớ với Hinoka (ổn định)", encoding="utf-8")
    loaded2 = load_and_validate_chapter(series_dir, "chapter_1", verify_hashes=True)
    assert "cậu/tớ" in loaded2.lore_text


def test_c2_rejects_bad_hash_dimension_and_m1_a01_metadata(tmp_path: Path):
    series_dir, chapter_dir = _make_sample_series(tmp_path, unicode_name=False)
    ch_json_path = chapter_dir / "chapter.json"
    s_json_path = series_dir / "series.json"
    ch_data = json.loads(ch_json_path.read_text(encoding="utf-8"))
    s_data = json.loads(s_json_path.read_text(encoding="utf-8"))

    # Bad SHA-256
    bad_hash = json.loads(json.dumps(ch_data))
    bad_hash["assets"][0]["sha256"] = "0" * 64
    ch_json_path.write_text(json.dumps(bad_hash), encoding="utf-8")
    with pytest.raises(WorkspaceError, match="SHA-256 mismatch"):
        load_and_validate_chapter(series_dir, "chapter_1", verify_hashes=True)

    # Bad dimension
    bad_dim = json.loads(json.dumps(ch_data))
    bad_dim["assets"][0]["width"] = 999
    ch_json_path.write_text(json.dumps(bad_dim), encoding="utf-8")
    with pytest.raises(WorkspaceError, match="Dimension mismatch"):
        load_and_validate_chapter(series_dir, "chapter_1", verify_hashes=True)

    # Missing schema_version on chapter.json
    no_ver = json.loads(json.dumps(ch_data))
    del no_ver["schema_version"]
    ch_json_path.write_text(json.dumps(no_ver), encoding="utf-8")
    with pytest.raises(Exception, match="schema_version"):
        load_and_validate_chapter(series_dir, "chapter_1", verify_hashes=True)

    # Duplicate asset index
    dup_idx = json.loads(json.dumps(ch_data))
    dup_idx["assets"][1]["index"] = 0
    ch_json_path.write_text(json.dumps(dup_idx), encoding="utf-8")
    with pytest.raises(WorkspaceError, match="Duplicate asset index"):
        load_and_validate_chapter(series_dir, "chapter_1", verify_hashes=True)

    # Index order disagrees with natural sort
    bad_order = json.loads(json.dumps(ch_data))
    bad_order["assets"][0]["index"] = 2
    bad_order["assets"][2]["index"] = 0
    ch_json_path.write_text(json.dumps(bad_order), encoding="utf-8")
    with pytest.raises(WorkspaceError, match="natural filename sort order"):
        load_and_validate_chapter(series_dir, "chapter_1", verify_hashes=True)

    # Unsupported source language outside v1 5-language PoC
    bad_lang = json.loads(json.dumps(ch_data))
    bad_lang["language"] = "fr"
    ch_json_path.write_text(json.dumps(bad_lang), encoding="utf-8")
    with pytest.raises(WorkspaceError):
        load_and_validate_chapter(series_dir, "chapter_1", verify_hashes=True)

    # Restore valid chapter.json, then test missing schema_version & bad target_language on series.json
    ch_json_path.write_text(json.dumps(ch_data), encoding="utf-8")
    bad_tgt = json.loads(json.dumps(s_data))
    bad_tgt["target_language"] = "en"
    s_json_path.write_text(json.dumps(bad_tgt), encoding="utf-8")
    with pytest.raises(WorkspaceError, match="must normalize to 'VIN'"):
        load_and_validate_chapter(series_dir, "chapter_1", verify_hashes=True)

    no_s_ver = json.loads(json.dumps(s_data))
    del no_s_ver["schema_version"]
    s_json_path.write_text(json.dumps(no_s_ver), encoding="utf-8")
    with pytest.raises(Exception, match="schema_version"):
        load_and_validate_chapter(series_dir, "chapter_1", verify_hashes=True)


def test_c2_real_chapter_56_read_only():
    if not TEST_SERIES_DIR.is_dir():
        pytest.skip("Real test series folder not present")
    loaded = load_and_validate_chapter(TEST_SERIES_DIR, "chapter_56", verify_hashes=True)
    assert loaded.series.reading_direction == "rtl"
    assert loaded.chapter.language == "en"
    assert len(loaded.image_paths) == 14
    assert loaded.image_paths[0].name == "001.png"
    assert loaded.image_paths[-1].name == "014.png"
    assert verify_source_immutability(loaded) is True


def test_c3_immutability_path_traversal_and_windows_junction(tmp_path: Path):
    series_dir, chapter_dir = _make_sample_series(tmp_path, unicode_name=False)
    loaded = load_and_validate_chapter(series_dir, "chapter_1", verify_hashes=True)

    # Safe write inside output/
    out_file = resolve_output_path(series_dir, "chapter_1", "handoff", "req.json")
    written = atomic_write_text(series_dir, out_file, '{"ok": true}')
    assert written.read_text(encoding="utf-8") == '{"ok": true}'

    # Traversal attempts must raise PathSecurityError
    for bad in ("../chapters/chapter_1/001.png", "..\\escape.txt", "C:\\Windows\\System32\\x.txt", "a\x00b"):
        with pytest.raises(PathSecurityError):
            resolve_output_path(series_dir, bad)

    # Direct atomic write into chapters/ must be refused
    with pytest.raises(PathSecurityError):
        atomic_write_text(series_dir, chapter_dir / "hack.txt", "nope")

    # M1-A02: Windows NTFS junction for output/ pointing outside series_dir MUST be blocked
    if os.name == "nt":
        j_series, _ = _make_sample_series(tmp_path / "junction_case", unicode_name=False)
        outside = tmp_path / "outside_target"
        outside.mkdir()
        output_link = j_series / "output"
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(output_link), str(outside)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        try:
            with pytest.raises(PathSecurityError, match="symlink|junction"):
                resolve_output_path(j_series, "chapter_1", "leak.txt")
            with pytest.raises(PathSecurityError, match="symlink|junction"):
                atomic_write_text(j_series, output_link / "leak.txt", "escaped")
            assert not (outside / "leak.txt").exists()
        finally:
            subprocess.run(["cmd", "/c", "rmdir", str(output_link)], capture_output=True, check=False)

    # M1-A02: Full chapter snapshot catches edits to chapter.json and extra files
    assert verify_source_immutability(loaded) is True
    ch_json = chapter_dir / "chapter.json"
    orig_ch = ch_json.read_text(encoding="utf-8")
    ch_json.write_text(orig_ch + " ", encoding="utf-8")
    assert verify_source_immutability(loaded) is False
    ch_json.write_text(orig_ch, encoding="utf-8")
    assert verify_source_immutability(loaded) is True

    extra = chapter_dir / "extra.tmp"
    extra.write_text("oops", encoding="utf-8")
    assert verify_source_immutability(loaded) is False
    extra.unlink()
    assert verify_source_immutability(loaded) is True


def test_c4_credentials_scoping_allowlist_and_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_modal_id = "ak-" + "FAKE_MODAL_ID_1234567890"
    fake_modal_sec = "as-" + "FAKE_MODAL_SECRET_1234567890"
    fake_kaggle_key = "KGAT_" + "FAKE_KAGGLE_KEY_1234567890123456"
    fake_hf = "hf_" + "FAKE_TOKEN_12345678901234567890"
    fake_hf_alt = "hf_" + "DIFFERENT_999999999999999999"

    k_m_id = "MODAL_TOKEN_" + "ID"
    k_m_sec = "MODAL_TOKEN_" + "SECRET"
    k_k_key = "KAGGLE_" + "KEY"
    k_hf = "HF_" + "TOKEN"
    k_hf_alias = "HUGGING_FACE_ACCESS_" + "TOKEN"

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join([
            "MODAL_PROFILE=codevoicainay",
            f"{k_m_id}={fake_modal_id}",
            f"{k_m_sec}={fake_modal_sec}",
            "KAGGLE_USERNAME=hipbiquang",
            f"{k_k_key}={fake_kaggle_key}",
            f"{k_hf}={fake_hf}",
            f"{k_hf_alias}={fake_hf}",
        ]),
        encoding="utf-8",
    )

    for k in KNOWN_ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PYTHONPATH", "C:\\should_not_leak")

    flags = load_kannimy_env(env_file, override=True)
    assert set(flags.keys()) == set(KNOWN_ENV_KEYS)
    assert len(flags) == 14
    assert flags["MODAL_TOKEN_ID"] is True
    assert flags["KAGGLE_KEY"] is True
    assert flags["HF_TOKEN"] is True
    assert all(isinstance(v, bool) for v in flags.values())

    # Scoped subprocess envs isolate cross-provider secrets AND drop host PYTHONPATH
    modal_env = build_provider_env("modal", os.environ)
    assert modal_env["MODAL_TOKEN_ID"] == fake_modal_id
    assert "KAGGLE_KEY" not in modal_env
    assert "HF_TOKEN" not in modal_env
    assert "PYTHONPATH" not in modal_env

    kaggle_env = build_provider_env("kaggle", os.environ)
    assert kaggle_env["KAGGLE_KEY"] == fake_kaggle_key
    assert "MODAL_TOKEN_SECRET" not in kaggle_env
    assert "HF_TOKEN" not in kaggle_env

    hf_env = build_provider_env("huggingface", os.environ)
    assert hf_env["HF_TOKEN"] == fake_hf
    assert "MODAL_TOKEN_SECRET" not in hf_env
    assert "KAGGLE_KEY" not in hf_env

    # M1-A03: Strict allowlist on extra_env rejects disallowed/lowercase cross-provider keys
    for disallowed_key in ("KAGGLE_API_TOKEN", "hf_token", "KAGGLE_KEY", "PYTHONPATH", "RANDOM_SECRET"):
        with pytest.raises(CredentialError, match="disallowed env key"):
            build_provider_env("modal", os.environ, extra_env={disallowed_key: "x"})

    # Safe extra_env allowed & normalized uppercase
    safe_modal_env = build_provider_env("modal", os.environ, extra_env={"kannimy_job_id": "job-123"})
    assert safe_modal_env["KANNIMY_JOB_ID"] == "job-123"

    # HF alias conflict detected (including case variants)
    with pytest.raises(CredentialError, match="Conflicting values"):
        resolve_hf_token({k_hf: fake_hf, k_hf_alias: fake_hf_alt})

    # Redaction strips secrets from strings and dicts
    leaked = f"err modal={fake_modal_sec} kaggle={fake_kaggle_key} hf={fake_hf}"
    cleaned = redact_secrets(leaked, os.environ)
    assert fake_modal_sec not in cleaned
    assert fake_kaggle_key not in cleaned
    assert fake_hf not in cleaned

    sanitized = redact_mapping({"HF_TOKEN": fake_hf, "custom_api_token": "secret123", "nested": {"msg": leaked}}, os.environ)
    assert sanitized["HF_TOKEN"] == "[REDACTED]"
    assert sanitized["custom_api_token"] == "[REDACTED]"
    assert fake_hf not in sanitized["nested"]["msg"]
    assert len(credential_presence_report(os.environ)) == 14
