"""Security tests for path guards and isolated subprocess execution (C6)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import pytest

from kannimy_uploader.backends.subprocess_runner import (
    build_sanitized_env,
    parse_strict_json_object,
    redact_secrets,
    resolve_executable,
    run_isolated_subprocess,
)
from kannimy_uploader.errors import (
    BackendParseError,
    BinaryNotFoundError,
    PathSecurityError,
    SubprocessTimeoutError,
)
from kannimy_uploader.paths import (
    ensure_contained_path,
    ensure_contained_relative,
    resolve_output_subpath,
    validate_safe_namespace,
    validate_safe_single_segment,
)


@pytest.mark.parametrize("bad", ["", ".", "..", "a/b", "a\\b", "C:foo", "CON", "NUL.txt", "file.", "file ", "a\x00b", "lead "])
def test_validate_safe_single_segment_rejects_unsafe(bad: str) -> None:
    with pytest.raises(PathSecurityError):
        validate_safe_single_segment(bad)


def test_validate_safe_namespace_and_relative_paths(tmp_path: Path) -> None:
    assert validate_safe_namespace("modal_multi_v2") == "modal_multi_v2"
    with pytest.raises(PathSecurityError):
        validate_safe_namespace("../evil")
    with pytest.raises(PathSecurityError):
        ensure_contained_relative(tmp_path, "../escape.png")
    with pytest.raises(PathSecurityError):
        ensure_contained_relative(tmp_path, "sub\\cover.png")
    with pytest.raises(PathSecurityError):
        ensure_contained_relative(tmp_path, "/etc/passwd")
    assert ensure_contained_relative(tmp_path, "assets/cover.png") == (tmp_path / "assets" / "cover.png").resolve()


def test_resolve_output_subpath_blocks_chapters_escape(tmp_path: Path) -> None:
    (tmp_path / "chapters").mkdir()
    (tmp_path / "output").mkdir()
    p = resolve_output_subpath(tmp_path, "chapter_01", "modal_v1", "uploads")
    assert p == (tmp_path / "output" / "chapter_01" / "modal_v1" / "uploads").resolve()
    with pytest.raises(PathSecurityError):
        resolve_output_subpath(tmp_path, "..", "chapters", "chapter_01")


def test_ensure_contained_path_blocks_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    base = tmp_path / "base"
    base.mkdir()
    link = base / "link.txt"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("OS does not permit creating symlinks without elevation.")
    with pytest.raises(PathSecurityError):
        ensure_contained_path(base, "link.txt")


def test_sanitized_env_blocks_secrets_and_allows_scoped_key() -> None:
    dirty = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "MODAL_TOKEN_ID": "ak-secret-1234",
        "MODAL_TOKEN_SECRET": "as-secret-5678",
        "KAGGLE_KEY": "kg-secret",
        "HF_TOKEN": "hf_secret",
        "OPENAI_API_KEY": "sk-secret",
        "COMI_INGEST_KEY": "ingest-secret-xyz",
    }
    base_clean = build_sanitized_env(base_env=dirty)
    for forbidden in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "KAGGLE_KEY", "HF_TOKEN", "OPENAI_API_KEY", "COMI_INGEST_KEY"):
        assert forbidden not in base_clean

    scoped = build_sanitized_env(base_env=dirty, allowed_extra_keys=("COMI_INGEST_KEY",))
    assert scoped["COMI_INGEST_KEY"] == "ingest-secret-xyz"
    assert "MODAL_TOKEN_ID" not in scoped
    assert "HF_TOKEN" not in scoped


def test_redact_secrets_masks_values_and_headers() -> None:
    msg = "Failed X-Ingest-Key: my-super-secret-value Authorization: Bearer abc.def.ghi token=tok12345"
    redacted = redact_secrets(msg, extra_secrets=("my-super-secret-value",))
    assert "my-super-secret-value" not in redacted
    assert "abc.def.ghi" not in redacted
    assert "tok12345" not in redacted
    assert "[REDACTED]" in redacted


def test_resolve_executable_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(BinaryNotFoundError):
        resolve_executable(
            "nonexistent-cli-xyz",
            env_override_var="KANNIMY_COMIREAD_BIN",
            base_env={"KANNIMY_COMIREAD_BIN": str(tmp_path / "missing.exe"), "PATH": os.environ.get("PATH", "")},
        )
    if sys.platform == "win32":
        bat = tmp_path / "wrapper.cmd"
        bat.write_text("@echo off\r\n", encoding="utf-8")
        with pytest.raises(BinaryNotFoundError):
            resolve_executable(
                "comiread-cli",
                env_override_var="KANNIMY_COMIREAD_BIN",
                base_env={"KANNIMY_COMIREAD_BIN": str(bat), "PATH": ""},
            )


def test_parse_strict_json_object_rejects_dups_and_arrays() -> None:
    assert parse_strict_json_object('{"ok": true}') == {"ok": True}
    with pytest.raises(BackendParseError):
        parse_strict_json_object('{"ok": true, "ok": false}')
    with pytest.raises(BackendParseError):
        parse_strict_json_object("[1, 2, 3]")
    with pytest.raises(BackendParseError):
        parse_strict_json_object("")


def test_isolated_subprocess_truncation_and_timeout() -> None:
    py = Path(sys.executable)
    env = build_sanitized_env()
    out = run_isolated_subprocess(
        py,
        ["-c", "import sys; sys.stdout.write('A' * 50000); sys.stderr.write('E' * 20000)"],
        env=env,
        timeout_s=10.0,
        max_stdout_bytes=4096,
        max_stderr_bytes=1024,
    )
    assert out.returncode == 0
    assert out.stdout_truncated is True
    assert out.stderr_truncated is True
    assert len(out.stdout) == 4096
    assert len(out.stderr) == 1024

    with pytest.raises(SubprocessTimeoutError):
        run_isolated_subprocess(py, ["-c", "import time; time.sleep(30)"], env=env, timeout_s=0.5)
