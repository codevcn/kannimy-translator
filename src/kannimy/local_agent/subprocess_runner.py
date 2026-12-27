"""Safe isolated subprocess runner for local AI CLI translation adapters (TR-06).

Security and reliability guarantees:
- shell=False always; argv is validated as a list of strings (never a shell command string).
- Whole-element placeholders only; no placeholder allowed in argv[0]; no prompt text in argv.
- On Windows, refuses .cmd/.bat/.ps1 batch execution (Python executes batch files via cmd.exe).
  Generic commands require real .exe/.com binaries; Codex preset resolves official npm installs
  to native codex.exe or node.exe + bin/codex.js directly.
- Environment built strictly from an allowlist (never copies os.environ wholesale).
  Case-insensitive denylist ALWAYS overrides pass_env.
- Single finite deadline across the entire attempt, concurrent stdin/stdout/stderr handling,
  live output-byte caps (including polled output-file mode and symlink/reparse rejection),
  and real process-tree cleanup (Windows Job Object KILL_ON_JOB_CLOSE; POSIX process group).
- Isolated per-attempt temp working directory; never claims OS-level filesystem sandboxing for
  arbitrary user-configured executables (GenericCmdAdapter runs trusted user executables).
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from ..config import redact_secrets
from ..workspace import _is_reparse_point

DEFAULT_TIMEOUT_S = 300.0
DEFAULT_MAX_OUTPUT_BYTES = 4 * 1024 * 1024  # 4 MiB
_PIPE_READ_CHUNK = 65536
_POST_EXIT_PIPE_GRACE_S = 1.0
_MAX_STDERR_SNIPPET = 600

ALLOWED_PLACEHOLDERS = frozenset({
    "{prompt_file}",
    "{request_file}",
    "{output_file}",
    "{request_id}",
    "{chapter_id}",
    "{chunk_index}",
    "{total_chunks}",
})
_PLACEHOLDER_TOKEN_RE = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*\}")

# Minimal OS/runtime environment allowlist (case-normalized uppercase).
# Built fresh — never copies os.environ and subtracts keys.
BASE_SAFE_ENV_KEYS = frozenset({
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "TEMP",
    "TMP",
    "TMPDIR",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "HOME",
    "LOCALAPPDATA",
    "APPDATA",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "LANG",
    "LC_ALL",
    "PYTHONUTF8",
    "PYTHONIOENCODING",
    "CODEX_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
})

# Absolute denylist (case-insensitive) — ALWAYS overrides pass_env.
DENY_ENV_EXACT = frozenset({
    "PYTHONPATH",
    "PYTHONHOME",
    "NODE_OPTIONS",
    "NODE_PATH",
    "BASH_ENV",
    "ENV",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "HF_TOKEN",
    "HUGGING_FACE_ACCESS_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
})
DENY_ENV_PREFIXES = (
    "MODAL_",
    "KAGGLE_",
    "DYLD_",
    "HUGGING_FACE_",
    "HUGGINGFACE_",
)

_WINDOWS_SAFE_EXTS = (".exe", ".com")
_WINDOWS_BATCH_EXTS = (".cmd", ".bat", ".ps1")
_SECRET_HINT_RE = re.compile(r"(TOKEN|SECRET|KEY|PASSWORD|CREDENTIAL|AUTH)", re.IGNORECASE)


def validate_timeout_s(timeout_s: float) -> float:
    """Validate timeout_s is a finite positive number (rejects bool, NaN, +/-inf, <= 0)."""
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
        raise ValueError(f"timeout_s must be a finite positive number, got {timeout_s!r}.")
    val = float(timeout_s)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}.")
    return val


def validate_max_output_bytes(max_output_bytes: int) -> int:
    """Validate max_output_bytes is a positive int (rejects bool and <= 0)."""
    if isinstance(max_output_bytes, bool) or not isinstance(max_output_bytes, int) or max_output_bytes <= 0:
        raise ValueError(f"max_output_bytes must be a positive integer, got {max_output_bytes!r}.")
    return max_output_bytes


def redact_cli_text(
    text: str,
    *,
    env_for_redaction: Mapping[str, str] | None = None,
    pass_env: Sequence[str] = (),
) -> str:
    """
    Unified secret redaction covering config SECRET_ENV_KEYS, token patterns, and pass_env secret keys.

    Handles short pass_env credentials (< 6 chars) by replacing the entire diagnostic string when a
    short credential value appears, avoiding both leaks and noisy single-character over-redaction.
    """
    source = env_for_redaction if env_for_redaction is not None else os.environ
    out = redact_secrets(str(text), source)
    pass_set = {str(k).strip().upper() for k in pass_env if str(k).strip()}
    if not pass_set:
        return out
    long_secrets: list[str] = []
    short_secrets: list[str] = []
    for k, v in source.items():
        k_up = str(k).upper()
        if k_up in pass_set and _SECRET_HINT_RE.search(k_up):
            s = str(v).strip()
            if not s:
                continue
            if len(s) >= 6:
                long_secrets.append(s)
            else:
                short_secrets.append(s)
    for sec in sorted(set(long_secrets), key=len, reverse=True):
        if sec in out:
            out = out.replace(sec, "[REDACTED]")
    for sec in sorted(set(short_secrets), key=len, reverse=True):
        if sec in out:
            return "[REDACTED: diagnostic contained short pass_env secret]"
    return out


class SubprocessRunnerError(RuntimeError):
    """Base error for safe subprocess runner failures."""


class SubprocessSecurityError(SubprocessRunnerError):
    """Raised when command, executable, env, or output path violates security policy."""


class ExecutableNotFoundError(SubprocessRunnerError):
    """Raised when the configured executable cannot be safely located."""


class SubprocessTimeoutError(SubprocessRunnerError):
    """Raised when a subprocess exceeds its single finite attempt deadline."""


class OutputLimitExceededError(SubprocessRunnerError):
    """Raised when stdout, stderr, or output file exceeds max_output_bytes."""


class SubprocessExitError(SubprocessRunnerError):
    """Raised when a subprocess exits with a non-zero return code."""

    def __init__(self, message: str, *, returncode: int, stderr_excerpt: str = "") -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr_excerpt = stderr_excerpt


@dataclass(frozen=True)
class SubprocessResult:
    returncode: int
    stdout_bytes: bytes
    stderr_bytes: bytes
    output_text: str
    elapsed_s: float
    cleanup_mechanism: str  # "none" | "win_job_object" | "win_taskkill_fallback" | "posix_pgid"
    pipe_forced_closed: bool = False


def is_denied_env_key(key: str) -> bool:
    """Return True if env variable name is strictly forbidden for AI CLI subprocesses."""
    up = str(key).strip().upper()
    if not up:
        return True
    if up in DENY_ENV_EXACT:
        return True
    return any(up.startswith(prefix) for prefix in DENY_ENV_PREFIXES)


def build_cli_env(
    *,
    base_env: Mapping[str, str] | None = None,
    pass_env: Sequence[str] = (),
) -> tuple[dict[str, str], list[str]]:
    """
    Construct a minimal subprocess env strictly from an allowlist.

    Denylist ALWAYS overrides pass_env (raises SubprocessSecurityError when a caller
    explicitly requests a denied key). Returns `(env_dict, sorted_allowed_key_names)`.
    Never logs or returns secret values in metadata.
    """
    source_raw = base_env if base_env is not None else os.environ
    source: dict[str, str] = {}
    for k, v in source_raw.items():
        if not k or v is None:
            continue
        source[str(k).upper()] = str(v)

    env: dict[str, str] = {}
    for key in sorted(BASE_SAFE_ENV_KEYS):
        if is_denied_env_key(key):
            continue
        if key in source:
            env[key] = source[key]

    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    for raw_key in pass_env:
        key_clean = str(raw_key).strip()
        if not key_clean:
            raise SubprocessSecurityError("Empty env key in pass_env is not allowed.")
        key_up = key_clean.upper()
        if not re.match(r"^[A-Z_][A-Z0-9_]*$", key_up):
            raise SubprocessSecurityError(f"Invalid env variable name in pass_env: {raw_key!r}")
        if is_denied_env_key(key_up):
            raise SubprocessSecurityError(
                f"Refusing to pass denied env variable '{key_clean}' to AI CLI subprocess."
            )
        if key_up in source:
            env[key_up] = source[key_up]

    return env, sorted(env.keys())


def _split_clean_path_entries(path_value: str) -> list[Path]:
    """Split PATH while excluding empty or relative entries (never search cwd/series_dir)."""
    entries: list[Path] = []
    for raw in path_value.split(os.pathsep):
        cleaned = raw.strip().strip('"')
        if not cleaned or cleaned in (".", ".."):
            continue
        p = Path(cleaned)
        if not p.is_absolute():
            continue
        entries.append(p)
    return entries


def _validate_resolved_executable(path: Path, *, is_windows: bool, source_label: str = "") -> Path:
    """
    Re-validate a canonical resolved executable target (prevents symlink/junction bypass such as
    safe.exe -> unsafe.cmd). Applies uniformly to explicit paths, PATH lookup, and Codex resolvers.
    """
    label = f" (from '{source_label}')" if source_label else ""
    if not path.exists() or not path.is_file():
        raise ExecutableNotFoundError(f"Executable not found: {path}{label}")
    if is_windows:
        ext = path.suffix.lower()
        if ext in _WINDOWS_BATCH_EXTS:
            raise SubprocessSecurityError(
                f"Refusing unsafe Windows batch/script target '{path.name}' ({ext}){label}. "
                "Python invokes .cmd/.bat via cmd.exe even with shell=False, allowing argument shell interpretation. "
                "Configure a real .exe directly (for example: ['node.exe', 'C:/.../tool.js'] or ['python.exe', 'C:/.../agent.py'])."
            )
        if ext not in _WINDOWS_SAFE_EXTS:
            raise SubprocessSecurityError(
                f"Unsupported Windows executable extension '{ext or '(none)'}' for '{path}'{label}. "
                "Expected a native .exe or .com executable."
            )
    else:
        if not os.access(path, os.X_OK):
            raise ExecutableNotFoundError(f"File is not executable: {path}{label}")
    return path


def _check_explicit_executable(candidate: Path, *, is_windows: bool) -> Path:
    if not candidate.exists() or not candidate.is_file():
        raise ExecutableNotFoundError(f"Executable not found: {candidate}")
    if is_windows:
        ext = candidate.suffix.lower()
        if ext in _WINDOWS_BATCH_EXTS:
            raise SubprocessSecurityError(
                f"Refusing unsafe Windows batch/script executable '{candidate.name}' ({ext}). "
                "Python invokes .cmd/.bat via cmd.exe even with shell=False, allowing argument shell interpretation. "
                "Configure a real .exe directly (for example: ['node.exe', 'C:/.../tool.js'] or ['python.exe', 'C:/.../agent.py'])."
            )
        if ext not in _WINDOWS_SAFE_EXTS:
            raise SubprocessSecurityError(
                f"Unsupported Windows executable extension '{ext or '(none)'}' for '{candidate}'. "
                "Expected a native .exe or .com executable."
            )
    else:
        if not os.access(candidate, os.X_OK):
            raise ExecutableNotFoundError(f"File is not executable: {candidate}")
    return _validate_resolved_executable(candidate.resolve(), is_windows=is_windows, source_label=str(candidate))


def resolve_executable(
    exe: str,
    *,
    env: Mapping[str, str] | None = None,
    is_windows: bool | None = None,
) -> Path:
    """
    Resolve an executable safely without searching cwd or untrusted directories.

    On Windows, only .exe and .com are accepted; .cmd/.bat/.ps1 fail closed.
    """
    win = (os.name == "nt") if is_windows is None else bool(is_windows)
    raw = str(exe or "").strip()
    if not raw or "\x00" in raw:
        raise SubprocessSecurityError(f"Invalid executable specification: {exe!r}")

    has_sep = ("/" in raw) or ("\\" in raw) or (win and len(raw) >= 2 and raw[1] == ":")
    if has_sep:
        p = Path(raw)
        if not p.is_absolute():
            raise SubprocessSecurityError(
                f"Relative executable paths are rejected for safety: {exe!r}. Use an absolute path or bare command name."
            )
        return _check_explicit_executable(p, is_windows=win)

    env_map = env if env is not None else os.environ
    path_val = ""
    for k, v in env_map.items():
        if str(k).upper() == "PATH":
            path_val = str(v)
            break
    dirs = _split_clean_path_entries(path_val)
    if not dirs:
        raise ExecutableNotFoundError(f"Cannot resolve '{raw}': PATH has no absolute directories.")

    if win:
        raw_ext = Path(raw).suffix.lower()
        if raw_ext in _WINDOWS_BATCH_EXTS:
            raise SubprocessSecurityError(
                f"Refusing unsafe Windows batch/script executable '{raw}'. "
                "Configure a native .exe (e.g. node.exe + script.js or python.exe + script.py)."
            )
        saw_batch: Path | None = None
        exts = (raw_ext,) if raw_ext in _WINDOWS_SAFE_EXTS else _WINDOWS_SAFE_EXTS
        stem = raw if raw_ext in _WINDOWS_SAFE_EXTS else raw
        for d in dirs:
            for ext in exts:
                name = stem if raw_ext in _WINDOWS_SAFE_EXTS else f"{stem}{ext}"
                cand = d / name
                if cand.is_file():
                    return _validate_resolved_executable(cand.resolve(), is_windows=True, source_label=str(cand))
            if saw_batch is None and raw_ext not in _WINDOWS_SAFE_EXTS:
                for bext in _WINDOWS_BATCH_EXTS:
                    bc = d / f"{raw}{bext}"
                    if bc.is_file():
                        saw_batch = bc
                        break
        if saw_batch is not None:
            raise SubprocessSecurityError(
                f"Found only unsafe Windows batch/script shim '{saw_batch}' for '{raw}'. "
                "Python invokes .cmd/.bat via cmd.exe even with shell=False. "
                "Configure the real .exe (or ['node.exe', 'C:/.../entrypoint.js'] / ['python.exe', 'C:/.../agent.py'])."
            )
        raise ExecutableNotFoundError(f"Executable '{raw}' (.exe/.com) not found in PATH.")

    for d in dirs:
        cand = d / raw
        if cand.is_file() and os.access(cand, os.X_OK):
            return _validate_resolved_executable(cand.resolve(), is_windows=False, source_label=str(cand))
    raise ExecutableNotFoundError(f"Executable '{raw}' not found in PATH.")


def _windows_codex_target_pairs(machine: str | None = None) -> tuple[tuple[str, str], ...]:
    mach = (machine or platform.machine() or "").lower()
    if "arm" in mach or "aarch64" in mach:
        return (
            ("codex-win32-arm64", "aarch64-pc-windows-msvc"),
            ("codex-win32-x64", "x86_64-pc-windows-msvc"),
        )
    return (("codex-win32-x64", "x86_64-pc-windows-msvc"),)


def resolve_codex_argv(
    *,
    explicit_exe: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    is_windows: bool | None = None,
    machine: str | None = None,
) -> list[str]:
    """
    Resolve the Codex CLI prefix argv safely (never invoking codex.cmd / cmd.exe).

    If explicit_exe is supplied, validates it strictly with NO silent fallback.
    On Windows, inspects npm @openai/codex layout next to codex.cmd/codex shims:
      1. Native vendor `codex.exe` (preferred — zero Node wrapper, zero shell).
      2. Official `node.exe` + `node_modules/@openai/codex/bin/codex.js`.
    """
    win = (os.name == "nt") if is_windows is None else bool(is_windows)
    env_map = env if env is not None else os.environ

    if explicit_exe is not None:
        p = Path(explicit_exe)
        if not p.is_absolute():
            raise SubprocessSecurityError(
                f"Explicit codex executable path must be absolute: {explicit_exe!r}"
            )
        return [str(_check_explicit_executable(p, is_windows=win))]

    if not win:
        return [str(resolve_executable("codex", env=env_map, is_windows=False))]

    # 1. Prefer real native codex.exe / codex.com on PATH.
    path_val = ""
    for k, v in env_map.items():
        if str(k).upper() == "PATH":
            path_val = str(v)
            break
    dirs = _split_clean_path_entries(path_val)
    for d in dirs:
        for ext in _WINDOWS_SAFE_EXTS:
            cand = d / f"codex{ext}"
            if cand.is_file():
                return [str(_validate_resolved_executable(cand.resolve(), is_windows=True, source_label=str(cand)))]

    # 2. Inspect npm @openai/codex layout alongside codex.cmd / codex shim dirs.
    targets = _windows_codex_target_pairs(machine)
    for d in dirs:
        has_shim = (d / "codex.cmd").is_file() or (d / "codex").is_file()
        pkg_root = d / "node_modules" / "@openai" / "codex"
        if not (has_shim and pkg_root.is_dir()):
            continue
        for pkg_name, triple in targets:
            candidates = (
                pkg_root / "node_modules" / "@openai" / pkg_name / "vendor" / triple / "bin" / "codex.exe",
                pkg_root / "vendor" / triple / "bin" / "codex.exe",
            )
            for native in candidates:
                if native.is_file():
                    return [str(_validate_resolved_executable(native.resolve(), is_windows=True, source_label=str(native)))]
        codex_js = pkg_root / "bin" / "codex.js"
        if codex_js.is_file():
            sibling_node = d / "node.exe"
            if sibling_node.is_file():
                return [
                    str(_validate_resolved_executable(sibling_node.resolve(), is_windows=True, source_label=str(sibling_node))),
                    str(codex_js.resolve()),
                ]
            node_exe = resolve_executable("node", env=env_map, is_windows=True)
            return [str(node_exe), str(codex_js.resolve())]

    raise ExecutableNotFoundError(
        "Could not resolve a safe Codex executable (native codex.exe or node.exe + @openai/codex/bin/codex.js). "
        "Pass --codex-exe <absolute path to codex.exe> or ensure @openai/codex is installed via npm."
    )


def validate_argv_template(argv: Sequence[str]) -> list[str]:
    """Validate an argv template list (no shell string, whole-element placeholders only, none in argv[0])."""
    if not isinstance(argv, (list, tuple)) or not argv:
        raise SubprocessSecurityError("Command template must be a non-empty JSON list of strings.")
    cleaned: list[str] = []
    for idx, item in enumerate(argv):
        if not isinstance(item, str):
            raise SubprocessSecurityError(f"Command argv[{idx}] must be a string, got {type(item).__name__}.")
        if "\x00" in item:
            raise SubprocessSecurityError(f"Command argv[{idx}] contains forbidden NUL byte.")
        if idx == 0:
            if not item.strip():
                raise SubprocessSecurityError("Command argv[0] cannot be empty.")
            if _PLACEHOLDER_TOKEN_RE.search(item):
                raise SubprocessSecurityError("Placeholders are forbidden in argv[0].")
        else:
            if item in ALLOWED_PLACEHOLDERS:
                pass
            elif _PLACEHOLDER_TOKEN_RE.search(item):
                raise SubprocessSecurityError(
                    f"Unsupported or partial placeholder in argv[{idx}]: {item!r}. "
                    f"Placeholders must occupy an entire argv element and be one of: {sorted(ALLOWED_PLACEHOLDERS)}."
                )
        cleaned.append(item)
    return cleaned


def load_cmd_file(cmd_file: str | Path) -> list[str]:
    """Load and validate an argv JSON file (must be a non-empty list of strings)."""
    p = Path(cmd_file)
    if not p.is_file():
        raise FileNotFoundError(f"Command config file not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SubprocessSecurityError(f"Invalid JSON in --cmd-file ({p}): {exc}") from exc
    if not isinstance(raw, list):
        raise SubprocessSecurityError(
            f"--cmd-file ({p}) must contain a JSON array of strings (argv list), not {type(raw).__name__}."
        )
    return validate_argv_template(raw)


def render_argv(
    argv_template: Sequence[str],
    placeholders: Mapping[str, str],
    *,
    input_mode: str,
    output_mode: str,
) -> list[str]:
    """Substitute whole-element placeholders safely without string interpolation."""
    validated = validate_argv_template(argv_template)
    rendered: list[str] = []
    for idx, item in enumerate(validated):
        if item in ALLOWED_PLACEHOLDERS:
            if item == "{prompt_file}" and input_mode != "file":
                raise SubprocessSecurityError(
                    "Placeholder '{prompt_file}' requires input_mode='file'."
                )
            if item == "{output_file}" and output_mode != "file":
                raise SubprocessSecurityError(
                    "Placeholder '{output_file}' requires output_mode='file'."
                )
            val = placeholders.get(item)
            if val is None or not str(val):
                raise SubprocessSecurityError(f"Missing value for placeholder {item} at argv[{idx}].")
            rendered.append(str(val))
        else:
            rendered.append(item)
    return rendered


# --- Windows Job Object process-tree lifecycle management ---

if os.name == "nt":
    from ctypes import wintypes

    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _JOB_OBJECT_EXTENDED_LIMIT_INFO = 9
    _CREATE_SUSPENDED = 0x00000004
    _CREATE_NEW_PROCESS_GROUP = 0x00000200
    _TH32CS_SNAPTHREAD = 0x00000004
    _THREAD_SUSPEND_RESUME = 0x0002
    _INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _THREADENTRY32(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ThreadID", wintypes.DWORD),
            ("th32OwnerProcessID", wintypes.DWORD),
            ("tpBasePri", wintypes.LONG),
            ("tpDeltaPri", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    _kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _kernel32.Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(_THREADENTRY32)]
    _kernel32.Thread32First.restype = wintypes.BOOL
    _kernel32.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(_THREADENTRY32)]
    _kernel32.Thread32Next.restype = wintypes.BOOL
    _kernel32.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenThread.restype = wintypes.HANDLE
    _kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
    _kernel32.ResumeThread.restype = wintypes.DWORD

    class _WindowsJobObject:
        """Win32 Job Object configured with KILL_ON_JOB_CLOSE for deterministic tree cleanup."""

        def __init__(self) -> None:
            handle = _kernel32.CreateJobObjectW(None, None)
            if not handle:
                raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
            self._handle: int | None = int(handle)
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = _kernel32.SetInformationJobObject(
                self._handle,
                _JOB_OBJECT_EXTENDED_LIMIT_INFO,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                err = ctypes.get_last_error()
                self.close()
                raise OSError(err, "SetInformationJobObject failed")

        def assign_process(self, proc_handle: int) -> None:
            if self._handle is None:
                raise RuntimeError("Job Object already closed.")
            if not _kernel32.AssignProcessToJobObject(self._handle, proc_handle):
                raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject failed")

        def terminate(self, exit_code: int = 1) -> bool:
            if self._handle is None:
                return False
            return bool(_kernel32.TerminateJobObject(self._handle, exit_code))

        def close(self) -> None:
            if self._handle is not None:
                h = self._handle
                self._handle = None
                _kernel32.CloseHandle(h)

    def _resume_process_threads(pid: int) -> int:
        snap = _kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPTHREAD, 0)
        if not snap or snap == _INVALID_HANDLE_VALUE:
            raise OSError(ctypes.get_last_error(), "CreateToolhelp32Snapshot failed")
        resumed = 0
        try:
            entry = _THREADENTRY32()
            entry.dwSize = ctypes.sizeof(_THREADENTRY32)
            ok = _kernel32.Thread32First(snap, ctypes.byref(entry))
            while ok:
                if entry.th32OwnerProcessID == pid:
                    th = _kernel32.OpenThread(_THREAD_SUSPEND_RESUME, False, entry.th32ThreadID)
                    if th:
                        try:
                            prev = _kernel32.ResumeThread(th)
                            if prev != 0xFFFFFFFF:
                                resumed += 1
                        finally:
                            _kernel32.CloseHandle(th)
                ok = _kernel32.Thread32Next(snap, ctypes.byref(entry))
        finally:
            _kernel32.CloseHandle(snap)
        if resumed == 0:
            raise OSError(f"Failed to resume suspended process threads for PID {pid}")
        return resumed

    def _taskkill_fallback(pid: int) -> None:
        taskkill = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "taskkill.exe"
        exe = str(taskkill) if taskkill.is_file() else "taskkill.exe"
        try:
            subprocess.run(
                [exe, "/T", "/F", "/PID", str(pid)],
                capture_output=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass


def _safe_rmtree(path: Path, *, retries: int = 5) -> None:
    for attempt in range(retries):
        try:
            if path.exists():
                shutil.rmtree(path)
            return
        except OSError:
            if attempt + 1 < retries:
                time.sleep(0.05)


def _check_safe_output_file(path: Path, *, max_bytes: int) -> None:
    if path.exists() or path.is_symlink() or (os.name == "nt" and hasattr(path, "is_junction") and path.is_junction()):
        if _is_reparse_point(path):
            raise SubprocessSecurityError(f"Refusing symlink/reparse point output file: {path}")
        if not path.is_file():
            raise SubprocessSecurityError(f"Output path is not a regular file: {path}")
        size = path.stat().st_size
        if size > max_bytes:
            raise OutputLimitExceededError(
                f"Subprocess output file exceeded max_output_bytes ({size} > {max_bytes})."
            )


def _bounded_read_file(path: Path, *, max_bytes: int) -> bytes:
    _check_safe_output_file(path, max_bytes=max_bytes)
    with path.open("rb") as fh:
        data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise OutputLimitExceededError(
            f"Subprocess output file exceeded max_output_bytes ({len(data)} > {max_bytes})."
        )
    return data


def _format_stderr_excerpt(
    stderr_bytes: bytes,
    *,
    env_for_redaction: Mapping[str, str],
    pass_env: Sequence[str] = (),
) -> str:
    if not stderr_bytes:
        return ""
    text = stderr_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    redacted = redact_cli_text(text, env_for_redaction=env_for_redaction, pass_env=pass_env)
    if len(redacted) > _MAX_STDERR_SNIPPET:
        return redacted[:_MAX_STDERR_SNIPPET] + "..."
    return redacted


def _terminate_suspended_windows_process(proc: subprocess.Popen[bytes], job: _WindowsJobObject | None) -> None:
    """Terminate and reap a suspended Windows subprocess when Job Object assignment fails."""
    if job is not None:
        try:
            job.terminate(1)
        except OSError:
            pass
        job.close()
    try:
        proc.terminate()
    except OSError:
        pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        _taskkill_fallback(proc.pid)
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
    for pipe in (proc.stdin, proc.stdout, proc.stderr):
        if pipe is not None:
            try:
                pipe.close()
            except (OSError, ValueError):
                pass


def run_isolated_subprocess(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: Path,
    stdin_text: str | None = None,
    output_mode: str = "stdout",
    output_file: Path | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    secret_env_for_redaction: Mapping[str, str] | None = None,
    pass_env: Sequence[str] = (),
) -> SubprocessResult:
    """
    Execute a pre-resolved argv with shell=False in an isolated cwd, bounded by a single deadline.

    Reads stdout/stderr concurrently while writing stdin, enforces live byte caps on stdout/stderr
    and polled output_file, cleans up entire descendant process trees on timeout/overflow/exit,
    fails closed if Windows Job Object setup fails, and always terminates POSIX process groups
    before closing buffered pipes. Uses strict UTF-8 decoding for response payloads.
    """
    timeout_val = validate_timeout_s(timeout_s)
    max_bytes = validate_max_output_bytes(max_output_bytes)
    if output_mode not in ("stdout", "file"):
        raise ValueError(f"Unsupported output_mode: {output_mode!r}")
    if output_mode == "file" and output_file is None:
        raise ValueError("output_file is required when output_mode='file'.")

    redaction_env = secret_env_for_redaction if secret_env_for_redaction is not None else os.environ
    t0 = time.monotonic()
    deadline = t0 + timeout_val

    # Allocate ALL tracking/synchronization objects BEFORE Popen so zero fallible setup runs
    # between Popen() and the unified try/finally cleanup boundary (TR06-R3-A01).
    job: _WindowsJobObject | None = None
    job_assigned = False
    cleanup_mech = "posix_pgid" if os.name != "nt" else "win_job_object"
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    overflow_flag = threading.Event()
    overflow_stream: list[str] = []
    stream_lock = threading.Lock()
    started_threads: list[threading.Thread] = []
    pipe_forced_closed = False
    post_exit_deadline: float | None = None
    had_exception = False

    popen_kwargs: dict = {
        "args": list(argv),
        "cwd": str(cwd),
        "env": dict(env),
        "stdin": subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "shell": False,
    }
    suspended = False
    if os.name == "nt":
        popen_kwargs["creationflags"] = _CREATE_NEW_PROCESS_GROUP | _CREATE_SUSPENDED
        suspended = True
    else:
        popen_kwargs["start_new_session"] = True

    proc: subprocess.Popen[bytes]
    try:
        proc = subprocess.Popen(**popen_kwargs)
    except FileNotFoundError as exc:
        raise ExecutableNotFoundError(
            redact_cli_text(f"Failed to execute '{argv[0]}': {exc}", env_for_redaction=redaction_env, pass_env=pass_env)
        ) from exc
    except OSError as exc:
        raise SubprocessRunnerError(
            redact_cli_text(f"Failed to start subprocess '{argv[0]}': {exc}", env_for_redaction=redaction_env, pass_env=pass_env)
        ) from exc

    # Enter unified try/finally IMMEDIATELY after Popen() returns (TR06-R3-A01, TR06-R3-A02).
    try:
        def _terminate_tree() -> None:
            if os.name == "nt":
                if job is not None and job_assigned:
                    job.terminate(1)
                else:
                    try:
                        proc.terminate()
                    except OSError:
                        pass
            else:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except OSError:
                    try:
                        proc.kill()
                    except OSError:
                        pass

        def _close_pipes() -> None:
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except (OSError, ValueError):
                        pass

        def _read_pipe(pipe, buf: bytearray, label: str) -> None:
            try:
                while True:
                    chunk = pipe.read(_PIPE_READ_CHUNK)
                    if not chunk:
                        break
                    with stream_lock:
                        if len(buf) + len(chunk) > max_bytes:
                            overflow_stream.append(label)
                            overflow_flag.set()
                            break
                        buf.extend(chunk)
            except (OSError, ValueError):
                pass

        def _write_stdin(pipe, payload: bytes) -> None:
            try:
                view = memoryview(payload)
                offset = 0
                while offset < len(view):
                    n = pipe.write(view[offset : offset + _PIPE_READ_CHUNK])
                    if n is None or n <= 0:
                        break
                    offset += n
                pipe.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass
            finally:
                try:
                    pipe.close()
                except (OSError, ValueError):
                    pass

        if os.name == "nt":
            try:
                job = _WindowsJobObject()
                job.assign_process(int(proc._handle))  # type: ignore[attr-defined]
                job_assigned = True
                cleanup_mech = "win_job_object"
            except OSError as exc:
                raise SubprocessRunnerError(
                    redact_cli_text(
                        f"Windows Job Object setup failed; refused to resume unprotected subprocess: {exc}",
                        env_for_redaction=redaction_env,
                        pass_env=pass_env,
                    )
                ) from exc
            if suspended:
                try:
                    _resume_process_threads(proc.pid)
                except OSError as exc:
                    raise SubprocessRunnerError(
                        redact_cli_text(
                            f"Failed to resume subprocess PID {proc.pid}: {exc}",
                            env_for_redaction=redaction_env,
                            pass_env=pass_env,
                        )
                    ) from exc

        t_out = threading.Thread(target=_read_pipe, args=(proc.stdout, stdout_buf, "stdout"), daemon=True)
        t_out.start()
        started_threads.append(t_out)

        t_err = threading.Thread(target=_read_pipe, args=(proc.stderr, stderr_buf, "stderr"), daemon=True)
        t_err.start()
        started_threads.append(t_err)

        if stdin_text is not None and proc.stdin is not None:
            t_in = threading.Thread(
                target=_write_stdin,
                args=(proc.stdin, stdin_text.encode("utf-8")),
                daemon=True,
            )
            t_in.start()
            started_threads.append(t_in)

        while True:
            if overflow_flag.is_set():
                which = overflow_stream[0] if overflow_stream else "output"
                raise OutputLimitExceededError(
                    f"Subprocess {which} exceeded max_output_bytes ({max_bytes})."
                )

            if output_mode == "file" and output_file is not None:
                _check_safe_output_file(output_file, max_bytes=max_bytes)

            now = time.monotonic()
            if now >= deadline:
                raise SubprocessTimeoutError(
                    f"Subprocess timed out after {timeout_val:.1f}s (cleanup={cleanup_mech})."
                )

            rc = proc.poll()
            readers_done = (not t_out.is_alive()) and (not t_err.is_alive())
            if rc is not None:
                if readers_done:
                    break
                if post_exit_deadline is None:
                    post_exit_deadline = min(deadline, now + _POST_EXIT_PIPE_GRACE_S)
                elif now >= post_exit_deadline:
                    # Parent exited while descendant still holds stdout/stderr pipe — terminate tree below.
                    pipe_forced_closed = True
                    break

            time.sleep(0.05)
    except BaseException:
        had_exception = True
        raise
    finally:
        # Always terminate directly (if job not yet assigned, calls proc.terminate() directly!)
        # BEFORE closing buffered pipes (handles exit 0, setup failure, unexpected exception, KeyboardInterrupt).
        if os.name == "nt":
            if job is not None and job_assigned:
                job.terminate(1)
            else:
                try:
                    proc.terminate()
                except OSError:
                    pass
            if job is not None:
                job.close()
                job = None
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                _taskkill_fallback(proc.pid)
            else:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except (OSError, ValueError):
                    pass
        for thr in started_threads:
            thr.join(timeout=1.0)

    # Post-join overflow check closes any race right at loop exit (TR06-R1-A06).
    if not had_exception and overflow_flag.is_set():
        which = overflow_stream[0] if overflow_stream else "output"
        raise OutputLimitExceededError(
            f"Subprocess {which} exceeded max_output_bytes ({max_bytes})."
        )

    elapsed = round(time.monotonic() - t0, 3)
    out_bytes = bytes(stdout_buf)
    err_bytes = bytes(stderr_buf)
    rc = proc.returncode if proc.returncode is not None else -1

    if rc != 0:
        excerpt = _format_stderr_excerpt(err_bytes, env_for_redaction=redaction_env, pass_env=pass_env)
        detail = f" stderr={excerpt!r}" if excerpt else ""
        msg = redact_cli_text(
            f"AI CLI exited with code {rc}.{detail}",
            env_for_redaction=redaction_env,
            pass_env=pass_env,
        )
        raise SubprocessExitError(
            msg,
            returncode=rc,
            stderr_excerpt=excerpt,
        )

    if output_mode == "file":
        assert output_file is not None
        if not output_file.exists() and not output_file.is_symlink():
            raise SubprocessRunnerError(
                f"AI CLI exited 0 but did not write expected output file: {output_file.name}"
            )
        raw_out = _bounded_read_file(output_file, max_bytes=max_bytes)
        try:
            output_text = raw_out.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise SubprocessRunnerError(f"AI CLI output file is not valid UTF-8: {exc}") from exc
    else:
        try:
            output_text = out_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise SubprocessRunnerError(f"AI CLI stdout is not valid UTF-8: {exc}") from exc

    return SubprocessResult(
        returncode=rc,
        stdout_bytes=out_bytes,
        stderr_bytes=err_bytes,
        output_text=output_text,
        elapsed_s=elapsed,
        cleanup_mechanism=cleanup_mech,
        pipe_forced_closed=pipe_forced_closed,
    )


def create_isolated_attempt_dir(prefix: str = "kannimy-cli-") -> Path:
    """Create a fresh isolated temporary directory for one chunk attempt."""
    return Path(tempfile.mkdtemp(prefix=prefix))
