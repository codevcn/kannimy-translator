"""Safe, shell-free subprocess runner with env allowlist, suspended Job Object, tree cleanup, caps & redaction.

Security boundary:
- Never executes shell wrappers (.cmd/.bat/.ps1) or shell=True.
- Validates finite positive non-bool timeouts.
- Uses stdin=DEVNULL, isolated temp cwd, concurrent stdout/stderr drain threads, byte caps,
  strict UTF-8 decoding, and strict JSON parsing rejecting duplicate keys and NaN/Infinity.
- Windows: CreateProcessW with CREATE_SUSPENDED -> AssignProcessToJobObject -> ResumeThread
  (terminates child without resuming if Job assignment fails), plus System32 taskkill fallback.
- POSIX: start_new_session=True with unconditional process-group SIGKILL cleanup on all exit paths.
- Redacts every non-empty secret value (including 1-3 char secrets) before truncation, and
  provides recursive `redact_value()` for JSON payloads, receipts, and ledger fields.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Collection, Mapping

from kannimy_uploader.errors import (
    BackendParseError,
    BinaryNotFoundError,
    SubprocessTimeoutError,
)
from kannimy_uploader.paths import is_symlink_or_reparse_point

if sys.platform == "win32":
    import msvcrt  # type: ignore[import-not-found]

DEFAULT_STDOUT_CAP_BYTES = 8 * 1024 * 1024
DEFAULT_STDERR_CAP_BYTES = 1 * 1024 * 1024

_BASE_SAFE_ENV_KEYS = frozenset({
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "PATH",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
    "HOMEDRIVE",
    "HOMEPATH",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PROGRAMDATA",
    "USERNAME",
    "USERDOMAIN",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "OS",
    "LANG",
    "LC_ALL",
    "HOME",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
})

_BLOCKED_WIN_SCRIPT_EXTS = frozenset({".cmd", ".bat", ".ps1", ".vbs", ".js", ".jse", ".wsf"})

_SECRET_PATTERN_RES = (
    re.compile(r"(?i)(authorization\s*[:=]\s*)(bearer\s+)?[^\s,;\"']+"),
    re.compile(r"(?i)(x-ingest-key\s*[:=]\s*)[^\s,;\"']+"),
    re.compile(r"(?i)(comi_ingest_key\s*[:=]\s*)[^\s,;\"']+"),
    re.compile(r"(?i)(api[_-]?key|token|secret|password)(\s*[:=]\s*[\"']?)[^\s,;\"']+"),
)


@dataclass(frozen=True)
class SubprocessOutcome:
    returncode: int
    stdout: str
    stderr: str
    stdout_truncated: bool
    stderr_truncated: bool
    stdout_decode_error: bool
    stderr_decode_error: bool
    reader_incomplete: bool
    elapsed_s: float


def validate_timeout_s(timeout_s: float) -> float:
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
        raise ValueError(f"timeout_s must be a finite positive number, got {timeout_s!r}")
    val = float(timeout_s)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"timeout_s must be a finite positive number, got {timeout_s!r}")
    return val


def redact_secrets(text: str, *, extra_secrets: Collection[str] = ()) -> str:
    """Redact every non-empty secret value (including short 1-3 char secrets) and auth patterns."""
    if not text:
        return ""
    out = text
    # Replace longest secrets first so overlapping substrings redact cleanly.
    for secret in sorted({s for s in extra_secrets if isinstance(s, str) and len(s) >= 1}, key=len, reverse=True):
        out = out.replace(secret, "[REDACTED]")
    for pat in _SECRET_PATTERN_RES:
        out = pat.sub(
            lambda m: f"{m.group(1)}{m.group(2) if m.lastindex and m.lastindex >= 2 and m.group(2) else ''}[REDACTED]",
            out,
        )
    return out


def redact_value(value: Any, *, extra_secrets: Collection[str] = ()) -> Any:
    """Recursively sanitize dicts, lists, tuples, and strings before ledger/JSON persistence."""
    if isinstance(value, str):
        return redact_secrets(value, extra_secrets=extra_secrets)
    if isinstance(value, dict):
        return {
            redact_secrets(str(k), extra_secrets=extra_secrets): redact_value(v, extra_secrets=extra_secrets)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_value(item, extra_secrets=extra_secrets) for item in value]
    if isinstance(value, tuple):
        return [redact_value(item, extra_secrets=extra_secrets) for item in value]
    return value


def build_sanitized_env(
    *,
    base_env: Mapping[str, str] | None = None,
    allowed_extra_keys: Collection[str] = (),
) -> dict[str, str]:
    """Return a clean environment containing OS basics plus explicitly allowed provider keys only."""
    src = os.environ if base_env is None else base_env
    extra_upper = {k.upper() for k in allowed_extra_keys}
    clean: dict[str, str] = {}
    for key, val in src.items():
        ku = key.upper()
        if ku in _BASE_SAFE_ENV_KEYS or ku in extra_upper:
            clean[key] = val
    return clean


def resolve_executable(
    binary_name: str,
    *,
    env_override_var: str,
    base_env: Mapping[str, str] | None = None,
    provider_id: str | None = None,
) -> Path:
    """Resolve an external native executable fail-closed (no PATH fallback on bad env override)."""
    env = os.environ if base_env is None else base_env
    raw_override = env.get(env_override_var)
    if raw_override is not None and raw_override.strip() != "":
        candidate = Path(raw_override.strip())
        if is_symlink_or_reparse_point(candidate):
            raise BinaryNotFoundError(
                f"{env_override_var} points to a symlink/reparse point: {candidate}",
                provider=provider_id,
            )
        if not candidate.is_file():
            raise BinaryNotFoundError(
                f"{env_override_var} is set to a missing or non-file path (no PATH fallback): {candidate}",
                provider=provider_id,
            )
        resolved = candidate.resolve()
    else:
        found = shutil.which(binary_name, path=env.get("PATH"))
        if not found:
            raise BinaryNotFoundError(
                f"External CLI '{binary_name}' not found on PATH and {env_override_var} is not set.",
                provider=provider_id,
            )
        cand = Path(found)
        if is_symlink_or_reparse_point(cand):
            raise BinaryNotFoundError(
                f"Resolved CLI path is a symlink/reparse point: {cand}",
                provider=provider_id,
            )
        resolved = cand.resolve()

    if sys.platform == "win32":
        suffix = resolved.suffix.lower()
        if suffix in _BLOCKED_WIN_SCRIPT_EXTS or suffix != ".exe":
            raise BinaryNotFoundError(
                f"Refusing non-native executable on Windows (expected .exe, got {suffix or '<none>'}): {resolved}",
                provider=provider_id,
            )
    elif not os.access(resolved, os.X_OK):
        raise BinaryNotFoundError(f"Executable is not runnable (+x missing): {resolved}", provider=provider_id)
    return resolved


def parse_strict_json_object(raw: str, *, provider_id: str | None = None, label: str = "CLI stdout") -> dict[str, Any]:
    """Parse a JSON object strictly rejecting duplicate keys, NaN/Infinity, and non-objects."""
    stripped = (raw or "").strip()
    if not stripped:
        raise BackendParseError(f"Empty JSON output from {label}.", provider=provider_id)

    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise BackendParseError(f"Duplicate JSON key {k!r} in {label}.", provider=provider_id)
            obj[k] = v
        return obj

    def _reject_constant(token: str) -> Any:
        raise BackendParseError(f"Disallowed non-standard JSON constant {token!r} in {label}.", provider=provider_id)

    try:
        parsed = json.loads(stripped, object_pairs_hook=_no_dups, parse_constant=_reject_constant)
    except BackendParseError:
        raise
    except json.JSONDecodeError as exc:
        raise BackendParseError(f"Invalid JSON from {label}: {exc.msg}", provider=provider_id) from exc
    if not isinstance(parsed, dict):
        raise BackendParseError(f"Expected JSON object from {label}, got {type(parsed).__name__}.", provider=provider_id)
    return parsed


def _windows_taskkill_exe() -> str | None:
    if sys.platform != "win32":
        return None
    sysroot = os.environ.get("SYSTEMROOT") or os.environ.get("WINDIR") or r"C:\Windows"
    cand = Path(sysroot) / "System32" / "taskkill.exe"
    return str(cand) if cand.is_file() else None


def terminate_process_tree(pid: int, job_handle: int | None = None) -> None:
    """Terminate subprocess and all descendants (Windows Job/System32 taskkill; POSIX process group)."""
    if sys.platform == "win32":
        if job_handle is not None:
            try:
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
                kernel32.TerminateJobObject.restype = wintypes.BOOL
                kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
                kernel32.CloseHandle.restype = wintypes.BOOL
                kernel32.TerminateJobObject(wintypes.HANDLE(job_handle), 1)
                kernel32.CloseHandle(wintypes.HANDLE(job_handle))
            except Exception:
                pass
        tk = _windows_taskkill_exe()
        if tk and pid > 0:
            try:
                subprocess.run(
                    [tk, "/PID", str(pid), "/T", "/F"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=build_sanitized_env(),
                    timeout=10,
                    check=False,
                )
            except Exception:
                pass
    else:
        sig = getattr(signal, "SIGKILL", 9)
        if pid > 0:
            try:
                os.killpg(pid, sig)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    os.kill(pid, sig)
                except OSError:
                    pass


def _drain_stream(stream: Any, cap_bytes: int, sink: list[bytes], truncated_flag: list[bool]) -> None:
    collected = 0
    try:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            if collected < cap_bytes:
                room = cap_bytes - collected
                sink.append(chunk[:room])
                collected += min(len(chunk), room)
                if len(chunk) > room:
                    truncated_flag[0] = True
            else:
                truncated_flag[0] = True
    finally:
        try:
            stream.close()
        except Exception:
            pass


def _decode_utf8_strict(data: bytes) -> tuple[str, bool]:
    try:
        return data.decode("utf-8", errors="strict"), False
    except UnicodeDecodeError:
        return data.decode("utf-8", errors="replace"), True


def _run_windows_suspended(
    argv: list[str],
    *,
    cwd_dir: str,
    env: Mapping[str, str],
    timeout_s: float,
    max_stdout_bytes: int,
    max_stderr_bytes: int,
    provider_id: str | None,
    secrets_to_redact: Collection[str],
) -> SubprocessOutcome:
    """CreateProcessW(CREATE_SUSPENDED) -> AssignProcessToJobObject -> ResumeThread (no escape window)."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    CREATE_SUSPENDED = 0x00000004
    CREATE_NEW_PROCESS_GROUP = 0x00000200
    CREATE_UNICODE_ENVIRONMENT = 0x00000400
    EXTENDED_STARTUPINFO_PRESENT = 0x00080000
    PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
    STARTF_USESTDHANDLES = 0x00000100
    HANDLE_FLAG_INHERIT = 0x00000001
    WAIT_OBJECT_0 = 0x00000000
    WAIT_TIMEOUT = 0x00000102

    class _SECURITY_ATTRIBUTES(ctypes.Structure):
        _fields_ = [
            ("nLength", wintypes.DWORD),
            ("lpSecurityDescriptor", wintypes.LPVOID),
            ("bInheritHandle", wintypes.BOOL),
        ]

    class _STARTUPINFOW(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("lpReserved", wintypes.LPWSTR),
            ("lpDesktop", wintypes.LPWSTR),
            ("lpTitle", wintypes.LPWSTR),
            ("dwX", wintypes.DWORD),
            ("dwY", wintypes.DWORD),
            ("dwXSize", wintypes.DWORD),
            ("dwYSize", wintypes.DWORD),
            ("dwXCountChars", wintypes.DWORD),
            ("dwYCountChars", wintypes.DWORD),
            ("dwFillAttribute", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("wShowWindow", wintypes.WORD),
            ("cbReserved2", wintypes.WORD),
            ("lpReserved2", ctypes.POINTER(ctypes.c_byte)),
            ("hStdInput", wintypes.HANDLE),
            ("hStdOutput", wintypes.HANDLE),
            ("hStdError", wintypes.HANDLE),
        ]

    class _STARTUPINFOEXW(ctypes.Structure):
        _fields_ = [
            ("StartupInfo", _STARTUPINFOW),
            ("lpAttributeList", ctypes.c_void_p),
        ]

    class _PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("hProcess", wintypes.HANDLE),
            ("hThread", wintypes.HANDLE),
            ("dwProcessId", wintypes.DWORD),
            ("dwThreadId", wintypes.DWORD),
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

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32.CreatePipe.argtypes = [ctypes.POINTER(wintypes.HANDLE), ctypes.POINTER(wintypes.HANDLE), ctypes.POINTER(_SECURITY_ATTRIBUTES), wintypes.DWORD]
    kernel32.CreatePipe.restype = wintypes.BOOL
    kernel32.SetHandleInformation.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD]
    kernel32.SetHandleInformation.restype = wintypes.BOOL
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateProcess.restype = wintypes.BOOL
    kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
    kernel32.ResumeThread.restype = wintypes.DWORD
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.InitializeProcThreadAttributeList.argtypes = [ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_size_t)]
    kernel32.InitializeProcThreadAttributeList.restype = wintypes.BOOL
    kernel32.UpdateProcThreadAttribute.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
    ]
    kernel32.UpdateProcThreadAttribute.restype = wintypes.BOOL
    kernel32.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
    kernel32.DeleteProcThreadAttributeList.restype = None
    kernel32.CreateProcessW.argtypes = [
        wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.LPVOID, wintypes.LPVOID,
        wintypes.BOOL, wintypes.DWORD, wintypes.LPVOID, wintypes.LPCWSTR,
        ctypes.c_void_p, ctypes.POINTER(_PROCESS_INFORMATION),
    ]
    kernel32.CreateProcessW.restype = wintypes.BOOL

    def _safe_close(h: Any) -> None:
        if h:
            try:
                kernel32.CloseHandle(h)
            except Exception:
                pass

    sa = _SECURITY_ATTRIBUTES(ctypes.sizeof(_SECURITY_ATTRIBUTES), None, True)
    out_r, out_w = wintypes.HANDLE(), wintypes.HANDLE()
    err_r, err_w = wintypes.HANDLE(), wintypes.HANDLE()
    devnull_f = open(os.devnull, "rb")
    devnull_h = msvcrt.get_osfhandle(devnull_f.fileno())
    kernel32.SetHandleInformation(wintypes.HANDLE(devnull_h), HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT)

    job = None
    pi = _PROCESS_INFORMATION()
    out_stream = None
    err_stream = None
    t_out = None
    t_err = None
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    out_trunc = [False]
    err_trunc = [False]
    t0 = time.monotonic()
    process_created = False
    job_assigned = False
    attr_list_buf = None
    attr_list_initialized = False

    try:
        if not kernel32.CreatePipe(ctypes.byref(out_r), ctypes.byref(out_w), ctypes.byref(sa), 0):
            raise OSError(ctypes.get_last_error(), "CreatePipe stdout failed")
        if not kernel32.CreatePipe(ctypes.byref(err_r), ctypes.byref(err_w), ctypes.byref(sa), 0):
            raise OSError(ctypes.get_last_error(), "CreatePipe stderr failed")
        kernel32.SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(err_r, HANDLE_FLAG_INHERIT, 0)

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise OSError(ctypes.get_last_error(), "SetInformationJobObject failed")

        # Restrict inherited handles strictly to stdin (devnull), stdout, and stderr!
        inherit_handles = (wintypes.HANDLE * 3)(wintypes.HANDLE(devnull_h), out_w, err_w)
        attr_size = ctypes.c_size_t(0)
        kernel32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(attr_size))
        if attr_size.value == 0:
            raise OSError(ctypes.get_last_error(), "InitializeProcThreadAttributeList size query failed")
        attr_list_buf = ctypes.create_string_buffer(attr_size.value)
        if not kernel32.InitializeProcThreadAttributeList(attr_list_buf, 1, 0, ctypes.byref(attr_size)):
            raise OSError(ctypes.get_last_error(), "InitializeProcThreadAttributeList failed")
        attr_list_initialized = True
        if not kernel32.UpdateProcThreadAttribute(
            attr_list_buf,
            0,
            PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
            ctypes.byref(inherit_handles),
            ctypes.sizeof(inherit_handles),
            None,
            None,
        ):
            raise OSError(ctypes.get_last_error(), "UpdateProcThreadAttribute HANDLE_LIST failed")

        siex = _STARTUPINFOEXW()
        siex.StartupInfo.cb = ctypes.sizeof(_STARTUPINFOEXW)
        siex.StartupInfo.dwFlags = STARTF_USESTDHANDLES
        siex.StartupInfo.hStdInput = wintypes.HANDLE(devnull_h)
        siex.StartupInfo.hStdOutput = out_w
        siex.StartupInfo.hStdError = err_w
        siex.lpAttributeList = ctypes.cast(attr_list_buf, ctypes.c_void_p)

        cmdline = ctypes.create_unicode_buffer(subprocess.list2cmdline(argv))
        env_block_str = "".join(f"{k}={v}\x00" for k, v in sorted(env.items())) + "\x00"
        env_block = ctypes.create_unicode_buffer(env_block_str)

        ok = kernel32.CreateProcessW(
            argv[0],
            cmdline,
            None,
            None,
            True,
            CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT,
            ctypes.byref(env_block),
            cwd_dir,
            ctypes.byref(siex),
            ctypes.byref(pi),
        )
        if not ok:
            raise OSError(ctypes.get_last_error(), f"CreateProcessW failed for {argv[0]}")
        process_created = True

        # Assign to Job BEFORE resuming main thread so child cannot spawn escaped descendants!
        if not kernel32.AssignProcessToJobObject(job, pi.hProcess):
            err_code = ctypes.get_last_error()
            kernel32.TerminateProcess(pi.hProcess, 1)
            kernel32.WaitForSingleObject(pi.hProcess, 5000)
            raise OSError(err_code, "AssignProcessToJobObject failed; terminated suspended child without resuming")
        job_assigned = True

        # Close child ends in parent so EOF fires accurately.
        _safe_close(out_w)
        out_w = wintypes.HANDLE()
        _safe_close(err_w)
        err_w = wintypes.HANDLE()

        out_fd = msvcrt.open_osfhandle(int(out_r.value), os.O_RDONLY)
        out_r = wintypes.HANDLE()
        out_stream = os.fdopen(out_fd, "rb")
        err_fd = msvcrt.open_osfhandle(int(err_r.value), os.O_RDONLY)
        err_r = wintypes.HANDLE()
        err_stream = os.fdopen(err_fd, "rb")

        t_out = threading.Thread(target=_drain_stream, args=(out_stream, max_stdout_bytes, out_chunks, out_trunc), daemon=True)
        t_err = threading.Thread(target=_drain_stream, args=(err_stream, max_stderr_bytes, err_chunks, err_trunc), daemon=True)
        t_out.start()
        t_err.start()

        if kernel32.ResumeThread(pi.hThread) == 0xFFFFFFFF:
            raise OSError(ctypes.get_last_error(), "ResumeThread failed")

        timeout_ms = max(1, int(math.ceil(timeout_s * 1000.0)))
        wait_res = kernel32.WaitForSingleObject(pi.hProcess, timeout_ms)
        if wait_res == WAIT_TIMEOUT:
            kernel32.TerminateJobObject(job, 1)
            kernel32.WaitForSingleObject(pi.hProcess, 5000)
            if t_out:
                t_out.join(timeout=2)
            if t_err:
                t_err.join(timeout=2)
            elapsed = round(time.monotonic() - t0, 3)
            raise SubprocessTimeoutError(
                redact_secrets(
                    f"External CLI timed out after {timeout_s:.1f}s (elapsed {elapsed:.1f}s).",
                    extra_secrets=secrets_to_redact,
                ),
                provider=provider_id,
                details={"timeout_s": timeout_s, "elapsed_s": elapsed},
            )
        if wait_res != WAIT_OBJECT_0:
            err_code = ctypes.get_last_error()
            raise OSError(err_code, f"WaitForSingleObject returned unexpected status {wait_res:#x}")

        exit_code = wintypes.DWORD(0)
        if not kernel32.GetExitCodeProcess(pi.hProcess, ctypes.byref(exit_code)):
            err_code = ctypes.get_last_error()
            raise OSError(err_code, "GetExitCodeProcess failed; refusing to default exit code to 0")
        # Terminate any lingering descendants still inside the Job before closing pipes/joining!
        kernel32.TerminateJobObject(job, 0)
        job_assigned = False  # already terminated cleanly

        if t_out:
            t_out.join(timeout=5)
        if t_err:
            t_err.join(timeout=5)
        reader_incomplete = bool((t_out and t_out.is_alive()) or (t_err and t_err.is_alive()))
        stdout_text, out_dec_err = _decode_utf8_strict(b"".join(out_chunks))
        stderr_text, err_dec_err = _decode_utf8_strict(b"".join(err_chunks))
        elapsed = round(time.monotonic() - t0, 3)
        return SubprocessOutcome(
            returncode=int(exit_code.value),
            stdout=stdout_text,
            stderr=stderr_text,
            stdout_truncated=out_trunc[0],
            stderr_truncated=err_trunc[0],
            stdout_decode_error=out_dec_err,
            stderr_decode_error=err_dec_err,
            reader_incomplete=reader_incomplete,
            elapsed_s=elapsed,
        )
    finally:
        if process_created:
            if job_assigned and job:
                try:
                    kernel32.TerminateJobObject(job, 1)
                except Exception:
                    pass
            elif pi.hProcess:
                # Exception/KeyboardInterrupt between CreateProcessW and AssignProcessToJobObject!
                try:
                    kernel32.TerminateProcess(pi.hProcess, 1)
                except Exception:
                    pass
            if pi.hProcess:
                try:
                    kernel32.WaitForSingleObject(pi.hProcess, 5000)
                except Exception:
                    pass
        if attr_list_initialized and attr_list_buf is not None:
            try:
                kernel32.DeleteProcThreadAttributeList(attr_list_buf)
            except Exception:
                pass
        _safe_close(out_w)
        _safe_close(err_w)
        _safe_close(out_r)
        _safe_close(err_r)
        if out_stream is not None:
            try:
                out_stream.close()
            except Exception:
                pass
        if err_stream is not None:
            try:
                err_stream.close()
            except Exception:
                pass
        _safe_close(pi.hThread)
        _safe_close(pi.hProcess)
        _safe_close(job)
        try:
            devnull_f.close()
        except Exception:
            pass


def run_isolated_subprocess(
    executable: Path,
    args: list[str],
    *,
    env: Mapping[str, str],
    timeout_s: float,
    max_stdout_bytes: int = DEFAULT_STDOUT_CAP_BYTES,
    max_stderr_bytes: int = DEFAULT_STDERR_CAP_BYTES,
    provider_id: str | None = None,
    secrets_to_redact: Collection[str] = (),
) -> SubprocessOutcome:
    """Execute `executable` safely with isolated cwd, bounded buffers, strict UTF-8, and full tree cleanup."""
    valid_timeout = validate_timeout_s(timeout_s)
    argv = [str(executable), *[str(a) for a in args]]

    with tempfile.TemporaryDirectory(prefix="kannimy_uploader_cwd_") as cwd_dir:
        if sys.platform == "win32":
            return _run_windows_suspended(
                argv,
                cwd_dir=cwd_dir,
                env=env,
                timeout_s=valid_timeout,
                max_stdout_bytes=max_stdout_bytes,
                max_stderr_bytes=max_stderr_bytes,
                provider_id=provider_id,
                secrets_to_redact=secrets_to_redact,
            )

        t0 = time.monotonic()
        proc: subprocess.Popen[bytes] | None = None
        t_out: threading.Thread | None = None
        t_err: threading.Thread | None = None
        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []
        out_trunc = [False]
        err_trunc = [False]
        try:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=cwd_dir,
                env=dict(env),
                shell=False,
                start_new_session=True,
            )
            t_out = threading.Thread(target=_drain_stream, args=(proc.stdout, max_stdout_bytes, out_chunks, out_trunc), daemon=True)
            t_err = threading.Thread(target=_drain_stream, args=(proc.stderr, max_stderr_bytes, err_chunks, err_trunc), daemon=True)
            t_out.start()
            t_err.start()
            try:
                returncode = proc.wait(timeout=valid_timeout)
            except subprocess.TimeoutExpired as exc:
                terminate_process_tree(proc.pid)
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
                if t_out:
                    t_out.join(timeout=2)
                if t_err:
                    t_err.join(timeout=2)
                elapsed = round(time.monotonic() - t0, 3)
                raise SubprocessTimeoutError(
                    redact_secrets(
                        f"External CLI timed out after {valid_timeout:.1f}s (elapsed {elapsed:.1f}s).",
                        extra_secrets=secrets_to_redact,
                    ),
                    provider=provider_id,
                    details={"timeout_s": valid_timeout, "elapsed_s": elapsed},
                ) from exc
            # Always kill remaining process-group descendants even on exit 0!
            terminate_process_tree(proc.pid)
            if t_out:
                t_out.join(timeout=5)
            if t_err:
                t_err.join(timeout=5)
            reader_incomplete = bool((t_out and t_out.is_alive()) or (t_err and t_err.is_alive()))
            stdout_text, out_dec_err = _decode_utf8_strict(b"".join(out_chunks))
            stderr_text, err_dec_err = _decode_utf8_strict(b"".join(err_chunks))
            return SubprocessOutcome(
                returncode=int(returncode),
                stdout=stdout_text,
                stderr=stderr_text,
                stdout_truncated=out_trunc[0],
                stderr_truncated=err_trunc[0],
                stdout_decode_error=out_dec_err,
                stderr_decode_error=err_dec_err,
                reader_incomplete=reader_incomplete,
                elapsed_s=round(time.monotonic() - t0, 3),
            )
        finally:
            if proc is not None:
                terminate_process_tree(proc.pid)
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
                for s in (proc.stdout, proc.stderr):
                    if s is not None:
                        try:
                            s.close()
                        except Exception:
                            pass
