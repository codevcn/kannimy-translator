"""Shared subprocess backend for the external `manga-downloader` CLI (v30.x).

License & distribution boundary:
- `elboletaire/manga-downloader` is AGPL-3.0 and is NOT bundled with kannimy-crawler.
- Users install it externally and configure `KANNIMY_MANGA_DOWNLOADER_BIN` or `PATH`.

Security boundary:
- Uses `asyncio.create_subprocess_exec` (no shell), `stdin=DEVNULL`, isolated cwd,
  sanitized environment (does NOT forward `.env` or translator/API credentials),
  bounded stdout/stderr buffers, finite timeouts, and process-tree termination
  (Windows Job Object + `taskkill /PID ... /T /F` fallback).
- External binaries perform their own HTTP/browser requests; ImageDownloader's
  SSRF guards do not automatically apply inside the external binary.
- Never attempts to solve or bypass CAPTCHAs/anti-bot challenges.
"""

from __future__ import annotations

import asyncio
import ctypes
from ctypes import wintypes
import json
import logging
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping

from pydantic import BaseModel, Field

from kannimy_crawler.errors import (
    AuthRequiredError,
    BackendParseError,
    BinaryNotFoundError,
    ChallengeBlockedError,
    InteractionRequiredError,
    InvalidArgumentError,
    SubprocessTimeoutError,
    UnsupportedUrlError,
)

logger = logging.getLogger(__name__)

ENV_BIN_VAR = "KANNIMY_MANGA_DOWNLOADER_BIN"
BACKEND_NAME = "manga-downloader"
DEFAULT_LIST_TIMEOUT_S = 120.0
DEFAULT_DOWNLOAD_TIMEOUT_S = 300.0
DEFAULT_VERSION_TIMEOUT_S = 15.0
MAX_STDOUT_BYTES = 16 * 1024 * 1024  # 16 MiB
MAX_STDERR_BYTES = 1 * 1024 * 1024   # 1 MiB

_VERSION_RE = re.compile(r"Version:\s*(.+?)(?:\s+-\s+.*)?$", re.MULTILINE)
_SELECTOR_RE = re.compile(r"^\d+(?:\.\d+)?$")
_SAFE_ENV_KEYS = frozenset({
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

_CHALLENGE_PATTERNS = (
    "captcha",
    "puzzle to solve",
    "cloudflare",
    "verify you are human",
    "turnstile",
    "anti-bot",
    "pass a check on",
    "challenge",
)
_INTERACTION_PATTERNS = (
    "interactive",
    "open a browser",
    "opened a window",
    "needs a real browser",
    "manual",
    "sign in",
)
_AUTH_PATTERNS = (
    "login required",
    "unauthorized",
    "authentication required",
    "please log in",
    "forbidden",
    "403",
)
_UNSUPPORTED_PATTERNS = (
    "unsupported",
    "no grabber",
    "not supported",
    "unknown site",
    "invalid url",
)


class MangaDownloaderChapter(BaseModel):
    """Normalized chapter entry parsed from `manga-downloader list --json`."""

    id: str
    number: float | int | str
    title: str | None = None
    group: str | None = None
    groups: list[str] = Field(default_factory=list)
    language: str | None = None
    volume: str | None = None
    locked: bool = False

    @property
    def normalized_number(self) -> str:
        return format_selector_number(self.number)

    @property
    def effective_groups(self) -> list[str]:
        items: list[str] = []
        if self.group and self.group.strip():
            items.append(self.group.strip())
        for g in self.groups:
            gs = g.strip()
            if gs and gs not in items:
                items.append(gs)
        return items


class MangaDownloaderListing(BaseModel):
    """Normalized listing parsed from `manga-downloader list --json`."""

    title: str
    grabber: str | None = None
    chapters: list[MangaDownloaderChapter] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    scanlators: list[str] = Field(default_factory=list)
    volumes: str | None = None


def format_selector_number(value: float | int | str) -> str:
    """Format a chapter number cleanly for manga-downloader range selectors."""
    if isinstance(value, bool):
        raise InvalidArgumentError(f"Invalid chapter selector: {value!r}")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return f"{value:.6f}".rstrip("0").rstrip(".")
    s = str(value).strip()
    try:
        num = float(s)
        if num.is_integer():
            return str(int(num))
        return f"{num:.6f}".rstrip("0").rstrip(".")
    except ValueError:
        return s


def build_sanitized_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a minimal environment without leaking .env or translator secrets."""
    src = os.environ if base_env is None else base_env
    clean: dict[str, str] = {}
    for key, val in src.items():
        if key.upper() in _SAFE_ENV_KEYS:
            clean[key] = val
    return clean


def _create_windows_kill_on_close_job(pid: int) -> int | None:
    """Best-effort Windows Job Object handle with explicit 64-bit ctypes signatures."""
    if sys.platform != "win32":
        return None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None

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

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        job_object_limit_kill_on_job_close = 0x2000
        job_object_extended_limit_information = 9
        info.BasicLimitInformation.LimitFlags = job_object_limit_kill_on_job_close
        ok = kernel32.SetInformationJobObject(
            job,
            job_object_extended_limit_information,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            kernel32.CloseHandle(job)
            return None

        process_set_quota = 0x0100
        process_terminate = 0x0001
        proc_handle = kernel32.OpenProcess(process_set_quota | process_terminate, False, pid)
        if not proc_handle:
            kernel32.CloseHandle(job)
            return None
        try:
            assigned = kernel32.AssignProcessToJobObject(job, proc_handle)
        finally:
            kernel32.CloseHandle(proc_handle)
        if not assigned:
            kernel32.CloseHandle(job)
            return None
        return int(job)
    except Exception as exc:
        logger.debug("Could not attach Windows Job Object to PID %s: %s", pid, exc)
        return None


def _close_windows_handle(handle: int | None) -> None:
    if handle is None or sys.platform != "win32":
        return
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle(wintypes.HANDLE(handle))
    except Exception:
        pass


def _terminate_process_tree(pid: int, job_handle: int | None = None) -> None:
    """Terminate subprocess and all descendants (Windows Job/taskkill; POSIX process group)."""
    _close_windows_handle(job_handle)
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        except Exception as exc:
            logger.debug("taskkill fallback failed for PID %s: %s", pid, exc)
    else:
        sig = getattr(signal, "SIGKILL", 9)
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            pass
        except PermissionError:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        except OSError:
            try:
                os.kill(pid, sig)
            except OSError:
                pass


async def _read_stream_capped(
    stream: asyncio.StreamReader | None,
    max_bytes: int,
    buf: bytearray,
    flag: list[bool],
) -> None:
    """Read an async stream into a shared bounded bytearray so timeout cancellation preserves captured bytes."""
    if stream is None:
        return
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            break
        remaining = max_bytes - len(buf)
        if remaining > 0:
            buf.extend(chunk[:remaining])
        if len(chunk) > remaining:
            flag[0] = True


def _classify_failure(
    stderr_text: str,
    stdout_text: str,
    *,
    provider: str | None = None,
    exit_code: int | None = None,
    timed_out: bool = False,
) -> Exception:
    combined = f"{stderr_text}\n{stdout_text}".lower()
    snippet = (stderr_text.strip() or stdout_text.strip() or "no output")[:600]

    if timed_out:
        if any(pat in combined for pat in _CHALLENGE_PATTERNS) or any(pat in combined for pat in _INTERACTION_PATTERNS):
            return ChallengeBlockedError(
                f"manga-downloader timed out while waiting on browser/challenge verification: {snippet}",
                provider=provider,
                details={"backend": BACKEND_NAME, "timed_out": True},
            )
        return SubprocessTimeoutError(
            f"manga-downloader timed out: {snippet}",
            provider=provider,
            details={"backend": BACKEND_NAME},
        )

    if any(pat in combined for pat in _CHALLENGE_PATTERNS):
        return ChallengeBlockedError(
            f"Target site blocked or required a CAPTCHA/check: {snippet}",
            provider=provider,
            details={"backend": BACKEND_NAME, "returncode": exit_code},
        )
    if any(pat in combined for pat in _INTERACTION_PATTERNS):
        return InteractionRequiredError(
            f"Target site requires manual browser interaction: {snippet}",
            provider=provider,
            details={"backend": BACKEND_NAME, "returncode": exit_code},
        )
    if any(pat in combined for pat in _AUTH_PATTERNS):
        return AuthRequiredError(
            f"Target site denied access or required authentication: {snippet}",
            provider=provider,
            details={"backend": BACKEND_NAME, "returncode": exit_code},
        )
    if any(pat in combined for pat in _UNSUPPORTED_PATTERNS):
        return UnsupportedUrlError(
            f"manga-downloader does not support this URL: {snippet}",
            provider=provider,
            details={"backend": BACKEND_NAME, "returncode": exit_code},
        )
    return RuntimeError(f"manga-downloader exited with code {exit_code}: {snippet}")


def _extract_string_list(raw: Any) -> list[str]:
    """Handle v30.0.1 list JSON shapes: null, list[str], or {'values': [...], 'all': bool}."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, dict):
        vals = raw.get("values")
        if isinstance(vals, list):
            return [str(x).strip() for x in vals if str(x).strip()]
    return []


def _parse_listing_json(stdout_text: str, *, provider: str | None = None) -> MangaDownloaderListing:
    if not stdout_text.strip():
        raise BackendParseError("manga-downloader list --json returned empty stdout.", provider=provider)
    try:
        payload = json.loads(stdout_text)
    except json.JSONDecodeError as exc:
        raise BackendParseError(
            f"Failed to parse manga-downloader list --json output: {exc}",
            provider=provider,
        ) from exc
    if not isinstance(payload, dict):
        raise BackendParseError("manga-downloader list --json returned non-object JSON.", provider=provider)

    raw_chapters = payload.get("chapters")
    if not isinstance(raw_chapters, list):
        raise BackendParseError("manga-downloader list --json missing 'chapters' list.", provider=provider)

    chapters: list[MangaDownloaderChapter] = []
    for item in raw_chapters:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("id")
        raw_num = item.get("number")
        if raw_id is None or raw_num is None:
            continue
        chapters.append(
            MangaDownloaderChapter(
                id=str(raw_id),
                number=raw_num,
                title=str(item["title"]) if item.get("title") is not None else None,
                group=str(item["group"]) if item.get("group") is not None else None,
                groups=[str(g) for g in (item.get("groups") or []) if g is not None],
                language=str(item["language"]) if item.get("language") is not None else None,
                volume=str(item["volume"]) if item.get("volume") is not None else None,
                locked=bool(item.get("locked", False)),
            )
        )

    title = str(payload.get("title") or "").strip() or "Unknown Series"
    return MangaDownloaderListing(
        title=title,
        grabber=str(payload["grabber"]) if payload.get("grabber") is not None else None,
        chapters=chapters,
        languages=_extract_string_list(payload.get("languages")),
        scanlators=_extract_string_list(payload.get("scanlators")),
        volumes=str(payload["volumes"]) if payload.get("volumes") is not None else None,
    )


class MangaDownloaderBackend:
    """Shared safe subprocess adapter for `manga-downloader` CLI."""

    def __init__(
        self,
        *,
        binary_path: str | Path | None = None,
        list_timeout_s: float = DEFAULT_LIST_TIMEOUT_S,
        download_timeout_s: float = DEFAULT_DOWNLOAD_TIMEOUT_S,
        version_timeout_s: float = DEFAULT_VERSION_TIMEOUT_S,
        max_stdout_bytes: int = MAX_STDOUT_BYTES,
        max_stderr_bytes: int = MAX_STDERR_BYTES,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._explicit_binary = str(binary_path) if binary_path is not None else None
        self.list_timeout_s = list_timeout_s
        self.download_timeout_s = download_timeout_s
        self.version_timeout_s = version_timeout_s
        self.max_stdout_bytes = max_stdout_bytes
        self.max_stderr_bytes = max_stderr_bytes
        self._base_env = env
        self._cached_version: str | None = None

    def find_binary(self) -> Path | None:
        """Resolve binary via explicit arg, KANNIMY_MANGA_DOWNLOADER_BIN, or PATH.

        When an explicit path or env var IS configured, do NOT silently fall back
        to PATH if that configured path is invalid/missing (CRAWLER-R1-O02).
        """
        if self._explicit_binary is not None and self._explicit_binary.strip():
            p = Path(self._explicit_binary.strip()).expanduser()
            return p.resolve() if p.is_file() else None

        env_bin = os.environ.get(ENV_BIN_VAR, "").strip()
        if env_bin:
            p = Path(env_bin).expanduser()
            return p.resolve() if p.is_file() else None

        on_path = shutil.which(BACKEND_NAME)
        if on_path:
            p = Path(on_path)
            if p.is_file():
                return p.resolve()
        return None

    def require_binary(self, *, provider: str | None = None) -> Path:
        configured = (self._explicit_binary or "").strip() or os.environ.get(ENV_BIN_VAR, "").strip()
        exe = self.find_binary()
        if exe is None:
            if configured:
                raise BinaryNotFoundError(
                    f"Configured '{BACKEND_NAME}' binary path does not exist or is not a file: '{configured}'. "
                    f"Fix {ENV_BIN_VAR} (or unset it to use PATH).",
                    provider=provider,
                    details={"backend": BACKEND_NAME, "env_var": ENV_BIN_VAR, "configured_path": configured},
                )
            raise BinaryNotFoundError(
                f"External binary '{BACKEND_NAME}' not found. Install it externally (AGPL-3.0) "
                f"and set {ENV_BIN_VAR} to its absolute path or add it to PATH.",
                provider=provider,
                details={"backend": BACKEND_NAME, "env_var": ENV_BIN_VAR},
            )
        return exe

    @property
    def cached_version(self) -> str | None:
        return self._cached_version

    async def _run_command(
        self,
        args: list[str],
        *,
        cwd: Path,
        timeout_s: float,
        provider: str | None = None,
    ) -> tuple[int, str, str]:
        exe = self.require_binary(provider=provider)
        cwd.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + float(timeout_s)
        spawn_kwargs: dict[str, Any] = {
            "cwd": str(cwd),
            "env": build_sanitized_env(self._base_env),
            "stdin": asyncio.subprocess.DEVNULL,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
        }
        if sys.platform != "win32":
            spawn_kwargs["start_new_session"] = True
        else:
            spawn_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)

        proc = await asyncio.create_subprocess_exec(str(exe), *args, **spawn_kwargs)
        job_handle = _create_windows_kill_on_close_job(proc.pid)
        stdout_buf = bytearray()
        stderr_buf = bytearray()
        stdout_trunc = [False]
        stderr_trunc = [False]
        stdout_task = asyncio.create_task(_read_stream_capped(proc.stdout, self.max_stdout_bytes, stdout_buf, stdout_trunc))
        stderr_task = asyncio.create_task(_read_stream_capped(proc.stderr, self.max_stderr_bytes, stderr_buf, stderr_trunc))
        try:
            # Cover FULL lifecycle (wait + stdout/stderr EOF draining) under one deadline.
            remaining = max(0.0, deadline - time.monotonic())
            await asyncio.wait_for(
                asyncio.gather(proc.wait(), stdout_task, stderr_task),
                timeout=remaining,
            )
        except asyncio.TimeoutError:
            _terminate_process_tree(proc.pid, job_handle)
            job_handle = None
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except Exception:
                pass
            for task in (stdout_task, stderr_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            # Preserve ALL bytes captured into shared buffers BEFORE cancellation (CRAWLER-R2-A03)!
            raise _classify_failure(
                bytes(stderr_buf).decode("utf-8", errors="replace"),
                bytes(stdout_buf).decode("utf-8", errors="replace"),
                provider=provider,
                timed_out=True,
            ) from None
        except asyncio.CancelledError:
            _terminate_process_tree(proc.pid, job_handle)
            job_handle = None
            for task in (stdout_task, stderr_task):
                if not task.done():
                    task.cancel()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                pass
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            raise
        finally:
            _close_windows_handle(job_handle)

        stdout_text = bytes(stdout_buf).decode("utf-8", errors="replace")
        stderr_text = bytes(stderr_buf).decode("utf-8", errors="replace")
        if stdout_trunc[0]:
            raise BackendParseError(
                f"manga-downloader stdout exceeded cap ({self.max_stdout_bytes} bytes).",
                provider=provider,
            )
        return int(proc.returncode or 0), stdout_text, stderr_text

    async def probe_version(self, *, provider: str | None = None) -> str:
        """Probe and cache `manga-downloader --version`."""
        if self._cached_version:
            return self._cached_version
        with tempfile.TemporaryDirectory(prefix="kannimy_md_ver_") as td:
            rc, stdout_text, stderr_text = await self._run_command(
                ["--version"],
                cwd=Path(td),
                timeout_s=self.version_timeout_s,
                provider=provider,
            )
        if rc != 0:
            raise _classify_failure(stderr_text, stdout_text, provider=provider, exit_code=rc)
        m = _VERSION_RE.search(stdout_text)
        ver = m.group(1).strip() if m else (stdout_text.strip().splitlines()[0][:80] if stdout_text.strip() else "unknown")
        self._cached_version = ver
        return ver

    async def list_chapters(
        self,
        url: str,
        *,
        language: str | None = None,
        scanlator: str | None = None,
        provider: str | None = None,
    ) -> tuple[MangaDownloaderListing, list[str]]:
        """Invoke `manga-downloader list --json` and return (listing, warnings)."""
        clean_url = url.strip()
        if not clean_url.startswith("https://"):
            raise InvalidArgumentError(f"Expected https URL for manga-downloader, got '{url}'.", provider=provider)
        args = ["list", "--json"]
        if language and language.strip():
            args.append(f"--language={language.strip()}")
        if scanlator and scanlator.strip():
            args.append(f"--scanlator={scanlator.strip()}")
        args.append(clean_url)

        with tempfile.TemporaryDirectory(prefix="kannimy_md_list_") as td:
            rc, stdout_text, stderr_text = await self._run_command(
                args,
                cwd=Path(td),
                timeout_s=self.list_timeout_s,
                provider=provider,
            )
        if rc != 0:
            raise _classify_failure(stderr_text, stdout_text, provider=provider, exit_code=rc)

        listing = _parse_listing_json(stdout_text, provider=provider)
        warnings: list[str] = []
        if stderr_text.strip():
            err_low = stderr_text.lower()
            if any(p in err_low for p in _INTERACTION_PATTERNS) or any(p in err_low for p in _CHALLENGE_PATTERNS):
                warnings.append(f"Browser check notice from {BACKEND_NAME}: {stderr_text.strip()[:300]}")
        return listing, warnings

    async def download_chapter(
        self,
        url: str,
        chapter_selector: str,
        raw_out_dir: Path,
        *,
        language: str | None = None,
        scanlator: str | None = None,
        max_retries: int = 3,
        page_concurrency: int = 4,
        provider: str | None = None,
    ) -> list[str]:
        """Download a single chapter into raw_out_dir using `--format=raw`."""
        clean_url = url.strip()
        if not clean_url.startswith("https://"):
            raise InvalidArgumentError(f"Expected https URL for manga-downloader, got '{url}'.", provider=provider)
        selector = chapter_selector.strip()
        if not _SELECTOR_RE.match(selector):
            raise InvalidArgumentError(
                f"Invalid single-chapter selector '{chapter_selector}'. Expected numeric chapter selector.",
                provider=provider,
            )

        out_dir = Path(raw_out_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        bounded_retries = max(0, min(3, int(max_retries)))
        bounded_pages = max(1, min(10, int(page_concurrency)))

        args = [
            "--format=raw",
            "--convert-images=avif,svg",
            "--concurrency=1",
            f"--concurrency-pages={bounded_pages}",
            f"--retry={bounded_retries}",
            f"--output-dir={out_dir}",
        ]
        if language and language.strip():
            args.append(f"--language={language.strip()}")
        if scanlator and scanlator.strip():
            args.append(f"--scanlator={scanlator.strip()}")
        args.extend([clean_url, selector])

        rc, stdout_text, stderr_text = await self._run_command(
            args,
            cwd=out_dir,
            timeout_s=self.download_timeout_s,
            provider=provider,
        )
        if rc != 0:
            raise _classify_failure(stderr_text, stdout_text, provider=provider, exit_code=rc)

        warnings: list[str] = []
        combined_notice = stderr_text.strip()
        if combined_notice:
            low = combined_notice.lower()
            if any(p in low for p in _INTERACTION_PATTERNS) or any(p in low for p in _CHALLENGE_PATTERNS):
                warnings.append(f"Browser check notice from {BACKEND_NAME}: {combined_notice[:300]}")
        return warnings
