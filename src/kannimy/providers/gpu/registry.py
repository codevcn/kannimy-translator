"""GPU provider registry with atomic locked disk ledger and safe fallback policy (C9, T1-B05, R2-B05)."""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator

from ...workspace import atomic_write_json, resolve_output_path
from .base import (
    GpuDuplicateJobError,
    GpuJobFailedError,
    GpuProviderError,
    GpuUncertainStateError,
    GpuUnavailableError,
    GpuVisionProvider,
    VisionJobRequest,
    VisionJobResult,
)

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, threading.Lock] = {}


def _get_thread_lock(ledger_path: Path) -> threading.Lock:
    key = ledger_path.resolve()
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = lock
        return lock


@contextmanager
def _locked_ledger(ledger_path: Path, timeout_s: float = 10.0) -> Iterator[None]:
    """Cross-thread AND cross-process exclusive lock for atomic read-check-claim on _jobs_ledger.json."""
    t_lock = _get_thread_lock(ledger_path)
    lock_file = ledger_path.with_suffix(".lock")
    deadline = time.monotonic() + timeout_s
    with t_lock:
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        fd: int | None = None
        while True:
            try:
                fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()}:{threading.get_ident()}".encode("ascii"))
                break
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise GpuProviderError(f"Timed out acquiring GPU job ledger lock: {lock_file}")
                time.sleep(0.01)
        try:
            yield
        finally:
            if fd is not None:
                os.close(fd)
            try:
                lock_file.unlink(missing_ok=True)
            except OSError:
                pass


class GpuProviderRegistry:
    """Registry managing primary/fallback GPU providers with atomic locked on-disk ledger."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], GpuVisionProvider]] = {}

    def register(self, name: str, factory: Callable[[], GpuVisionProvider]) -> None:
        self._factories[name.lower().strip()] = factory

    def get(self, name: str) -> GpuVisionProvider:
        key = name.lower().strip()
        if key not in self._factories:
            raise KeyError(f"Unknown GPU provider: {name!r}. Registered: {sorted(self._factories)}")
        return self._factories[key]()

    def available(self) -> list[str]:
        return sorted(self._factories)

    def _ledger_path(self, request: VisionJobRequest) -> Path:
        parts = [request.chapter_id]
        if request.output_namespace:
            parts.append(request.output_namespace)
        parts.append("_jobs_ledger.json")
        return resolve_output_path(request.series_dir, *parts)

    def _read_ledger(self, path: Path) -> dict[str, dict]:
        if not path.is_file():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def _update_ledger(self, request: VisionJobRequest, ledger_path: Path, entry: dict) -> None:
        with _locked_ledger(ledger_path):
            ledger = self._read_ledger(ledger_path)
            ledger[request.job_id] = entry
            atomic_write_json(request.series_dir, ledger_path, ledger)

    def dispatch_with_policy(
        self,
        request: VisionJobRequest,
        *,
        primary: str,
        fallback: str | None = None,
        allow_auto_fallback: bool = False,
        max_primary_retries: int = 1,
    ) -> VisionJobResult:
        """
        Execute a vision job with atomic locked read-check-claim duplicate-job guard:
        - Blocks re-submitting a job_id currently marked RUNNING or UNCERTAIN across threads/processes.
        - NEVER retries or falls back on GpuUncertainStateError or terminal GpuJobFailedError.
        - Transitions terminal failures cleanly to FAILED (never leaves stuck at RUNNING).
        - Falls back primary -> fallback ONLY when allow_auto_fallback=True and primary raised GpuUnavailableError.
        """
        ledger_path = self._ledger_path(request)
        logical_key = request.logical_job_key or (
            f"{request.series_slug}/{request.chapter_id}/{request.output_namespace or primary}"
        )
        with _locked_ledger(ledger_path):
            ledger = self._read_ledger(ledger_path)
            # R3-B01: Block new execution if SAME execution ID OR SAME logical job key is still RUNNING/UNCERTAIN.
            for existing_id, rec in ledger.items():
                if rec.get("status") not in ("RUNNING", "UNCERTAIN"):
                    continue
                same_exec = existing_id == request.job_id
                same_logical = rec.get("logical_job_key") == logical_key
                if same_exec or same_logical:
                    raise GpuDuplicateJobError(
                        f"Duplicate GPU job blocked: logical_job='{logical_key}' "
                        f"(existing execution '{existing_id}' is {rec.get('status')} in {ledger_path})."
                    )
            ledger[request.job_id] = {
                "execution_id": request.job_id,
                "logical_job_key": logical_key,
                "status": "RUNNING",
                "primary": primary,
                "started_at": datetime.now(timezone.utc).isoformat(),
            }
            atomic_write_json(request.series_dir, ledger_path, ledger)

        def _entry(status: str, prov: str, **extra: str) -> dict:
            return {
                "execution_id": request.job_id,
                "logical_job_key": logical_key,
                "status": status,
                "provider": prov,
                **extra,
            }

        try:
            primary_provider = self.get(primary)
            last_error: Exception | None = None
            for attempt in range(max_primary_retries + 1):
                try:
                    res = primary_provider.run_vision_job(request)
                    self._update_ledger(
                        request,
                        ledger_path,
                        _entry("COMPLETED", res.provider, finished_at=datetime.now(timezone.utc).isoformat()),
                    )
                    return res
                except GpuUncertainStateError as exc:
                    uncertain_extra: dict[str, str] = {
                        "error": str(exc)[:300],
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                    last_status = getattr(exc, "last_status", None)
                    if isinstance(last_status, str) and last_status.strip():
                        uncertain_extra["last_status"] = last_status.strip()
                    self._update_ledger(
                        request,
                        ledger_path,
                        _entry("UNCERTAIN", primary, **uncertain_extra),
                    )
                    raise
                except GpuUnavailableError as exc:
                    last_error = exc
                    if attempt < max_primary_retries:
                        continue
                    break
                except GpuJobFailedError as exc:
                    self._update_ledger(
                        request,
                        ledger_path,
                        _entry("FAILED", primary, error=str(exc)[:300], finished_at=datetime.now(timezone.utc).isoformat()),
                    )
                    raise

            if allow_auto_fallback and fallback:
                fb_provider = self.get(fallback)
                try:
                    res = fb_provider.run_vision_job(request)
                except GpuUncertainStateError as exc:
                    fb_uncertain_extra: dict[str, str] = {
                        "error": str(exc)[:300],
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                    last_status = getattr(exc, "last_status", None)
                    if isinstance(last_status, str) and last_status.strip():
                        fb_uncertain_extra["last_status"] = last_status.strip()
                    self._update_ledger(
                        request,
                        ledger_path,
                        _entry("UNCERTAIN", fallback, **fb_uncertain_extra),
                    )
                    raise
                except Exception as exc:
                    self._update_ledger(
                        request,
                        ledger_path,
                        _entry("FAILED", fallback, error=str(exc)[:300], finished_at=datetime.now(timezone.utc).isoformat()),
                    )
                    raise
                self._update_ledger(
                    request,
                    ledger_path,
                    _entry("COMPLETED", res.provider, finished_at=datetime.now(timezone.utc).isoformat()),
                )
                return res

            self._update_ledger(
                request,
                ledger_path,
                _entry(
                    "FAILED",
                    primary,
                    error=str(last_error)[:300] if last_error else "unavailable",
                    finished_at=datetime.now(timezone.utc).isoformat(),
                ),
            )
            raise GpuProviderError(
                f"Primary provider '{primary}' unavailable for job '{request.job_id}' and "
                f"auto fallback is {'disabled' if not allow_auto_fallback else 'unconfigured'}: {last_error}"
            ) from last_error
        except (GpuUncertainStateError, GpuJobFailedError, GpuProviderError):
            raise
        except Exception as exc:
            self._update_ledger(
                request,
                ledger_path,
                _entry("FAILED", primary, error=str(exc)[:300], finished_at=datetime.now(timezone.utc).isoformat()),
            )
            raise
