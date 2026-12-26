"""Rate Limiter for MangaDex REST API v5.

Respects MangaDex rate limiting guidelines, parses X-RateLimit headers,
and handles HTTP 429 Retry-After with exponential backoff and jitter.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from typing import Any, Mapping

logger = logging.getLogger(__name__)


class MangaDexRateLimiter:
    """Token-bucket rate limiter for MangaDex API requests."""

    def __init__(self, requests_per_second: float = 4.0, burst_limit: int = 5):
        self.rate: float = requests_per_second
        self.capacity: float = float(burst_limit)
        self.tokens: float = float(burst_limit)
        self.last_update: float = time.monotonic()
        self._lock: asyncio.Lock | None = None
        self._lock_loop: Any = None
        self._retry_after_until: float = 0.0

    def _get_lock(self) -> asyncio.Lock:
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        if self._lock is None or self._lock_loop is not current_loop:
            self._lock = asyncio.Lock()
            self._lock_loop = current_loop
        return self._lock

    async def acquire(self) -> None:
        """Wait until a request token is available and any Retry-After cooldown has elapsed."""
        async with self._get_lock():
            now = time.monotonic()
            if self._retry_after_until > now:
                wait_time = self._retry_after_until - now
                logger.warning("MangaDex rate limit cooldown active; sleeping %.2fs", wait_time)
                await asyncio.sleep(wait_time)
                now = time.monotonic()

            elapsed = now - self.last_update
            self.last_update = now
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)

            if self.tokens < 1.0:
                needed = 1.0 - self.tokens
                await asyncio.sleep(needed / self.rate)
                self.tokens = 0.0
                self.last_update = time.monotonic()
            else:
                self.tokens -= 1.0

    def update_from_headers(self, headers: Mapping[str, Any], status_code: int = 200) -> None:
        """Parse rate limit headers from MangaDex API response and adjust state."""
        h_lower = {k.lower(): str(v) for k, v in headers.items()}

        remaining_str = h_lower.get("x-ratelimit-remaining")
        retry_in_str = h_lower.get("x-ratelimit-retry-in")
        retry_after_str = h_lower.get("x-ratelimit-retry-after") or h_lower.get("retry-after")

        remaining = None
        if remaining_str is not None:
            try:
                remaining = int(remaining_str)
                if remaining <= 1:
                    self.tokens = 0.0
            except ValueError:
                pass

        if status_code == 429 or (remaining is not None and remaining == 0):
            wait_delay = None
            if retry_in_str is not None:
                try:
                    wait_delay = float(retry_in_str)
                except ValueError:
                    pass
            if (wait_delay is None or wait_delay <= 0.0) and retry_after_str is not None:
                try:
                    delay = float(retry_after_str)
                    if delay > 1_000_000_000:
                        delay = max(0.0, delay - time.time())
                    wait_delay = delay
                except ValueError:
                    pass
            if wait_delay is not None and wait_delay > 0.0:
                self.record_429(wait_delay)
            elif status_code == 429:
                self.record_429(2.0)

    def record_429(self, retry_after_seconds: float = 2.0) -> None:
        """Record an HTTP 429 response and set backoff cooldown."""
        jitter = random.uniform(0.1, 0.5)
        total_delay = max(1.0, retry_after_seconds) + jitter
        self._retry_after_until = time.monotonic() + total_delay
        self.tokens = 0.0
        logger.warning("Recorded HTTP 429; pausing API calls for %.2fs", total_delay)
