"""MangaDex Official REST API v5 Client for kannimy-crawler."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Sequence
from urllib.parse import urlparse
import uuid

import httpx

from kannimy_crawler.providers.mangadex.auth import MangaDexTokenManager
from kannimy_crawler.providers.mangadex.rate_limiter import MangaDexRateLimiter

logger = logging.getLogger(__name__)

MANGADEX_API_BASE_URL: str = "https://api.mangadex.org"
CHAPTER_URL_PATTERN = re.compile(
    r"^https?://(?:www\.)?mangadex\.org/chapter/([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})(?:[/?#].*)?$"
)
TITLE_URL_PATTERN = re.compile(
    r"^https?://(?:www\.)?mangadex\.org/title/([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})(?:[/?#].*)?$"
)
UUID_PATTERN = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
ALL_CONTENT_RATINGS = ("safe", "suggestive", "erotica", "pornographic")


def extract_chapter_id_from_url(url: str) -> str | None:
    """Extract and validate chapter UUID from a MangaDex chapter URL or raw UUID."""
    clean = url.strip()
    match = CHAPTER_URL_PATTERN.match(clean)
    if match:
        return str(uuid.UUID(match.group(1).lower()))
    if UUID_PATTERN.match(clean):
        return str(uuid.UUID(clean))
    return None


def extract_manga_id_from_url(url: str) -> str | None:
    """Extract and validate manga/title UUID from a MangaDex title URL or raw UUID."""
    clean = url.strip()
    match = TITLE_URL_PATTERN.match(clean)
    if match:
        return str(uuid.UUID(match.group(1).lower()))
    if UUID_PATTERN.match(clean):
        return str(uuid.UUID(clean))
    return None


class MangaDexClient:
    """Async client for the official MangaDex REST API v5."""

    def __init__(
        self,
        base_url: str = MANGADEX_API_BASE_URL,
        rate_limiter: MangaDexRateLimiter | None = None,
        at_home_rate_limiter: MangaDexRateLimiter | None = None,
        token_manager: MangaDexTokenManager | None = None,
        use_auth: bool = True,
        timeout_seconds: float = 30.0,
        max_retries: int = 4,
        user_agent: str = "KannimyCrawler/0.1.0",
        custom_headers: dict[str, str] | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        parsed_base = urlparse(self.base_url)
        self._api_origin = (parsed_base.scheme.lower(), parsed_base.netloc.lower())
        self.rate_limiter = rate_limiter or MangaDexRateLimiter(requests_per_second=4.0, burst_limit=5)
        # /at-home/server/{id} is capped at ~40 req/min separately from the general 5 req/s API limit
        self.at_home_rate_limiter = at_home_rate_limiter or MangaDexRateLimiter(
            requests_per_second=38.0 / 60.0,
            burst_limit=2,
        )
        self.use_auth = use_auth
        self.token_manager = token_manager if token_manager is not None else MangaDexTokenManager(user_agent=user_agent)
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.headers = {
            "User-Agent": user_agent,
            "Accept": "application/json",
        }
        if custom_headers:
            self.headers.update(custom_headers)
        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        if self._client is None or self._client.is_closed or self._client_loop is not current_loop:
            # Disable automatic redirects so Bearer tokens are strictly bound to self._api_origin
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_seconds),
                headers=self.headers,
                follow_redirects=False,
            )
            self._client_loop = current_loop
        return self._client

    def _is_api_origin(self, url: str) -> bool:
        parsed = urlparse(url)
        return (parsed.scheme.lower(), parsed.netloc.lower()) == self._api_origin

    async def _build_request_headers(self, url: str, *, force_refresh: bool = False) -> dict[str, str]:
        headers = dict(self.headers)
        if self.use_auth and self.token_manager is not None and self._is_api_origin(url):
            token = await self.token_manager.get_access_token(force_refresh=force_refresh)
            if token:
                headers["Authorization"] = f"Bearer {token}"
        return headers

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            try:
                if self._client_loop is asyncio.get_running_loop():
                    await self._client.aclose()
            except Exception:
                pass
        self._client = None
        self._client_loop = None

    async def _request_with_retry(
        self,
        method: str,
        endpoint: str,
        params: dict[str, Any] | Sequence[tuple[str, Any]] | None = None,
        *,
        limiter: MangaDexRateLimiter | None = None,
    ) -> dict[str, Any]:
        """Perform API request with rate limiting, origin-bound Bearer auth, and 401/429 retry."""
        client = await self._get_client()
        active_limiter = limiter or self.rate_limiter
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        backoff = 1.0
        refreshed_once = False

        for attempt in range(self.max_retries + 1):
            await active_limiter.acquire()
            try:
                req_headers = await self._build_request_headers(url, force_refresh=False)
                response = await client.request(method, url, params=params, headers=req_headers)
                active_limiter.update_from_headers(response.headers, status_code=response.status_code)

                if response.status_code in (301, 302, 303, 307, 308):
                    location = response.headers.get("location", "")
                    raise RuntimeError(
                        f"Unexpected redirect (HTTP {response.status_code}) from API endpoint '{endpoint}' to '{location}'."
                    )

                if response.status_code == 200:
                    data = response.json()
                    if data.get("result") == "error":
                        errors = data.get("errors", [])
                        detail = "; ".join(e.get("detail", str(e)) for e in errors)
                        raise ValueError(f"MangaDex API error: {detail}")
                    return data

                if (
                    response.status_code == 401
                    and not refreshed_once
                    and self.use_auth
                    and self.token_manager is not None
                    and "Authorization" in req_headers
                ):
                    refreshed_once = True
                    await self.token_manager.get_access_token(force_refresh=True)
                    continue

                if response.status_code == 404:
                    raise FileNotFoundError(f"MangaDex resource not found: {endpoint} (HTTP 404)")

                if response.status_code == 429:
                    retry_after_str = response.headers.get("retry-after")
                    wait_s = float(retry_after_str) if retry_after_str else backoff
                    active_limiter.record_429(wait_s)
                    if attempt == self.max_retries:
                        raise RuntimeError(f"MangaDex rate limit exceeded (HTTP 429) after {attempt} retries.")
                    await asyncio.sleep(wait_s)
                    backoff = min(backoff * 2.0, 16.0)
                    continue

                if response.status_code >= 500:
                    if attempt == self.max_retries:
                        response.raise_for_status()
                    logger.warning("MangaDex server error (HTTP %d). Retrying in %.1fs...", response.status_code, backoff)
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2.0, 16.0)
                    continue

                response.raise_for_status()

            except (httpx.ConnectError, httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout) as err:
                if attempt == self.max_retries:
                    raise RuntimeError(f"MangaDex network failure after {attempt} retries: {err}") from err
                logger.warning("Network issue (%s). Retrying in %.1fs...", err, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 16.0)

        raise RuntimeError(f"MangaDex request failed after {self.max_retries} attempts.")

    async def get_chapter_metadata(self, chapter_id: str) -> dict[str, Any]:
        """Fetch chapter details and linked manga/scanlation relationships."""
        endpoint = f"chapter/{chapter_id}"
        params = [
            ("includes[]", "manga"),
            ("includes[]", "scanlation_group"),
            ("includes[]", "user"),
        ]
        return await self._request_with_retry("GET", endpoint, params=params)

    async def get_manga_metadata(self, manga_id: str) -> dict[str, Any]:
        """Fetch manga series metadata including author, artist, and cover_art relationships."""
        endpoint = f"manga/{manga_id}"
        params = [
            ("includes[]", "author"),
            ("includes[]", "artist"),
            ("includes[]", "cover_art"),
        ]
        return await self._request_with_retry("GET", endpoint, params=params)

    async def get_manga_feed(
        self,
        manga_id: str,
        *,
        languages: Sequence[str] | None = None,
        limit: int = 100,
        offset: int = 0,
        content_ratings: Sequence[str] = ALL_CONTENT_RATINGS,
    ) -> dict[str, Any]:
        """Fetch one page of chapters from official /manga/{id}/feed (note: no chapter[] filter)."""
        params: list[tuple[str, Any]] = [
            ("includes[]", "scanlation_group"),
            ("order[chapter]", "asc"),
            ("limit", str(min(max(limit, 1), 500))),
            ("offset", str(max(offset, 0))),
        ]
        if languages:
            for lang in languages:
                params.append(("translatedLanguage[]", lang))
        for rating in content_ratings:
            params.append(("contentRating[]", rating))
        return await self._request_with_retry("GET", f"manga/{manga_id}/feed", params=params)

    async def list_all_chapters(
        self,
        manga_id: str,
        *,
        languages: Sequence[str] | None = None,
        max_items: int = 2000,
    ) -> list[dict[str, Any]]:
        """Paginate through /manga/{id}/feed and return all chapter objects."""
        items: list[dict[str, Any]] = []
        offset = 0
        page_size = 100
        while offset < max_items:
            resp = await self.get_manga_feed(
                manga_id, languages=languages, limit=page_size, offset=offset
            )
            batch = resp.get("data") or []
            items.extend(batch)
            total = int(resp.get("total") or len(items))
            offset += len(batch)
            if not batch or offset >= total:
                break
        return items

    async def check_auth(self) -> dict[str, Any]:
        """Call official GET /auth/check to verify whether the current Bearer token is accepted."""
        return await self._request_with_retry("GET", "auth/check")

    async def get_at_home_server(self, chapter_id: str, force_port_443: bool = True) -> dict[str, Any]:
        """Fetch MangaDex@Home node server information using the dedicated ~40 req/min limiter."""
        endpoint = f"at-home/server/{chapter_id}"
        params = {"forcePort443": "true" if force_port_443 else "false"}
        return await self._request_with_retry(
            "GET", endpoint, params=params, limiter=self.at_home_rate_limiter
        )
