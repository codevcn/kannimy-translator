"""MangaDex Personal API Client OAuth 2.0 Token Manager.

Follows official MangaDex authentication docs (auth.mangadex.org Keycloak OIDC):
- Endpoint: POST https://auth.mangadex.org/realms/mangadex/protocol/openid-connect/token
- Content-Type: application/x-www-form-urlencoded (NOT JSON)
- Never stores the user's MangaDex password on disk.
- Never prints or logs tokens, passwords, or client secrets.
- Falls back cleanly to anonymous mode when no credentials/tokens are configured.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

MANGADEX_TOKEN_URL = "https://auth.mangadex.org/realms/mangadex/protocol/openid-connect/token"
DEFAULT_CONFIG_DIR = Path.home() / ".kannimy"
DEFAULT_TOKEN_FILE = DEFAULT_CONFIG_DIR / "mangadex_tokens.json"
DEFAULT_CLIENT_FILE = DEFAULT_CONFIG_DIR / "mangadex_client.json"
ACCESS_TOKEN_SKEW_S = 60.0
REFRESH_TOKEN_SKEW_S = 60.0


class MangaDexAuthError(RuntimeError):
    """Raised when MangaDex authentication or token refresh fails."""


def _restrict_permissions(path: Path) -> None:
    """Best-effort restrictive file permissions (effective on POSIX; safe no-op on Windows)."""
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _restrict_permissions(tmp)
    os.replace(tmp, path)
    _restrict_permissions(path)


def _extract_oauth_error(response: httpx.Response) -> str:
    """Extract safe non-secret error message from OAuth error JSON."""
    try:
        data = response.json()
        err = data.get("error") or ""
        desc = data.get("error_description") or ""
        detail = " - ".join(part for part in (err, desc) if part)
        return detail or f"HTTP {response.status_code}"
    except Exception:
        return f"HTTP {response.status_code}"


def _inspect_jwt_has_sub(token: str | None) -> bool | None:
    """Inspect JWT payload (without logging/exposing claims) to report whether 'sub' is present."""
    if not token or token.count(".") != 2:
        return None
    try:
        payload_b64 = token.split(".")[1]
        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        if not isinstance(payload, dict):
            return None
        sub = payload.get("sub")
        return bool(isinstance(sub, str) and sub.strip())
    except Exception:
        return None


class MangaDexTokenManager:
    """Manages MangaDex Personal Client access/refresh tokens with safe local persistence."""

    def __init__(
        self,
        *,
        token_file: Path | str | None = None,
        client_file: Path | str | None = None,
        token_url: str = MANGADEX_TOKEN_URL,
        timeout_seconds: float = 20.0,
        user_agent: str = "KannimyCrawler/0.1.0",
        env: dict[str, str] | None = None,
    ):
        self._env = os.environ if env is None else env
        env_token_file = self._env.get("MANGADEX_TOKEN_FILE")
        env_client_file = self._env.get("MANGADEX_CLIENT_FILE")
        self.token_file = Path(token_file or env_token_file or DEFAULT_TOKEN_FILE).expanduser()
        self.client_file = Path(client_file or env_client_file or DEFAULT_CLIENT_FILE).expanduser()
        self.token_url = token_url
        self.timeout_seconds = timeout_seconds
        self.user_agent = user_agent
        self._lock: asyncio.Lock | None = None
        self._lock_loop: Any = None

    def _get_lock(self) -> asyncio.Lock:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    def _load_json(self, path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.warning("Could not parse auth state file %s: %s", path.name, exc)
            return {}

    def _resolve_client_credentials(self) -> tuple[str | None, str | None]:
        """Resolve client_id/client_secret from env first, then optional client file, then token file client_id."""
        saved_client = self._load_json(self.client_file)
        saved_tokens = self._load_json(self.token_file)
        client_id = (
            self._env.get("MANGADEX_CLIENT_ID")
            or saved_client.get("client_id")
            or saved_tokens.get("client_id")
        )
        client_secret = self._env.get("MANGADEX_CLIENT_SECRET") or saved_client.get("client_secret")
        return (client_id or None), (client_secret or None)

    def _resolve_password_env(self) -> tuple[str | None, str | None]:
        username = self._env.get("MANGADEX_USERNAME") or None
        password = self._env.get("MANGADEX_PASSWORD") or None
        return username, password

    def save_client_credentials(self, client_id: str, client_secret: str) -> None:
        """Persist Personal API Client credentials outside the repository."""
        _atomic_write_json(
            self.client_file,
            {
                "client_id": client_id.strip(),
                "client_secret": client_secret.strip(),
                "saved_at": time.time(),
            },
        )

    def _persist_tokens(
        self,
        data: dict[str, Any],
        *,
        client_id: str,
        username: str | None = None,
        previous_refresh_token: str | None = None,
        previous_refresh_expires_at: float | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        access_token = data.get("access_token")
        if not access_token or not isinstance(access_token, str):
            raise MangaDexAuthError("MangaDex token response missing access_token.")

        expires_in = float(data.get("expires_in") or 900)
        refresh_token = data.get("refresh_token") or previous_refresh_token
        if "refresh_expires_in" in data and data["refresh_expires_in"] is not None:
            refresh_expires_in = float(data["refresh_expires_in"])
            refresh_expires_at: float | None = now + refresh_expires_in if refresh_expires_in > 0 else None
        else:
            refresh_expires_at = previous_refresh_expires_at

        existing = self._load_json(self.token_file)
        record: dict[str, Any] = {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "token_type": data.get("token_type") or "Bearer",
            "expires_at": now + expires_in,
            "refresh_expires_at": refresh_expires_at,
            "client_id": client_id,
            "username": username or existing.get("username"),
            "updated_at": now,
        }
        _atomic_write_json(self.token_file, record)
        return record

    async def _post_token_form(self, form_data: dict[str, str]) -> dict[str, Any]:
        headers = {
            "User-Agent": self.user_agent,
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        }
        async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout_seconds), follow_redirects=False) as client:
            response = await client.post(self.token_url, data=form_data, headers=headers)
        if response.status_code != 200:
            raise MangaDexAuthError(
                f"MangaDex OAuth token request failed: {_extract_oauth_error(response)}"
            )
        payload = response.json()
        if not isinstance(payload, dict):
            raise MangaDexAuthError("Unexpected non-object response from MangaDex token endpoint.")
        return payload

    async def login_with_password(
        self,
        *,
        username: str,
        password: str,
        client_id: str,
        client_secret: str,
        save_client: bool = False,
    ) -> dict[str, Any]:
        """Authenticate via OAuth 2.0 password grant and persist tokens (never saves password)."""
        if not all(v and v.strip() for v in (username, password, client_id, client_secret)):
            raise MangaDexAuthError("username, password, client_id, and client_secret are all required.")
        async with self._get_lock():
            payload = await self._post_token_form(
                {
                    "grant_type": "password",
                    "username": username.strip(),
                    "password": password,
                    "client_id": client_id.strip(),
                    "client_secret": client_secret.strip(),
                }
            )
            self._persist_tokens(payload, client_id=client_id.strip(), username=username.strip())
            if save_client:
                self.save_client_credentials(client_id.strip(), client_secret.strip())
            return self.status()

    async def refresh_access_token(self) -> str:
        """Refresh access token using stored refresh_token + client_id/client_secret."""
        async with self._get_lock():
            return await self._refresh_locked()

    async def _refresh_locked(self) -> str:
        tokens = self._load_json(self.token_file)
        refresh_token = tokens.get("refresh_token")
        refresh_expires_at = tokens.get("refresh_expires_at")
        if not refresh_token or not isinstance(refresh_token, str):
            raise MangaDexAuthError(
                "No refresh_token available. Run 'kannimy-crawler auth login' to authenticate."
            )
        if isinstance(refresh_expires_at, (int, float)) and refresh_expires_at - REFRESH_TOKEN_SKEW_S <= time.time():
            raise MangaDexAuthError(
                "Stored refresh_token has expired. Run 'kannimy-crawler auth login' again."
            )

        client_id, client_secret = self._resolve_client_credentials()
        if not client_id or not client_secret:
            raise MangaDexAuthError(
                "Missing client_id or client_secret for token refresh. Set MANGADEX_CLIENT_ID and "
                "MANGADEX_CLIENT_SECRET or re-login with --save-client."
            )

        payload = await self._post_token_form(
            {
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": client_id,
                "client_secret": client_secret,
            }
        )
        updated = self._persist_tokens(
            payload,
            client_id=client_id,
            previous_refresh_token=refresh_token,
            previous_refresh_expires_at=refresh_expires_at if isinstance(refresh_expires_at, (int, float)) else None,
        )
        return str(updated["access_token"])

    def is_configured(self) -> bool:
        """True if tokens exist or all 4 password-grant env vars are present."""
        tokens = self._load_json(self.token_file)
        if tokens.get("access_token") or tokens.get("refresh_token"):
            return True
        client_id, client_secret = self._resolve_client_credentials()
        username, password = self._resolve_password_env()
        return bool(username and password and client_id and client_secret)

    async def get_access_token(self, *, force_refresh: bool = False) -> str | None:
        """
        Return a valid Bearer access_token, refreshing if expired.
        Returns None cleanly in anonymous mode when no auth state or env creds exist.
        """
        async with self._get_lock():
            tokens = self._load_json(self.token_file)
            now = time.time()
            access_token = tokens.get("access_token")
            expires_at = tokens.get("expires_at")

            if (
                not force_refresh
                and isinstance(access_token, str)
                and access_token
                and isinstance(expires_at, (int, float))
                and expires_at - ACCESS_TOKEN_SKEW_S > now
            ):
                return access_token

            refresh_token = tokens.get("refresh_token")
            refresh_expires_at = tokens.get("refresh_expires_at")
            client_id, client_secret = self._resolve_client_credentials()
            refresh_valid = bool(
                isinstance(refresh_token, str)
                and refresh_token
                and (
                    not isinstance(refresh_expires_at, (int, float))
                    or refresh_expires_at - REFRESH_TOKEN_SKEW_S > now
                )
            )

            if refresh_valid and client_id and client_secret:
                return await self._refresh_locked()

            username, password = self._resolve_password_env()
            if username and password and client_id and client_secret:
                payload = await self._post_token_form(
                    {
                        "grant_type": "password",
                        "username": username,
                        "password": password,
                        "client_id": client_id,
                        "client_secret": client_secret,
                    }
                )
                updated = self._persist_tokens(payload, client_id=client_id, username=username)
                return str(updated["access_token"])

            if access_token or refresh_token:
                raise MangaDexAuthError(
                    "MangaDex token expired and cannot be refreshed automatically. "
                    "Provide MANGADEX_CLIENT_ID/MANGADEX_CLIENT_SECRET or run 'kannimy-crawler auth login'."
                )
            return None

    def logout(self, *, clear_client: bool = False) -> dict[str, Any]:
        """Remove persisted token file (and optionally saved client credentials)."""
        removed_tokens = False
        removed_client = False
        if self.token_file.exists():
            self.token_file.unlink()
            removed_tokens = True
        if clear_client and self.client_file.exists():
            self.client_file.unlink()
            removed_client = True
        return {
            "status": "OK",
            "removed_tokens": removed_tokens,
            "removed_client": removed_client,
            "token_file": str(self.token_file),
            "client_file": str(self.client_file),
        }

    def status(self) -> dict[str, Any]:
        """Return strictly non-secret authentication state summary."""
        now = time.time()
        tokens = self._load_json(self.token_file)
        client_id, client_secret = self._resolve_client_credentials()
        username, password = self._resolve_password_env()

        has_access = bool(tokens.get("access_token"))
        expires_at = tokens.get("expires_at")
        access_remaining = int(max(0, expires_at - now)) if isinstance(expires_at, (int, float)) else None
        access_valid = bool(has_access and isinstance(expires_at, (int, float)) and expires_at - ACCESS_TOKEN_SKEW_S > now)

        has_refresh = bool(tokens.get("refresh_token"))
        refresh_exp = tokens.get("refresh_expires_at")
        refresh_remaining = int(max(0, refresh_exp - now)) if isinstance(refresh_exp, (int, float)) else None
        refresh_valid = bool(
            has_refresh
            and (not isinstance(refresh_exp, (int, float)) or refresh_exp - REFRESH_TOKEN_SKEW_S > now)
        )

        has_password_env = bool(username and password and client_id and client_secret)
        mode = "authenticated" if (access_valid or (refresh_valid and client_id and client_secret) or has_password_env) else "anonymous"

        return {
            "mode": mode,
            "username": tokens.get("username") or username,
            "has_access_token": has_access,
            "access_token_valid": access_valid,
            "access_expires_in_s": access_remaining,
            "token_has_sub": _inspect_jwt_has_sub(tokens.get("access_token")) if has_access else None,
            "has_refresh_token": has_refresh,
            "refresh_token_valid": refresh_valid,
            "refresh_expires_in_s": refresh_remaining,
            "has_client_id": bool(client_id),
            "has_client_secret": bool(client_secret),
            "has_password_env": has_password_env,
            "token_file": str(self.token_file),
            "client_file": str(self.client_file),
            "client_file_exists": self.client_file.is_file(),
        }
