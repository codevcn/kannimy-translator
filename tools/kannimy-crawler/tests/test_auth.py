"""Tests for MangaDex Personal API Client OAuth 2.0 auth and origin-bound headers."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from kannimy_crawler.providers.mangadex.auth import MangaDexAuthError, MangaDexTokenManager
from kannimy_crawler.providers.mangadex.client import MangaDexClient


def _mock_response(status_code: int, payload: dict, headers: dict | None = None) -> MagicMock:
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.json.return_value = payload
    return resp


@pytest.mark.asyncio
async def test_anonymous_mode_when_unconfigured(tmp_path: Path):
    tm = MangaDexTokenManager(
        token_file=tmp_path / "tokens.json",
        client_file=tmp_path / "client.json",
        env={},
    )
    assert tm.is_configured() is False
    assert await tm.get_access_token() is None
    st = tm.status()
    assert st["mode"] == "anonymous"
    assert st["has_access_token"] is False


@pytest.mark.asyncio
async def test_login_persists_tokens_without_password_and_status_redacts_secrets(tmp_path: Path):
    token_file = tmp_path / "tokens.json"
    client_file = tmp_path / "client.json"
    tm = MangaDexTokenManager(token_file=token_file, client_file=client_file, env={})

    with patch.object(
        tm,
        "_post_token_form",
        new=AsyncMock(
            return_value={
                "access_token": "tok_access_secret_value",
                "refresh_token": "tok_refresh_secret_value",
                "expires_in": 900,
                "refresh_expires_in": 2592000,
                "token_type": "Bearer",
            }
        ),
    ) as mock_post:
        st = await tm.login_with_password(
            username="alice",
            password="super_secret_password",
            client_id="personal-client-123",
            client_secret="super_secret_client_key",
            save_client=True,
        )

    assert mock_post.await_args.args[0]["grant_type"] == "password"
    raw_tokens = token_file.read_text(encoding="utf-8")
    assert "super_secret_password" not in raw_tokens
    assert "super_secret_client_key" not in raw_tokens
    assert client_file.is_file()

    # Status must never expose tokens or client secrets
    st_text = str(st)
    assert st["mode"] == "authenticated"
    assert st["access_token_valid"] is True
    assert st["refresh_token_valid"] is True
    assert "tok_access_secret_value" not in st_text
    assert "tok_refresh_secret_value" not in st_text
    assert "super_secret_client_key" not in st_text

    # logout clears tokens (and client when requested)
    out = tm.logout(clear_client=True)
    assert out["removed_tokens"] is True
    assert out["removed_client"] is True
    assert not token_file.exists()
    assert not client_file.exists()


@pytest.mark.asyncio
async def test_auto_refresh_when_access_token_expired(tmp_path: Path):
    token_file = tmp_path / "tokens.json"
    client_file = tmp_path / "client.json"
    tm = MangaDexTokenManager(token_file=token_file, client_file=client_file, env={})
    tm.save_client_credentials("personal-client-1", "client-sec-1")
    tm._persist_tokens(
        {
            "access_token": "old_expired",
            "refresh_token": "rt_valid",
            "expires_in": -10,
            "refresh_expires_in": 3600,
        },
        client_id="personal-client-1",
        username="alice",
    )

    with patch.object(
        tm,
        "_post_token_form",
        new=AsyncMock(return_value={"access_token": "new_fresh", "expires_in": 900}),
    ) as mock_post:
        tok = await tm.get_access_token()

    assert tok == "new_fresh"
    assert mock_post.await_args.args[0]["grant_type"] == "refresh_token"
    assert mock_post.await_args.args[0]["refresh_token"] == "rt_valid"


@pytest.mark.asyncio
async def test_client_sends_bearer_only_to_api_origin_and_retries_once_on_401(tmp_path: Path):
    tm = MangaDexTokenManager(
        token_file=tmp_path / "tokens.json",
        client_file=tmp_path / "client.json",
        env={},
    )
    tm.save_client_credentials("cid", "csec")
    tm._persist_tokens(
        {"access_token": "tok_1", "refresh_token": "rt_1", "expires_in": 900, "refresh_expires_in": 3600},
        client_id="cid",
    )
    client = MangaDexClient(token_manager=tm, use_auth=True, max_retries=1)

    # Origin guard: never attach Bearer to external CDN
    cdn_headers = await client._build_request_headers("https://uploads.mangadex.org/covers/x/y.jpg")
    assert "Authorization" not in cdn_headers
    api_headers = await client._build_request_headers("https://api.mangadex.org/auth/check")
    assert api_headers["Authorization"] == "Bearer tok_1"

    mock_http = AsyncMock()
    mock_http.is_closed = False
    mock_http.request.side_effect = [
        _mock_response(401, {}),
        _mock_response(200, {"result": "ok", "isAuthenticated": True}),
    ]
    client._client = mock_http
    client._client_loop = asyncio.get_running_loop()

    with patch.object(
        tm,
        "_post_token_form",
        new=AsyncMock(return_value={"access_token": "tok_2", "expires_in": 900}),
    ):
        res = await client.check_auth()

    assert res["isAuthenticated"] is True
    assert mock_http.request.call_count == 2
    first_hdr = mock_http.request.call_args_list[0].kwargs["headers"]["Authorization"]
    second_hdr = mock_http.request.call_args_list[1].kwargs["headers"]["Authorization"]
    assert (first_hdr, second_hdr) == ("Bearer tok_1", "Bearer tok_2")
    await client.close()


@pytest.mark.asyncio
async def test_client_blocks_redirect_without_forwarding_auth(tmp_path: Path):
    tm = MangaDexTokenManager(token_file=tmp_path / "t.json", client_file=tmp_path / "c.json", env={})
    client = MangaDexClient(token_manager=tm, use_auth=False, max_retries=0)
    mock_http = AsyncMock()
    mock_http.is_closed = False
    mock_http.request.return_value = _mock_response(302, {}, headers={"location": "https://evil.example/steal"})
    client._client = mock_http
    client._client_loop = asyncio.get_running_loop()

    with pytest.raises(RuntimeError, match="Unexpected redirect"):
        await client.get_manga_metadata("f0e7d5cf-7952-4752-b816-52f9b8c628e9")
    await client.close()


@pytest.mark.asyncio
async def test_expired_refresh_without_secret_raises_clear_error(tmp_path: Path):
    tm = MangaDexTokenManager(token_file=tmp_path / "t.json", client_file=tmp_path / "c.json", env={})
    tm._persist_tokens(
        {"access_token": "old", "refresh_token": "rt", "expires_in": -10, "refresh_expires_in": -10},
        client_id="cid",
    )
    with pytest.raises(MangaDexAuthError, match="auth login"):
        await tm.get_access_token()


@pytest.mark.asyncio
async def test_at_home_uses_separate_rate_limiter(tmp_path: Path):
    tm = MangaDexTokenManager(token_file=tmp_path / "t.json", client_file=tmp_path / "c.json", env={})
    gen_limiter = MagicMock()
    gen_limiter.acquire = AsyncMock()
    gen_limiter.update_from_headers = MagicMock()

    athome_limiter = MagicMock()
    athome_limiter.acquire = AsyncMock()
    athome_limiter.update_from_headers = MagicMock()

    client = MangaDexClient(
        rate_limiter=gen_limiter,
        at_home_rate_limiter=athome_limiter,
        token_manager=tm,
        use_auth=False,
    )
    mock_http = AsyncMock()
    mock_http.is_closed = False
    mock_http.request.return_value = _mock_response(200, {"result": "ok", "baseUrl": "https://node.mangadex.network"})
    client._client = mock_http
    client._client_loop = asyncio.get_running_loop()

    await client.get_at_home_server("522ee604-bb70-4f53-b26a-93979ea23ac4")
    assert athome_limiter.acquire.await_count == 1
    assert gen_limiter.acquire.await_count == 0
    await client.close()
