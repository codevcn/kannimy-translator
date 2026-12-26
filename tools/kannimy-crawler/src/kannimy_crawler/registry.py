"""Provider Registry and strict URL validation for Kannimy Crawler Subsystem."""

from __future__ import annotations

import logging
from typing import Any, Collection
from urllib.parse import ParseResult, unquote, urlparse

from kannimy_crawler.contracts import CrawlerProvider, UrlMatch, UrlTargetKind
from kannimy_crawler.errors import AmbiguousTargetError, InvalidArgumentError, UnsupportedUrlError

logger = logging.getLogger(__name__)


def validate_url_strict(
    url: str,
    *,
    allowed_hosts: Collection[str] | None = None,
    require_https: bool = True,
) -> ParseResult | None:
    """Strictly parse and validate an HTTP(S) URL without substring matching.

    Rejects option-injection inputs (leading '-'), userinfo (user:pass@host),
    disallowed schemes, missing hostnames, and hostnames outside exact allowlist.
    Returns ParseResult if valid, else None.
    """
    clean = url.strip()
    if not clean or clean.startswith("-"):
        return None
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in clean):
        return None
    if "\\" in clean:
        return None
    try:
        parsed = urlparse(clean)
        port = parsed.port  # Validates port syntax; urlparse alone ignores ':invalid'!
    except (ValueError, Exception):
        return None

    scheme = parsed.scheme.lower()
    allowed_schemes = ("https",) if require_https else ("https", "http")
    if scheme not in allowed_schemes:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    expected_default_port = 443 if scheme == "https" else 80
    if port is not None and port != expected_default_port:
        return None
    raw_host = parsed.hostname or ""
    if not raw_host or raw_host.endswith("."):
        return None
    hostname = raw_host.lower()
    if allowed_hosts is not None:
        normalized_hosts = {h.rstrip(".").lower() for h in allowed_hosts}
        if hostname not in normalized_hosts:
            return None
    path_parts = (parsed.path or "").split("/")
    for part in path_parts:
        if part in (".", ".."):
            return None
        decoded = unquote(part)
        decoded_twice = unquote(decoded)
        for cand in (decoded, decoded_twice):
            if cand in (".", "..") or "/" in cand or "\\" in cand or "\x00" in cand:
                return None
            if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cand):
                return None
    return parsed


class ProviderRegistry:
    """Registry managing available CrawlerProvider plugins."""

    def __init__(self) -> None:
        self._providers: dict[str, CrawlerProvider] = {}

    def register(self, provider: CrawlerProvider) -> None:
        """Register a new crawler provider instance."""
        pid = provider.provider_id.strip().lower()
        if not pid:
            raise ValueError("Provider ID cannot be empty.")
        if pid in self._providers:
            logger.warning("Overwriting existing provider for ID: %s", pid)
        self._providers[pid] = provider

    def get(self, provider_id: str) -> CrawlerProvider:
        """Lookup provider by its unique provider ID."""
        pid = provider_id.strip().lower()
        if pid not in self._providers:
            raise KeyError(
                f"No crawler provider registered with ID: '{provider_id}'. "
                f"Available: {list(self._providers.keys())}"
            )
        return self._providers[pid]

    def resolve_target(
        self,
        url: str,
        *,
        provider_id: str | None = None,
        expected_kind: UrlTargetKind | None = None,
    ) -> tuple[CrawlerProvider, UrlMatch]:
        """Resolve (provider, UrlMatch) using priority ordering and strict match rules."""
        clean_url = url.strip()
        if not clean_url or clean_url.startswith("-"):
            raise InvalidArgumentError(f"Invalid target URL: '{url}'")

        if provider_id is not None:
            pid = provider_id.strip().lower()
            try:
                provider = self.get(pid)
            except KeyError as exc:
                raise InvalidArgumentError(str(exc)) from exc
            matched = provider.match(clean_url)
            if matched is None:
                raise UnsupportedUrlError(
                    f"Provider '{pid}' cannot handle URL: '{url}'.",
                    provider=pid,
                )
            if expected_kind is not None and matched.kind != expected_kind:
                raise InvalidArgumentError(
                    f"Expected a {expected_kind} URL for provider '{pid}', got {matched.kind}: '{url}'.",
                    provider=pid,
                )
            return provider, matched

        candidates: list[tuple[int, int, CrawlerProvider, UrlMatch]] = []
        for provider in self._providers.values():
            try:
                matched = provider.match(clean_url)
            except Exception as exc:
                logger.debug("Provider '%s' error during match check: %s", provider.provider_id, exc)
                continue
            if matched is None:
                continue
            if expected_kind is not None and matched.kind != expected_kind:
                continue
            candidates.append((provider.priority, matched.confidence, provider, matched))

        if not candidates:
            raise UnsupportedUrlError(
                f"No acquisition provider can handle URL: '{url}'. "
                f"Registered providers: {list(self._providers.keys())}"
            )

        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        top_score = (candidates[0][0], candidates[0][1])
        tied = [item for item in candidates if (item[0], item[1]) == top_score]
        if len(tied) > 1:
            provider_ids = [item[2].provider_id for item in tied]
            raise AmbiguousTargetError(
                f"Multiple providers match URL '{url}' with equal priority {top_score}: {provider_ids}. "
                f"Re-run with --provider <id>.",
                details={"candidates": provider_ids},
            )
        return tied[0][2], tied[0][3]

    def resolve(self, url: str) -> CrawlerProvider:
        """Resolve the highest-priority provider capable of handling the specified URL."""
        provider, _ = self.resolve_target(url)
        return provider

    def list_providers(self) -> list[str]:
        """List all registered provider IDs."""
        return list(self._providers.keys())

    def describe_providers(self) -> list[dict[str, Any]]:
        """Return structured metadata, capabilities, and availability for all providers."""
        details: list[dict[str, Any]] = []
        for provider in self._providers.values():
            avail = provider.availability()
            details.append(
                {
                    "provider_id": provider.provider_id,
                    "priority": provider.priority,
                    "capabilities": provider.capabilities.model_dump(),
                    "availability": avail.model_dump(),
                }
            )
        return details


_GLOBAL_REGISTRY: ProviderRegistry | None = None


def get_crawler_registry() -> ProviderRegistry:
    """Retrieve or initialize the global provider registry."""
    global _GLOBAL_REGISTRY
    if _GLOBAL_REGISTRY is None:
        _GLOBAL_REGISTRY = ProviderRegistry()
        _register_builtin_providers(_GLOBAL_REGISTRY)
    return _GLOBAL_REGISTRY


def _register_builtin_providers(registry: ProviderRegistry) -> None:
    """Register built-in providers lazily."""
    for mod_path, cls_name in (
        ("kannimy_crawler.providers.mangadex.provider", "MangaDexProvider"),
        ("kannimy_crawler.providers.webtoons.provider", "WebtoonsProvider"),
        ("kannimy_crawler.providers.comix.provider", "ComixProvider"),
    ):
        try:
            module = __import__(mod_path, fromlist=[cls_name])
            provider_cls = getattr(module, cls_name)
            registry.register(provider_cls())
        except ImportError as exc:
            logger.debug("Provider '%s.%s' not available: %s", mod_path, cls_name, exc)
