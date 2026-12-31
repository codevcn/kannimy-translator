"""Upload provider registry."""

from __future__ import annotations

from typing import Any

from kannimy_uploader.contracts import UploadProvider
from kannimy_uploader.errors import InvalidArgumentError


class UploadRegistry:
    """Registry managing available UploadProvider implementations."""

    def __init__(self) -> None:
        self._providers: dict[str, UploadProvider] = {}

    def register(self, provider: UploadProvider) -> None:
        pid = provider.provider_id.strip().lower()
        if not pid:
            raise ValueError("Provider ID cannot be empty.")
        self._providers[pid] = provider

    def get(self, provider_id: str) -> UploadProvider:
        pid = provider_id.strip().lower()
        if pid not in self._providers:
            raise InvalidArgumentError(
                f"Unknown upload service '{provider_id}'. Available: {sorted(self._providers.keys())}"
            )
        return self._providers[pid]

    def list_providers(self) -> list[str]:
        return sorted(self._providers.keys())

    def describe_providers(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for pid in sorted(self._providers.keys()):
            provider = self._providers[pid]
            avail = provider.availability()
            rows.append({
                "provider_id": pid,
                "capabilities": provider.capabilities.model_dump(),
                "availability": avail.model_dump(),
            })
        return rows
