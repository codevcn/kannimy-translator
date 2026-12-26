"""Tests for kannimy_crawler ProviderRegistry."""

from pathlib import Path

import pytest

from kannimy_crawler.contracts import (
    ChapterDescriptor,
    CrawlOptions,
    CrawlResult,
    CrawlerProvider,
    DownloadPlan,
)
from kannimy_crawler.registry import ProviderRegistry


class DummyProvider(CrawlerProvider):
    @property
    def provider_id(self) -> str:
        return "dummy"

    def can_handle(self, url: str) -> bool:
        return "dummy.example/chapter" in url

    async def inspect(self, url: str) -> ChapterDescriptor:
        raise NotImplementedError

    async def create_download_plan(self, chapter: ChapterDescriptor, options: CrawlOptions) -> DownloadPlan:
        raise NotImplementedError

    async def download(self, plan: DownloadPlan, staging_dir: Path) -> CrawlResult:
        raise NotImplementedError


def test_registry_lifecycle():
    reg = ProviderRegistry()
    p = DummyProvider()
    reg.register(p)
    assert reg.list_providers() == ["dummy"]
    assert reg.get("dummy") is p
    assert reg.resolve("https://dummy.example/chapter/1") is p

    with pytest.raises(ValueError, match="No acquisition provider"):
        reg.resolve("https://unsupported.example/1")
    with pytest.raises(KeyError, match="No crawler provider"):
        reg.get("missing")
