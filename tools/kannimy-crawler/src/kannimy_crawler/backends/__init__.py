"""Reusable external acquisition backends for kannimy-crawler."""

from kannimy_crawler.backends.manga_downloader import (
    ENV_BIN_VAR,
    MangaDownloaderBackend,
    MangaDownloaderChapter,
    MangaDownloaderListing,
)

__all__ = [
    "ENV_BIN_VAR",
    "MangaDownloaderBackend",
    "MangaDownloaderChapter",
    "MangaDownloaderListing",
]
