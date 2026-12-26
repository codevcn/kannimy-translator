"""Image Acquisition Engine for kannimy-crawler.

Handles:
- Bounded concurrent downloads via asyncio.Semaphore.
- Atomic writes: download to .part, compute SHA-256, verify with PIL, atomic os.replace.
- First-class resume: checks pre-existing files, validates image decode, skips re-download.
- Security: never leaks auth headers to CDN/image hosts; blocks non-HTTP schemes and private IPs;
  re-validates every HTTP redirect hop against SSRF rules.
- Generates staging AcquisitionManifest (kannimy-acquisition/1.0).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, NamedTuple
from urllib.parse import urljoin, urlparse

import httpx
from PIL import Image

from kannimy_crawler.contracts import (
    AcquisitionManifest,
    AssetDescriptor,
    CrawlOptions,
    CrawlResult,
    DownloadPageTask,
    DownloadPlan,
    ProvenanceDescriptor,
    SeriesDescriptor,
)
from kannimy_crawler.errors import StagingValidationError
from kannimy_crawler.paths import (
    atomic_write_bytes,
    create_exclusive_temp_file,
    ensure_no_reparse_ancestors,
    is_symlink_or_reparse_point,
    validate_safe_single_segment,
)

logger = logging.getLogger(__name__)
_PIL_LIMIT_LOCK = threading.Lock()
_PLAN_CACHE_FILENAME = ".url_plan_cache.json"

MAX_REDIRECTS = 5
DEFAULT_MAX_IMAGE_PIXELS = 89_478_485  # Matches Pillow's default decompression-bomb safety threshold
DEFAULT_MAX_IMAGE_DIMENSION = 65_535
DEFAULT_MAX_IMAGE_BYTES = 50 * 1024 * 1024  # 50 MiB per image
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_MIME_BY_EXT = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
_EXTS_BY_PIL_FORMAT = {
    "JPEG": frozenset({".jpg", ".jpeg"}),
    "PNG": frozenset({".png"}),
    "WEBP": frozenset({".webp"}),
}
_MIME_BY_PIL_FORMAT = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}


class ImageInspectionResult(NamedTuple):
    """Detailed Pillow inspection result including real format and rejection reason."""

    is_valid: bool
    sha256: str | None
    width: int | None
    height: int | None
    size_bytes: int
    pil_format: str | None
    mime_type: str | None
    reason: str | None = None


def is_safe_image_url(url: str) -> bool:
    """Validate URL to prevent SSRF and unsafe schemes."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return False
        hostname = parsed.hostname
        if not hostname:
            return False
        if hostname.lower() in ("localhost", "127.0.0.1", "::1"):
            return False
        try:
            ip = ipaddress.ip_address(hostname)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False
        except ValueError:
            pass
        return True
    except Exception:
        return False


def inspect_and_verify_image(
    file_path: Path,
    *,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    max_dimension: int = DEFAULT_MAX_IMAGE_DIMENSION,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    require_extension_match: bool = False,
) -> ImageInspectionResult:
    """
    Validate image header limits before full decode, verify actual Pillow format,
    load pixels fully, and compute SHA-256 without modifying source bytes.
    """
    if not file_path.exists():
        return ImageInspectionResult(False, None, None, None, 0, None, None, "file does not exist")
    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        return ImageInspectionResult(False, None, None, None, 0, None, None, "empty file")
    if size_bytes > max_bytes:
        return ImageInspectionResult(
            False, None, None, None, size_bytes, None, None,
            f"file size {size_bytes} exceeds max_bytes={max_bytes}",
        )

    sha256_hasher = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while chunk := fh.read(65536):
            sha256_hasher.update(chunk)
    sha256_hex = sha256_hasher.hexdigest()

    with _PIL_LIMIT_LOCK:
        prev_max_pixels = Image.MAX_IMAGE_PIXELS
        try:
            # Never disable MAX_IMAGE_PIXELS globally; apply explicit configured limit per check.
            Image.MAX_IMAGE_PIXELS = max_pixels
            with Image.open(file_path) as img:
                width, height = img.size
                pil_format = (img.format or "").upper() or None
                if width <= 0 or height <= 0:
                    return ImageInspectionResult(False, None, width, height, size_bytes, pil_format, None, "non-positive dimensions")
                if width > max_dimension or height > max_dimension:
                    return ImageInspectionResult(
                        False, None, width, height, size_bytes, pil_format, None,
                        f"image dimensions {width}x{height} exceed max_dimension={max_dimension}",
                    )
                if width * height > max_pixels:
                    return ImageInspectionResult(
                        False, None, width, height, size_bytes, pil_format, None,
                        f"image pixels {width * height} exceed max_pixels={max_pixels}",
                    )
                if pil_format not in _EXTS_BY_PIL_FORMAT:
                    return ImageInspectionResult(
                        False, None, width, height, size_bytes, pil_format, None,
                        f"unsupported image format '{pil_format or 'unknown'}'",
                    )
                if require_extension_match:
                    suffix = file_path.suffix.lower()
                    if suffix not in _EXTS_BY_PIL_FORMAT[pil_format]:
                        return ImageInspectionResult(
                            False, None, width, height, size_bytes, pil_format, None,
                            f"extension '{suffix}' does not match real image format '{pil_format}'",
                        )
                img.verify()

            with Image.open(file_path) as img:
                img.load()
                width, height = img.size
                pil_format = (img.format or "").upper()

            return ImageInspectionResult(
                True,
                sha256_hex,
                width,
                height,
                size_bytes,
                pil_format,
                _MIME_BY_PIL_FORMAT.get(pil_format, "application/octet-stream"),
                None,
            )
        except Exception as exc:
            logger.warning("Image verification failed for %s: %s", file_path.name, exc)
            return ImageInspectionResult(False, None, None, None, size_bytes, None, None, str(exc))
        finally:
            Image.MAX_IMAGE_PIXELS = prev_max_pixels


def verify_image_file(
    file_path: Path,
    *,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    max_dimension: int = DEFAULT_MAX_IMAGE_DIMENSION,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> tuple[bool, str | None, int | None, int | None, int]:
    """
    Verify image integrity using PIL and compute SHA-256.
    Returns: (is_valid, sha256_hex, width, height, file_size_bytes)
    """
    res = inspect_and_verify_image(
        file_path,
        max_pixels=max_pixels,
        max_dimension=max_dimension,
        max_bytes=max_bytes,
    )
    return res.is_valid, res.sha256, res.width, res.height, res.size_bytes


class ImageDownloader:
    """Bounded concurrent image asset downloader with per-hop redirect SSRF validation."""

    def __init__(
        self,
        options: CrawlOptions | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ):
        self.options = options or CrawlOptions()
        self.progress_callback = progress_callback
        self._newly_downloaded = 0

    async def _stream_with_safe_redirects(
        self,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        part_path: Path,
    ) -> tuple[str, int]:
        """Stream response while validating every redirect target with is_safe_image_url()."""
        current_url = url
        for _ in range(MAX_REDIRECTS + 1):
            if not is_safe_image_url(current_url):
                raise ValueError(f"Unsafe or blocked redirect/image URL: {current_url}")

            async with client.stream("GET", current_url, headers=headers, follow_redirects=False) as response:
                status = response.status_code
                resp_headers = getattr(response, "headers", {})
                if status in _REDIRECT_STATUSES:
                    location = resp_headers.get("location") if hasattr(resp_headers, "get") else None
                    if not location:
                        raise RuntimeError(f"HTTP {status} redirect without Location header from {current_url}")
                    current_url = urljoin(current_url, location)
                    if not is_safe_image_url(current_url):
                        raise ValueError(f"Blocked unsafe redirect target: {current_url}")
                    continue

                if status == 429:
                    return current_url, 429

                if status != 200:
                    raise RuntimeError(f"HTTP {status} downloading image from {current_url}")

                ct = resp_headers.get("content-type", "").lower() if hasattr(resp_headers, "get") else ""
                if "text/html" in ct or "application/json" in ct:
                    raise ValueError(
                        f"Endpoint returned invalid non-image content-type '{ct}' from {current_url}"
                    )

                part_path.parent.mkdir(parents=True, exist_ok=True)
                with open(part_path, "wb") as fh:
                    async for chunk in response.aiter_bytes(chunk_size=65536):
                        fh.write(chunk)
                return current_url, 200

        raise RuntimeError(f"Exceeded maximum redirects ({MAX_REDIRECTS}) downloading from {url}")

    async def _download_single_page(
        self,
        task: DownloadPageTask,
        staging_dir: Path,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        *,
        cached_entries: dict[str, dict[str, Any]] | None = None,
        cache_lock: asyncio.Lock | None = None,
        cache_path: Path | None = None,
        cache_identity: dict[str, Any] | None = None,
    ) -> AssetDescriptor:
        """Download one image page atomically with identity-bound resume and symlink guards."""
        safe_filename = validate_safe_single_segment(task.filename, label="download filename")
        target_path = staging_dir / safe_filename
        ensure_no_reparse_ancestors(target_path, stop_at=staging_dir, label="download target")
        if is_symlink_or_reparse_point(target_path):
            raise StagingValidationError(f"Blocked symlink or reparse point at download target: {target_path}")
        mime_type = _MIME_BY_EXT.get(Path(safe_filename).suffix.lower(), "image/jpeg")

        # 1. Identity-bound Resume Check (CRAWLER-R1-A04 / R2-A02):
        # Never reuse a pre-existing file solely because Pillow decodes it when expected_sha256 is None.
        max_px = self.options.max_image_pixels or DEFAULT_MAX_IMAGE_PIXELS
        max_dim = self.options.max_image_dimension or DEFAULT_MAX_IMAGE_DIMENSION
        max_sz = self.options.max_image_bytes or DEFAULT_MAX_IMAGE_BYTES
        if target_path.exists():
            cached_meta = (cached_entries or {}).get(safe_filename)
            can_trust_cache = bool(
                task.expected_sha256
                or (
                    isinstance(cached_meta, dict)
                    and cached_meta.get("remote_url") == task.remote_url
                    and isinstance(cached_meta.get("sha256"), str)
                )
            )
            if can_trust_cache:
                expected_hash = task.expected_sha256 or str(cached_meta["sha256"])  # type: ignore[index]
                valid, sha256_hex, width, height, size_bytes = verify_image_file(
                    target_path,
                    max_pixels=max_px,
                    max_dimension=max_dim,
                    max_bytes=max_sz,
                )
                if valid and sha256_hex and sha256_hex.lower() == expected_hash.lower():
                    if self.progress_callback:
                        self.progress_callback(task.index, task.index, f"Skipped (cached): {safe_filename}")
                    return AssetDescriptor(
                        index=task.index,
                        filename=safe_filename,
                        url=task.remote_url,
                        sha256=sha256_hex,
                        width=width,
                        height=height,
                        size_bytes=size_bytes,
                        mime_type=mime_type,
                    )
                logger.warning("Pre-existing %s failed cache hash/decode verification. Re-downloading.", safe_filename)
                target_path.unlink(missing_ok=True)
            else:
                logger.info("Pre-existing %s has no matching plan cache identity. Re-downloading.", safe_filename)
                target_path.unlink(missing_ok=True)

        # 2. SSRF check on initial URLs
        urls_to_try = [task.remote_url] + task.fallback_urls
        valid_urls = [u for u in urls_to_try if is_safe_image_url(u)]
        if not valid_urls:
            raise ValueError(f"Unsafe or invalid image URL for page {task.index}: {task.remote_url}")

        # 3. Bounded Concurrent Download using exclusive temp files (no fixed .part symlink risk!)
        async with semaphore:
            last_err: Exception | None = None
            download_headers = {
                "User-Agent": "KannimyCrawler/0.1.0",
                "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
            }
            for url in valid_urls:
                for attempt in range(self.options.max_retries + 1):
                    part_path = create_exclusive_temp_file(staging_dir, prefix=f".{safe_filename}.", suffix=".part")
                    try:
                        final_url, status = await self._stream_with_safe_redirects(
                            client, url, download_headers, part_path
                        )
                        if status == 429:
                            part_path.unlink(missing_ok=True)
                            last_err = RuntimeError(f"HTTP 429 rate limited downloading image from {url}")
                            if attempt == self.options.max_retries:
                                continue
                            wait_s = 2.0 * (attempt + 1)
                            logger.warning("Image node rate limited (429). Retrying in %.1fs...", wait_s)
                            await asyncio.sleep(wait_s)
                            continue

                        valid, sha256_hex, width, height, size_bytes = verify_image_file(
                            part_path,
                            max_pixels=max_px,
                            max_dimension=max_dim,
                            max_bytes=max_sz,
                        )
                        if not valid or not sha256_hex:
                            part_path.unlink(missing_ok=True)
                            raise ValueError(f"Downloaded file {safe_filename} failed image decoding/integrity.")

                        if task.expected_sha256 and sha256_hex != task.expected_sha256:
                            part_path.unlink(missing_ok=True)
                            raise ValueError(f"Downloaded file {safe_filename} SHA-256 mismatch.")

                        if is_symlink_or_reparse_point(target_path):
                            part_path.unlink(missing_ok=True)
                            raise StagingValidationError(
                                f"Blocked symlink or reparse point at download target: {target_path}"
                            )
                        os.replace(part_path, target_path)
                        self._newly_downloaded += 1

                        # Incrementally persist identity-bound cache per verified page (CRAWLER-R2-A02)
                        if cache_lock is not None and cache_path is not None and cache_identity is not None and cached_entries is not None:
                            async with cache_lock:
                                cached_entries[safe_filename] = {
                                    "remote_url": task.remote_url,
                                    "sha256": sha256_hex,
                                    "width": width,
                                    "height": height,
                                    "size_bytes": size_bytes,
                                }
                                atomic_write_bytes(
                                    cache_path,
                                    json.dumps({"identity": cache_identity, "entries": cached_entries}, indent=2).encode("utf-8"),
                                    allowed_parent=staging_dir,
                                    label="url_plan cache",
                                )

                        if self.progress_callback:
                            self.progress_callback(task.index, task.index, f"Downloaded: {safe_filename}")

                        return AssetDescriptor(
                            index=task.index,
                            filename=safe_filename,
                            url=final_url,
                            sha256=sha256_hex,
                            width=width,
                            height=height,
                            size_bytes=size_bytes,
                            mime_type=mime_type,
                        )

                    except StagingValidationError:
                        part_path.unlink(missing_ok=True)
                        raise
                    except ValueError as exc:
                        # Do not retry unsafe URL / redirect blocks
                        part_path.unlink(missing_ok=True)
                        last_err = exc
                        if "redirect" in str(exc).lower() or "unsafe" in str(exc).lower():
                            raise
                        wait_s = 1.0 * (attempt + 1)
                        logger.warning("Attempt %d failed downloading %s: %s. Retrying in %.1fs...", attempt + 1, safe_filename, exc, wait_s)
                        await asyncio.sleep(wait_s)
                    except Exception as exc:
                        part_path.unlink(missing_ok=True)
                        last_err = exc
                        wait_s = 1.0 * (attempt + 1)
                        logger.warning("Attempt %d failed downloading %s: %s. Retrying in %.1fs...", attempt + 1, safe_filename, exc, wait_s)
                        await asyncio.sleep(wait_s)

            raise RuntimeError(
                f"Failed to download page {task.index} ({safe_filename}) after trying all sources: {last_err}"
            )

    async def download_single_url(
        self,
        url: str,
        target_path: Path,
        *,
        expected_sha256: str | None = None,
        index: int = 0,
    ) -> AssetDescriptor:
        """Download a single verified image (e.g., series cover) with symlink/reparse & SSRF checks."""
        raw_target = Path(target_path)
        ensure_no_reparse_ancestors(raw_target, label="download target")
        if is_symlink_or_reparse_point(raw_target):
            raise StagingValidationError(f"Blocked symlink or reparse point at download target: {raw_target}")
        resolved_target = raw_target.expanduser().resolve()
        resolved_target.parent.mkdir(parents=True, exist_ok=True)
        task = DownloadPageTask(
            index=index,
            filename=resolved_target.name,
            remote_url=url,
            expected_sha256=expected_sha256,
        )
        semaphore = asyncio.Semaphore(1)
        timeout = httpx.Timeout(self.options.request_timeout)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            return await self._download_single_page(task, resolved_target.parent, client, semaphore)

    async def execute(
        self,
        plan: DownloadPlan,
        staging_dir: Path,
        *,
        provider_api_version: str = "unknown",
        backend_name: str | None = None,
        backend_version: str | None = None,
    ) -> CrawlResult:
        """Execute download plan into staging directory and write AcquisitionManifest."""
        t0 = time.perf_counter()
        self._newly_downloaded = 0
        raw_staging = Path(staging_dir)
        ensure_no_reparse_ancestors(raw_staging, label="staging directory")
        staging_dir = raw_staging.expanduser().resolve()
        staging_dir.mkdir(parents=True, exist_ok=True)

        series_id = plan.chapter.series.provider_series_id if plan.chapter.series else plan.chapter.provider_id
        cache_identity = {
            "provider": plan.chapter.provider_id,
            "series_id": series_id,
            "chapter_id": plan.chapter.provider_chapter_id,
            "data_saver": bool(plan.options.data_saver),
        }
        cache_path = staging_dir / _PLAN_CACHE_FILENAME
        cached_entries: dict[str, dict[str, Any]] = {}
        if cache_path.is_file() and not is_symlink_or_reparse_point(cache_path):
            try:
                loaded_cache = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded_cache, dict) and loaded_cache.get("identity") == cache_identity:
                    raw_entries = loaded_cache.get("entries")
                    if isinstance(raw_entries, dict):
                        cached_entries = raw_entries
            except Exception:
                cached_entries = {}

        semaphore = asyncio.Semaphore(self.options.image_concurrency)
        cache_lock = asyncio.Lock()
        timeout = httpx.Timeout(self.options.request_timeout)

        # Ensure cache file target is not a symlink before any incremental writes
        if is_symlink_or_reparse_point(cache_path):
            raise StagingValidationError(f"Blocked symlink or reparse point at cache file: {cache_path}")

        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            tasks = [
                self._download_single_page(
                    page_task,
                    staging_dir,
                    client,
                    semaphore,
                    cached_entries=cached_entries,
                    cache_lock=cache_lock,
                    cache_path=cache_path,
                    cache_identity=cache_identity,
                )
                for page_task in plan.pages
            ]
            assets: list[AssetDescriptor] = await asyncio.gather(*tasks)

        assets.sort(key=lambda a: a.index)
        new_cache_entries = {
            a.filename: {
                "remote_url": next((p.remote_url for p in plan.pages if p.filename == a.filename), a.url),
                "sha256": a.sha256,
                "width": a.width,
                "height": a.height,
                "size_bytes": a.size_bytes,
            }
            for a in assets
        }
        atomic_write_bytes(
            cache_path,
            json.dumps({"identity": cache_identity, "entries": new_cache_entries}, indent=2).encode("utf-8"),
            allowed_parent=staging_dir,
            label="url_plan cache",
        )

        series_desc = plan.chapter.series
        if series_desc is None:
            series_desc = SeriesDescriptor(
                title=plan.chapter.title or "Unknown Series",
                provider_series_id=plan.chapter.provider_id,
            )

        provenance = ProvenanceDescriptor(
            retrieved_at=datetime.now(timezone.utc).isoformat(),
            provider_api_version=provider_api_version,
            backend_name=backend_name,
            backend_version=backend_version,
            policy_checked_at=datetime.now(timezone.utc).isoformat(),
            scanlation_groups=plan.chapter.scanlation_groups,
            attribution=f"Acquired via {plan.chapter.provider_id.capitalize()} Provider",
        )

        manifest = AcquisitionManifest(
            provider=plan.chapter.provider_id,
            source_url=plan.chapter.source_url,
            series=series_desc,
            chapter=plan.chapter,
            assets=assets,
            provenance=provenance,
        )

        manifest_file = staging_dir / "acquisition_manifest.json"
        atomic_write_bytes(
            manifest_file,
            manifest.to_json(indent=2).encode("utf-8"),
            allowed_parent=staging_dir,
            label="acquisition manifest",
        )

        elapsed = time.perf_counter() - t0
        elapsed_ms = round(elapsed * 1000.0, 2)
        duplicate_detected = self._newly_downloaded == 0 and len(plan.pages) > 0

        return CrawlResult(
            success=True,
            manifest=manifest,
            staging_dir=str(staging_dir),
            downloaded_pages=len(assets),
            total_pages=len(plan.pages),
            new_assets_downloaded=self._newly_downloaded,
            elapsed_time_s=round(elapsed, 3),
            duplicate_detected=duplicate_detected,
            timing={
                "image_download_wall_ms": elapsed_ms,
                "total_acquisition_wall_ms": elapsed_ms,
            },
            errors=[],
        )
