# `manga-downloader` Backend Reference

## Purpose & License Boundary
- Used by `staging_fetch` providers (`webtoons`, `comix`) via shared module `kannimy_crawler.backends.manga_downloader`.
- Upstream: `https://github.com/elboletaire/manga-downloader` (`AGPL-3.0`).
- **NOT bundled** inside `kannimy-translator`. Keep any local binary outside Git (e.g., `upstream/manga-downloader/binary/`, which is gitignored) and never redistribute it inside repo archives.

## Setup (Windows PowerShell 5.1)
1. Download the official Windows AMD64 CLI release (`manga-downloader-v*-windows-amd64.zip`) and verify against `SHA256SUMS.txt`.
2. Extract `manga-downloader.exe` to a local folder outside Git (e.g., `.\upstream\manga-downloader\binary\manga-downloader.exe`, gitignored by `upstream/`).
3. Configure either:
   - Environment variable `KANNIMY_MANGA_DOWNLOADER_BIN` pointing to the absolute path of `manga-downloader.exe` (preferred; if explicitly set to an invalid path, crawler fails clearly rather than silently falling back to `PATH`), **or**
   - Add its directory to `PATH`.
4. Confirm detection:
   ```powershell
   python -m kannimy_crawler providers --details --json
   ```

## Security & Runtime Behavior
- Invoked with `asyncio.create_subprocess_exec` (`shell=False`, `stdin=DEVNULL`, isolated `cwd`, sanitized environment excluding `.env` / API credentials).
- Uses `--format=raw --convert-images=avif,svg --concurrency=1 --concurrency-pages={bounded_pages}` (`bounded_pages` clamped to `1..10`) so `JPEG`/`PNG`/`WEBP` stay untouched bytes while unexpected `AVIF`/`SVG` remain Pillow-decodable.
- Enforces one finite deadline covering the full subprocess lifecycle (`wait` + stdout/stderr EOF draining). On timeout/cancellation, terminates the process tree via POSIX process group (`start_new_session=True` + `os.killpg`) or Windows 64-bit-safe Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) + `taskkill /PID ... /T /F` fallback.
- **Note:** `ImageDownloader`'s SSRF protections do not apply inside the external Go binary, and the staging directory is not a security sandbox.
