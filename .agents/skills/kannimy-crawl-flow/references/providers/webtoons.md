# Provider: `webtoons` (`webtoons.com`)

- **Backend:** `manga-downloader` CLI (`staging_fetch`, priority `80`). See [../backends/manga-downloader.md](../backends/manga-downloader.md).
- **Supported URLs:**
  - Series: `https://www.webtoons.com/<lang>/<genre>/<slug>/list?title_no=<id>`
  - Episode: `https://www.webtoons.com/<lang>/<genre>/<slug>/<ep-slug>/viewer?title_no=<id>&episode_no=<ep>`
- **Hosts:** `webtoons.com`, `www.webtoons.com`, `m.webtoons.com` (`https` only).
- **Reading direction:** `ttb` (top-to-bottom vertical webtoon).
- **Identity:** `provider_chapter_id = "<title_no>:<episode_no>"`; folder normalized to `chapters/chapter_XX/`.
- **Capabilities:** `list_chapters`, `inspect_series`, `acquire`. No cover URL / authors metadata from `manga-downloader list --json` → completes with `warnings`.
- **Long strips:** Original JPEG/PNG/WebP bytes preserved without re-encoding or tiling. Adjust `--max-image-pixels` / `--max-image-dimension` only when a legitimate strip exceeds Pillow defaults.
