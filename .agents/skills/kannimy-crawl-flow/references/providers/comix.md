# Provider: `comix` (`comix.li`)

- **Backend:** `manga-downloader` CLI (`staging_fetch`, priority `80`). See [../backends/manga-downloader.md](../backends/manga-downloader.md).
- **Supported URLs:**
  - Series: `https://comix.li/title/<series-key>`
  - Chapter: `https://comix.li/title/<series-key>/<chapter-id>-chapter-<num>` (supports decimals like `58.5`).
- **Hosts:** `comix.li`, `www.comix.li` (`https` only).
- **Reading direction:** `ltr` default.
- **Identity & duplicate releases:** Comix frequently hosts multiple releases with the same `chapter_number` (e.g., an `Official` release plus an ungrouped release). `provider_chapter_id` keeps the exact `/title/.../<id>-chapter-<num>` path.
  - When a chapter URL uniquely maps to a scanlation group (`--scanlator`), the provider isolates it automatically.
  - When using a series URL + `--chapter <num>`, pass `--group <name>` (e.g., `--group Official`) or pass the exact chapter URL.
  - If multiple releases cannot be uniquely isolated via `--scanlator`, the provider fails closed with exit code `2` (`AmbiguousTargetError`).
- **Browser check note:** `comix.li` sets `requires_browser=true`; `manga-downloader` may launch Chrome to pass a site verification check. On exit code `0`, the notice is recorded as a warning. On timeout/failure during a CAPTCHA/check, the provider stops with exit code `3` (`BLOCKED`, `retryable: false`).
- **Metadata/cover:** `manga-downloader list --json` does not supply `cover_url` or `authors` → completes with `warnings`.
