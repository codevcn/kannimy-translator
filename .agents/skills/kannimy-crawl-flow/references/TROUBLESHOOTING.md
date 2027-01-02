# kannimy-crawler — Troubleshooting

## MangaDex API Issues
- **HTTP 400 on `/manga/{id}/feed`:** Official API v5 rejects `chapter[]` and `order[translatedLanguage]` query parameters on `/feed`. Always use `kannimy-crawler list-chapters` (which filters `chapter` client-side after fetching `translatedLanguage[]` / `order[chapter]=asc`).
- **HTTP 404:** Wrong UUID, deleted chapter, or missing resource. Confirm the UUID from the user's URL.
- **HTTP 429 (rate limited):** `MangaDexRateLimiter` automatically honors `X-RateLimit-Remaining` and `Retry-After` with jittered cooldown. For large chapters, lower `--concurrency 2`.
- **`external_url` is non-null:** The chapter is hosted outside MangaDex@Home (e.g., MangaPlus). `kannimy-crawler` refuses to scrape third-party sites — report the `external_url` to the user and stop.
- **Anti-bot challenge (`/edge/challenge`):** Never attempt to solve or bypass it. Only official `https://api.mangadex.org` endpoints are permitted.
- **Cover art `HEAD` returns HTTP 405:** `uploads.mangadex.org/covers/...` rejects `HEAD` requests. Always use `GET` via `kannimy-crawler fetch-cover` or `acquire` (never probe covers with `HEAD`).
- **Auth expired / `MangaDexAuthError`:** Access tokens last ~15 minutes and auto-refresh using `refresh_token` + `client_id`/`client_secret`. If refresh fails (expired refresh token or missing `client_secret`), ask the user to run `auth login --save-client` in their own terminal (never ask for credentials in chat). Also note MangaDex's `at-home/server/{id}` endpoint uses a separate `~38 req/min` limiter from general API calls (`4 req/s`).
- **HTTP 401 on API calls:** Authenticated requests automatically refresh the access token once and retry. Bearer tokens are strictly origin-bound to `https://api.mangadex.org` and never forwarded to redirects or image CDNs.
- **HTTP 400 `"Invalid token sub format"`:** Known MangaDex server-side issue affecting Personal API Clients created after **2026-12-04** (`auth.mangadex.org` issues JWTs without a `sub` claim, even when requesting `scope=openid`; tracked publicly in `AndyHazz/bookshelf.koplugin#642`). Check `auth.token_has_sub` in `auth status --json`. Until MangaDex fixes this server-side, pass `--anonymous` (or run `auth logout` without `--clear-client` to keep `client_id`/`client_secret` saved for later). Do not downgrade silently inside code.

## Ambiguous / Duplicate Downloads
- **`status: "AMBIGUOUS"` (exit code `2`):** Multiple translations or scanlation groups matched `--chapter`. Show `candidates` to the user or re-run with `--lang <code>` or the exact `/chapter/<uuid>` URL.
- **`duplicate_detected: true`:** An identical chapter already exists in `chapters/chapter_XX/` with matching `provider_chapter_id` and verified SHA-256 across every image; copying was skipped safely. Pass `--overwrite` only if the user explicitly wants to replace it.

## Resuming Interrupted Downloads (`url_plan` vs `staging_fetch`)
- **`url_plan` providers (`mangadex`):** Pass a persistent `--staging-dir <path>`. `ImageDownloader` updates an identity-bound `.url_plan_cache.json` incrementally as each page verifies (keyed by `(provider, series_id, chapter_id, data_saver)` plus each page's `remote_url` and SHA-256) using exclusive temp files and atomic replace. If a later page fails, already-verified pages are skipped on retry; files from another chapter, URL, or lacking cache metadata are re-downloaded.
- **`staging_fetch` providers (`webtoons`, `comix`):** **No per-image resume** in v2. Incomplete runs clean `raw/` before retrying cleanly. Only a **completed** `normalized/acquisition_manifest.json` whose schema, provider, series ID, chapter ID, requested group, options fingerprint, sequential filenames/indices, page count, real Pillow image decoding, dimensions, byte sizes, and SHA-256 hashes (including cover metadata when present) all verify is reused.

```powershell
$env:PYTHONPATH = (Resolve-Path ".\tools\kannimy-crawler\src").Path
python -m kannimy_crawler acquire "<url>" --out-root "<dir>" --staging-dir "<temp-staging>" --json
```
Clean up only temporary staging directories created for the current acquisition, unless the user requests keeping them. Never delete a user-managed directory without confirmation.

## SSRF / Redirect Blocks
`ImageDownloader` disables automatic redirects and validates **every redirect hop** against `is_safe_image_url()` (blocks non-HTTP/S, `localhost`, private/loopback/link-local/reserved IPs). If a download fails with `Blocked unsafe redirect target`, do not disable the check — report the URL.

## External CLI Backend (`manga-downloader` — `webtoons` / `comix`)
- **`BinaryNotFoundError` (exit code `1`):** `manga-downloader` was not found (or `KANNIMY_MANGA_DOWNLOADER_BIN` points to a missing/invalid file — no silent fallback to `PATH` when explicitly configured). See [backends/manga-downloader.md](backends/manga-downloader.md). Never auto-download or bundle the `AGPL-3.0` binary inside the repo.
- **`status: "BLOCKED"` (exit code `3`, `ChallengeBlockedError` / `InteractionRequiredError`):** The site triggered a CAPTCHA, Cloudflare check, login gate, or required manual Chrome interaction and timed out/failed. Do not retry automatically or bypass challenges — stop and report to the user.
- **`status: "AMBIGUOUS"` on Comix (exit code `2`, `AmbiguousTargetError`):** Multiple releases share the same chapter number (e.g., `Official` and an ungrouped release). Pass `--group Official` or use a chapter URL tied to a uniquely named release.
- **`ChapterCollisionError` (exit code `2`):** Existing `series.json` belongs to a different `(provider, provider_series_id)` (choose the matching series folder or a different destination — `--chapter-folder`/`--overwrite` do **not** bypass series mismatch), or existing `chapters/<folder>/` lacks a valid `chapter.json` (missing/corrupt/incomplete identity), belongs to a different `(provider, provider_chapter_id)`, or has differing incoming asset hashes without `--overwrite` (pass `--chapter-folder <unique_name>` to save separately, or explicit `--overwrite` with user approval; chapter overwrite stages into a sibling directory with backup/rollback on error). Replacing an existing `cover.<ext>` requires explicit `--overwrite-cover` or `--overwrite`.
- **`StagingValidationError` (exit code `1`):** Raw backend output contained unexpected archives (`.cbz`/`.zip`/`.pdf`), ambiguous multiple chapter folders, natural-sort ties (e.g., `1.png` and `01.png`), symlinks/Windows reparse points (checked on un-resolved paths and ancestors before deletion), spoofed extensions, or images exceeding Pillow pixel/dimension/size limits.
- **Process cleanup & challenge timeout:** Subprocess timeout covers the full lifecycle (exit + stdout/stderr EOF draining) while preserving buffered stderr/stdout in shared bounded buffers so a hang/timeout after a CAPTCHA/check notice still exits `3` (`BLOCKED`, `retryable: false`). On timeout/cancellation, `manga-downloader` terminates the process group (POSIX) or Job Object + `taskkill /PID ... /T /F` fallback (Windows). Note: external Go binary HTTP requests are outside `ImageDownloader`'s SSRF protections.

## Windows PowerShell 5.1 Tips
- Do not chain commands with `&&` or `||`; use `;` and inspect `$LASTEXITCODE`.
- Always quote URLs containing `?` or `#` (or paths with spaces).
- `kannimy-crawler` reconfigures stdout/stderr to UTF-8 automatically so Japanese/Vietnamese titles print safely.

## `kannimy validate` Errors After Import
- If `source_language` / `chapter.json` `language` is outside v1 supported set (`JPN`, `CHS`, `CHT`, `ENG`, `KOR`), `kannimy validate` will reject it even though downloading succeeded. Report this clearly to the user.
- Check `reading_direction` in `series.json` (`rtl` for manga `ja`, `ltr`/`ttb` for webtoons/manhwa/comics) and adjust if needed.
