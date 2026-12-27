---
name: kannimy-crawl-flow
description: Downloads and inspects comic, manga, and webtoon series, chapters, and cover art using the standalone kannimy_crawler CLI. Use when users ask to crawl, fetch, list chapters, or download images from MangaDex, Webtoons, Comix, or other registered providers into the kannimy folder layout.
license: GPL-3.0-only
compatibility: Requires the kannimy-translator repository, CLI execution permissions, Internet access, Python 3.12+, pydantic>=2.10, httpx>=0.27, and Pillow>=11.0. Subprocess providers (webtoons, comix) require user-installed `manga-downloader` via KANNIMY_MANGA_DOWNLOADER_BIN or PATH.
metadata:
  author: kannimy-translator
  version: "2.2.0"
---

# kannimy-crawl-flow Skill (Multi-Provider Router)

Use the standalone `kannimy_crawler` CLI at `tools/kannimy-crawler` to inspect and download comic/manga/webtoon chapters from **any registered provider** into the canonical **kannimy** folder layout. Do **not** inspect crawler source code or write ad-hoc scraping scripts unless extending the tool itself.

## Supported Providers

| `provider_id` | Site | Mode | Key Reference |
|---|---|---|---|
| `mangadex` | `mangadex.org` | Official API v5 (`url_plan`, priority `100`) | [references/providers/mangadex.md](references/providers/mangadex.md) |
| `webtoons` | `webtoons.com` | `manga-downloader` CLI (`staging_fetch`, `ttb`, priority `80`) | [references/providers/webtoons.md](references/providers/webtoons.md) |
| `comix` | `comix.li` | `manga-downloader` CLI (`staging_fetch`, browser check, priority `80`) | [references/providers/comix.md](references/providers/comix.md) |

For external CLI setup (`KANNIMY_MANGA_DOWNLOADER_BIN`, `PATH`, `AGPL-3.0` boundary), read [references/backends/manga-downloader.md](references/backends/manga-downloader.md).

> Read only the reference for the selected provider. Read the backend reference only when setup or backend-specific behavior is relevant. Consult [references/SCHEMA_AND_CLI.md](references/SCHEMA_AND_CLI.md) for command details and [references/TROUBLESHOOTING.md](references/TROUBLESHOOTING.md) only when diagnosing failures.

## Hard Rules

1. **Never bypass anti-bot challenges:** Never solve, click through, or bypass CAPTCHAs, puzzles, Cloudflare gates, or `/edge/challenge` URLs. On exit code `3` (`status: "BLOCKED"`), stop and report clearly (`retryable: false`).
2. **Never guess language, chapter, or duplicate scanlation group:** For series URLs, run `list-chapters` first. Only pass optional flags (`--lang`, `--group`, `--data-saver`) supported by the selected provider's `capabilities` (check `providers --details --json`). If multiple releases share a chapter number (exit code `2`, `status: "AMBIGUOUS"`), inspect `candidates` and ask the user or pass explicit supported filters / exact chapter URL.
3. **Preserve existing data & atomic chapter import:** Never overwrite user-edited `lore.txt`, `series.json`, or existing `cover.<ext>` (replacing an existing cover requires explicit `--overwrite-cover`). Chapter imports stage into a temporary sibling directory and commit atomically (with backup/rollback on explicit `--overwrite`). On `ChapterCollisionError` (exit `2`):
   - **Chapter folder conflict** (missing/corrupt `chapter.json`, different chapter ID, or differing hashes): use `--chapter-folder <unique_name>` to save separately, or explicit `--overwrite` only with user approval.
   - **Series identity mismatch** (`series.json` belongs to a different `(provider, provider_series_id)`): choose the matching series folder or a different destination (`--chapter-folder` / `--overwrite` do **not** bypass a series mismatch).
4. **Stay isolated:** Do not import `kannimy.*` or legacy `kannan.*` modules inside `kannimy_crawler`.
5. **Default to full quality:** Omit `--data-saver` and keep `--cover-size original` unless requested. Missing metadata/cover on CLI-backed providers completes with `warnings` (never invent authors, covers, or IDs).
6. **Require explicit destination:** Always pass `--out-root` or `--series-dir` supplied by the user — ask before running `acquire` if omitted.
7. **Protect credentials:** Never paste passwords, OAuth tokens, client secrets, or `.env` values into chat. Never forward repo credentials into external subprocess backends.

## Invocation (from repository root)

Windows PowerShell 5.1:
```powershell
$env:PYTHONPATH = (Resolve-Path ".\tools\kannimy-crawler\src").Path
python -m kannimy_crawler <command> [args] --json
```

POSIX (Linux/macOS):
```bash
PYTHONPATH="$PWD/tools/kannimy-crawler/src" \
python3 -m kannimy_crawler <command> [args] --json
```

Always pass `--json` when parsing results programmatically.

## Exit Codes

| Code | `status` | Meaning |
|---:|---|---|
| `0` | `OK` | Success (warnings allowed) |
| `1` | `ERROR` | Runtime failure, missing external binary, timeout, corrupt/invalid staging |
| `2` | `AMBIGUOUS` / `ERROR` | Multiple matching chapters/groups/providers, invalid args/URL, unsupported capability, or chapter folder collision |
| `3` | `BLOCKED` | CAPTCHA/challenge, login required, or manual browser interaction needed (`retryable: false`) |

## Standard Workflow

1. **Discover providers & runtime availability:**
   ```powershell
   python -m kannimy_crawler providers --details --json
   ```
   Check `availability.available` before calling subprocess-backed providers (`webtoons`, `comix`).

2. **List chapters (for series URLs or to inspect duplicate releases):**
   ```powershell
   python -m kannimy_crawler list-chapters "<url>" [--lang en] [--chapter 1] [--group "<name>"] [--provider <id>] --json
   ```
   Only pass optional flags supported by the selected provider's `capabilities` from step 1.

3. **Acquire a chapter (unified input → unified output):**
   ```powershell
   python -m kannimy_crawler acquire "<chapter_or_series_url>" `
     --out-root "<out_root>" `
     [--chapter <num>] [--lang <code>] [--group "<name>"] [--provider <id>] `
     --json
   ```
   Only pass optional flags supported by the selected provider's `capabilities`. Use `--series-dir "<series_dir>"` instead of `--out-root` to add a chapter to an existing series folder.

4. **Verify output:**
   - Confirm `status: "OK"` and review any `warnings` (e.g., missing cover/authors or browser check notices).
   - Confirm `downloaded_pages == total_pages` as integrity parity of verified fetched images — **note:** when a `staging_fetch` backend omits an independent source page count, `total_pages` equals the count of verified fetched pages, so do not claim 100% source completeness from equality alone.
   - **Multi-chapter loops:** `kannimy_crawler acquire` stays strictly single-chapter per CLI call. When the user supplies multiple chapters, deduplicate chapter IDs (URLs differing only by page suffix refer to the same chapter), sort by numeric `chapter_number` (decimal-aware, e.g., `12.5` before `13`), run `acquire` sequentially into the same `--series-dir`, report any missing integer chapter gaps upfront without auto-downloading them, and validate each imported chapter individually.
   - Validate the imported chapter with `kannimy` without permanently hijacking `PYTHONPATH`:
     ```powershell
     $prevPyPath = $env:PYTHONPATH
     $env:PYTHONPATH = (Resolve-Path ".\src").Path
     try { python -m kannimy.cli validate "<series_dir>" --chapter <chapter_name> }
     finally { $env:PYTHONPATH = $prevPyPath }
     ```

Expected layout (identical across all providers):

```text
<series_slug>/
├── cover.<ext>                 # when provider supplies cover art
├── series.json                 # kannimy-series/1.0 (reading_direction: rtl | ltr | ttb)
├── lore.txt                    # untouched if already present
├── chapters/
│   └── chapter_XX/
│       ├── chapter.json        # kannimy-chapter/1.0 (exact chapter identity + SHA-256)
│       └── 001.<ext> ...       # Pillow-verified, original bytes preserved
└── output/
```

## Adding a New Website Provider (Architecture Rule)

To add a new site:
1. Add `src/kannimy_crawler/providers/<site>/provider.py` implementing `CrawlerProvider` (`match()` pure URL parse, `capabilities`, `availability()`, `acquire_chapter()`). Reuse `backends/manga_downloader.py` + `staging.py` if CLI-backed, or `download.py` if API-backed.
2. Register the provider in `registry.py`.
3. Add mocked unit tests in `tools/kannimy-crawler/tests/`.
4. Add `references/providers/<site>.md` and one row in the table above. Do not duplicate workflow docs.
