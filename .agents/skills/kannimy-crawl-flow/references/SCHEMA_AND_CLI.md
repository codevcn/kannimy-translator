# kannimy-crawler — CLI & Output Schema Reference (v2)

## Subcommands

> `<url>` also accepts provider-supported IDs (e.g., MangaDex raw UUIDs; see [providers/mangadex.md](providers/mangadex.md)).

### `providers [--details] [--json]`
- Lists registered provider IDs (`["mangadex", "webtoons", "comix"]`).
- `--details`: includes `priority`, `capabilities`, and `availability` (binary presence without launching a download).

### `inspect <url> [--provider <id>] [--anonymous] [--json]`
- Resolves `<url>` via exact hostname allowlist + priority routing.
- Returns `kind: "series"` or `"chapter"` with metadata descriptor.

### `list-chapters <url> [--provider <id>] [--lang <code>] [--chapter <num>] [--group <name>] [--anonymous] [--json]`
- Lists chapters without downloading images.
- Note: MangaDex supports `--lang` and `--group`; Comix supports `--group` (scanlator); Webtoons returns episodes without groups.

### `acquire <url> (--out-root <dir> | --series-dir <dir>) [options]`
- `<url>`: chapter URL, or series URL combined with `--chapter <num>`.
- Common flags:
  - `--provider <id>`: force a specific registered provider.
  - `--chapter <num>`, `--lang <code>`, `--group <name>`: disambiguate series/release selection.
  - `--slug <kebab>`, `--chapter-folder <name>`, `--source-lang <code>`, `--target-lang vi`.
  - `--data-saver` (when supported), `--cover-size original|512|256`, `--no-cover`, `--overwrite-cover`.
  - `--concurrency <int>`, `--max-retries <int>`, `--timeout <float>`.
  - `--max-image-pixels <int>`, `--max-image-dimension <int>`, `--max-image-bytes <int>`: override per-image Pillow validation limits (never disables `MAX_IMAGE_PIXELS` globally).
  - `--staging-dir <dir>`, `--keep-staging`, `--overwrite`, `--anonymous`, `--json`.

### `fetch-cover <url> --series-dir <dir> [--provider <id>] [--cover-size original|512|256] [--overwrite] [--max-retries <int>] [--timeout <float>] [--anonymous] [--json]`
- Available only when `capabilities.supports_cover == true` (otherwise exit `2`, `UnsupportedCapabilityError`).

### `auth [provider | --provider <id>] <login|status|refresh|logout> ...`
- Defaults to `mangadex` for backward compatibility (`auth login` == `auth mangadex login` == `auth --provider mangadex login`).
- Sub-flags (all accept `--json`): `login` (`--username`, `--client-id`, `--save-client`), `status` (`--verify`), `logout` (`--clear-client`).

## Exit Codes & Error Payload

- `0`: `OK` (warnings allowed)
- `1`: `ERROR` (`BinaryNotFoundError`, `SubprocessTimeoutError`, `BackendParseError`, `StagingValidationError`, runtime error)
- `2`: `AMBIGUOUS` / `ERROR` (`AmbiguousTargetError`, `InvalidArgumentError`, `UnsupportedUrlError`, `UnsupportedCapabilityError`, `ChapterCollisionError`)
- `3`: `BLOCKED` (`ChallengeBlockedError`, `InteractionRequiredError`, `AuthRequiredError`, always `retryable: false`)

## Output Schemas

- `series.json`: `schema_version: "kannimy-series/1.0"`, `reading_direction: "rtl" | "ltr" | "ttb"`, `provider`, `provider_series_id`, `series_url` (`null` when unavailable — never fabricated), `attribution`.
- `chapters/chapter_XX/chapter.json`: `schema_version: "kannimy-chapter/1.0"`, `chapter_number`, `provider`, `provider_chapter_id` (canonical identity — UUID / `title_no:episode_no` / Comix path), `source_url`, `scanlation_groups[]`, `page_count` (for `staging_fetch` backends that omit an independent total count, records the count of verified fetched pages), `assets[]` (`index`, `filename`, `width`, `height`, `size_bytes`, `sha256`).
- **Import safety:** Series identity collisions (`series.json`) require choosing the matching series folder or a different destination (`--chapter-folder` and `--overwrite` do **not** resolve series mismatch). Existing chapter directories lacking valid `chapter.json` and chapter identity/hash mismatches fail closed with exit code `2` (`ChapterCollisionError`) unless `--chapter-folder <unique_name>` or explicit `--overwrite` is passed; replacing an existing cover requires `--overwrite-cover` or `--overwrite`. All file/temp writes use exclusive temp files and reject symlinks/reparse points on un-resolved paths and ancestors. Chapter commits publish atomically via a temporary sibling directory with backup/rollback on `--overwrite`.
