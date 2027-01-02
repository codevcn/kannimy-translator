# kannimy-translate-flow — Handoff Contract, CLI Flags & Troubleshooting

## CLI Subcommands (`src/kannimy/cli.py`)

| Subcommand | Required | Key Optional Flags |
|---|---|---|
| `validate <series_dir>` | `--chapter <name>` | `--skip-hash` (skip SHA-256 check) |
| `status <series_dir>` | `--chapter <name>` | `--output-ns <ns>` |
| `vision <series_dir>` | `--chapter <name>` | `--provider modal\|kaggle\|mock` (default `modal`), `--output-ns <ns>` (defaults to provider name), `--two-pass`, `--pages 001.png,002.png`, `--detector default\|ctd`, `--reading-layout standard\|four_koma\|auto`, `--text-threshold <float>`, `--box-threshold <float>` |
| `prepare <series_dir>` | `--chapter <name>` | `--output-ns <ns>`, `--agent antigravity_handoff`, `--continuity <path>`, `--glossary <path>` |
| `submit <series_dir>` | `--chapter <name>`, `--response <path>` | `--output-ns <ns>`, `--agent antigravity_handoff`, `--request-id <id>`, `--replace` (requires `--request-id`) |
| `resume <series_dir>` | `--chapter <name>` | `--output-ns <ns>`, `--font <font_id>`, `--compare`, `--min-font-size <int>`, `--render-overrides <path>` |
| `reuse-vision <series_dir>` | `--chapter <name>`, `--from-ns <src>`, `--output-ns <dst>` | *(CPU-only copy of verified completed vision artifact into a fresh namespace)* |
| `continuity-export <series_dir>` | `--chapter <name>`, `--out <path>` *(in `<ns>`)* | `--output-ns <ns>`, `--summary <text>` \| `--summary-file <path>` (mutually exclusive), `--glossary-file <path>` |
| `kaggle-collect <series_dir>` | `--chapter <name>` | `--output-ns <ns>` (default `kaggle`), `--job-id <id>`, `--kernel-ref <owner/slug>`, `--two-pass`, `--pages 001.png,002.png`, `--detector default\|ctd`, `--reading-layout standard\|four_koma\|auto`, `--text-threshold <float>`, `--box-threshold <float>`, `--mark-failed` |
| `fonts <subcommand>` | `list` \| `verify <font_path>` \| `add <font_path>` \| `use <font_id>` \| `reset` \| `remove <font_id>` | `add`: `--id <font_id>`, `--family <name>`, `--weight regular\|bold`, `--no-set-default` *(never reads `.env`)* |

## Output Layout (`<series_dir>/output/<chapter>/[output-ns/]`)

```text
output/<chapter>/<ns>/
├── input_snapshot.json            # execution-bound SHA-256 baseline of chapters/<chapter>/
├── vision_meta.json               # provider timing, batch_count, cost_rate / estimated_cost_usd
├── vision_reuse.json              # optional: provenance written by reuse-vision (incremental_gpu_cost_usd: 0.0)
├── regions.json                   # detected/OCR/inpaint metadata + artifact_sha256
├── clean/                         # cleaned PNG pages (verified SHA-256 on resume)
├── masks/                         # optional: saved inpaint masks (SHA-256 checked on reuse-vision)
├── render_overrides.json          # optional: committed kannimy-render-overrides/1.0 for --render-overrides
├── handoff/
│   ├── state.json                 # chunk status, commit pointers, pronoun_state, semantic_continuations
│   ├── <request_id>_request.json
│   ├── <request_id>_prompt.md
│   ├── <request_id>_response.json
│   └── revisions/                 # immutable revision files emitted by submit --replace
├── effective_reading_order.json   # derived reading order from validated continues_from hints
├── translated/                    # final Vietnamese PNG pages
├── compare/                       # 3-column Original|Clean|Translated PNGs (when --compare)
├── test_report.json               # integrity flags, region/empty OCR counts, timing, coverage note
└── continuity.json                # optional: exported kannimy-series-continuity/1.0 (path chosen via --out inside this ns)
```

## Strict Translation Response Contract (`kannimy-translation-response/1.0`)

Allowed root keys **only** (extra root keys and duplicate JSON keys are rejected):

```json
{
  "schema_version": "kannimy-translation-response/1.0",
  "request_id": "<exact request_id>",
  "artifact_sha256": "<exact artifact_sha256>",
  "translations": [
    {
      "region_id": "<exact region_id>",
      "translation": "<non-empty NFC Vietnamese text>",
      "speaker": null,
      "semantic_role": null,
      "continues_from": null
    }
  ],
  "pronoun_updates": []
}
```

- **Strict 1-to-1:** Never map by array index. Include every requested `region_id` exactly once. Do not wrap with leading/trailing conversational prose. Keep proper nouns/short interjections if appropriate (never drop or return whitespace-only).
- **`continues_from`:** Optional `region_id` string on the same page for split bubbles continuing a non-adjacent earlier bubble.
- **`--replace` rules:** Works only on `SUBMITTED` chunks with `--request-id`. Writes immutable files under `handoff/revisions/` and flips `handoff/state.json` atomically. Rejects edits that change `pronoun_updates` or `semantic_continuations`.

Common `strict_validator.py` errors:
- `MalformedJsonError`: invalid JSON, duplicate keys, wrong root field types, or unexpected root keys.
- `UncontrolledProseError`: leading/trailing prose or multiple/broken code fences.
- `StaleResponseError`: mismatched `schema_version`, `request_id`, or `artifact_sha256`.
- `MissingRegionIdError` / `UnknownRegionIdError` / `DuplicateRegionIdError`: region ID set does not match the request 1-to-1.
- `InvalidTranslationTypeError`: non-string or empty/whitespace-only `translation`, or invalid `continues_from`.

## Provider & Rendering Config Highlights

- **`configs/modal.toml`:** Modal L4 (`app_name = "kannimy-vision"`, `volume_name = "kannimy-models"`), `lama = "bf16"`, `max_batch_pages = 24`, `max_batch_bytes = 41943040` (40 MiB), `allow_auto_fallback = false`, `[billing].gpu_rate_usd_per_s = 0.000206` (GPU-only estimate; CPU/memory billed separately).
- **`configs/kaggle.toml`:** Kaggle T4 (`NvidiaTeslaT4`, `gpu_count = 1`), `lama = "fp32"` (mandatory — T4 lacks native BF16), `queue_timeout_s = 600`, `run_timeout_s = 1800`.
- **`configs/default.toml`:** `target_language = "VIN"`, `supported_source_languages = ["JPN", "CHS", "CHT", "ENG", "KOR"]`, `detector = "default"`, `text_threshold = 0.50`, `box_threshold = 0.70`, built-in fallback `default_font_id = "be_vietnam_pro"` (runtime `FontRegistry` resolves shell env `KANNIMY_DEFAULT_FONT` / `--font` → active custom user font from `kannimy fonts` → `be_vietnam_pro`; `KANNIMY_DEFAULT_FONT` is ignored from `.env`), `min_font_size = 10`, `overflow_policy = "error"`.

## Troubleshooting

- **`CREDENTIAL_ERROR` (exit `2`):** `.env` is malformed/conflicting or missing for cloud providers. Do not print `.env`; ask the user to fix it.
- **`Output namespace already contains completed artifact`:** Modal refuses overwriting an existing `regions.json` before modifying `input_snapshot.json`. Pass a fresh `--output-ns` (do the same for every new Kaggle run to keep artifacts isolated).
- **Duplicate/uncertain GPU job ledger state (`RUNNING`/`UNCERTAIN`):** Do not retry or start a new job to bypass the guard; inspect and reconcile the existing job/state first. For Kaggle jobs that timed out in `QUEUED`/`RUNNING`, run `kaggle-collect` to collect verified late output (exit `0` on `COLLECTED` or `RECONCILED_FAILED`, exit `1` on `STILL_ACTIVE` or `REMOTE_TERMINATED` without `--mark-failed`; pass `--mark-failed` only after confirming the remote kernel terminated).
- **`reuse-vision` failures:** Refuses overwriting an existing `--output-ns`, symlinks/reparse points, missing `vision_meta.json` / `_jobs_ledger.json` (non-mock), or mismatched `logical_job_key` / mask SHA-256. Never copies `handoff/`, `translated/`, `compare/`, `test_report.json`, or `_jobs_ledger.json`.
- **`--render-overrides` / committed `render_overrides.json`:** `--render-overrides` must point to `<series_dir>/output/<chapter>/<ns>/render_overrides.json` (`kannimy-render-overrides/1.0`, matching `artifact_sha256` and `output_ns`), cannot overlap another active region, and cannot target already-skipped/empty regions. If that committed file exists in the namespace, `resume` refuses to run when `--render-overrides` is omitted.
- **`continuity-export` / `prepare --continuity` failures:** Fail-closed on `mock`/partial runs, stale `test_report.json` (re-run `resume` after `submit --replace`), `errors != []`, mismatched `provider`/`provider_series_id`/`series_slug`/`source_language`, non-increasing `chapter_number` (`Decimal`), glossary conflicts or duplicate JSON keys, `story_summary > 1500` chars (after escaping), symlink/out-of-namespace `--out`, or existing `--out` file (`O_CREAT | O_EXCL`). Report any emitted `gap_warning` clearly without fabricating missing chapters.
- **`input_snapshot.json` mismatch / not `COMPLETED`:** `chapters/<chapter>/` changed after `vision`, or the prior vision job failed. Never hand-edit `input_snapshot.json`; investigate and re-run `vision` into a fresh namespace with approval.
- **Overflow error at `min_font_size = 10`:** Tighten Vietnamese phrasing via `submit --replace` first. Only lower `--min-font-size` if the user explicitly approves.
- **`empty_ocr_regions` / `needs_review` / `skipped_page_number`:** Regions with `ocr_empty` or `inpaint_method == "skipped_page_number"` are excluded from handoff chunks automatically. Report remaining `empty_ocr_regions` and any `needs_review` lines honestly.
- **Older clean artifacts / single-line font check:** To pick up `uniform_white_around_mask` white-fill handling, create a fresh Vision artifact and re-render. To inspect recovered single-line bubble font sizes, check `metadata.expanded_regions` in `test_report.json`.
