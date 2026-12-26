---
name: kannimy-use
description: Runs the complete end-to-end Kannimy workflow from a comic URL to finished Vietnamese-translated chapter images by chaining kannimy-crawl-flow and kannimy-translate-flow. Use when the user asks to download and translate a comic/manga/webtoon chapter into Vietnamese in one workflow.
license: GPL-3.0-only
compatibility: Requires the kannimy-translator repository with sibling skills kannimy-crawl-flow and kannimy-translate-flow, CLI execution permissions, Python 3.12+, Internet access for crawling, and user-approved cloud GPU credentials (.env) for translation vision stages.
metadata:
  author: kannimy-translator
  version: "1.0.1"
---

# kannimy-use Skill (End-to-End Orchestrator)

Run the full Kannimy pipeline by **composing** two dedicated project skills — never duplicate or override their internal rules:

1. **Acquisition (Phase 1):** `kannimy-crawl-flow` (`.agents/skills/kannimy-crawl-flow/SKILL.md`)
2. **Localization & Rendering (Phase 2):** `kannimy-translate-flow` (`.agents/skills/kannimy-translate-flow/SKILL.md`)

## Routing Shortcuts

- **User only wants raw chapter download/inspection:** Use `kannimy-crawl-flow` directly and stop after Phase 1.
- **User already has a valid Kannimy series/chapter folder:** Skip Phase 1 and use `kannimy-translate-flow` directly.
- **User wants URL → translated Vietnamese output:** Follow both phases below in order.

## Pre-Flight Decision Gates (Ask Before Proceeding)

Pause and ask the user **before** running a gated step if any of these is missing or triggered:

1. **Destination folder (`--out-root` or `--series-dir`)** is unspecified.
2. **Target ambiguity** during Phase 1 (exit `2`, `status: "AMBIGUOUS"` — multiple languages, chapter numbers, or scanlation groups).
3. **Anti-bot / login / manual check block** (exit `3`, `status: "BLOCKED"`, `retryable: false`) — stop immediately; never bypass.
4. **Cloud GPU approval** before `kannimy-translate-flow` runs `vision --provider modal` (paid) **or** `--provider kaggle` (cloud GPU quota), and confirm a fresh `--output-ns` if unspecified. Never auto-fallback between providers.
5. **Destructive or quality overrides:** `--overwrite`, `--overwrite-cover`, or lowering `--min-font-size` below `10`.

## End-to-End Workflow

On Windows PowerShell 5.1, wrap the entire orchestration in `try { ... } finally { $env:PYTHONPATH = $prevPyPath }` (saving `$prevPyPath = $env:PYTHONPATH` at the start) so the shell environment is restored even if either phase fails. On POSIX, set `PYTHONPATH=...` per command instead of mutating shell state.

### Phase 1 — Acquire via `kannimy-crawl-flow`
1. Scope `PYTHONPATH` to `.\tools\kannimy-crawler\src` (Windows) or `$PWD/tools/kannimy-crawler/src` (POSIX) and follow `.agents/skills/kannimy-crawl-flow/SKILL.md` verbatim.
2. Capture actual handoff values from the JSON output (never guess missing fields — cross-check `series.json`/`chapter.json` if omitted):
   - `series_dir` (`import.series_dir`)
   - `chapter_name` (`import.chapter_name`, e.g., `chapter_01`)
   - `source_language` (`language`) and `reading_direction`
   - `downloaded_pages`, `total_pages` (note if `staging_fetch` lacked an independent source total), and `warnings` (e.g., missing cover/authors, browser check notice).

### Handoff Gate (Fail-Closed Between Phase 1 & Phase 2)
Stop immediately before Phase 2 (and before any GPU call) if **any** check fails:
1. Phase 1 exited `0` with `status: "OK"` and `downloaded_pages > 0`, and the imported chapter directory contains valid image files.
2. `series_dir` and `chapter_name` are verified from actual import output / metadata on disk (never inferred).
3. Switch `PYTHONPATH` to `.\src` (Windows) or `$PWD/src` (POSIX) and run `python -m kannimy.cli validate "<series_dir>" --chapter <chapter_name>` **without** `--skip-hash`.
   - Require exit code `0`, `status: "OK"`, `hashes_verified: true`, and `language` in `{JPN, CHS, CHT, ENG, KOR}`.
4. Check `reading_direction` / layout hints (e.g., 4-koma strips may need `--reading-layout four_koma` or `auto` — confirm with the user if unsure).

### Phase 2 — Translate & Render via `kannimy-translate-flow`
1. Follow `.agents/skills/kannimy-translate-flow/SKILL.md` verbatim (`status` → pick exact entry step → `vision` [fresh `--output-ns`, after GPU approval] → `prepare` → sequential chunk translation & `submit` → `resume --compare`).
2. Keep `chapters/` untouched; inherit all strict-validator, ledger-reconciliation, and untrusted-data guards from `kannimy-translate-flow`. Never report `--provider mock` or partial `--pages` runs as a completed chapter.
3. Ensure original `PYTHONPATH` is restored when Phase 2 completes or exits with an error.

## Final Delivery Checklist

Report concisely to the user with exact verified paths and facts:
- **Source & crawl summary:** URL, provider, `series_dir`, `chapter_name`, `downloaded_pages` (with honesty caveat if `staging_fetch` lacks independent source total), and crawl `warnings`.
- **Translation & render summary:** `output_ns`, GPU provider, `page_count`, `region_count`, `empty_ocr_regions`, `gpu_time_s`, `estimated_cost_usd` (`null` if billing rate is unset), `min_font_size`, font ID, `source_integrity_verified`, and `ocr_live_coverage_note`.
- **Outputs:** clickable links to `translated/`, `compare/` (if generated), and `test_report.json`.
- **Open review items:** any `needs_review` / `empty_ocr_regions` / visual clipping or overlap observed, and remind if `JPN`/`CHS`/`CHT` still need live OCR verification.
