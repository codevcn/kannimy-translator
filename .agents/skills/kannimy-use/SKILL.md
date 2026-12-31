---
name: kannimy-use
description: Runs the complete end-to-end Kannimy workflow from a comic URL to finished Vietnamese-translated chapter images (plus optional opt-in upload) by chaining kannimy-crawl-flow, kannimy-translate-flow, and optionally kannimy-upload-flow. Use when the user asks to download and translate a comic/manga/webtoon chapter into Vietnamese in one workflow.
license: GPL-3.0-only
compatibility: Requires the kannimy-translator repository with sibling skills kannimy-crawl-flow, kannimy-series-check, kannimy-translate-flow, and optional kannimy-upload-flow, CLI execution permissions, Python 3.12+, Internet access for crawling, and user-approved cloud GPU credentials (.env) for translation vision stages.
metadata:
  author: kannimy-translator
  version: "1.1.0"
---

# kannimy-use Skill (End-to-End Orchestrator)

Run the full Kannimy pipeline (single chapter **or** a multi-chapter sequence of 5–10 chapters) by **composing** dedicated project skills — never duplicate or override their internal rules:

1. **Acquisition (Phase 1):** `kannimy-crawl-flow` (`.agents/skills/kannimy-crawl-flow/SKILL.md`)
2. **Pre-Translation Check (optional / recommended for multi-chapter or Webtoons/Comix):** `kannimy-series-check` (`.agents/skills/kannimy-series-check/SKILL.md`)
3. **Localization & Rendering (Phase 2):** `kannimy-translate-flow` (`.agents/skills/kannimy-translate-flow/SKILL.md`)
4. **Optional Upload (Phase 3, opt-in):** `kannimy-upload-flow` (`.agents/skills/kannimy-upload-flow/SKILL.md`)

## Routing Shortcuts

- **User only wants raw chapter download/inspection:** Use `kannimy-crawl-flow` directly and stop after acquisition.
- **User already has ONE valid Kannimy chapter folder:** Skip acquisition and use `kannimy-translate-flow` directly.
- **User wants to translate MULTIPLE already-downloaded chapters (2+ chapters):** Stay in `kannimy-use` as the coordinator (skip only Phase 1 acquisition, keeping decimal ordering, gap policy, single scoped GPU approval, `checkpoint.json`, and continuity gating).
- **User wants URL → translated Vietnamese output (1 or more chapters):** Follow the workflow below.

## Pre-Flight Decision Gates (Ask Before Proceeding)

Pause and ask the user **before** running a gated step if any of these is missing or triggered:

1. **Destination folder (`--out-root` or `--series-dir`)** is unspecified.
2. **Target ambiguity** during acquisition (exit `2`, `status: "AMBIGUOUS"` — multiple languages, chapter numbers, or scanlation groups).
3. **Anti-bot / login / manual check block** (exit `3`, `status: "BLOCKED"`, `retryable: false`) — stop immediately; never bypass.
4. **Cloud GPU approval:** Before `kannimy-translate-flow` runs `vision --provider modal` (paid) **or** `--provider kaggle` (cloud GPU quota), obtain **one scoped approval** covering the provider, exact ordered chapter list, total page count, budget/quota cap (when specified), and fresh per-chapter `--output-ns`. Never auto-fallback between providers.
5. **Destructive or quality overrides:** `--overwrite`, `--overwrite-cover`, or lowering `--min-font-size` below `10`.

## End-to-End Workflow (Single or Multi-Chapter)

On Windows PowerShell 5.1, wrap the entire orchestration in `try { ... } finally { $env:PYTHONPATH = $prevPyPath }` (saving `$prevPyPath = $env:PYTHONPATH` at the start). On POSIX, set `PYTHONPATH=...` per command.

### Multi-Chapter Planning & Gap Policy (5–10 chapters per prompt)
1. **Lock exact chapter order by numeric `chapter_number` (decimal-aware):** e.g., `12.5` → `13` → `15` → `16` → `17` (never naive string sort).
2. **Detect & report missing chapters upfront** before GPU execution (e.g., `GAP_DETECTED: missing integer chapter 14 between 13 and 15`). Never auto-download missing chapters unless requested; if the gap is intentional or confirmed, carry continuity from the latest completed earlier chapter with explicit provenance and never fabricate events for missing chapters.
3. **Default to vertical chapter-atomic execution** (`validate → vision → prepare [with --continuity] → translate/submit → resume --compare → continuity-export → checkpoint`), finishing and verifying chapter N before starting chapter N+1. Keep Kaggle strictly one chapter at a time (shared kernel slug).
4. **Batch checkpoint location (do NOT use `output/_batch/`):** store lightweight orchestration state under `output/<first_chapter>/batchctl_<batch_id>/checkpoint.json` (preserving the `output/<chapter>/[output-ns/]` rule). Update atomically after each chapter completes or pauses (`COMPLETED`, `NEEDS_REVIEW`, `VISION_READY`, `PENDING`). Never re-run GPU for completed chapters when resuming.
5. **Partial failure isolation:** a failure in chapter N (e.g., overflow, `empty_ocr_regions`, hash mismatch, Kaggle `QUEUED`) never rolls back chapters `1..N-1`. Default to pausing continuity chaining into chapter `N+1` until chapter N is resolved (unless the user explicitly approves independent translation).
6. **Practical session pacing (by text volume):** long/untested chapters → `1/session`; standard chapters → `2–3/session`; short/light chapters → `3–5/session`; `10+` chapters → split across sessions via `checkpoint.json` + continuity snapshots.

### Phase 1 — Acquire via `kannimy-crawl-flow`
1. Scope `PYTHONPATH` to `.\tools\kannimy-crawler\src` (Windows) or `$PWD/tools/kannimy-crawler/src` (POSIX) and follow `.agents/skills/kannimy-crawl-flow/SKILL.md` sequentially for each requested chapter URL / number.
2. Capture actual handoff values from each JSON output: `series_dir`, `chapter_name`, `chapter_number`, `source_language`, `reading_direction`, `downloaded_pages`, `total_pages`, and `warnings`.

### Handoff Gate (Fail-Closed Between Phase 1 & Phase 2)
Stop immediately before Phase 2 (and before any GPU call) for any chapter that fails:
1. Phase 1 exited `0` with `status: "OK"` and `downloaded_pages > 0`.
2. Switch `PYTHONPATH` to `.\src` (Windows) or `$PWD/src` (POSIX) and run `python -m kannimy.cli validate "<series_dir>" --chapter <chapter_name>` **without** `--skip-hash`. Require exit `0`, `status: "OK"`, `hashes_verified: true`, and `language` in `{JPN, CHS, CHT, ENG, KOR}`.
3. Run `kannimy-series-check` on the target chapters when metadata completeness or gaps should be inspected.

### Phase 2 — Translate & Render via `kannimy-translate-flow`
1. Follow `.agents/skills/kannimy-translate-flow/SKILL.md` verbatim for each chapter in order. Only run `continuity-export` **after** Step 7 (`Verify & Report`, including visual QA acceptance of the chapter), then pass that exported snapshot to the next chapter's `prepare --continuity` (keeping `lore.txt` untouched!).
2. If chapter N is not accepted (`NEEDS_REVIEW`, failed render, or unresolved QA issue), **pause continuity chaining** into chapter `N+1` unless the user explicitly approved independent translation.
3. Keep `chapters/` untouched; inherit all strict-validator, ledger-reconciliation, and untrusted-data guards. Never report `--provider mock` or partial `--pages` runs as a completed chapter.
4. Ensure original `PYTHONPATH` is restored when Phase 2 completes or exits with an error.

### Phase 3 — Optional Upload via `kannimy-upload-flow` (Opt-in Only)
1. **Default behavior (never silently upload):** after translation and verification finish, ask briefly: *"Bạn có muốn upload chapter này lên Comi Read không?"* (or for a batch, reference the completed chapters).
2. **Explicit upfront request:** if the user already asked to download → translate → upload and specified the destination/target in their prompt, invoke `.agents/skills/kannimy-upload-flow/SKILL.md` directly without redundant confirmation (still respecting dry-run, auth, `NEEDS_REVIEW`, and `UNCERTAIN` safety gates).
3. Keep upload completely decoupled from translation; an upload failure never rolls back completed Vietnamese chapter outputs.

## Final Delivery Checklist

Report concisely to the user with exact verified paths and facts:
- **Source & crawl summary:** URL(s), provider, `series_dir`, ordered chapter list (plus any detected gaps), `downloaded_pages` (with `staging_fetch` caveat if applicable), and crawl `warnings`.
- **Translation & render summary (per chapter + batch totals):** `output_ns`, GPU provider, `page_count`, `region_count`, `empty_ocr_regions`, `provider_wall_time_s`, `gpu_time_s`, `gpu_page_time_s`, `estimated_cost_usd` (`null` if billing rate unset), `min_font_size`, font ID, `source_integrity_verified`, continuity provenance/gap warnings, and `ocr_live_coverage_note`.
- **Outputs:** clickable links to each chapter's `translated/`, `compare/` (if generated), `test_report.json`, exported `continuity.json`, and `checkpoint.json` (for multi-chapter runs).
- **Open review items:** any `needs_review` / `empty_ocr_regions` / visual clipping or overlap observed, and remind if `JPN`/`CHS`/`CHT` still need live OCR verification.
