---
name: kannimy-series-check
description: Checks a Kannimy comic series folder for technical integrity, cover art, rich metadata, and lore context before starting translation using scripts/check_series_completeness.py. Use when verifying whether a downloaded series folder is complete and ready for kannimy-translate-flow.
license: GPL-3.0-only
compatibility: Requires Python 3.12+ (Pillow recommended for image decode and dimension verification). Read-only; does not require GPU, Internet, .env, or PYTHONPATH.
metadata:
  author: kannimy-translator
  version: "1.2.0"
---

# kannimy-series-check Skill

Audit whether a **kannimy-series/1.0** comic folder is both **technically valid** and **metadata/context-complete** before entering `kannimy-translate-flow`. Unlike `kannimy validate` (which checks structure, schema, languages, and asset hashes only), this check also catches technically valid folders that are missing cover art, `description`, `tags`, `original_title`, `authors`, `artists`, `status`, `original_language`, or `lore.txt` overview fields.

## Script

Run [scripts/check_series_completeness.py](./scripts/check_series_completeness.py) directly from the repository root (no `PYTHONPATH`, no `.env`, no GPU, no Internet):

```powershell
# Windows PowerShell 5.1 (always pass --json when parsing programmatically)
python .agents/skills/kannimy-series-check/scripts/check_series_completeness.py "<series_dir>" --json
```

```bash
# POSIX
python3 .agents/skills/kannimy-series-check/scripts/check_series_completeness.py "<series_dir>" --json
```

Optional flags:
- **`--chapter <chapter_name>`** — check only one chapter folder (default: all chapters under `chapters/`). Repeat per target chapter when auditing a selected subset of a multi-chapter series, sort by numeric `chapter_number` (decimal-aware, e.g., `12.5` before `13`), and flag any missing chapter numbers between selected chapters in plain language (e.g., *"Danh sách hiện thiếu chương 14 giữa chương 13 và 15"* — never auto-download missing chapters).
- `--strict-lore` — promote empty optional `lore.txt` sections `2..5` (characters, pronouns, glossary, tone) to `INCOMPLETE`.
- `--skip-hash` — quick structural pass only; **do not** use `--skip-hash` before starting a real translation run.

## Exit Codes & Agent Actions

| Status | Exit Code | Meaning | Required Action |
| :--- | :---: | :--- | :--- |
| **`READY`** | `0` | Technically valid, cover verified, metadata rich, and `lore.txt` overview populated (`optional_notes` allowed). | Tell the user in plain language that the comic folder is ready to translate (and still run `python -m kannimy.cli validate` without `--skip-hash` at handoff). Briefly mention any helpful optional notes (e.g., unfilled character/pronoun guide). |
| **`INCOMPLETE`** | `1` | Technically valid, but missing critical translation context (`description`, `tags`, `lore.txt` overview) and/or enrichment metadata/cover (`cover.*`, `cover_filename`, `cover_sha256`, `original_title`, `authors`, `artists`, `status`, `original_language`). | **Pause and report in non-technical language** using the User-Facing Reporting Rules below, grouping items that hurt translation quality separately from general book details. Ask the user whether to add real missing information first or proceed with limited context. |
| **`INVALID`** | `2` | Structural, schema, v1 language, symlink/path-safety, cover integrity, or image size/dimension/SHA-256 error. | **Stop immediately.** Do not run `vision`, GPU jobs, or `prepare`. Explain clearly in plain language what is broken (e.g., missing/corrupted page image, unsupported language, unreadable info file) so the user can fix or re-download the chapter. |

## User-Facing Reporting Rules (Non-Technical First)

When replying to the user after running the script, **write in plain, everyday language** (in the user's language) so a non-technical reader understands immediately:

1. **Avoid raw jargon in the main summary:** Do **not** lead with or clutter sentences with JSON field paths, internal codes, enum names, or exit codes (e.g., avoid `series.json.description (MISSING_DESCRIPTION)`, `LORE_EMPTY_TAGS`, `NO_RELEVANT_ENTRIES`, `exit_code = 1`). Only mention technical details if the user explicitly asks for raw output or needs to locate a broken file.
2. **State the translation impact for every missing item:** Every missing item reported to the user must pair *what is missing* with *how it affects translation*.
   - Example (avoid): `series.json.description (MISSING_DESCRIPTION): rỗng.`
   - Example (prefer): `Truyện thiếu mô tả, làm giảm ngữ cảnh câu chuyện khi dịch.`
3. **Plain-language impact guide** (adapt phrasing naturally to the user's language):
   - **Missing description / summary (`MISSING_DESCRIPTION`, `LORE_EMPTY_SUMMARY`):** Reduces story context, making it harder to understand plot, tone, and subtle lines while translating.
   - **Missing genres / tags (`MISSING_TAGS`, `LORE_EMPTY_TAGS`):** Prevents automatically selecting style and phrasing rules tailored to the genre (e.g., school life, romance, historical, action).
   - **Missing lore overview or file (`MISSING_LORE_FILE`, `EMPTY_LORE_FILE`):** Removes the shared reference sheet for story background, leaving the translator without an overall guide.
   - **Missing optional lore sections 2–5 (characters, pronouns, glossary, tone):** Does not block readiness, but for longer series adding these helps keep character names, pronouns, and voice consistent across chapters.
   - **Missing cover image or cover metadata (`MISSING_COVER_FILE`, `MISSING_COVER_FILENAME_FIELD`, `MISSING_COVER_SHA256`, `MISSING_COVER_URL`):** **Does not affect translation**; only makes the comic folder harder to recognize, manage, and verify integrity (cover link is optional when the local cover file is valid).
   - **Missing original title (`MISSING_ORIGINAL_TITLE`):** **Does not affect translation**; only missing reference info for the series' original name.
   - **Missing author / artist (`MISSING_AUTHORS`, `MISSING_ARTISTS`):** **Does not affect translation**; only omits creator info for tracking or attribution.
   - **Missing or unknown status (`MISSING_STATUS`):** **Does not affect translation**; only does not show whether the series is ongoing or completed.
   - **Missing original language (`MISSING_ORIGINAL_LANGUAGE`):** **Does not affect translation**; only omits reference info about the series' origin.
   - **Optional chapter details (`MISSING_CHAPTER_TITLE`, `MISSING_RELEASE_DATE`, `MISSING_SCANLATION_GROUPS`):** **Does not affect translation**; minor missing bookkeeping info.
   - **Technical errors (`INVALID`):** Explain in plain words what prevents translating safely (e.g., missing/corrupted page image, mismatched page count, unsupported source language, or damaged info file) and that the chapter must be fixed or re-downloaded first.
4. **Stay factual:** Only describe items actually present in the script's JSON output; keep the pause-and-ask decision simple and clear (e.g., *"add the missing info first, or continue translating anyway with less context"*).
5. **Group clearly:** Separate (1) missing items that **directly affect translation quality**, (2) missing **general comic info / cover** — state explicitly that this group **does not affect translation** (e.g., in Vietnamese: *"không ảnh hưởng đến việc dịch truyện"*), and (3) **nice-to-have notes**.

## Classification Notes

- **`cover_url`:** treated as `optional_notes` when a valid local `cover.<ext>` file, `cover_filename`, and matching `cover_sha256` are already present.
- **Optional `chapter.json` fields:** empty `chapter_title`, `release_date`, or `scanlation_groups` are `optional_notes` only.
- **Optional `lore.txt` sections `2..5`:** unfilled template sections are `optional_notes` by default (promoted to `INCOMPLETE` only with `--strict-lore`).
- **Authoring or optimizing `lore.txt`:** follow the canonical multi-genre specification at [docs/specs/lore-txt-format.md](../../../docs/specs/lore-txt-format.md).
- **Known CLI crawler caveat:** `webtoons`/`comix` downloads via `manga-downloader` commonly complete with `INCOMPLETE` because `list --json` omits `cover_url`, `authors`, `description`, and `tags`.

## Hard Rules

1. **Read-only audit:** Never modify, rename, or delete files inside `chapters/`, `series.json`, `lore.txt`, or `cover.*` during the check.
2. **Never fabricate metadata:** Never invent `description`, `tags`, `authors`, `artists`, `original_title`, `status`, or cover art to turn `INCOMPLETE` into `READY`.
3. **Do not bypass `kannimy validate`:** This skill complements — and never replaces — `python -m kannimy.cli validate` (without `--skip-hash`) before GPU `vision` stages in `kannimy-translate-flow`.
4. **Never launch cloud GPU automatically:** Even on `READY`, follow `kannimy-translate-flow` approval gates before running `--provider modal` or `--provider kaggle`.
5. **Check JSON `pillow_verified`:** If `false`, tell the user plainly that image readability and size checks were skipped because an image tool (Pillow) was not available.
6. **Non-technical user replies:** Always follow the User-Facing Reporting Rules above — avoid raw codes/field paths in the main reply and explain how each missing item affects translation.
