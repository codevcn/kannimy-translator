---
name: kannimy-add-text-font
description: Helps users add, inspect, switch, reset, or remove custom Vietnamese comic fonts (.ttf/.otf) in Kannimy using a local font file path, rejecting invalid/unsupported/incomplete fonts while keeping the current working font (or Kannimy's built-in default font when none is active). Always communicate with the user in warm, plain, non-technical Vietnamese.
license: GPL-3.0-only
compatibility: Requires Python 3.12+ and the Kannimy CLI (`kannimy fonts` or `python -m kannimy.cli fonts`). Does not require GPU, Internet, or .env credentials.
metadata:
  author: kannimy-translator
  version: "1.1.0"
---

# kannimy-add-text-font Skill

Guide the user through using their own font file for Vietnamese comic lettering in Kannimy without touching repository files, original comic images, or cloud GPU.

## User Communication Rules (Non-Technical First)
- **Always reply to the user in Vietnamese** using warm, simple, everyday language suitable for someone with zero coding background.
- **Avoid technical jargon** in user-facing messages: do NOT mention JSON keys, exit codes, CLI flags, env vars, `SFNT`, `cmap`, `magic bytes`, `SHA-256`, `reparse point`, `Pillow`, `fvar`, `NFC`, or internal folder paths unless the user explicitly asks for technical details.
- Explain outcomes directly in human terms:
  - What happened (added and activated / rejected / switched / reset / removed).
  - Why (when rejected: wrong file type, damaged file, or missing Vietnamese accents).
  - What font Kannimy is using right now (e.g., *"font mặc định sẵn có của Kannimy — Be Vietnam Pro"* or the previously working custom font).
- When the user hasn't provided a font file path yet, kindly ask them for the file path on their computer and remind them briefly that Kannimy accepts standard **`.ttf`** or **`.otf`** font files with full Vietnamese accents.
- Never promise re-rendering without telling the user clearly that changing fonts only applies to **future renders** (and existing translated chapters can be re-rendered locally with **no extra cloud GPU cost**).

## Supported CLI Commands (Internal Agent Execution)

Prefer the installed `kannimy` CLI; if unavailable, set `$env:PYTHONPATH = (Resolve-Path ".\src").Path` (Windows PowerShell 5.1, saving/restoring in `try/finally`) and run `python -m kannimy.cli`. Always pass file paths in quotes.

| User intent | Command |
| :--- | :--- |
| See available fonts / active font | `kannimy fonts list` |
| Check a font file without saving it | `kannimy fonts verify "<font_path>"` |
| Add a font file (and make it active right away) | `kannimy fonts add "<font_path>"` |
| Add a bold variant to an existing custom font | `kannimy fonts add "<font_path>" --id <font_id> --weight bold` |
| Add a font without switching away from the current default | `kannimy fonts add "<font_path>" --no-set-default` |
| Switch to a font already saved in Kannimy | `kannimy fonts use <font_id>` |
| Go back to Kannimy's built-in default font | `kannimy fonts reset` |
| Delete a custom font the user previously added | `kannimy fonts remove <font_id>` |

## Step-by-Step Workflow

1. **Confirm intent & input path:**
   - If the user wants to add a font but gave no file path, ask for the full path to their **`.ttf`** or **`.otf`** file on their computer.
   - Do **not** download fonts from random websites, convert files silently, or try to bypass licensing prompts.
2. **Run the matching `kannimy fonts` command:**
   - For adding a font, run `kannimy fonts add "<font_path>"`. When adding a bold variant to an existing custom font, pass **`--id <font_id> --weight bold`** explicitly (check `kannimy fonts list` first if unsure of the ID). Pass `--no-set-default` if the user only wants to store the font without switching right now.
   - For checking a file without saving it, run `kannimy fonts verify "<font_path>"` (strictly read-only — saves nothing and never changes the active font).
   - Never manually edit `assets/fonts/registry.json` or copy font files into the project folder or installed package folder.
   - Never run cloud GPU commands (`vision`), modify `chapters/`, or read `.env`.
3. **Read the exact CLI result for each command (do NOT mix up response shapes):**
   - **`verify` (reads boolean `ok`):**
     - `ok: true` (exit `0`): tell the user in plain Vietnamese the font passed checks and is ready to add, and remind them nothing was saved yet. If `borrowed_chars` is non-empty, gently mention which rare punctuation marks (dashes/curly quotes) will be borrowed from **Be Vietnam Pro** when drawing text.
     - `ok: false` (exit `1`): explain why using the Plain-Language Rejection Guide below and remind them nothing was saved or changed.
   - **`add` (reads `status: "OK"` or `"REJECTED"`):**
     - **`status: "OK"` (exit `0`):** tell the user the display name, that Kannimy saved its own safe copy (so moving/deleting the original file later is fine), and **only** say it is now active when `active_default_font_id == font_id`! If `borrowed_chars` is non-empty, mention gently in plain Vietnamese that the font is missing a few rare comic dashes or curly quotes (show the actual characters from `borrowed_chars`), so Kannimy will borrow those exact punctuation marks from the built-in safety font (**Be Vietnam Pro**) automatically while keeping the user's font for all Vietnamese letters and numbers. If `env_override_active` is `true` (or `env_override_font_id` differs from the added font), gently explain that a fixed font setting on the machine is currently taking priority, so the displayed font on rendered pages won't change until that setting is removed. Offer to re-render an already-translated chapter locally to preview (no extra cloud GPU cost).
     - **`status: "REJECTED"` (exit `1`):** **never** retry with hacks, rename extensions, or bypass checks. Explain clearly using the Plain-Language Rejection Guide below, reassure the user that **no bad file was saved**, and report the actual active font from the CLI result:
       - If `active_default_font_id == builtin_default_font_id`: *"Kannimy đã không thêm file này và vẫn tiếp tục dùng font mặc định sẵn có (Be Vietnam Pro)."*
       - If the user previously had another working custom font active (`active_default_font_id != builtin_default_font_id`): tell them Kannimy **kept that working font safe** so nothing broke, and offer to switch back to **Be Vietnam Pro** if they want (`kannimy fonts reset`).
   - **`list` (reads `fonts`, `active_default_font_id`, `env_override_font_id`, `fallback_notice`, `user_registry_error`):**
     - Summarize available fonts and report the actual active font strictly from `active_default_font_id` in plain Vietnamese. If any font has non-empty `borrowed_chars`, note gently that those few rare dashes/curly quotes are borrowed from **Be Vietnam Pro**. If `env_override_font_id` is set, mention that a fixed font setting on the machine currently takes priority. Use `fallback_notice` or `user_registry_error` only as supporting reason (e.g., only say Kannimy switched back to **Be Vietnam Pro** when `active_default_font_id == builtin_default_font_id`; otherwise tell the user which active font is still being used and that part of the personal font list needs attention).
   - **`use` / `reset` / `remove` (reads `status: "OK"` on exit `0`, or `stderr` `"ERROR"` on exit `1`):**
     - Confirm the updated active font from `active_default_font_id` (and mention `env_override_font_id` if it still takes priority, or `cleanup_warning` gently if `remove` updated the list but the old file is temporarily busy). If an error occurs (e.g., unknown font name or trying to delete the built-in font), explain calmly in plain Vietnamese.
4. **Optional verification (only when asked or helpful):**
   - If the user wants to preview the new font on a chapter they already translated, run `kannimy resume` on CPU via `kannimy-translate-flow` (no GPU needed). If the render report includes `metadata.font_fallback_notice`, explain simply that the saved custom font could not be used so Kannimy fell back to **Be Vietnam Pro**. If `metadata.font_borrowed_chars` is non-empty, mention warmly which rare dashes/curly quotes were borrowed from **Be Vietnam Pro** (same font size, aligned baseline) so the user can check visually whether they look harmonious.

## Plain-Language Rejection Guide

Translate internal rejection reasons into friendly Vietnamese without showing raw codes:

| Internal reason | What to say to the user (plain Vietnamese) |
| :--- | :--- |
| `empty_path` / `file_not_found` | *"Mình chưa tìm thấy file font ở đường dẫn bạn gửi. Bạn kiểm tra lại xem file có còn nằm đúng thư mục đó không nhé."* |
| `not_a_file` / `symlink_rejected` | *"Đường dẫn bạn gửi là thư mục hoặc lối tắt chứ không phải file font thật. Bạn chọn trực tiếp file `.ttf` hoặc `.otf` nhé."* |
| `unsupported_extension` / `unsupported_format_magic` / `extension_format_mismatch` | *"File này không đúng định dạng font chữ mà Kannimy hỗ trợ (chỉ nhận file `.ttf` hoặc `.otf` tĩnh thông thường, không đổi đuôi từ loại khác). Kannimy xin phép từ chối thêm file này và giữ nguyên font đang dùng."* |
| `variable_font_unsupported` | *"File này là dạng font chữ linh hoạt (chưa được hỗ trợ ổn định). Bạn chọn bản font tĩnh thông thường (`.ttf` hoặc `.otf`) có đủ dấu tiếng Việt nhé — Kannimy tạm giữ nguyên font đang dùng."* |
| `empty_file` / `file_too_large` / `read_error` / `invalid_font_structure` / `invalid_font_data` | *"File font này bị lỗi, rỗng, quá lớn hoặc không mở được để vẽ chữ. Bạn thử tải lại bản gốc `.ttf` hoặc `.otf` khác nhé."* |
| `missing_vietnamese_glyphs` | *"Font này thiếu một số dấu/chữ tiếng Việt hoặc dấu câu cơ bản (ví dụ: `<sample chars>`) nên nếu dùng sẽ bị lỗi ô vuông hoặc mất dấu. Kannimy chưa thêm font này để tránh hỏng bản dịch. (Lưu ý: nếu chỉ thiếu vài dấu gạch ngang dài hoặc ngoặc kép cong hiếm thì Kannimy vẫn nhận và tự mượn từ Be Vietnam Pro.)"* |
| `builtin_fallback_unavailable` | *"Hiện bộ font dự phòng an toàn (Be Vietnam Pro) trên máy đang thiếu, hỏng hoặc không còn nguyên vẹn nên Kannimy tạm chưa thêm font có dấu cần mượn để tránh lỗi hiển thị."* |
| `builtin_id_conflict` / `invalid_font_id` | *"Tên định danh font bạn chọn trùng với font sẵn có hoặc có ký tự chưa phù hợp. Mình có thể đặt một tên ngắn gọn khác (hoặc để Kannimy tự đặt tên)."* |
| `registry_corrupt` / `storage_error` | *"Danh sách hoặc kho lưu font cá nhân trên máy đang gặp sự cố đọc/ghi nên mình tạm giữ nguyên dữ liệu cũ. Hiện Kannimy vẫn dùng đúng font đang hoạt động theo kết quả trả về (bạn có thể yêu cầu khôi phục về font mặc định Be Vietnam Pro bất cứ lúc nào)."* |
