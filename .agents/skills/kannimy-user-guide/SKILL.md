---
name: kannimy-user-guide
description: End-user-friendly (non-technical) guide explaining how to use Kannimy to download, check, translate, and optionally upload comics into Vietnamese, along with the role of every skill in this repository. Only runs when explicitly invoked via /kannimy-user-guide.
disable-model-invocation: true
license: GPL-3.0-only
compatibility: Does not require CLI execution, network access, GPU, or configuration files.
metadata:
  author: kannimy-translator
  version: "1.3.0"
---

# Kannimy End-User Guide Skill

## Response Rules for the AI Agent
- **Always reply to the user in Vietnamese** using plain, everyday, non-technical language suitable for someone with zero coding background.
- Avoid CLI flags, internal filenames, JSON schemas, env var names, error codes, or exit codes unless the user explicitly asks for technical details.
- Answer concisely for what the user actually asked (e.g., if they only ask *"which skill should I use?"*, show the quick-pick table and sample prompts instead of dumping the entire guide).
- Never run downloads, folder checks, or cloud GPU jobs merely because `/kannimy-user-guide` was invoked.

---

## 1. What Kannimy Does (4 Simple Steps)

Kannimy helps turn a foreign-language comic chapter into finished Vietnamese comic pages:

**Download comic → Check completeness → Remove original text & translate into Vietnamese → View finished pages (with optional before/after comparison) → Optionally upload to your comic reader (only if you ask)**

- **Original comic images stay untouched:** translated pages and final outputs are always saved in a separate output area.
- **Revisions do not cost extra GPU:** if you want to adjust dialogue wording or pronouns later, Kannimy updates the text and re-renders the pages locally with no extra cloud GPU cost.

---

## 2. Role of Every Skill in Kannimy

| Skill (how to invoke) | What it does | When to use it | What you provide | What you get back |
| :--- | :--- | :--- | :--- | :--- |
| **`/kannimy-use`** | **End-to-end flow** (download → check → translate → finish Vietnamese pages, plus optional upload if you ask). | When you have a comic link and want everything done in one flow. | Comic/chapter link + destination folder (and upload target only if you want to upload). | Downloaded original folder + translated Vietnamese pages (plus optional before/after comparison). |
| **`/kannimy-crawl-flow`** | **Download only** (browse chapter list, download chapters, fetch cover art). | When you only want to check available chapters or save raw comics for later without translating yet. | Comic/chapter link (and destination folder when downloading). | Clean comic folder with chapter pages, basic info, and cover art (when supported by the source site). |
| **`/kannimy-series-check`** | **Pre-translation completeness check** for a downloaded comic folder. | When you already have a comic folder (especially from Webtoons or Comix) and want to verify whether images are intact and whether helpful story info is missing. | Path to the comic folder (optionally a specific chapter). | Plain-language Vietnamese report clearly separating: (1) missing items that **affect translation quality**, (2) missing general info/cover that **do not affect translation**, and (3) optional notes. |
| **`/kannimy-translate-flow`** | **Translate & render only** for an already-downloaded comic folder. | When the comic is already on your machine and you want to start translating, resume unfinished work, revise dialogue/pronouns, or regenerate comparison images. | Path to the comic folder + chapter name. | Finished Vietnamese pages, optional before/after comparison images, and a clear result summary. |
| **`/kannimy-upload-flow`** | **Optional upload** of finished Vietnamese chapters to an external reading service (default **Comi Read**). | When translation is done and you explicitly want to upload finished chapters to your reading library, check upload status, or resume an interrupted upload. | Comic folder, chapter(s), destination server, and target library (plus signing in on your own computer beforehand). | Clear pre-upload summary, confirmation step before uploading, and plain-language status for each chapter. |
| **`/kannimy-add-text-font`** | **Add or manage custom fonts** (check, add, switch, reset to default, or remove your own `.ttf`/`.otf` font). | When you want comic dialogue rendered in a font you like, or want to switch back to Kannimy's default font. | Path to a **`.ttf`** or **`.otf`** font file on your computer (with full Vietnamese accents). | Plain-language confirmation that your font is saved and ready for future renders — or a clear rejection notice keeping your current working font (or **Be Vietnam Pro** if none was added yet). |
| **`/kannimy-user-guide`** | **User guide** (this skill). | When you are new to Kannimy, forgot which skill to call, or want a plain-language overview. | Nothing required. | Short, friendly guidance in Vietnamese tailored to your question. |

---

## 3. Quick-Pick Scenarios (Sample Prompts in Vietnamese)

Share these directly in Vietnamese when helping the user get started:

1. **Have a new link, want to download only:**
   > *"Dùng `/kannimy-crawl-flow` xem danh sách chương của `<link truyện>`, rồi tải chương `<số>` tiếng Anh vào `<thư mục lưu>`."*
2. **Already downloaded, want to check if it is ready to translate:**
   > *"Dùng `/kannimy-series-check` kiểm tra thư mục `<đường dẫn truyện>` giúp tôi."*
3. **Already have the folder, want to translate it into Vietnamese:**
   > *"Dùng `/kannimy-translate-flow` dịch chương `<tên chương>` trong `<đường dẫn truyện>` sang tiếng Việt, kèm ảnh so sánh."*
4. **Have a link, want the full result from start to finish (single or 5–10 chapters):**
   > *"Dùng `/kannimy-use` tải và dịch chương `<số>` (hoặc danh sách chương `<12.5, 13, 15...>`) từ `<link truyện>` sang tiếng Việt, lưu ở `<thư mục lưu>`."*
5. **Want to tweak dialogue or pronouns after translating:**
   > *"Trong bản dịch chương `<tên chương>`, sửa lại câu thoại/xưng hô này rồi xuất lại ảnh giúp tôi."* *(No extra cloud GPU run needed.)*
6. **Want to use your own font for comic dialogue:**
   > *"Dùng `/kannimy-add-text-font` thêm file font `<đường dẫn file .ttf hoặc .otf>` giúp tôi."* *(If the file isn't supported or lacks Vietnamese accents, Kannimy declines it safely and keeps the font you are already using — or **Be Vietnam Pro** if no custom font was added yet. Re-rendering an old chapter with a new font costs no extra cloud GPU.)*
7. **Want to upload finished chapters to Comi Read:**
   > *"Dùng `/kannimy-upload-flow` kiểm tra trước rồi upload chương `<tên chương>` trong `<đường dẫn truyện>` lên thư viện `<tên/ID thư viện>` trên Comi Read giúp tôi."* *(Kannimy never uploads silently — it always checks completeness and asks before sending anything. If a past upload stopped with an uncertain status, Kannimy pauses and asks you to check Comi Read before trying again.)*
8. **Multi-chapter note:** Kannimy processes chapters in numeric order one by one, carries character pronouns/glossary/short story summary forward between chapters automatically without modifying your original series notes, and alerts you if a chapter is missing in the sequence or hits an issue — already-finished chapters remain safe and do not need to be re-run.

---

## 4. Comic Sources & Image-Processing Options

### Supported Comic Sources
- **MangaDex:** usually provides full info (cover art, description, genres/tags, author/artist) and lets you pick language and translation group.
- **Webtoons:** great for vertical-scrolling comics. Downloads chapter images cleanly, but usually **omits cover art, description, and genres/tags**.
- **Comix:** downloads chapter images normally, but also usually **omits cover art, description, and genres/tags**, and may briefly open a browser window to pass the site's check. When multiple releases share the same chapter number, Kannimy will ask which one you want.

*(For Webtoons and Comix downloads, recommend running `/kannimy-series-check` before translating so the user can decide whether to fill in description/tags first for better translation quality.)*

### Cloud GPU Options (Text Detection, Reading & Cleanup)
The user's computer does not need a strong graphics card because heavy image processing runs on cloud GPU — and **always asks for user approval first**:
- **Modal (default):** fast and steady for everyday use; incurs a small pay-per-second cloud cost.
- **Kaggle (fallback):** uses the user's Kaggle free GPU quota in batch runs (usually slower than Modal).
- **No automatic switching:** Kannimy never silently switches between Modal and Kaggle on failure, preventing duplicate runs or unexpected charges.

The **actual Vietnamese translation** is performed locally with the AI Agent — no separate translation API account or paid key is needed.

---

## 5. Safety & Quality Tips for End Users

- **Never paste passwords, access keys, or login details into chat.** Users should always sign in or set up keys directly on their own computer.
- **Anti-bot checks are respected:** if a site shows a CAPTCHA, verification block, or login prompt, Kannimy stops and tells the user instead of trying to bypass it.
- **Supported languages:** Japanese, Chinese (Simplified & Traditional), English, and Korean → **Vietnamese**. *(English and Korean have been live-tested end-to-end; for Japanese and Chinese, users should inspect the first few pages carefully.)*
- **What missing information means:**
  - Missing **description or genres/tags** reduces story context and prevents automatic genre-specific style/pronoun rules — users can add real details first for better quality, or confirm proceeding right away.
  - Missing **cover art, original title, author/artist, status, or original language** **does not affect translation**; they only help organize and identify the comic folder.
  - For **multi-chapter series**, filling in characters and two-way pronoun rules in the series notes helps keep names and pronouns consistent.
- **Tight speech bubbles:** if Vietnamese text is too long to fit cleanly inside a small bubble, Kannimy alerts the user so the line can be tightened naturally instead of silently cutting off text.
- **Custom fonts:** Kannimy accepts standard static **`.ttf`** and **`.otf`** font files that support full Vietnamese accents. Your custom font is saved in your own user area (separate from the original comic images); if you move or delete the original file later, Kannimy still works. If a file isn't the right format or is missing Vietnamese accents, Kannimy turns it down and keeps the working custom font you already had (or stays on **Be Vietnam Pro** if no custom font was active). Kannimy switches back to **Be Vietnam Pro** when you ask to reset, or automatically if a saved custom font later goes missing or gets damaged when rendering.
- **Uploads are always opt-in:** Kannimy checks translated chapters for completeness first, always asks for your confirmation on the destination before sending files, never uploads chapters marked for review without your approval, and stops immediately if an upload's final status is uncertain so you do not end up with duplicates.
