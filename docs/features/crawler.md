# Crawler Đa Nguồn Độc Lập (`crawler`)

> **Áp dụng cho:** `tools/kannimy-crawler/` (`kannimy-crawler` `v0.1.0`, nghiệm thu `TASK-KANNIMY-CRAWLER-V2` `APPROVED` Round 4/6)
> **ADR liên quan:** [ADR-0003](../decisions/0003-multi-provider-crawler-and-external-agpl-binary.md)

## 1. Hành vi hiện hành

- Công cụ độc lập (`GPL-3.0-only`, zero import `kannimy.*`) nhận đầu vào URL truyện/chapter thống nhất và xuất cùng một cấu trúc thư mục `kannimy-series/1.0` & `kannimy-chapter/1.0` (`cover.<ext>` khi có, `series.json`, `lore.txt` không ghi đè, `chapters/chapter_XX/chapter.json` + ảnh đã xác minh Pillow/SHA-256, `output/`).
- **3 provider đã triển khai:**

| `provider_id` | Website | Backend / Chế độ | Ưu tiên | Hướng đọc mặc định |
| :--- | :--- | :--- | ---: | :--- |
| `mangadex` | `mangadex.org` | Official API v5 + MangaDex@Home (`url_plan`) | `100` | Theo ngôn ngữ gốc (`rtl` cho `ja`) |
| `webtoons` | `webtoons.com` | `manga-downloader` CLI (`staging_fetch`) | `80` | `ttb` |
| `comix` | `comix.li` | `manga-downloader` CLI (`staging_fetch`, có thể mở Chrome check) | `80` | `ltr` |

- **Lệnh CLI (`kannimy-crawler` khi cài qua `uv tool` hoặc `python -m kannimy_crawler`):** `providers [--details]`, `inspect`, `list-chapters`, `acquire`, `fetch-cover`, `auth [provider] <login|status|refresh|logout>` (đều hỗ trợ `--json`).
- **Exit codes chuẩn:** `0` (`OK`, cho phép `warnings`), `1` (`ERROR`), `2` (`AMBIGUOUS` / tham số-URL sai / capability không hỗ trợ / collision), `3` (`BLOCKED` — CAPTCHA/challenge/login/yêu cầu tương tác, `retryable: false`).

## 2. An toàn, Hợp đồng & Giới hạn

- **Ranh giới `AGPL-3.0`:** không bundle binary `elboletaire/manga-downloader` trong repo; người dùng tự cài bên ngoài và trỏ qua `KANNIMY_MANGA_DOWNLOADER_BIN` hoặc `PATH`. Nếu biến môi trường cấu hình sai đường dẫn, crawler báo lỗi rõ và không tự fallback sang `PATH`.
- **URL, đường dẫn & import an toàn:**
  - `registry.py` chặn non-HTTPS, hostname ngoài allowlist, userinfo, port không mặc định, ký tự điều khiển, dấu gạch ngược, tiền tố `-`, literal & 2× `unquote()` dot-segments (`.`, `..`, `%2f`, `%5c`).
  - `paths.py` chạy `os.path.expanduser()` trước và duyệt ngược từng component **chưa** `abspath`/`normpath`/`resolve` để chặn symlink/Windows reparse point/junction kể cả dạng `~/link` hay `<root>/link/../victim`.
  - `download.py`, `staging.py`, `importer.py` dùng exclusive temp file, chặn archive/spoofed extension/natural-sort tie, kiểm giới hạn Pillow trước decode (không tắt `MAX_IMAGE_PIXELS` toàn cục), kiểm identity/SHA-256 fail-closed cho cả `series.json` lẫn `chapter.json`, và publish chapter nguyên tử kèm backup/rollback khi `--overwrite`.
- **Subprocess hardening (`backends/manga_downloader.py`):** `create_subprocess_exec` (`shell=False`, `stdin=DEVNULL`, cwd cách ly, lọc sạch env), deadline bao gồm EOF draining, giữ buffer stderr/stdout qua timeout để phân loại `ChallengeBlockedError` (`exit 3`), dọn cả cây tiến trình (POSIX process group; Windows Job Object + `taskkill /T /F`). Lưu ý: request HTTP bên trong binary Go nằm ngoài bộ lọc SSRF của `ImageDownloader`.
- **Resume:** `mangadex` (`url_plan`) cache tăng dần từng trang qua `.url_plan_cache.json` gắn identity; `webtoons`/`comix` (`staging_fetch`) không resume theo từng ảnh ở v2 mà chỉ tái sử dụng staging đã hoàn tất và xác minh đầy đủ (kể cả metadata cover).
- **Kiểm thử gần nhất:** `pytest tools/kannimy-crawler/tests -v` đạt `63 passed, 1 warning in 18.39s` (warning duy nhất là `DecompressionBombWarning` dự kiến ở test pixel-limit). Đã live PoC thành công `webtoons.com` (`232` JPG, `ttb`), `comix.li` (`28` WEBP, `ltr`, `--group Official`) và **`mangadex.org` v2 (`CR-01`)** (`murcielago chapter_28`, `30/30` trang, `10.53 MB`, `2.60s`), tất cả đạt `kannimy validate` (`hashes_verified: true`).
- **Giới hạn đã biết:** `manga-downloader v30.0.1` chưa trả `cover_url`/`authors` trong `list --json` (hoàn tất với `warnings`); `comix.li` mở cửa sổ Chrome để qua bước kiểm tra của site.
- **Tài liệu & Skill liên quan:** [tools/kannimy-crawler/README.md](../../tools/kannimy-crawler/README.md), [external-services.md](../specs/external-services.md) *(chi tiết MangaDex OAuth 2.0 & ranh giới dịch vụ ngoài)*, [.agents/skills/kannimy-crawl-flow/SKILL.md](../../.agents/skills/kannimy-crawl-flow/SKILL.md), bản đặc tả kế hoạch cũ tại [archive/kannimy-crawler-v2-spec.md](../archive/kannimy-crawler-v2-spec.md).

## 3. File nguồn & kiểm thử chính

- `tools/kannimy-crawler/src/kannimy_crawler/{__init__,cli,contracts,download,errors,importer,paths,registry,staging}.py`
- `tools/kannimy-crawler/src/kannimy_crawler/backends/manga_downloader.py`
- `tools/kannimy-crawler/src/kannimy_crawler/providers/{mangadex,webtoons,comix}/`
- `tools/kannimy-crawler/tests/` (`test_auth.py`, `test_contracts.py`, `test_download_engine.py`, `test_importer.py`, `test_manga_downloader_and_providers.py`, `test_mangadex_api.py`, `test_path_traversal_tilde_guards.py`, `test_registry.py`, `test_resume_and_symlink_guards.py`, `test_routing_staging_and_cli.py`, `test_url_process_and_downloader_guards.py`)
