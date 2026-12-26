# kannimy-crawler

Công cụ tải truyện tranh/manga độc lập, kiến trúc đa nguồn (**plugin từng website**) cho dự án **kannimy-translator** (`GPL-3.0-only`).

## Providers hiện có

| Provider ID | Website | Backend / Chế độ | Hướng đọc mặc định |
|---|---|---|---|
| `mangadex` | `mangadex.org` | Official API v5 + MangaDex@Home (`url_plan`, ưu tiên `100`) | `rtl` (theo ngôn ngữ gốc) |
| `webtoons` | `webtoons.com` | `manga-downloader` CLI (`staging_fetch`, ưu tiên `80`) | `ttb` |
| `comix` | `comix.li` | `manga-downloader` CLI (`staging_fetch`, ưu tiên `80`, có thể mở Chrome check) | `ltr` |

## Đặc điểm chính
- Độc lập hoàn toàn với pipeline dịch/render của `kannimy` (zero import `kannimy.*` hay `kannan.*`).
- Xuất đồng nhất cấu trúc thư mục chuẩn của `kannimy`: `cover.<ext>` (khi provider có cover), `series.json` (`kannimy-series/1.0`), `lore.txt` (không ghi đè), `chapters/chapter_XX/chapter.json` (`kannimy-chapter/1.0`, `assets[]` kiểm `width`, `height`, `size_bytes`, `sha256`), `output/`.
- Guard đầy đủ: exact hostname/HTTPS/default-port allowlist, reject option-injection/userinfo/control-char, kiểm Pillow format + giới hạn pixel trước decode, chặn symlink/Windows reparse point trên đường dẫn chưa resolve và các ancestor, reject path traversal và reserved names, natural sort (fail closed khi tie), identity-bound cache, collision guard cho cả `series.json` lẫn `chapter.json`, atomic chapter-level publish/rollback, exit codes chuẩn `0/1/2/3`.
- Binary `manga-downloader` (`AGPL-3.0`) **không** được bundle trong repo — người dùng tự cài bên ngoài và đặt biến môi trường `KANNIMY_MANGA_DOWNLOADER_BIN` hoặc thêm vào `PATH`. (Khi biến môi trường được đặt sai path, engine báo lỗi rõ và **không** âm thầm fallback sang `PATH`.)

## Chạy nhanh (từ repository root — Windows PowerShell 5.1)

```powershell
$env:PYTHONPATH = (Resolve-Path ".\tools\kannimy-crawler\src").Path
python -m kannimy_crawler providers --details --json
```

Xem tài liệu sống hiện hành tại [docs/features/crawler.md](../../docs/features/crawler.md), quyết định kiến trúc tại [ADR-0003](../../docs/decisions/0003-multi-provider-crawler-and-external-agpl-binary.md), và hướng dẫn cho AI Agent tại [.agents/skills/kannimy-crawl-flow/SKILL.md](../../.agents/skills/kannimy-crawl-flow/SKILL.md).
