# Lộ trình & Backlog (`docs/roadmap.md`)

> Quản lý trực tiếp tại file này (repo chưa gắn issue tracker công khai).
> Khi bắt đầu một mục, cập nhật trạng thái (`backlog` → `planned` → `in-progress`). Khi hoàn tất, cập nhật tài liệu sống liên quan và xóa/chuyển mục khỏi bảng hoạt động.

## Quy ước nhãn

- **Phạm vi:** `scope:translator`, `scope:crawler`, `scope:infra`, `scope:docs`
- **Loại:** `type:feature`, `type:bug`, `type:quality`, `type:chore`
- **Trạng thái:** `backlog`, `planned`, `in-progress`

## Backlog đang mở

| ID | Hạng mục dự kiến | Phạm vi | Loại | Trạng thái | Ghi chú / Ràng buộc |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `TR-01` | Bubble-border awareness / polygon-shaped line wrapping (P2) | `scope:translator` | `type:quality` | `backlog` | Giải quyết viền bóng thoại cong (`murcielago p017.png`, `p024-r003`) và chữ sát SFX (`dakaretai p039.png`) |
| `TR-02` | Heuristic gộp đại từ đơn (`"I"`/`"A"`) nằm ngay trên đỉnh bóng thoại trước khi dịch | `scope:translator` | `type:quality` | `backlog` | Khắc phục `murcielago p020-r004` (`15×20` px) tách rời khỏi cụm dưới nên render `7px` |
| `TR-03` | Xử lý các vùng khó còn lại trên `murcielago/modal_v3` & `dakaretai/modal_v2` | `scope:translator` | `type:quality` | `backlog` | `p028-r005` (`60×37` px cần `--min-font-size 7`), 5 vùng `empty_ocr_regions` (`p010-r005`, `p011-r008`, `p011-r009`, `p017-r005`, `p017-r006`), số trang bảo thủ `dakaretai 008`/`019` |
| `TR-04` | Kiểm chứng live GPU cho `JPN`, `CHS`, `CHT` | `scope:translator` | `type:quality` | `backlog` | Hiện mới live-test `ENG` và `KOR`; 3 ngôn ngữ còn lại mới có unit test |
| `TR-05` | Chạy lại `dakaretai` (`47` trang) sau OCR Fix 1 & Fix 2 | `scope:translator` | `type:chore` | `backlog` | Cần cấp quyền chạy Modal GPU trước khi thực hiện |
| `TR-06` | Triển khai sâu các adapter `codex_cli.py` và `generic_cmd.py` | `scope:translator` | `type:feature` | `backlog` | Hiện tập trung `antigravity_handoff` |
| `TR-07` | Xử lý box cực nhỏ (`<=12px`), credit line bìa `CXC Scans` và va chạm vùng rỗng OCR (`FIX004-R2-A01`) mà không hạ `min_font_size` dưới `10` | `scope:translator` | `type:quality` | `backlog` | Tách từ `KANNIMY-MULTICHAPTER-P1P2-001` (`murcielago/modal_multi_v1`, 123/132 trang đạt ở `min_font_size=10`): `ch12_5`/`ch13`/`ch15`/`ch16`/`ch17 p001-r002`, `ch12_5 p005-r010`, `ch13 p003-r003`/`p015-r005`/`p015-r013`, `ch17 p017-r002`, và thoại vẽ tay bỏ sót OCR tại `ch13 p012` |
| `INF-01` | Cấu hình `[billing].gpu_rate_usd_per_s` trong `configs/modal.toml` | `scope:infra` | `type:chore` | `backlog` | Hiện `estimated_cost_usd` để `null` khi chưa đặt rate (base rate tham chiếu L4 là `$0.000206/s`) |
| `CR-01` | Kiểm chứng tải live `mangadex` sau refactor crawler v2 | `scope:crawler` | `type:chore` | `backlog` | Toàn bộ unit test (`7/7` auth + api tests) đã PASS nhưng chưa live-test lại sau v2 |
| `CR-02` | Thêm provider mở rộng (`SuwayomiProvider`, `WebtoonDownloaderProvider`) | `scope:crawler` | `type:feature` | `backlog` | Theo lộ trình [ADR-0003](./decisions/0003-multi-provider-crawler-and-external-agpl-binary.md) |

## Câu hỏi thiết kế còn mở

- **OCR Fix 1 & 2 review riêng:** Đã test local (`113/113`) và live `murcielago/modal_v3`, chưa mở vòng review độc lập riêng nếu cần.
- **Lấy `cover_url` / `authors` cho `webtoons.com` & `comix.li`:** `manga-downloader v30.0.1` chưa trả 2 trường này trong `list --json`; cân nhắc có bổ sung adapter/nguồn khác hay giữ nguyên hành vi hoàn tất kèm `warnings`.

## Đã hoàn tất (mốc chính)

- Engine dịch v1 (`TASK-KANNIMY-001`..`004`, `APPROVED`; sau đó bản vá OCR Fix 1 & Fix 2 lưu tại [archive/fix-murcielago-ocr-v3-report.md](./archive/fix-murcielago-ocr-v3-report.md)).
- Crawler đa nguồn v2 (`TASK-KANNIMY-CRAWLER-V2`, `APPROVED` Round 4/6; chi tiết hiện hành tại [features/crawler.md](./features/crawler.md)).
- Bộ 3 skill cấp project (`kannimy-crawl-flow v2.1.0`, `kannimy-translate-flow v1.0.1`, `kannimy-use v1.0.1` — 2 skill mới đã `APPROVED`).
