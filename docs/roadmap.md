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
| `TR-02` | Heuristic gộp đại từ đơn (`"I"`/`"A"`) nằm ngay trên đỉnh bóng thoại trước khi dịch *(tạm hoãn P2)* | `scope:translator` | `type:quality` | `backlog` | Khắc phục `murcielago ch13 p020-r004` và `ch28 p010-r002`/`p012-r008` (`14–15×19–20` px). **Lý do chưa sửa ngay:** chỉ xảy ra ở `ENG`; nếu sửa trong `vision/` sẽ phải chạm `pipeline_worker.py` (kèm `vision/regions.py` đang protected), tốn GPU live-test lại và rủi ro gộp nhầm ký tự sát viền khung/SFX. Tần suất thấp (`2/229` vùng trên `ch28`) và dễ xử lý bằng `submit --replace`; nếu sau này lặp lại nhiều, ưu tiên bản gộp thuần CPU ở bước `render`/`prepare` thay vì sửa `vision/`. |
| `TR-03` | Xử lý các vùng khó còn lại trên `murcielago/modal_v3` & `dakaretai/modal_v2` | `scope:translator` | `type:quality` | `backlog` | `p028-r005` (`60×37` px cần `--min-font-size 7`), 5 vùng `empty_ocr_regions` (`p010-r005`, `p011-r008`, `p011-r009`, `p017-r005`, `p017-r006`), số trang bảo thủ `dakaretai 008`/`019` |
| `TR-04` | Kiểm chứng live GPU cho `JPN`, `CHS`, `CHT` | `scope:translator` | `type:quality` | `backlog` | Hiện mới live-test `ENG` và `KOR`; 3 ngôn ngữ còn lại mới có unit test |
| `TR-05` | Chạy lại `dakaretai` (`47` trang) sau OCR Fix 1 & Fix 2 | `scope:translator` | `type:chore` | `backlog` | Cần cấp quyền chạy Modal GPU trước khi thực hiện |
| `TR-07` | Phần B (OCR/Detection): các lỗi lẻ còn lại trên `murcielago` sau kiểm chứng `0.35/0.50` | `scope:translator` | `type:quality` | `backlog` | Phần A đã xong (`4c32a56`, `132/132` trang `modal_multi_v2` tại `min_font_size=10`, `$0` GPU). Đã chạy lại **`--detector default --text-threshold 0.35 --box-threshold 0.50`** opt-in vào `modal_def_low_v2` (chưa đổi mặc định `configs/default.toml`) cho cả 3 chapter chính: `chapter_12_5` (`14/14p`, `104` render + `7` `preserve_source`, `errors: []`, chữa xong `p005-r010` `"I"` → `"괴"`, cứu `p011` `"UUUUH!!!"` & `p013` `"OJIYA IS"`), `chapter_13` (`31/31p`, `226` render + `6` `preserve_source`, `errors: []`, chữa xong `p012` & `p015` `"OF THAT,"`), và `chapter_16` (`27/27p`, `102` render + `5` `preserve_source`, `errors: []`, chữa xong `p006` `"SO"`/`"WAAAH"`, `p014` `"ABH"`, `p020` `"!!!"`). Chỉ còn các mục nhẹ/không gấp: `ch12_5 p005-r017` (dòng chú thích `"PULLS THEIR FINGERS IN TO"` đã detect nhưng `ocr_empty`), `ch13 p012-r006` (gộp ngang 2 cột nhưng dịch đúng) + viền bóng gai (`TR-01`), `ch17 p017-r002` (`"RURUTF"` biển nền), và thu hẹp `_find_white_surrounded_orphan_mask()` |
| `CR-02` | Thêm provider mở rộng (`SuwayomiProvider`, `WebtoonDownloaderProvider`) | `scope:crawler` | `type:feature` | `backlog` | Theo lộ trình [ADR-0003](./decisions/0003-multi-provider-crawler-and-external-agpl-binary.md) |
| `UP-01` | Live upload verification với server Comi Read thật, kiểm chứng POSIX `killpg` trên Linux thật & mở rộng provider upload tương lai (S3/R2/GDrive/WebDAV) | `scope:infra` | `type:feature` | `backlog` | `tools/kannimy-uploader/` (`comi_read`) đã hoàn tất offline & real-pack `0.4.2` ([ADR-0009](./decisions/0009-standalone-uploader-and-comi-read-cli.md), [ADR-0010](./decisions/0010-uploader-fail-closed-recovery-and-secret-hygiene.md)); kiểm chứng upload live cần user duyệt server/library đích và kiểm tra phạm vi deduplicate exit `5` trên server thật |

## Câu hỏi thiết kế còn mở

- **OCR Fix 1 & 2 review riêng:** Đã test local (`113/113`) và live `murcielago/modal_v3`, chưa mở vòng review độc lập riêng nếu cần.
- **Lấy `cover_url` / `authors` cho `webtoons.com` & `comix.li`:** `manga-downloader v30.0.1` chưa trả 2 trường này trong `list --json`; cân nhắc có bổ sung adapter/nguồn khác hay giữ nguyên hành vi hoàn tất kèm `warnings`.

## Đã hoàn tất (mốc chính)

- Engine dịch v1 (`TASK-KANNIMY-001`..`004`, `APPROVED`; sau đó bản vá OCR Fix 1 & Fix 2 lưu tại [archive/fix-murcielago-ocr-v3-report.md](./archive/fix-murcielago-ocr-v3-report.md)).
- Crawler đa nguồn v2 (`TASK-KANNIMY-CRAWLER-V2`, `APPROVED` Round 4/6; chi tiết hiện hành tại [features/crawler.md](./features/crawler.md)).
- Bộ 7 skill cấp project (`kannimy-crawl-flow v2.2.0`, `kannimy-series-check v1.2.0`, `kannimy-translate-flow v1.3.1`, `kannimy-upload-flow v1.2.0`, `kannimy-add-text-font v1.1.0`, `kannimy-use v1.1.0`, `kannimy-user-guide v1.3.0`).
- Gia cố lifecycle Kaggle `QUEUED`, `kaggle-collect`, pin lockfile local & phát hành `v0.2.0` (`538ce1c`).
- Dịch nhiều chapter Phase 1 & Phase 2 (`kannimy-series-continuity/1.0`, `continuity-export`, `--continuity`, `e498319`) — xem [ADR-0004](./decisions/0004-multichapter-continuity-and-render-overrides.md).
- `TR-07` Phần A (`compact/expand`, `preserve_source` tường minh, `reuse-vision` CPU-only, `4c32a56`, `APPROVED` 8/8) và bản vá kẹp biên `bbox_xyxy`/`polygons` (`0183831`, `134/134` pytest pass).
- Đóng gói Local CLI (`src/kannimy/resources.py` `importlib.resources`, `setup.py`, `MANIFEST.in`, toàn văn FSF `GPL-3.0` trong `LICENSE`, cài cô lập `uv tool` cho `kannimy v0.4.0` + `kannimy-crawler v0.1.0`). *(Lưu ý lịch sử: `TR-06` — `kannimy translate`, `generic_cmd`, `codex_cli` — đã từng được nghiệm thu `APPROVED` Round 4/6 nhưng sau đó gỡ sạch khỏi codebase theo [ADR-0007](./decisions/0007-remove-codex-cli-preset.md) và [ADR-0008](./decisions/0008-remove-generic-cmd-translate.md).)*
- Cơ chế font chữ cá nhân theo người dùng (`kannimy fonts list|verify|add|use|reset|remove`, lưu cô lập ngoài repo, kiểm định `.ttf`/`.otf` tĩnh + `be_vietnam_pro` làm font dự phòng an toàn không thể xóa/ghi đè qua CLI; `KANNIMY-CUSTOM-FONTS-001` **`APPROVED` Round 4/6**) và nâng cấp tự động mượn bất kỳ dấu nào trong 7 dấu câu truyện tranh hiếm (`… — – “ ” ‘ ’`) từ `be_vietnam_pro` ở cùng `font_size` căn baseline + vẽ 2 pass stroke→fill + bắt buộc SHA-256 không thể tắt qua `verify_sha256=False` (`KANNIMY-CUSTOM-FONTS-BORROW-001` **`APPROVED` Round 3/6**; mốc trước khi gỡ `TR-06`: **`202 passed, 1 warning`** engine + **`63 passed, 1 warning`** crawler).
- `INF-01`: cấu hình `[billing].gpu_rate_usd_per_s = 0.000206` (NVIDIA L4 GPU-only theo `modal.com/pricing`, chưa gồm CPU/Memory tính riêng) cùng `rate_provenance` trong [configs/modal.toml](../configs/modal.toml) — đã live-verify trên `murcielago chapter_28/modal_v1` (`estimated_cost_usd: 0.029338`, `gpu_time_s: 142.417s`).
- `CR-01`: kiểm chứng tải live `mangadex` sau refactor crawler v2 thành công trên `murcielago chapter_28` (`30/30` trang, `10.53 MB`, `2.60s`, giữ nguyên `cover.jpg`/`series.json`/`lore.txt`, `validate` + `kannimy-series-check` `READY`).
- Sửa xung đột font giữa `.env` và `kannimy fonts`: `load_kannimy_env()` bỏ qua `KANNIMY_DEFAULT_FONT` từ `.env` (chỉ nạp khóa/cấu hình cloud; font mặc định do `kannimy fonts` quản lý, chỉ bị ghi đè khi truyền `--font` hoặc export biến môi trường shell trực tiếp).
- Uploader độc lập dạng plugin (`tools/kannimy-uploader/`, `kannimy-uploader v0.1.0`, `comi_read` qua external `comiread-cli >= 0.4.2`; `KANNIMY-UPLOADER-001`, [ADR-0009](./decisions/0009-standalone-uploader-and-comi-read-cli.md) & [ADR-0010](./decisions/0010-uploader-fail-closed-recovery-and-secret-hygiene.md)): nghiệm thu offline & real-pack `0.4.2` (`122 passed`, branch coverage `75%`); live upload trên server thật theo dõi tại `UP-01`.
