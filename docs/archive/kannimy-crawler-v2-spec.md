> **ARCHIVED (Historical Reference Only — 2026-12-26)**
> Bản đặc tả thiết kế & kế hoạch milestone M0–M4 của đợt triển khai TASK-KANNIMY-CRAWLER-V2 (đã nghiệm thu `APPROVED` tại Round 4/6).
> Xem tài liệu sống hiện hành tại [docs/features/crawler.md](../features/crawler.md) và [ADR-0003](../decisions/0003-multi-provider-crawler-and-external-agpl-binary.md).

---

# Đặc tả Kiến trúc `kannimy-crawler` v2 (Final — Approved for Implementation)

- **Ngày chốt:** `2026-12-26`
- **Phản biện kiến trúc:** ChatGPT Web (`ARCH-CONSULT-CRAWLER-V1`, `APPROVED FOR IMPLEMENTATION` kèm các điều chỉnh đã tích hợp đầy đủ bên dưới)
- **Phạm vi:** `tools/kannimy-crawler` (độc lập, Python `>=3.12`, `GPL-3.0-only`, zero import `kannimy.*`/`kannan.*`) và `.agents/skills/kannimy-crawl-flow/`. Không sửa engine dịch (`src/kannimy/*`, `upstream/manga-image-translator/`).

---

## 1. Mục tiêu & Quyết định đã chốt

Xây dựng kiến trúc crawler đa nguồn theo mô hình **plugin từng website**:
- **Input thống nhất:** URL truyện (`series`) hoặc URL chapter (`chapter`), kèm cờ lọc chuẩn (`--chapter`, `--lang`, `--group`, `--provider`).
- **Output thống nhất:** thư mục chuẩn `kannimy` (`cover.<ext>`, `series.json` schema `kannimy-series/1.0`, `lore.txt` không ghi đè, `chapters/chapter_XX/chapter.json` schema `kannimy-chapter/1.0` + ảnh `001.<ext>...`, `output/`).
- **Flow nội bộ tự do theo từng crawler/backend:** official API (`url_plan`), subprocess CLI ngoài (`staging_fetch`), Python library, hoặc GraphQL server ở giai đoạn sau.

### Quyết định cố định từ Product Owner
1. **Lộ trình:** Refactor core + PoC `manga-downloader` trước. `SuwayomiProvider` và `WebtoonDownloaderProvider` triển khai sau.
2. **Quản lý binary `manga-downloader` (`AGPL-3.0`):** KHÔNG bundle/vendor trong repo, KHÔNG tự tải binary. Người dùng tự cài bên ngoài và cấu hình qua `KANNIMY_MANGA_DOWNLOADER_BIN` (ưu tiên đường dẫn tuyệt đối) hoặc `PATH`.
3. **Providers v2:**
   - `mangadex` — giữ nguyên official API v5 + MangaDex@Home (`priority=100`, `url_plan`).
   - `webtoons` (`webtoons.com`) — provider riêng dùng chung backend `manga-downloader` (`priority=80`, `staging_fetch`, `reading_direction="ttb"`).
   - `comix` (`comix.li`) — provider riêng dùng chung backend `manga-downloader` (`priority=80`, `staging_fetch`, `requires_browser=True`).
   - PoC URLs:
     - `https://comix.li/title/em2de-it-would-be-great-if-you-didnt-exist/5080490-chapter-58`
     - `https://www.webtoons.com/en/action/raising-hell-from-day-one/episode-1/viewer?title_no=11765&episode_no=1`
4. **Metadata/cover thiếu từ `manga-downloader`:** cho phép hoàn tất với `warnings` (không tự bịa tác giả, cover hay định danh).
5. **Không triển khai generic fallback provider trong v1.**

---

## 2. Kiến trúc tổng thể

```text
CrawlerProvider (1 base contract duy nhất — chưa tách UrlPlanProvider/StagingFetchProvider)
├── MangaDexProvider   (api_native, url_plan, priority=100)
├── WebtoonsProvider   (subprocess_cli, staging_fetch, priority=80, backend=manga-downloader, ttb)
└── ComixProvider      (subprocess_cli, staging_fetch, priority=80, backend=manga-downloader, requires_browser)
```

| Thành phần | Trách nhiệm |
|---|---|
| `contracts.py` | `CrawlerProvider`, `UrlMatch`, `ProviderCapabilities`, `ProviderAvailability`, `AcquisitionManifest`, `CrawlOptions`, `CrawlResult` |
| `errors.py` | Typed exceptions ánh xạ chuẩn exit code `0/1/2/3` (`UnsupportedCapabilityError`, `AmbiguousTargetError`, `ChallengeBlockedError`, `BinaryNotFoundError`, `StagingValidationError`, `ChapterCollisionError`, ...) |
| `registry.py` | URL validation nghiêm ngặt (exact hostname allowlist, HTTPS, cấm userinfo, cấm bắt đầu bằng `-`), `resolve_target()` sắp theo `(priority, confidence)`, `describe_providers()` |
| `download.py` | `ImageDownloader` cho nhóm `url_plan` + `inspect_and_verify_image()` kiểm giới hạn pixel/kích thước/dung lượng **trước** decode, kiểm định dạng thật qua Pillow, SHA-256 |
| `staging.py` | Post-Fetch Normalizer & Integrity Gate dùng chung cho `staging_fetch` (cách ly `raw/`, chặn symlink & Windows reparse point/junction, chặn archive, natural sort, kiểm page count, atomic copy `normalized/001.<ext>`, reuse manifest hoàn chỉnh) |
| `backends/manga_downloader.py` | Binary resolution, `create_subprocess_exec` (`shell=False`, `stdin=DEVNULL`, cwd cách ly, env sạch không chuyển `.env`, giới hạn stdout/stderr, timeout + kill process tree bằng Job Object / `taskkill /T /F`), parse & phân loại lỗi (khóa flags/parser theo M0!) |
| `importer.py` | `KannimyFolderImporter` (gỡ fallback cứng MangaDex, chống ghi đè khi collision giữa 2 `provider_chapter_id` khác nhau cùng map về 1 folder) |
| `cli.py` | CLI provider-agnostic (`providers`, `inspect`, `list-chapters`, `acquire`, `fetch-cover`, `auth`), exit codes `0/1/2/3` |

---

## 3. Quy tắc thiết kế đã chốt sau phản biện ChatGPT

1. **Contract chung & `acquire_chapter()`:**
   - Giữ 1 `CrawlerProvider` base duy nhất (không tạo `UrlPlanProvider`/`StagingFetchProvider` quá sớm).
   - `acquire_chapter()` là entry point thống nhất cho mọi provider.
   - `create_download_plan()` / `download()` chỉ phục vụ nhóm `url_plan`.
   - Tính năng không được hỗ trợ raise `UnsupportedCapabilityError` (không để `NotImplementedError` thoát ra CLI).
   - `match()` **thuần parse URL**, tuyệt đối không gọi mạng hay khởi chạy subprocess.
   - `availability()` kiểm tra khả năng chạy thực tế (ví dụ binary tồn tại), độc lập với `match()`.
2. **Exit codes & JSON status:**
   - `0` (`OK`): thành công, kể cả khi có `warnings`.
   - `1` (`ERROR`): lỗi thực thi, thiếu binary, timeout, dữ liệu hỏng/không hợp lệ.
   - `2` (`AMBIGUOUS` / `ERROR` invalid arg): target mơ hồ (nhiều chapter/group/provider hòa điểm), collision folder chapter, tham số CLI/URL không hợp lệ, capability không hỗ trợ.
   - `3` (`BLOCKED`): bị chặn bởi CAPTCHA, Cloudflare, login hoặc yêu cầu tương tác (`retryable: false`). Không tự retry challenge, không vượt CAPTCHA.
3. **Định danh chapter (`chapter_id != chapter_number`):**
   - `mangadex`: Chapter UUID.
   - `webtoons`: `title_no` + `episode_no` (KHÔNG giả định `episode_no=1` tương đương selector CLI `1` trước khi kiểm bằng M0!).
   - `comix`: Chapter ID + series ID (+ scanlation group nếu có). Nếu nhiều nhóm dịch cùng `chapter_number` mà backend không phân biệt được → bắt buộc raise `AmbiguousTargetError`, **không** tự chọn bản đầu tiên.
   - Collision guard tại `importer.py`: nếu 2 `provider_chapter_id` (hoặc 2 `provider`) khác nhau cùng ánh xạ tới `chapters/chapter_58/` → từ chối ghi đè (`ChapterCollisionError`).
4. **Ảnh Webtoon dài:**
   - **Không tắt toàn cục `PIL.Image.MAX_IMAGE_PIXELS`.**
   - Giới hạn pixel (`89_478_485`), kích thước cạnh (`65_535`) và dung lượng file (`50 MiB`) có thể cấu hình qua `CrawlOptions`.
   - Kiểm tra header kích thước trước khi `load()` toàn bộ ảnh; chạy `verify()` rồi mở lại để `load()`.
   - Kiểm định dạng thật của Pillow khớp extension; giữ nguyên bytes gốc và SHA-256 (không re-encode, không cắt dải). Vượt giới hạn → fail rõ ràng.
5. **Windows subprocess & resume `staging_fetch`:**
   - `asyncio.create_subprocess_exec`, `shell=False`, `stdin=DEVNULL`, cwd cách ly, env lọc sạch (không forward `.env`/credentials của engine dịch), giới hạn stdout/stderr, timeout + kill process tree (Job Object / fallback `taskkill /PID ... /T /F`).
   - Không làm per-image resume cho `staging_fetch` ở v1: fetch chưa xong → không import; fetch hoàn chỉnh có manifest hợp lệ → tái sử dụng nếu target identity & SHA-256 khớp; fetch lỗi → retry trong staging mới nếu `retryable`.
6. **Provenance & ranh giới bảo mật:**
   - Tách rõ `provider_api_version` (`"v5"` cho MangaDex, `"unknown"` nếu chưa xác định), `backend_name` (`"manga-downloader"`), `backend_version` (từ probe binary thật).
   - Reject symlink và Windows junction/reparse point trong staging (`FILE_ATTRIBUTE_REPARSE_POINT`).
   - Lưu ý rõ: thư mục staging **không phải security sandbox**; các SSRF guard của `ImageDownloader` không tự động bảo vệ HTTP request của binary Go bên ngoài.

---

## 4. Lộ trình Milestones

| Milestone | Phạm vi | Trạng thái phụ thuộc |
|---|---|---|
| **M0** | Preflight binary `manga-downloader` (`--version`, `--help`, `list --json`, syntax download, khả năng định danh chapter cho Webtoons & Comix) | Chờ người dùng cài binary ngoài & đặt `PATH` hoặc `KANNIMY_MANGA_DOWNLOADER_BIN` |
| **M1** | Refactor core (`errors.py`, `contracts.py`, `registry.py`, `download.py`, `staging.py`, `importer.py`, `cli.py`, `MangaDexProvider`) + regression tests | Độc lập — thực hiện ngay |
| **M2** | `backends/manga_downloader.py`, `providers/webtoons/`, `providers/comix/` + mocked unit tests | Khóa parser/flags bằng kết quả M0 |
| **M3** | Cập nhật `README.md` và `.agents/skills/kannimy-crawl-flow/` (router `SKILL.md` + `references/providers/*` + `references/backends/manga-downloader.md`) | Sau M2 |
| **M4** | Live PoC 2 URL (`webtoons.com`, `comix.li`), kiểm tra `kannimy validate`, báo cáo trung thực mọi giới hạn truy cập | Sau M2–M3 |

---

## 5. Acceptance Criteria (`C1`–`C7`)

| ID | Tiêu chí nghiệm thu |
|---|---|
| **C1** | Crawler độc lập, zero import `kannimy.*`/`kannan.*`, không bundle binary `AGPL-3.0`, không sửa engine dịch |
| **C2** | Provider contracts, URL routing, capabilities và MangaDex backward compatibility |
| **C3** | Shared backend an toàn, binary resolution, timeout, process cleanup và typed errors |
| **C4** | Chapter identity chính xác, không chọn nhầm nhóm dịch hoặc ghi đè chapter |
| **C5** | Staging integrity, image validation, natural sort, immutable source bytes và atomic import |
| **C6** | CLI, documentation, skill đa provider và toàn bộ regression tests PASS trên Windows Python 3.12 |
| **C7** | Live PoC Webtoons và Comix, output vượt qua `kannimy validate`; giới hạn truy cập được báo cáo trung thực |
