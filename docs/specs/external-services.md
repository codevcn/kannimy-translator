# Dịch vụ & Tích hợp Bên ngoài (`external-services`)

> **Áp dụng cho:** `kannimy-translator` (`src/kannimy/`, `workers/`, `tools/kannimy-crawler/`)
> **ADR liên quan:** [ADR-0001](../decisions/0001-upstream-flow-and-local-agent-handoff.md), [ADR-0002](../decisions/0002-gpu-providers-and-precision-policy.md), [ADR-0003](../decisions/0003-multi-provider-crawler-and-external-agpl-binary.md), [ADR-0006](../decisions/0006-user-fonts-and-rare-punctuation-borrowing.md), [ADR-0008](../decisions/0008-remove-generic-cmd-translate.md)

Tài liệu này là **SSOT** mô tả các dịch vụ, tài khoản, kho tải artifact và ranh giới dữ liệu/bảo mật bên ngoài mà `kannimy-translator` phụ thuộc. URL checkpoint, SHA-256, version pin và lý do kiến trúc **không** được chép lại tại đây mà dẫn link trực tiếp sang file nguồn tương ứng ở mục 4.

---

## 1. Danh mục dịch vụ (`Service Inventory`)

| Dịch vụ | Vai trò | Mức độ bắt buộc | Endpoint / Nguồn | Credential / Biến môi trường | Chi phí / Quota | Fallback / Hành vi khi lỗi |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Modal** *(NVIDIA L4)* | GPU chính cho bước `vision` (Detect + OCR + LaMa `bf16`); lưu cache checkpoint trên Volume `kannimy-models` (App `kannimy-vision`, `min_containers = 0`). | Tùy chọn *(mặc định khi chạy `vision` cloud)* | Modal CLI / Cloud API (`modal run workers/modal_worker.py`) | `MODAL_PROFILE`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` (khai báo tại [.env.example](../../.env.example); cấu hình app/volume tại [modal.toml](../../configs/modal.toml)) | Trả phí theo giây (cấu hình `[billing].gpu_rate_usd_per_s = 0.000206` trong [modal.toml](../../configs/modal.toml) để ước tính **riêng phần GPU**; CPU/Memory được Modal tính riêng) | Không auto-fallback (`allow_auto_fallback = false`). Từ chối ghi đè namespace đã hoàn tất; trạng thái `RUNNING`/`UNCERTAIN` bị chặn bởi `_jobs_ledger.json`. |
| **Kaggle** *(NVIDIA T4)* | GPU dự phòng chạy batch kernel private (`kannimy-gpu-worker`), gắn cache dataset `kannimy-vision-cache` và job dataset tạm (`kannimy-job-*`); pin `CUDA_VISIBLE_DEVICES=0`, bắt buộc LaMa `fp32`. | Dự phòng *(chỉ khi chọn `--provider kaggle`)* | Kaggle CLI / Cloud API (`enable_internet = true`) | `KAGGLE_USERNAME`, `KAGGLE_KEY` (khai báo tại [.env.example](../../.env.example); slug tại [kaggle.toml](../../configs/kaggle.toml)) | Theo quota GPU miễn phí/tài khoản Kaggle | Không auto-fallback. Chờ dataset đạt `ready` trước khi push kernel; chặn ghi đè kernel đang `QUEUED`/`RUNNING`; timeout tách 2 pha (`queue_timeout_s = 600`, `run_timeout_s = 1800`) chuyển sang `GpuUncertainStateError` (lưu `error`/`last_status` vào `_jobs_ledger.json`) để đối chiếu/thu hồi qua `kaggle-collect`, không tự retry. |
| **Hugging Face Hub** | Tải trọng số `lama_large_512px.ckpt` từ repo công khai `dreMaz/AnimeMangaInpainting` (xem chi tiết tại [models.lock.json](../../configs/models.lock.json)). | Tùy chọn *(token read-only giúp tránh rate-limit)* | `huggingface.co` | `HF_TOKEN` (hoặc alias `HUGGING_FACE_ACCESS_TOKEN`, `HUGGINGFACE_HUB_TOKEN`; conflict giá trị giữa các alias sẽ fail-fast với `CREDENTIAL_ERROR`) | Miễn phí cho repo public | Khi thiếu hoặc lỗi tải checkpoint, `bootstrap_checkpoints()` xóa file tạm, không thay thế checkpoint hiện có và dừng job trước khi nạp model. |
| **MangaDex API & CDN** | Crawler `mangadex` (`url_plan`, priority `100`): truy vấn metadata, danh sách chapter, ảnh bìa và tải trang qua node MangaDex@Home. | Tùy chọn *(chỉ khi cào `mangadex.org`)* | `https://api.mangadex.org`, `https://uploads.mangadex.org`, node MangaDex@Home (`https` only) | Không bắt buộc (hỗ trợ `--anonymous`). Rate limiter tách riêng API chung (`4 req/s`, burst `5`) và `/at-home/server/{id}` (`~38 req/min`, burst `2`). | Miễn phí | Tự tôn trọng `X-RateLimit-*` / `Retry-After` khi HTTP `429`. Từ chối chapter có `external_url != null` và dừng trên challenge/anti-bot. |
| **MangaDex Auth** *(OAuth 2.0 Personal API Client)* | Xác thực tùy chọn cho crawler `mangadex` khi không dùng `--anonymous`. | Tùy chọn | `https://auth.mangadex.org/realms/mangadex/protocol/openid-connect/token` | `MANGADEX_USERNAME`, `MANGADEX_PASSWORD`, `MANGADEX_CLIENT_ID`, `MANGADEX_CLIENT_SECRET`, `MANGADEX_TOKEN_FILE`, `MANGADEX_CLIENT_FILE` (đọc trong [auth.py](../../tools/kannimy-crawler/src/kannimy_crawler/providers/mangadex/auth.py); chưa khai báo trong `.env.example`). Token lưu ngoài repo tại `~/.kannimy/mangadex_tokens.json`; client tùy chọn (`--save-client`) tại `~/.kannimy/mangadex_client.json`. | Miễn phí | Tự refresh access token (`~15 phút`) và thử lại 1 lần khi HTTP `401`. Không có token/env thì về chế độ ẩn danh. Lưu ý sự cố JWT thiếu `sub` claim ở client mới — xem [TROUBLESHOOTING.md](../../.agents/skills/kannimy-crawl-flow/references/TROUBLESHOOTING.md). |
| **Webtoons** | Crawler `webtoons` (`staging_fetch`, `ttb`, priority `80`) qua binary ngoài `manga-downloader`. | Tùy chọn *(chỉ khi cào `webtoons.com`)* | `webtoons.com`, `www.webtoons.com`, `m.webtoons.com` (`https` only) | Không dùng tài khoản trong Kannimy; cần `KANNIMY_MANGA_DOWNLOADER_BIN` hoặc `PATH` | Miễn phí (theo điều khoản site) | Thiếu binary báo `BinaryNotFoundError` (exit `1`); CAPTCHA/challenge/login báo exit `3` (`BLOCKED`, `retryable: false`). |
| **Comix** | Crawler `comix` (`staging_fetch`, `ltr`, priority `80`, `requires_browser = true`) qua binary ngoài `manga-downloader`. | Tùy chọn *(chỉ khi cào `comix.li`)* | `comix.li`, `www.comix.li` (`https` only) | Không dùng tài khoản trong Kannimy; cần `KANNIMY_MANGA_DOWNLOADER_BIN` hoặc `PATH`; có thể bật Chrome/Chromium cục bộ | Miễn phí (theo điều khoản site) | Nhiều release trùng số chapter yêu cầu `--group` hoặc URL đích danh (exit `2` nếu mơ hồ); lỗi/timeout khi site check báo exit `3` (`BLOCKED`, `retryable: false`). |
| **Kho tải model & gói build** | Cung cấp checkpoint detection/OCR/alphabet (`beta-0.3`), gói Python/Rust wheel, và `pydensecrf` từ Git khi cài local hoặc build image GPU. | Bắt buộc khi cài đặt / bootstrap lần đầu | • GitHub Releases (`zyddnys/manga-image-translator` `beta-0.3`)<br>• GitHub Git (`zyddnys/pydensecrf`)<br>• Rust wheel index (`frederik-uni.github.io/manga-image-translator-rust/python/wheels/simple/`)<br>• PyPI | Không cần tài khoản | Miễn phí (repo public) | Checkpoint tải vào file tạm và kiểm SHA-256 theo [models.lock.json](../../configs/models.lock.json) trước khi `os.replace()`. Lỗi tải/sai hash làm fail job. |

> **Chế độ offline hoàn toàn:** các lệnh CPU-only (`validate`, `status`, `reuse-vision`, `prepare`, `submit`, `resume`, `continuity-export`, `fonts`) và `vision --provider mock` không kết nối tới bất kỳ dịch vụ ngoài nào.

---

## 2. Ranh giới credential & dữ liệu gửi ra ngoài

- **Cô lập biến môi trường (allowlist chặt):**
  - Trong engine dịch ([config.py](../../src/kannimy/config.py)), `build_provider_env()` chỉ chuyển tiếp nhóm biến tối thiểu của đúng provider được gọi (`modal`: `MODAL_PROFILE`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`; `kaggle`: `KAGGLE_USERNAME`, `KAGGLE_KEY`; `huggingface`: `HF_TOKEN`) cùng các biến OS/runtime an toàn (cố ý loại `PYTHONPATH`), tuyệt đối không forward chéo token giữa các dịch vụ.
  - `modal_provider.py` chặn cứng `app_name` trùng `jizura-forced-alignment`.
  - Crawler backend ([manga_downloader.py](../../tools/kannimy-crawler/src/kannimy_crawler/backends/manga_downloader.py)) chạy với `shell=False`, `stdin=DEVNULL`, `cwd` cách ly và env lọc sạch (không truyền `.env` hay token dịch thuật vào binary Go).
  - Trong crawler `mangadex` ([client.py](../../tools/kannimy-crawler/src/kannimy_crawler/providers/mangadex/client.py)), `follow_redirects=False` và header `Authorization: Bearer ...` chỉ gắn khi scheme/host khớp `api.mangadex.org`, không bao giờ rò sang CDN/redirect. `ImageDownloader` kiểm SSRF trên từng hop redirect.
- **Dữ liệu rời máy local:**
  - **Modal / Kaggle (`vision`):** chỉ gửi ảnh trang được chọn, metadata job/manifest (`series_slug`, `chapter_id`, `source_language`, `reading_direction`, hash, cấu hình vision), và bundle mã nguồn allowlisted (`src/kannimy`, `configs/`, `LICENSE`, `THIRD_PARTY_NOTICES.md`; riêng Modal kèm `upstream/manga-image-translator/manga_translator`). Không gửi `.env`, không gửi `lore.txt` hay bản dịch tiếng Việt. *(Lưu ý: `kaggle_provider.py` tạo dataset và kernel ở chế độ **private**.)*
  - **MangaDex / Webtoons / Comix:** chỉ gửi HTTP request tải metadata/ảnh (và thông tin OAuth nếu người dùng chủ động cấu hình cho MangaDex). **Lưu ý:** request HTTP bên trong binary Go `manga-downloader` nằm ngoài bộ lọc SSRF của `ImageDownloader`.
  - **Bước dịch văn bản:** chạy qua **Local AI Agent handoff** (`antigravity_handoff`, file JSON/Markdown cục bộ). Bản thân Kannimy không tự gọi bất kỳ REST API LLM nào và không kèm runner AI CLI ngoài (`TR-06` đã gỡ theo [ADR-0008](../decisions/0008-remove-generic-cmd-translate.md)).
  - **Quản lý font cá nhân (`kannimy fonts`):** chạy hoàn toàn offline, không đọc `.env`, lưu tách biệt tại thư mục dữ liệu người dùng của HĐH (override qua `KANNIMY_USER_FONTS_DIR`).
- **Lưu trữ & bảo mật credential:**
  - Không ghi token, mật khẩu, client secret hay username/profile cá nhân vào Git hoặc tài liệu. Xem mẫu tên biến tại [.env.example](../../.env.example); token MangaDex lưu ngoài repo tại `~/.kannimy/` (không lưu mật khẩu tài khoản).
  - `redact_secrets()` / `redact_mapping()` trong [config.py](../../src/kannimy/config.py) tự che các token/secret trước khi in lỗi CLI.

---

## 3. Phụ thuộc không dùng trực tiếp & công cụ không bundle

- **SDK LLM chỉ có mặt do transitive/upstream import:** Các gói `openai`, `google-genai`, `groq`, `deepl`, `tiktoken` xuất hiện trong [modal.lock.txt](../../requirements/modal.lock.txt), [kaggle.lock.txt](../../requirements/kaggle.lock.txt) và [kaggle_worker.py](../../workers/kaggle_worker.py) vì `upstream/manga-image-translator` import chúng khi khởi tạo. Kannimy luôn đặt `translator = Translator.none` trong [upstream_bridge.py](../../src/kannimy/vision/upstream_bridge.py) và **không** cấu hình hay gọi API của các dịch vụ này.
- **Binary ngoài không bundle (`AGPL-3.0`):** `elboletaire/manga-downloader` không nằm trong repo Git (`upstream/` đã gitignore). Người dùng tự cài bên ngoài và trỏ qua `KANNIMY_MANGA_DOWNLOADER_BIN` (khi biến này đặt sai đường dẫn, crawler báo lỗi rõ và không tự fallback sang `PATH`) hoặc thêm vào `PATH`. Khi cào `comix.li`, binary này có thể mở Chrome/Chromium cục bộ để qua bước kiểm tra của site.
- **Lịch sử adapter AI CLI ngoài (`TR-06`):** `kannimy translate`, `generic_cmd` và preset `codex_cli` đã được gỡ hoàn toàn khỏi mã nguồn theo [ADR-0008](../decisions/0008-remove-generic-cmd-translate.md) (trước đó gỡ `codex_cli` theo [ADR-0007](../decisions/0007-remove-codex-cli-preset.md)). Nếu mở rộng dịch tự động sau này, dự án sẽ ưu tiên viết adapter REST API LLM triển khai `LocalAgentAdapter`.

---

## 4. Liên kết nguồn sự thật (SSOT)

- **Quyết định chọn GPU provider, precision & cấm auto-fallback:** [ADR-0002](../decisions/0002-gpu-providers-and-precision-policy.md)
- **Kiến trúc crawler đa nguồn & ranh giới `AGPL-3.0`:** [ADR-0003](../decisions/0003-multi-provider-crawler-and-external-agpl-binary.md), [crawler.md](../features/crawler.md)
- **Pipeline dịch, cấu hình Modal/Kaggle & CLI:** [translation-pipeline.md](../features/translation-pipeline.md), [modal.toml](../../configs/modal.toml), [kaggle.toml](../../configs/kaggle.toml)
- **Danh sách checkpoint, URL nguồn & SHA-256:** [models.lock.json](../../configs/models.lock.json), [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)
- **Danh sách gói build, Rust wheel index & git pin `pydensecrf`:** [local.lock.txt](../../requirements/local.lock.txt), [modal.lock.txt](../../requirements/modal.lock.txt), [kaggle.lock.txt](../../requirements/kaggle.lock.txt), [kaggle_worker.py](../../workers/kaggle_worker.py)
- **Mẫu tên biến môi trường local/cloud:** [.env.example](../../.env.example)
- **Xử lý sự cố OAuth MangaDex & `manga-downloader`:** [TROUBLESHOOTING.md](../../.agents/skills/kannimy-crawl-flow/references/TROUBLESHOOTING.md), [manga-downloader.md](../../.agents/skills/kannimy-crawl-flow/references/backends/manga-downloader.md)
- **Backlog liên quan:** [roadmap.md](../roadmap.md)
