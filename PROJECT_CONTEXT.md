# PROJECT_CONTEXT.md — Bản đồ ngữ cảnh cho AI Agent

> **Dành cho AI Agent:** Đọc file này + [AGENTS.md](./AGENTS.md) để nắm bối cảnh cốt lõi của **`kannimy-translator`** (kiến trúc, module, hợp đồng dữ liệu, runtime, quy ước, ADR và ranh giới bảo mật) **mà không cần scan toàn bộ codebase**. Chỉ mở file nguồn/tài liệu SSOT được dẫn link khi tác vụ hiện tại thực sự chạm tới vùng đó.
>
> **Phiên bản tham chiếu:** `kannimy v0.4.0` (`pyproject.toml`) · `kannimy-crawler v0.1.0` (`tools/kannimy-crawler/pyproject.toml`) · `kannimy-uploader v0.1.0` (`tools/kannimy-uploader/pyproject.toml`) · Upstream pin `35bb0de1effe55e795188c072655808dad1b14c7` (`zyddnys/manga-image-translator`) · Giấy phép `GPL-3.0-only` ([LICENSE](./LICENSE)).

---

## 1. Tổng quan & Định hướng sản phẩm

- **Mục tiêu:** Cào và dịch truyện tranh sang **tiếng Việt (`VIN`)** theo kiến trúc **Local CLI / Open-source** (bản Backend/Web/App chưa triển khai).
- **Nguyên tắc vận hành:** Máy local chạy **thuần CPU trên Windows** (validate, handoff/dịch qua file-handoff không khóa vào IDE/agent riêng nào — Antigravity, Codex, Claude Code, Cursor đều dùng được — layout & render Pillow, quản lý font, crawler). Chỉ bước **Vision** (Detection + OCR + LaMa inpainting) chạy trên **GPU cloud tùy chọn** (Modal L4 mặc định hoặc Kaggle T4 dự phòng; `mock` cho test offline).
- **Ngôn ngữ nguồn v1:** `JPN`, `CHS`, `CHT`, `ENG`, `KOR` → `VIN`.
- **Cấu trúc 3 gói tách biệt hoàn toàn:**
  1. **Engine dịch (`kannimy`):** `src/kannimy/` + `workers/` + `configs/` + `assets/`.
  2. **Crawler độc lập (`kannimy-crawler`):** `tools/kannimy-crawler/` — **zero import `kannimy.*`**, giao tiếp duy nhất qua định dạng thư mục `kannimy-series/1.0` & `kannimy-chapter/1.0`.
  3. **Uploader độc lập (`kannimy-uploader`):** `tools/kannimy-uploader/` — **zero import `kannimy.*`/`kannan.*`/`kannimy_crawler.*`**, kiểm tra toàn vẹn fail-closed và upload tùy chọn theo kiến trúc plugin (`comi_read` qua external `comiread-cli >= 0.4.2`).

---

## 2. Kiến trúc tổng thể (End-to-End Flow)

```mermaid
flowchart LR
  U["URL truyện/chapter"] --> CR["kannimy-crawler<br/>(mangadex | webtoons | comix)"]
  CR --> D["Dữ liệu truyện<br/>series.json, lore.txt,<br/>chapters/ (BẤT BIẾN)"]
  D --> V["kannimy vision<br/>(modal L4 | kaggle T4 | mock)<br/>Detect + OCR + OpenCV/LaMa"]
  V --> O["output/&lt;chapter&gt;/[ns/]<br/>regions.json, clean/"]
  O --> RV["kannimy reuse-vision<br/>($0 GPU copy sang ns mới)"]
  O --> P["kannimy prepare<br/>(+ --continuity / --glossary)"]
  P --> A["Dịch 1-to-1:<br/>submit (antigravity_handoff)"]
  A --> H["handoff/state.json<br/>(strict_validator + xưng hô)"]
  H --> R["kannimy resume (CPU-only)<br/>Pillow + fonts + overrides"]
  R --> OUT["translated/, compare/,<br/>test_report.json"]
  OUT --> CE["kannimy continuity-export<br/>(snapshot cho chapter kế)"]
  CE -.-> P
```

- **Bất biến dữ liệu:** `chapters/` **không bao giờ bị sửa**. Mọi artifact sinh ra đều ghi cô lập dưới `output/<chapter>/[output-ns/]`.
- **Tái sử dụng miễn phí GPU:** `resume` và `reuse-vision` là CPU-only; đổi font, sửa lời văn (`submit --replace`), hoặc thêm `--render-overrides` đều không gọi lại GPU.

---

## 3. Bản đồ module cốt lõi (`Component Registry`)

Chỉ mở đúng thư mục/module tương ứng với tác vụ của bạn:

### 3.1. Engine dịch (`src/kannimy/`)

| Vùng / File | Trách nhiệm cốt lõi |
| :--- | :--- |
| `cli.py`, `pipeline.py`, `config.py`, `resources.py`, `workspace.py` | Điểm vào `10` lệnh CLI (`_ensure_utf8_stdio()` tránh lỗi `cp1252` trên Windows); điều phối từng stage; đọc TOML/`.env` (`load_kannimy_env()` bỏ qua `KANNIMY_DEFAULT_FONT` từ `.env`, allowlist `build_provider_env()`, `redact_secrets()`); load static resource qua `importlib.resources` (fallback repo root); guard đường dẫn/reparse/ghi nguyên tử. |
| `contracts.py` *(protected)* | Schema Pydantic v2 cốt lõi (`SeriesMeta`, `ChapterMeta`, `RegionRecord`, `RegionsArtifact`, `TranslationRequest/Response`, `TestReport`). |
| `vision/` (`detection`, `ocr`, `flat_background`, `inpainting`, `precision`, `reading_layout`, `regions` *(protected)*, `pipeline_worker`, `upstream_bridge`) | Cầu nối tới `upstream/manga-image-translator`; gộp Detect + OCR + OpenCV flat bg (có xác nhận nền trắng quanh mask) / `lama_large_512px` trong 1 lượt (`one_pass` mặc định, có `two_pass`); kẹp biên `bbox_xyxy`/`polygons` về `[0, W]×[0, H]`; `translator = Translator.none` (không gọi LLM trong worker). |
| `providers/gpu/` (`base`, `registry` *(cả 2 protected)*, `modal_provider`, `kaggle_provider`, `mock_provider`) | Quản lý job GPU, ledger `_jobs_ledger.json`, chặn ghi đè namespace đã hoàn tất/đang chạy, không auto-fallback; Kaggle parse chặt `KernelWorkerStatus.*` + timeout 2 pha + `kaggle-collect`. |
| `local_agent/` (`base`, `registry`, `chunking`, `characters`, `glossary`, `vi_pack`, `knowledge/`, `strict_validator` *(protected)*, `continuity`, `contract`) | Chia chunk theo ranh giới hội thoại, khóa xưng hô xuyên chunk, truy xuất tri thức `VI-*`, kiểm tra 1-to-1 nghiêm ngặt theo `region_id`, xuất/đọc continuity nhiều chapter (`kannimy-series-continuity/1.0`). |
| `local_agent/adapters/` (`antigravity_handoff`) | Adapter dịch file-handoff thủ công/agent (`prepare` → dịch JSON → `submit` → `resume`). |
| `rendering/` (`font_registry`, `user_fonts`, `layout`, `overrides`, `renderer`) | Registry font (`be_vietnam_pro` được bảo vệ + kho user ngoài repo), kiểm định tĩnh `.ttf`/`.otf` & SHA-256 bắt buộc, mượn 7 dấu câu hiếm (`… — – “ ” ‘ ’`) cùng `font_size` căn baseline + vẽ 2 pass stroke→fill, layout NFC không gạch nối, `OBB`/dọc `90°`/`safe_rect`/`compact`/mở rộng trắng bảo thủ & khôi phục cỡ chữ thoại 1 dòng, opt-in `preserve_source`. |
| `reporting/compare.py` | Ghép ảnh đối chiếu 3 cột (`Original | Clean | Translated`). |

### 3.2. Crawler độc lập (`tools/kannimy-crawler/src/kannimy_crawler/`)

| Vùng / File | Trách nhiệm cốt lõi |
| :--- | :--- |
| `cli.py`, `registry.py`, `contracts.py`, `errors.py`, `paths.py` | `6` lệnh CLI (`--json`), exit codes `0/1/2/3`, đăng ký provider, kiểm URL SSRF/dot-segments, chặn symlink/junction chưa normalize (`os.path.expanduser` trước). |
| `download.py`, `staging.py`, `importer.py` | Tải ảnh kiểm tra Pillow/SHA-256/pixel-limit, staging xác minh, publish chapter nguyên tử kèm backup/rollback khi `--overwrite`. |
| `backends/manga_downloader.py` | Chạy binary ngoài `manga-downloader` (`AGPL-3.0`, không bundle) bằng `shell=False`, env sạch, deadline gồm EOF draining, dọn cây tiến trình. |
| `providers/` (`mangadex/`, `webtoons/`, `comix/`) | `mangadex` (`url_plan`, priority `100`, API v5 + OAuth 2.0 tùy chọn, resume `.url_plan_cache.json`); `webtoons` (`ttb`, priority `80`) & `comix` (`ltr`, priority `80`, có thể bật Chrome check) qua `staging_fetch`. |

### 3.3. Uploader độc lập (`tools/kannimy-uploader/src/kannimy_uploader/`)

| Vùng / File | Trách nhiệm cốt lõi |
| :--- | :--- |
| `cli.py`, `contracts.py`, `registry.py`, `errors.py`, `paths.py` | `6` lệnh CLI (`7` tên gồm alias `libraries`: `providers`, `auth-status`, `targets`/`libraries`, `status`, `upload`, `resume`), exit codes `0/1/2/3/4/6/10` (ưu tiên `6 > 3 > 10 > 4 > 2 > 1`), plugin interface provider-agnostic, chặn traversal/symlink/reparse/reserved names. |
| `integrity.py`, `preflight.py`, `ledger.py`, `runner.py` | Port nguyên bản canonical digests (`artifact_sha256`, `handoff_revision_sha256`, mask `TR-07`), fail-closed Pre-Upload Gate toàn batch, `NEEDS_REVIEW` opt-in, lock độc quyền `upload.lock`, ledger nguyên tử (`kannimy-upload-state/1.0`), Unified Upload Flow cho `1..N` chapter, kiểm sớm `is_session_id_unsafe` / `redact_for_display`. |
| `backends/subprocess_runner.py`, `providers/comi_read/` | Subprocess `shell=False`, env allowlist sạch (`COMI_INGEST_KEY` chỉ riêng `comi_read` trên lệnh gọi server, không đọc `.env`), dọn cây tiến trình, strict JSON, CBZ verifier và luồng 2 pha `comiread-cli >= 0.4.2` (chỉ `exit 1` hợp lệ tạo `SESSION_OPEN`). |

### 3.4. Workers, Configs, Assets & Packaging

| Đường dẫn | Vai trò |
| :--- | :--- |
| `workers/modal_worker.py`, `workers/kaggle_worker.py` | Entrypoint chạy trên GPU cloud (`Modal L4 bf16`, `Kaggle T4 fp32`, pin `CUDA_VISIBLE_DEVICES=0`, hỗ trợ `wheels/*.whl` cache). |
| `configs/default.toml` *(protected)*, `modal.toml`, `kaggle.toml`, `models.lock.json` | SSOT cấu hình vision/render/agent mặc định, app/slug GPU, URL & SHA-256 checkpoint. |
| `requirements/{local,modal,kaggle}.lock.txt` | Pin phụ thuộc cho từng môi trường (local không cần `torch`). |
| `assets/fonts/` (`be-vietnam-pro/`, `registry.json`), `assets/vi_pack/`, `assets/branding/` | Font mặc định an toàn `SIL OFL 1.1`, bộ quy tắc dịch `master_vi_rules.md` + `native_vi_phrasing.md` + `lore_template.txt`, tài sản nhận diện thương hiệu. |
| `setup.py`, `MANIFEST.in`, `LICENSE`, `THIRD_PARTY_NOTICES.md` | Hook `build_py` đóng gói static resource (`configs/`, `assets/fonts/`, `assets/vi_pack/`, `workers/`); `LICENSE` (toàn văn `GPL-3.0`) & `THIRD_PARTY_NOTICES.md` bắt buộc giữ ở root (được worker và test tham chiếu trực tiếp). |
| `tests/`, `tools/kannimy-crawler/tests/` & `tools/kannimy-uploader/tests/` | Suite tách biệt đặt tên theo tính năng (`pythonpath = ["src", "tests"]`, `pytest-cov`): `conftest.py` (cô lập `KANNIMY_USER_FONTS_DIR`), `factories.py` (SSOT dựng `series.json`/`chapter.json`), helper `*_helpers.py`, phân tầng marker `slow`, `live_local_data`, `live_cloud_readonly`, `gpu`, và `integration` (offline real-pack uploader) — xem [docs/testing.md](./docs/testing.md). |

---

## 4. Hợp đồng dữ liệu (`Schema Contracts`)

| Schema `schema_version` | Nơi sinh / lưu | Định nghĩa nguồn |
| :--- | :--- | :--- |
| `kannimy-series/1.0` | `<series_dir>/series.json` | `src/kannimy/contracts.py` (+ `tools/kannimy-crawler/.../contracts.py`) |
| `kannimy-chapter/1.0` | `chapters/<chapter_id>/chapter.json` | `src/kannimy/contracts.py` |
| `kannimy-input-snapshot/1.0` | `output/<ch>/[ns/]input_snapshot.json` | `src/kannimy/pipeline.py` |
| `kannimy-regions/1.0` | `output/<ch>/[ns/]regions.json` | `src/kannimy/contracts.py` |
| `kannimy-vision-meta/1.0` | `output/<ch>/[ns/]vision_meta.json` | `src/kannimy/pipeline.py` |
| `kannimy-vision-reuse/1.0` | `output/<ch>/[ns/]vision_reuse.json` | `src/kannimy/pipeline.py` |
| `kannimy-translation-request/1.0` | `output/<ch>/[ns/]handoff/*.json` | `src/kannimy/contracts.py` |
| `kannimy-translation-response/1.0` | JSON nộp vào `submit` | `src/kannimy/contracts.py`, `strict_validator.py` |
| `kannimy-series-continuity/1.0` | Snapshot xuất bởi `continuity-export` | `src/kannimy/local_agent/continuity.py` |
| `kannimy-render-overrides/1.0` | File opt-in truyền qua `--render-overrides` | `src/kannimy/rendering/overrides.py` |
| `kannimy-test-report/1.0` | `output/<ch>/[ns/]test_report.json` | `src/kannimy/contracts.py` |
| `kannimy-user-font-registry/1.0` | `<user_fonts_dir>/registry.json` (ngoài repo) | `src/kannimy/rendering/user_fonts.py` |
| `kannimy-upload-state/1.0` | `output/<ch>/<ns>/uploads/<service>_state.json` | `tools/kannimy-uploader/src/kannimy_uploader/contracts.py` |

*(Chi tiết field, ràng buộc và exit codes: xem [docs/features/translation-pipeline.md](./docs/features/translation-pipeline.md) và [docs/features/crawler.md](./docs/features/crawler.md).)*

---

## 5. Điểm vào CLI & Project Skills

### 5.1. Lệnh CLI

- **Engine (`kannimy` hoặc `python -m kannimy.cli`):** `validate`, `status`, `vision`, `reuse-vision`, `prepare`, `submit`, `resume` *(hỗ trợ `--compare`, `--render-overrides`)*, `kaggle-collect`, `continuity-export`, `fonts` *(`list`, `verify`, `add`, `use`, `reset`, `remove`)*.
- **Crawler (`kannimy-crawler` hoặc `python -m kannimy_crawler`):** `providers`, `inspect`, `list-chapters`, `acquire`, `fetch-cover`, `auth` *(`[provider] login|status|refresh|logout`)*.
- **Uploader (`kannimy-uploader` hoặc `python -m kannimy_uploader.cli`):** `6` lệnh (`providers`, `auth-status`, `targets` *(alias `libraries`)*, `status`, `upload`, `resume`).

### 5.2. Project Skills (`.agents/skills/`)

| Skill | Kích hoạt khi | Ghi chú |
| :--- | :--- | :--- |
| `kannimy-crawl-flow` | Cào / kiểm tra / liệt kê chapter từ URL | Độc lập, không gọi GPU |
| `kannimy-series-check` | Đánh giá độ đầy đủ kỹ thuật, bìa, metadata & lore trước khi dịch | Read-only (`check_series_completeness.py`) |
| `kannimy-translate-flow` | Dịch & render trên folder truyện đã có | 8 bước (`v1.3.1`); bắt buộc chạy `kannimy-series-check`, mặc định font active + detector `0.50/0.70`, chỉ dừng hỏi khi chọn GPU hoặc `INCOMPLETE`/hard blocker |
| `kannimy-upload-flow` | Upload tùy chọn bản dịch hoàn chỉnh lên dịch vụ ngoài (mặc định Comi Read) | Luôn opt-in, dry-run trước, không tự thêm `--allow-needs-review`/`--overwrite` |
| `kannimy-add-text-font` | Thêm/kiểm tra/đổi/đặt lại/gỡ font `.ttf`/`.otf` cá nhân | **Giao tiếp non-tech tiếng Việt ấm áp, không dùng thuật ngữ kỹ thuật** |
| `kannimy-use` | Đầu cuối URL → ảnh tiếng Việt (đơn hoặc lô 5–10 chapter) | Điều phối các skill trên |
| `kannimy-user-guide` | Chỉ khi user gõ `/kannimy-user-guide` | Hướng dẫn người dùng cuối (non-tech) |

---

## 6. Quy ước Runtime, Môi trường & Cài đặt

- **Shell:** Windows PowerShell 5.1 — **không dùng `&&`/`||`** (dùng `;` và kiểm tra `$LASTEXITCODE`).
- **Cô lập `PYTHONPATH`:** luôn lưu/khôi phục trong `try/finally` khi chuyển giữa engine (`.\src`), crawler (`.\tools\kannimy-crawler\src`) và uploader (`.\tools\kannimy-uploader\src`).
- **Cài đặt `uv tool` editable (rất quan trọng):**
  - Đầy đủ kèm GPU cloud: `uv tool install --editable ".[cloud]" --python 3.12 -c requirements\local.lock.txt`
  - CPU-only: `uv tool install --editable . --python 3.12 -c requirements\local.lock.txt`
  - Crawler: `uv tool install --editable .\tools\kannimy-crawler --python 3.12`
  - Uploader: `uv tool install --editable .\tools\kannimy-uploader --python 3.12`
  - **Cảnh báo `--reinstall`:** luôn truyền lại `".[cloud]"` và `-c requirements\local.lock.txt`, nếu không `uv` sẽ gỡ nhóm gói cloud và tự nâng version vượt bản lock.
- **Kho font cá nhân:** tách biệt ngoài repo/wheel tại `%LOCALAPPDATA%\kannimy\fonts` (Windows), `~/Library/Application Support/kannimy/fonts` (macOS), `$XDG_DATA_HOME/kannimy/fonts` (Linux); override bằng `KANNIMY_USER_FONTS_DIR`.
- **Biến môi trường:** chỉ xem tên biến tại [.env.example](./.env.example) và [docs/specs/external-services.md](./docs/specs/external-services.md); **không bao giờ đọc/in/upload `.env`**. `load_kannimy_env()` cố ý bỏ qua `KANNIMY_DEFAULT_FONT` từ `.env` (chỉ `--font` hoặc biến môi trường shell trực tiếp mới ghi đè font đang active trong `kannimy fonts`).
- **Kiểm thử & coverage:** phân tầng marker (`slow`, `live_local_data`, `live_cloud_readonly`, `gpu`) và biến opt-in (`KANNIMY_REAL_TEST_SERIES_ROOT`, `KANNIMY_ALLOW_LIVE_*`) cùng lệnh chuẩn xem tại [docs/testing.md](./docs/testing.md) (`.coverage*` đã gitignore).
- **Lockfile crash:** nếu hard crash để lại `<user_fonts_dir>/registry.lock`, kiểm tra PID bên trong đã kết thúc rồi mới xóa thủ công.

---

## 7. Ranh giới bất biến & Lưu ý quan trọng (Must-Read)

> Danh sách quy tắc vận hành đầy đủ nằm tại [AGENTS.md](./AGENTS.md). Các điểm sống còn cần nhớ ngay:

1. **Không tự ý sửa:** `upstream/manga-image-translator/`, `chapters/`, namespace output đã chốt, và các file protected (`strict_validator.py`, `contracts.py`, `configs/default.toml`, `vision/regions.py`, `providers/gpu/registry.py`, `providers/gpu/base.py`). Giữ `LICENSE` và `THIRD_PARTY_NOTICES.md` ở root.
2. **Cô lập crawler, uploader & external binaries:** `tools/kannimy-crawler/` tuyệt đối không import `kannimy.*`; `tools/kannimy-uploader/` tuyệt đối không import `kannimy.*`, `kannan.*`, `kannimy_crawler.*`; không bundle binary `manga-downloader` (`AGPL-3.0`) hay `comiread-cli` vào repo.
3. **Bảo mật, chống bot & quyền upload:** không đọc/in/upload `.env`/secrets (không nạp `COMI_INGEST_KEY` từ `.env`; chỉ allowlist từ môi trường shell riêng cho `comi_read`); không bao giờ vượt CAPTCHA/Cloudflare/challenge gate; không bao giờ tự upload ngầm hoặc tự bật `--allow-needs-review`/`--overwrite` khi chưa có xác nhận user.
4. **GPU cloud & chi phí:** phải xin xác nhận user trước khi chạy `vision --provider modal` (trả phí) hoặc `--provider kaggle` (quota GPU, bắt buộc `fp32`, không auto-fallback).
5. **Dịch văn bản qua file-handoff:** toàn bộ `TR-06` (`kannimy translate`, `generic_cmd`, `codex_cli`) đã gỡ theo `ADR-0008`; dự án chỉ giữ `antigravity_handoff` và plugin interface `LocalAgentAdapter` (không tự gọi REST API LLM).
6. **Bảo toàn `be_vietnam_pro` & integrity font:** không xóa/ghi đè được qua CLI; **bắt buộc SHA-256 64-hex** (không thể tắt bằng `verify_sha256=False`) cho cả `user` font lẫn `be_vietnam_pro`; `REQUIRED_VIETNAMESE_CHARSET` (`211` ký tự) luôn bắt buộc 100%, chỉ mượn nhóm `7` dấu câu hiếm (`… — – “ ” ‘ ’`) cùng `font_size` căn baseline + 2 pass stroke→fill.
7. **Mặc định render/detection ổn định:** giữ `min_font_size = 10`, `overflow_policy = "error"`, `text_threshold = 0.50`, `box_threshold = 0.70`, `modal run` (không tự đổi sang `modal deploy`). Ngưỡng `0.35 / 0.50` cho `ENG` vẽ tay chỉ dùng opt-in qua cờ CLI.
8. **Không trộn tài liệu/lịch sử:** không hồi sinh dấu vết dự án cũ đã hủy hoặc sửa trực tiếp ADR `Accepted`; dùng ADR mới khi đổi kiến trúc.

---

## 8. Quyết định kiến trúc (ADRs) & Tài liệu SSOT

| Chủ đề | Tài liệu nguồn sự thật (SSOT) |
| :--- | :--- |
| Quy tắc Agent & lệnh test chuẩn | [AGENTS.md](./AGENTS.md) |
| Hướng dẫn kiểm thử, marker & factory | [docs/testing.md](./docs/testing.md) |
| Tổng quan người dùng & cài đặt | [README.md](./README.md) |
| Mục lục tài liệu sống vs lưu trữ | [docs/README.md](./docs/README.md) |
| Bản đồ định tuyến bảo trì & chống phình tài liệu | [docs/guides/documentation-map.md](./docs/guides/documentation-map.md) |
| Chi tiết pipeline dịch, GPU, CLI, font & test gần nhất | [docs/features/translation-pipeline.md](./docs/features/translation-pipeline.md) |
| Chi tiết crawler đa nguồn, SSRF, exit codes | [docs/features/crawler.md](./docs/features/crawler.md) |
| Chi tiết uploader độc lập, Pre-Upload Gate & `comiread-cli` | [docs/features/upload-flow.md](./docs/features/upload-flow.md) |
| Dịch vụ ngoài, env, quota & ranh giới dữ liệu | [docs/specs/external-services.md](./docs/specs/external-services.md) |
| Cấu trúc `lore.txt` tối ưu cho AI Agent | [docs/specs/lore-txt-format.md](./docs/specs/lore-txt-format.md) |
| Backlog & câu hỏi thiết kế đang mở | [docs/roadmap.md](./docs/roadmap.md) |
| **ADR-0001:** Luồng upstream + local agent file-handoff | [0001-upstream-flow-and-local-agent-handoff.md](./docs/decisions/0001-upstream-flow-and-local-agent-handoff.md) |
| **ADR-0002:** Modal L4 (`bf16`) chính, Kaggle T4 (`fp32`) dự phòng | [0002-gpu-providers-and-precision-policy.md](./docs/decisions/0002-gpu-providers-and-precision-policy.md) |
| **ADR-0003:** Crawler plugin + tách rời `manga-downloader` (`AGPL-3.0`) | [0003-multi-provider-crawler-and-external-agpl-binary.md](./docs/decisions/0003-multi-provider-crawler-and-external-agpl-binary.md) |
| **ADR-0004:** Continuity nhiều chapter, `preserve_source` & giữ mặc định ổn định | [0004-multichapter-continuity-and-render-overrides.md](./docs/decisions/0004-multichapter-continuity-and-render-overrides.md) |
| **ADR-0005:** *(Superseded by ADR-0008)* Cô lập AI CLI ngoài (`TR-06`, đã gỡ toàn bộ) | [0005-isolated-external-cli-translation-adapters.md](./docs/decisions/0005-isolated-external-cli-translation-adapters.md) |
| **ADR-0006:** Font cá nhân cô lập, bảo toàn `be_vietnam_pro` & mượn 7 dấu hiếm | [0006-user-fonts-and-rare-punctuation-borrowing.md](./docs/decisions/0006-user-fonts-and-rare-punctuation-borrowing.md) |
| **ADR-0007:** *(Superseded by ADR-0008)* Gỡ preset `codex_cli` | [0007-remove-codex-cli-preset.md](./docs/decisions/0007-remove-codex-cli-preset.md) |
| **ADR-0008:** Gỡ hoàn toàn `kannimy translate` và `generic_cmd`, giữ `antigravity_handoff` | [0008-remove-generic-cmd-translate.md](./docs/decisions/0008-remove-generic-cmd-translate.md) |
| **ADR-0009:** Uploader độc lập dạng plugin, external `comiread-cli >= 0.4.2` & ranh giới bảo mật | [0009-standalone-uploader-and-comi-read-cli.md](./docs/decisions/0009-standalone-uploader-and-comi-read-cli.md) |
| **ADR-0010:** Hợp đồng fail-closed, đối soát `UNCERTAIN`, kiểm định receipt & vệ sinh bí mật cho Uploader | [0010-uploader-fail-closed-recovery-and-secret-hygiene.md](./docs/decisions/0010-uploader-fail-closed-recovery-and-secret-hygiene.md) |

*(Tài liệu lịch sử trong `docs/archive/` chỉ dùng để tham khảo, không phản ánh trạng thái sống hiện hành.)*

---

## 9. Giới hạn kiểm chứng đã biết (Current Reality)

- **Ngôn ngữ nguồn:** mới live-test GPU trên `ENG` và `KOR`; `JPN`/`CHS`/`CHT` mới có unit test (`TR-04`).
- **Crawler `manga-downloader`:** chưa trả `cover_url`/`authors` trong `list --json` (hoàn tất kèm `warnings`); `comix.li` có thể bật cửa sổ Chrome.
- **Uploader `comi_read` (`UP-01`):** đã kiểm chứng offline và real-pack `comiread-cli 0.4.2`, nhưng chưa live-test upload/resume trên server Comi Read thật; `comiread-cli` hiện chỉ chạy Windows (`Qt 6` + Credential Manager) và nhánh POSIX `killpg` chưa kiểm chứng trên Linux thật.
- **Billing Modal:** `[billing].gpu_rate_usd_per_s = 0.000206` (`INF-01`) chỉ ước tính phần GPU; Modal tính riêng CPU và Memory.
- **Font mượn dấu:** ở v1 giữ cùng `font_size` (chỉ căn baseline) nên dấu `—`/`–` từ `Be Vietnam Pro` có thể hơi rộng hơn một số font comic chữ hẹp.
- **Đóng gói wheel & cloud `vision`:** `setup.py` / `MANIFEST.in` đã bundle `workers/`, nhưng bước `vision` cloud hiện vẫn cần repo checkout (`modal_worker.py` / `kaggle_provider.py` đọc lockfile & `upstream/` từ project root).
- **Config tồn đọng nhỏ:** `configs/modal.toml` còn khóa `default_profile` không được đọc trong code (không phải secret; xác thực thực tế đi qua `.env`).
- **Số lượng test & lịch sử release:** xem [docs/testing.md](./docs/testing.md), [docs/features/translation-pipeline.md](./docs/features/translation-pipeline.md) và [docs/roadmap.md](./docs/roadmap.md) *(cố ý không chép cứng số pass vào file này để tránh lỗi thời liên tục)*.

---

## 10. Quy tắc cập nhật `PROJECT_CONTEXT.md` khi dự án mở rộng

Để mở rộng dễ dàng **mà không phải viết lại toàn bộ file**:
- **Thêm module / gói mới** (vd: Backend/Web/App, provider crawler/GPU, adapter AI CLI) → thêm **1 dòng** vào bảng tương ứng ở **Mục 3** (chỉ ghi đường dẫn + vai trò 1 câu).
- **Thêm / đổi `schema_version`** → sửa/thêm **1 dòng** ở **Mục 4**.
- **Thêm lệnh CLI hoặc skill mới** → sửa/thêm **1 mục** ở **Mục 5**.
- **Thay đổi quy tắc bất biến / bảo mật / cài đặt** → sửa đúng **1 ý** ở **Mục 6–7** (đồng thời cập nhật `AGENTS.md` nếu là ranh giới bắt buộc).
- **Thêm ADR mới** → thêm **1 dòng** vào bảng **Mục 8** (và `docs/decisions/README.md`).
- **Đóng hoặc phát sinh giới hạn kiểm chứng lớn** → sửa **1 bullet** ở **Mục 9**.
- **Không** đưa changelog theo commit, số lượng test chi tiết, giá trị secret, đường dẫn máy cá nhân hoặc đặc tả dài vào file này — đặt chúng ở `docs/features/`, `docs/roadmap.md` hoặc GitHub Releases rồi dẫn link về.
