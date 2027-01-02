<p align="center">
  <img alt="kannimy-translator logo" src="./assets/branding/logo-circle.png" width="160" height="160" />
</p>

# Kannimy Translator

Hệ thống cào và dịch truyện tranh sang **tiếng Việt (`VIN`)** chạy local trên Windows CPU-only (render, handoff và kiểm định chạy thuần CPU; bước Detection, OCR và LaMa inpainting chạy trên GPU cloud tùy chọn).

## Thành phần chính

1. **Crawler đa nguồn độc lập** (`tools/kannimy-crawler/`):
   - Hỗ trợ `mangadex.org` (Official API v5), `webtoons.com` và `comix.li` (qua binary ngoài `manga-downloader`, `AGPL-3.0`).
   - Xuất đồng nhất chuẩn `kannimy-series/1.0` & `kannimy-chapter/1.0` (kiểm tra định dạng ảnh bằng Pillow và SHA-256).
   - Xem chi tiết tại [docs/features/crawler.md](./docs/features/crawler.md) và [tools/kannimy-crawler/README.md](./tools/kannimy-crawler/README.md).
2. **Pipeline thị giác** (`src/kannimy/vision/`, `workers/`):
   - Bám theo `zyddnys/manga-image-translator` (pin tại commit `35bb0de1effe55e795188c072655808dad1b14c7`).
   - Gộp Detection + OCR + xử lý nền phẳng bằng OpenCV / `lama_large_512px` trong 1 lượt GPU (`--provider modal` với L4 `bf16` hoặc `--provider kaggle` với T4 `fp32`; `--provider mock` cho kiểm thử offline).
3. **Dịch tiếng Việt qua Local AI Agent & render CPU** (`src/kannimy/local_agent/`, `src/kannimy/rendering/`, `assets/vi_pack/`):
   - Quy tắc dịch tiếng Việt (`master_vi_rules.md`) và tri thức `VI-*` (`native_vi_phrasing.md`).
   - Chia chunk tuần tự với `antigravity_handoff`, kiểm tra ánh xạ 1-to-1 nghiêm ngặt theo `region_id` (`kannimy-translation-response/1.0`).
   - Render bằng `Be Vietnam Pro` (`SIL OFL 1.1`, luôn giữ làm font dự phòng an toàn không thể xóa/ghi đè qua CLI; có thể thay qua [assets/fonts/registry.json](./assets/fonts/registry.json) hoặc thêm font `.ttf`/`.otf` tĩnh cá nhân bằng `kannimy fonts`, tự mượn tối đa nhóm 7 dấu câu hiếm `… — – “ ” ‘ ’` từ `Be Vietnam Pro` nếu thiếu), hỗ trợ chữ dọc 90° và xuất ảnh đối chiếu 3 cột (`--compare`).
4. **Uploader độc lập dạng plugin** (`tools/kannimy-uploader/`):
   - Kiểm tra toàn vẹn fail-closed toàn batch (chặn bản `mock`, `--pages` partial, `test_report.json` cũ, `NEEDS_REVIEW` mặc định) và upload tùy chọn 1 hoặc N chapter qua một luồng hợp nhất (`Decimal` ordering, ledger nguyên tử, resume).
   - Provider mặc định `comi_read` gọi external CLI `comiread-cli >= 0.4.2` (không bundle vào repo); xem [docs/features/upload-flow.md](./docs/features/upload-flow.md) và [tools/kannimy-uploader/README.md](./tools/kannimy-uploader/README.md).

## Yêu cầu môi trường

- **Python:** `>=3.12` (môi trường tham chiếu trong `requirements/local.lock.txt`: Python `3.12.0` trên Windows).
- **Shell:** Windows PowerShell 5.1 (dùng `;` thay vì `&&`/`||`) hoặc POSIX shell (Linux/macOS).
- **Cloud GPU (tùy chọn, chỉ cho bước `vision`):** tài khoản Modal (L4, mặc định) hoặc Kaggle (T4). Không cần PyTorch/GPU tại máy local.
- **External CLI (tùy chọn):**
  - `webtoons.com` / `comix.li`: người dùng tự cài `elboletaire/manga-downloader` (`AGPL-3.0`) bên ngoài repo và cấu hình `KANNIMY_MANGA_DOWNLOADER_BIN` hoặc `PATH`.
  - Upload lên Comi Read (`kannimy-uploader` / `comi_read`): người dùng tự cài `comiread-cli >= 0.4.2` (hiện hỗ trợ Windows) bên ngoài repo và cấu hình `KANNIMY_COMIREAD_BIN` hoặc `PATH`.

## Cài đặt & Cấu hình

Từ thư mục gốc repo (Windows PowerShell 5.1):

```powershell
# Cài các gói local theo bản lock (không cần torch)
python -m pip install -r requirements\local.lock.txt

# Tùy chọn: cài cô lập 3 lệnh CLI (kannimy v0.4.0, kannimy-crawler v0.1.0 & kannimy-uploader v0.1.0) bằng uv
# Bản CPU-only (chỉ dùng local/mock/submit/resume/fonts)
uv tool install --editable . --python 3.12 -c requirements\local.lock.txt
# Bản đầy đủ kèm cloud GPU (modal/kaggle/huggingface-hub)
uv tool install --editable ".[cloud]" --python 3.12 -c requirements\local.lock.txt
# Crawler độc lập (tùy chọn)
uv tool install --editable .\tools\kannimy-crawler --python 3.12
# Uploader độc lập (tùy chọn, dùng với external comiread-cli >= 0.4.2)
uv tool install --editable .\tools\kannimy-uploader --python 3.12

# Lưu ý khi --reinstall: nếu đã cài kèm .[cloud], luôn truyền lại ".[cloud]" và -c requirements\local.lock.txt
# để tránh bị gỡ nhóm gói cloud hoặc tự nâng version vượt bản lock.
```

Nếu dùng cloud GPU cho bước `vision`:

- Sao chép [.env.example](./.env.example) thành `.env` (đã gitignore) và điền biến phù hợp với provider bạn dùng — **không commit hoặc in giá trị `.env`**.
- Các nhóm biến chính:
  - **Modal (mặc định L4):** `MODAL_PROFILE`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `MODAL_APP_NAME`, `MODAL_VOLUME_NAME`.
  - **Kaggle (dự phòng T4):** `KAGGLE_USERNAME`, `KAGGLE_KEY`, `KAGGLE_CACHE_DATASET`, `KAGGLE_WORKER_KERNEL`.
  - **Hugging Face (tùy chọn, quyền read):** `HF_TOKEN` / `HUGGING_FACE_ACCESS_TOKEN`.
  - **Mặc định local:** `KANNIMY_DEFAULT_AGENT`, `KANNIMY_TARGET_LANG` *(font mặc định quản lý qua `kannimy fonts`; `KANNIMY_DEFAULT_FONT` không nạp từ `.env` — chỉ export trực tiếp trên shell hoặc truyền `--font` để ghi đè)*.
- Các cấu hình chi tiết nằm trong [configs/default.toml](./configs/default.toml), [configs/modal.toml](./configs/modal.toml), [configs/kaggle.toml](./configs/kaggle.toml) và [configs/models.lock.json](./configs/models.lock.json).

Nếu cào `webtoons.com` hoặc `comix.li`, đặt biến môi trường `KANNIMY_MANGA_DOWNLOADER_BIN` trỏ tới file thực thi `manga-downloader` đã cài ngoài (hoặc thêm thư mục chứa binary vào `PATH`). Nếu biến này được đặt sai đường dẫn, crawler sẽ báo lỗi rõ và không tự fallback sang `PATH`.

## Bắt đầu nhanh

Chạy từ thư mục gốc repo bằng Windows PowerShell 5.1 (lưu/khôi phục `$env:PYTHONPATH` khi chuyển giữa crawler và engine dịch).

### 1. Cào truyện (không cần GPU, cần Internet)

```powershell
$prevPyPath = $env:PYTHONPATH
$env:PYTHONPATH = (Resolve-Path ".\tools\kannimy-crawler\src").Path
try {
  python -m kannimy_crawler providers --details --json
  python -m kannimy_crawler acquire "<chapter_url>" --out-root "<out_root>" --json
} finally {
  $env:PYTHONPATH = $prevPyPath
}
```

- Nếu `<url>` là URL bộ truyện, chạy `list-chapters "<series_url>" --json` trước rồi truyền thêm `--chapter <num>` (và `--lang` / `--group` khi provider hỗ trợ để tránh mơ hồ).
- Trên POSIX: `PYTHONPATH="$PWD/tools/kannimy-crawler/src" python3 -m kannimy_crawler providers --details --json`.

### 2. Dịch & render tiếng Việt

```powershell
$prevPyPath = $env:PYTHONPATH
$env:PYTHONPATH = (Resolve-Path ".\src").Path
try {
  # Offline / CPU-only: kiểm tra cấu trúc và SHA-256
  python -m kannimy.cli validate "<series_dir>" --chapter chapter_01
  python -m kannimy.cli status   "<series_dir>" --chapter chapter_01 --output-ns modal_v1

  # Cloud GPU (tốn phí/quota — chỉ chạy khi bạn đã xác nhận)
  python -m kannimy.cli vision   "<series_dir>" --chapter chapter_01 --provider modal --output-ns modal_v1

  # Offline / CPU-only: chia chunk → nộp JSON dịch tuần tự → render
  python -m kannimy.cli prepare  "<series_dir>" --chapter chapter_01 --output-ns modal_v1
  python -m kannimy.cli submit   "<series_dir>" --chapter chapter_01 --output-ns modal_v1 --request-id "<id>" --response "<response.json>"
  python -m kannimy.cli resume   "<series_dir>" --chapter chapter_01 --output-ns modal_v1 --compare
} finally {
  $env:PYTHONPATH = $prevPyPath
}
```

- **`chapters/` là bất biến:** mọi artifact tạm, `input_snapshot.json`, `regions.json`, `clean/`, `handoff/`, `translated/`, `compare/` và `test_report.json` đều ghi trong `output/`.
- **`resume` chỉ chạy CPU:** đọc artifact đã lưu và render lại, không bao giờ kích hoạt lại GPU. Hỗ trợ nối tiếp nhiều chapter (`continuity-export` / `--continuity`), tái sử dụng artifact vision không tốn GPU (`reuse-vision`) và quản lý font cá nhân `.ttf`/`.otf` (`fonts list|verify|add|use|reset|remove`, lưu ngoài repo) — xem [docs/features/translation-pipeline.md](./docs/features/translation-pipeline.md).
- Dùng **AI Agent** trực tiếp qua 7 project skills trong `.agents/skills/` — bản thân Kannimy và toàn bộ CLI/output/skill **không phụ thuộc hay khóa vào một IDE/agent riêng nào**; **Antigravity, Codex, Claude Code, Cursor** (và bất kỳ coding agent nào có quyền đọc/ghi file + chạy lệnh shell) đều dùng được:
  - [kannimy-crawl-flow](./.agents/skills/kannimy-crawl-flow/SKILL.md) — chỉ cào / liệt kê / kiểm tra URL truyện.
  - [kannimy-series-check](./.agents/skills/kannimy-series-check/SKILL.md) — kiểm tra độ đầy đủ kỹ thuật, ảnh bìa, metadata & ghi chú bối cảnh trước khi dịch.
  - [kannimy-translate-flow](./.agents/skills/kannimy-translate-flow/SKILL.md) — chỉ dịch & render trên folder truyện đã có.
  - [kannimy-upload-flow](./.agents/skills/kannimy-upload-flow/SKILL.md) — upload tùy chọn bản dịch hoàn chỉnh lên dịch vụ ngoài (mặc định Comi Read).
  - [kannimy-add-text-font](./.agents/skills/kannimy-add-text-font/SKILL.md) — thêm, kiểm tra, chuyển đổi, đặt lại hoặc gỡ font chữ `.ttf`/`.otf` cá nhân.
  - [kannimy-use](./.agents/skills/kannimy-use/SKILL.md) — chạy đầu cuối từ URL truyện tới ảnh tiếng Việt (đơn hoặc nhiều chapter).
  - [kannimy-user-guide](./.agents/skills/kannimy-user-guide/SKILL.md) — hướng dẫn sử dụng dành cho người dùng cuối (chỉ chạy khi gọi `/kannimy-user-guide`).

## Cấu trúc thư mục

```text
kannimy-translator/
├── src/kannimy/             # Engine dịch, vision bridge, local_agent, renderer, CLI
├── tools/kannimy-crawler/   # Crawler đa nguồn độc lập (zero import kannimy.*)
├── tools/kannimy-uploader/  # Uploader độc lập dạng plugin (zero import kannimy.* / kannimy_crawler.*)
├── workers/                 # Entrypoint GPU cloud (modal_worker.py, kaggle_worker.py)
├── assets/
│   ├── branding/            # Logo chính thức (Concept G), biến thể light/dark, SVG, OG & tokens
│   ├── fonts/               # Be Vietnam Pro (SIL OFL 1.1) & registry.json
│   └── vi_pack/             # Quy tắc & tri thức dịch tiếng Việt
├── configs/                 # default.toml, modal.toml, kaggle.toml, models.lock.json
├── requirements/            # local.lock.txt, modal.lock.txt, kaggle.lock.txt
├── tests/                   # Kiểm thử engine dịch (unit, contract, integration)
├── docs/                    # Mục lục tài liệu sống, ADRs, roadmap và archive
└── .agents/skills/          # Project skills cho AI Agent
```

## Kiểm thử

```powershell
# Engine dịch
$prevPyPath = $env:PYTHONPATH
$env:PYTHONPATH = (Resolve-Path ".\src").Path
try { python -m pytest -v } finally { $env:PYTHONPATH = $prevPyPath }

# Crawler độc lập
$prevPyPath = $env:PYTHONPATH
$env:PYTHONPATH = (Resolve-Path ".\tools\kannimy-crawler\src").Path
try { python -m pytest tools/kannimy-crawler/tests -v } finally { $env:PYTHONPATH = $prevPyPath }

# Uploader độc lập
$prevPyPath = $env:PYTHONPATH
$env:PYTHONPATH = (Resolve-Path ".\tools\kannimy-uploader\src").Path
try { python -m pytest tools/kannimy-uploader/tests -v } finally { $env:PYTHONPATH = $prevPyPath }
```

*(Các lệnh trên sử dụng cấu hình `pytest` tại [pyproject.toml](./pyproject.toml), [tools/kannimy-crawler/pyproject.toml](./tools/kannimy-crawler/pyproject.toml) và [tools/kannimy-uploader/pyproject.toml](./tools/kannimy-uploader/pyproject.toml); kết quả chạy gần nhất được lưu trong tài liệu dự án.)*

## Giới hạn đã biết

- **Ngôn ngữ nguồn v1:** hỗ trợ `JPN`, `CHS`, `CHT`, `ENG`, `KOR` → `VIN`; hiện mới live-test GPU trên `ENG` và `KOR` (`JPN`/`CHS`/`CHT` mới có unit test).
- **`manga-downloader`:** chưa trả `cover_url`/`authors` trong `list --json` (hoàn tất với `warnings`); `comix.li` có thể mở cửa sổ Chrome để vượt bước kiểm tra của site.
- **Chi phí Modal:** `estimated_cost_usd` trong báo cáo ước tính **riêng phần GPU** theo `[billing].gpu_rate_usd_per_s` trong [configs/modal.toml](./configs/modal.toml) (Modal tính riêng CPU và Memory).
- **Uploader (`comi_read`):** đã hoàn tất kiểm thử offline và real-pack `comiread-cli 0.4.2`, nhưng chưa live-test upload/resume trên server Comi Read thật (`UP-01`); `comiread-cli` hiện chỉ chạy trên Windows (`Qt 6` + Credential Manager).
- **Backlog & cải tiến tiếp theo:** xem chi tiết tại [docs/roadmap.md](./docs/roadmap.md).

## Tài liệu & Giấy phép

- **Mục lục tài liệu:** [docs/README.md](./docs/README.md) · **Quy tắc AI Agent:** [AGENTS.md](./AGENTS.md) · **Roadmap:** [docs/roadmap.md](./docs/roadmap.md)
- **Đặc tả sống:** [translation-pipeline.md](./docs/features/translation-pipeline.md) · [crawler.md](./docs/features/crawler.md) · [upload-flow.md](./docs/features/upload-flow.md) · [external-services.md](./docs/specs/external-services.md) · [lore-txt-format.md](./docs/specs/lore-txt-format.md) · **ADRs:** [docs/decisions/README.md](./docs/decisions/README.md)
- **Giấy phép dự án:** `GPL-3.0-only` (toàn văn FSF `GPL-3.0` tại [LICENSE](./LICENSE), khớp [pyproject.toml](./pyproject.toml), [tools/kannimy-crawler/pyproject.toml](./tools/kannimy-crawler/pyproject.toml) và [tools/kannimy-uploader/pyproject.toml](./tools/kannimy-uploader/pyproject.toml)).
- **Nguồn gốc & giấy phép thành phần thứ ba:** xem [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) (font `Be Vietnam Pro` là `SIL OFL 1.1`; các binary ngoài `manga-downloader` (`AGPL-3.0`) và `comiread-cli` không được bundle trong repo).
