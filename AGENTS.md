# AGENTS.md — Quy tắc vận hành cho AI Agent

Tài liệu ngắn gọn nêu các ranh giới bắt buộc, lệnh chuẩn và quy tắc đồng bộ tài liệu cho repo `kannimy-translator`.

## 1. Ranh giới bất biến (KHÔNG tự ý sửa)

- `upstream/manga-image-translator/` (pin tại commit `35bb0de1effe55e795188c072655808dad1b14c7`).
- Các module bảo vệ cốt lõi của engine dịch (khi chưa được giao task sửa trực tiếp):
  - `src/kannimy/local_agent/strict_validator.py`
  - `src/kannimy/contracts.py`
  - `configs/default.toml`
  - `src/kannimy/vision/regions.py`
  - `src/kannimy/providers/gpu/registry.py`, `src/kannimy/providers/gpu/base.py`
- Toàn bộ thư mục `chapters/` trong dữ liệu truyện và các output namespace đã chốt.
- **Cô lập crawler & uploader:** `tools/kannimy-crawler/` tuyệt đối không import `kannimy.*`; `tools/kannimy-uploader/` tuyệt đối không import `kannimy.*`, `kannan.*`, `kannimy_crawler.*`; không bundle binary `AGPL-3.0` (`manga-downloader`) hay `comiread-cli` vào repo.
- **Bảo mật, chống bot & quyền upload:** không đọc/in/upload `.env` hoặc secrets (không nạp `COMI_INGEST_KEY` từ `.env`; chỉ allowlist từ môi trường shell riêng cho provider `comi_read`); không bao giờ vượt CAPTCHA/Cloudflare/challenge gate; không bao giờ tự upload ngầm hoặc tự bật `--allow-needs-review`/`--overwrite` khi chưa có xác nhận người dùng.
- **GPU cloud:** phải xin xác nhận trước khi chạy `vision --provider modal` (trả phí) hoặc `--provider kaggle` (quota GPU). `resume` chỉ chạy CPU.
- **File gốc bắt buộc giữ ở root:** `LICENSE`, `THIRD_PARTY_NOTICES.md` (được tham chiếu trực tiếp bởi `kaggle_provider.py`, `modal_worker.py` và `test_workspace_and_credentials.py`).

## 2. Lệnh chuẩn (Windows PowerShell 5.1)

Không dùng `&&` / `||` (dùng `;` và kiểm tra `$LASTEXITCODE`). Luôn lưu/khôi phục `$env:PYTHONPATH` khi chuyển giữa engine dịch, crawler và uploader. Chi tiết marker, biến opt-in và quy ước viết test mới xem tại [docs/testing.md](./docs/testing.md).

```powershell
# Kiểm thử engine dịch
$env:PYTHONPATH = (Resolve-Path ".\src").Path
python -m pytest -v

# Kiểm thử crawler độc lập
$env:PYTHONPATH = (Resolve-Path ".\tools\kannimy-crawler\src").Path
python -m pytest tools/kannimy-crawler/tests -v

# Kiểm thử uploader độc lập
$env:PYTHONPATH = (Resolve-Path ".\tools\kannimy-uploader\src").Path
python -m pytest tools/kannimy-uploader/tests -v
```

## 3. Project Skills (ưu tiên kích hoạt theo tác vụ)

- Chỉ cào / kiểm tra / liệt kê chapter: `.agents/skills/kannimy-crawl-flow/SKILL.md`
- Đánh giá độ đầy đủ kỹ thuật, cover, metadata & lore trước khi dịch: `.agents/skills/kannimy-series-check/SKILL.md`
- Chỉ dịch & render trên folder truyện đã có: `.agents/skills/kannimy-translate-flow/SKILL.md`
- Upload tùy chọn bản dịch hoàn chỉnh lên dịch vụ ngoài (mặc định Comi Read): `.agents/skills/kannimy-upload-flow/SKILL.md`
- Thêm, kiểm tra, chuyển đổi, đặt lại hoặc gỡ font tùy chỉnh `.ttf`/`.otf`: `.agents/skills/kannimy-add-text-font/SKILL.md`
- Đầu cuối từ URL → ảnh dịch tiếng Việt: `.agents/skills/kannimy-use/SKILL.md`
- Hướng dẫn người dùng cuối (chỉ kích hoạt khi gõ `/kannimy-user-guide`): `.agents/skills/kannimy-user-guide/SKILL.md`

## 4. Quy tắc đồng bộ tài liệu (proportional)

- Đổi hành vi sống của feature → cập nhật `docs/features/<slug>.md` tương ứng.
- Thêm/bỏ dịch vụ ngoài, đổi endpoint, auth flow, biến env, chi phí/quota hoặc ranh giới dữ liệu gửi ra ngoài → cập nhật `docs/specs/external-services.md`.
- Đổi quyết định kiến trúc lớn → thêm ADR mới tại `docs/decisions/NNNN-<slug>.md` (không xóa ADR cũ; đánh dấu `Superseded by ADR-XXXX` nếu thay thế).
- Phát sinh hoặc đóng backlog → cập nhật `docs/roadmap.md`.
- Báo cáo PoC/bản vá cũ → đưa vào `docs/archive/` kèm archive banner.
- Tài liệu tổng quan & mục lục: [README.md](./README.md), [docs/README.md](./docs/README.md).

## 5. Giới hạn kiểm chứng đã biết

- Ngôn ngữ nguồn v1: `JPN`, `CHS`, `CHT`, `ENG`, `KOR` → `VIN`; hiện mới live-test GPU trên `ENG` và `KOR` (`JPN`/`CHS`/`CHT` mới có unit test).
- `manga-downloader` không trả `cover_url`/`authors` trong `list --json` (hoàn tất với `warnings`); `comix.li` có thể mở cửa sổ Chrome để vượt bước kiểm tra của site.
- Toàn bộ luồng dịch `TR-06` (`kannimy translate`, `generic_cmd`, `codex_cli`) đã gỡ theo `ADR-0008`; dự án chỉ dùng `antigravity_handoff` cho bước dịch.
