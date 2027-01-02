# kannimy-uploader

Package độc lập (`GPL-3.0-only`, **zero import** `kannimy.*` / `kannan.*` / `kannimy_crawler.*`) để kiểm tra toàn vẹn bản dịch và upload truyện từ cấu trúc `kannimy-series/1.0` lên các dịch vụ bên ngoài theo kiến trúc plugin.

## Provider mặc định

- **`comi_read`**: gọi binary ngoài **`comiread-cli >= 0.4.2`** (không bundle vào repo; có thể đặt đường dẫn qua `KANNIMY_COMIREAD_BIN`, fail-closed nếu sai path và không fallback `PATH`).
  - Xác thực mặc định qua `comiread-cli auth login` (lưu trong Windows Credential Manager).
  - Tùy chọn headless: biến môi trường shell `COMI_INGEST_KEY` được đưa vào allowlist **riêng cho provider `comi_read`** (không đọc từ `.env`, không truyền sang provider khác hoặc lệnh offline `pack`/`config show`, chỉ gửi khi server đích khớp `serverUrl` của profile hoặc biến shell `KANNIMY_COMIREAD_KEY_SERVER`, tự che trong log/JSON lỗi).
  - Luồng 2 pha cố định SHA-256: `comiread-cli pack --mode kannimy --chapter-dir <ch> --variant <ns> --out <staging> --json` → `comiread-cli upload --mode cbz --input <archive.cbz> --wait-scan --json` (hoặc `resume --session <uploadId>`).

## Cài đặt & chạy (Windows PowerShell 5.1)

```powershell
# Cài độc lập (tùy chọn)
uv tool install --editable .\tools\kannimy-uploader --python 3.12

# Hoặc chạy trực tiếp bằng PYTHONPATH
$prevPyPath = $env:PYTHONPATH
$env:PYTHONPATH = (Resolve-Path ".\tools\kannimy-uploader\src").Path
try {
  python -m kannimy_uploader.cli providers --json
  python -m kannimy_uploader.cli upload "<series_dir>" --chapters chapter_12_5 chapter_13 --output-ns modal_v1 --target <library_id> --dry-run --json
} finally {
  $env:PYTHONPATH = $prevPyPath
}
```

## Lệnh chính

- `providers`: liệt kê provider, capabilities và trạng thái binary.
- `auth-status`: kiểm tra đăng nhập (exit `3` nếu chưa đăng nhập).
- `targets` (alias `libraries`): liệt kê thư viện/đích upload.
- `status`: đọc ledger local `output/<chapter>/<ns>/uploads/<service>_state.json`.
- `upload`: chạy **Unified Upload Flow** cho 1 hoặc N chapter (`--chapter` | `--chapters` | `--all`), sắp xếp bằng `Decimal`, fail-closed Pre-Upload Gate toàn batch, lock độc quyền, ledger nguyên tử, idempotent skip.
- `resume`: tiếp tục các session `SESSION_OPEN` / `SCAN_PENDING` / `FAILED_RETRYABLE` (có `upload_id` hợp lệ) qua cùng runner hợp nhất.

## Mã thoát (exit codes)

| Code | Ý nghĩa |
| :---: | :--- |
| `0` | Thành công / duplicate hợp lệ (exit `5` đã khớp `libraryId` & `finalPath`) / idempotent skip / dry-run đạt kèm đích hợp lệ |
| `1` | Lỗi runtime, chapter đang bị lock, hoặc `PARTIAL_FAILURE` cục bộ |
| `2` | Sai tham số, `dry-run` chưa xác định được đích, hoặc Pre-Upload Gate fail (gồm `NEEDS_REVIEW` khi chưa bật `--allow-needs-review`) |
| `3` | Chưa đăng nhập / thiếu quyền (`401`/`403`) — ưu tiên giữ exit `3` cả khi chap trước đã thành công |
| `4` | Server từ chối / conflict (`409`) / `503` / `507` — ưu tiên giữ exit `4` |
| `6` | Trạng thái `UNCERTAIN` — ưu tiên cao nhất, cần đối soát trước khi upload lại |
| `10` | `comiread-cli` báo có bản cập nhật mới (không tự cập nhật) |

## Kiểm thử

```powershell
$prevPyPath = $env:PYTHONPATH
$env:PYTHONPATH = (Resolve-Path ".\tools\kannimy-uploader\src").Path
try {
  python -m pytest tools/kannimy-uploader/tests -v --cov=kannimy_uploader --cov-branch
} finally {
  $env:PYTHONPATH = $prevPyPath
}
```

Xem tài liệu sống hiện hành tại [docs/features/upload-flow.md](../../docs/features/upload-flow.md), quyết định kiến trúc tại [ADR-0009](../../docs/decisions/0009-standalone-uploader-and-comi-read-cli.md) và [ADR-0010](../../docs/decisions/0010-uploader-fail-closed-recovery-and-secret-hygiene.md), và hướng dẫn cho AI Agent tại [.agents/skills/kannimy-upload-flow/SKILL.md](../../.agents/skills/kannimy-upload-flow/SKILL.md).
