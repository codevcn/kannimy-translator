---
name: kannimy-upload-flow
description: Uploads finished Vietnamese-translated Kannimy chapters to external services (default Comi Read via comiread-cli >= 0.4.2) using the standalone kannimy-uploader CLI. Use when the user asks to upload, check upload status, or resume a chapter upload after translation is complete.
license: GPL-3.0-only
compatibility: Requires tools/kannimy-uploader (Python 3.12+), external comiread-cli >= 0.4.2 for the default comi_read provider, and user-approved target server/library.
metadata:
  author: kannimy-translator
  version: "1.2.0"
---

# kannimy-upload-flow Skill

Giúp người dùng upload truyện đã dịch hoàn chỉnh lên **Comi Read** (hoặc dịch vụ upload khác được đăng ký trong `kannimy-uploader`). Luôn giao tiếp ngắn gọn, dễ hiểu bằng tiếng Việt đời thường — không buộc người dùng hiểu ledger, digest hay upload session.

## Ranh giới bắt buộc

1. **Không bao giờ tự upload ngầm** nếu người dùng chưa đồng ý rõ ràng (dịch vụ, `<server>`, `<profile>`, `<target>` và danh sách chapter).
2. **Không đọc `.env`**, không in/nhập/lưu `COMI_INGEST_KEY`, token hay mật khẩu. Mặc định hướng dẫn người dùng đăng nhập bằng `comiread-cli auth login`. Nếu dùng headless `COMI_INGEST_KEY` từ shell cho server khác profile đã lưu thì cần biến shell `KANNIMY_COMIREAD_KEY_SERVER` khớp đúng URL đó.
3. **Không vượt Pre-Upload Gate:** không bao giờ tự thêm `--allow-needs-review` hay `--overwrite` khi người dùng chưa duyệt rõ ràng.
4. **Dừng trên `UNCERTAIN` (exit `6`):** giải thích rằng lần upload trước có thể đã tới server nhưng chưa có xác nhận chắc chắn; hướng dẫn kiểm tra trên Comi Read trước khi làm lại.
5. **Cô lập `PYTHONPATH` & kiểm tra `$LASTEXITCODE` (PowerShell 5.1):** khi chạy từ repo, luôn lưu/khôi phục `$env:PYTHONPATH` trong `try/finally` và đặt `.\tools\kannimy-uploader\src`; **kiểm tra `$LASTEXITCODE` sau mỗi lệnh native** và dùng `throw` thay vì `exit` để không đóng nhầm phiên shell tương tác. *(Nếu đã cài wheel độc lập ngoài repo, gọi thẳng `kannimy-uploader` mà không chỉnh `PYTHONPATH`.)*

## Quy trình chuẩn

### Bước 1 — Xác định thông tin upload
Chốt rõ và dùng **đúng cùng một bộ tham số** cho mọi bước sau:
- `<series_dir>`, phạm vi chapter (chọn đúng 1: `--chapter <ch>` | `--chapters <ch1> <ch2>` | `--all`), và `<ns>` (`--output-ns`).
- `<service>` (mặc định `comi_read`), `<profile>`, `<server>` (`https://` bắt buộc ngoài loopback; không chứa query/fragment/credential), và `<target>` (ID thư viện đích — **không** kế thừa `defaultLibraryId` cũ khi `--server` khác profile đã lưu).

### Bước 2 — Kiểm tra công cụ & đăng nhập (không sửa dữ liệu)
```powershell
$prev = $env:PYTHONPATH
$env:PYTHONPATH = (Resolve-Path ".\tools\kannimy-uploader\src").Path
try {
  python -m kannimy_uploader.cli providers --json
  if ($LASTEXITCODE -ne 0) { throw "providers failed (exit $LASTEXITCODE)" }
  python -m kannimy_uploader.cli auth-status --service <service> --profile <profile> --server <server> --json
  if ($LASTEXITCODE -ne 0) { throw "auth-status failed (exit $LASTEXITCODE)" }
  python -m kannimy_uploader.cli targets --service <service> --profile <profile> --server <server> --json
  if ($LASTEXITCODE -ne 0) { throw "targets failed (exit $LASTEXITCODE)" }
} finally {
  $env:PYTHONPATH = $prev
}
```
- Nếu thiếu `comiread-cli >= 0.4.2`: hướng dẫn người dùng cài/cập nhật (hoặc đặt `KANNIMY_COMIREAD_BIN`).
- Nếu exit `3` (chưa đăng nhập): dừng và hướng dẫn người dùng tự chạy `comiread-cli auth login --profile <profile> --server <server>`.
- Nếu exit `10`: thông báo có bản cập nhật `comiread-cli` mới (không tự cập nhật).

### Bước 3 — Chạy kiểm tra trước upload (`--dry-run`)
```powershell
$prev = $env:PYTHONPATH
$env:PYTHONPATH = (Resolve-Path ".\tools\kannimy-uploader\src").Path
try {
  # Thay --chapters <ch1> <ch2> bằng --chapter <ch> hoặc --all tùy phạm vi ở Bước 1.
  python -m kannimy_uploader.cli upload "<series_dir>" --chapters <ch1> <ch2> --output-ns <ns> --service <service> --profile <profile> --server <server> --target <target> --dry-run --json
  if ($LASTEXITCODE -ne 0) { throw "dry-run failed (exit $LASTEXITCODE)" }
} finally {
  $env:PYTHONPATH = $prev
}
```
- `dry-run` cũng thất bại (exit `2`) nếu không xác định được `<server>`/`<target>` — chỉ coi là sẵn sàng upload khi trả `DRY_RUN` + exit `0` kèm `destination_summary`.
- Tóm tắt bằng tiếng Việt đời thường: đích (`server`, `profile`, `target`), số chapter sẵn sàng, thứ tự sắp xếp, cảnh báo thiếu chap (`GAP_DETECTED`), số vùng giữ nguyên gốc (nếu có), hoặc lý do bị chặn (`NEEDS_REVIEW`, thiếu trang, bản dịch lỗi/cũ).
- Nếu bị chặn vì `NEEDS_REVIEW`, hỏi rõ người dùng muốn kiểm tra lại bản dịch hay chủ động cho phép upload kèm cảnh báo (`--allow-needs-review`).

### Bước 4 — Upload (chỉ sau khi người dùng xác nhận)
Chạy lại đúng lệnh trên bỏ `--dry-run` (mặc định bật `--wait-scan` và `--keep-pack`), giữ nguyên `<service>`, `<profile>`, `<server>`, `<target>`, `<ns>` và kiểm tra `$LASTEXITCODE`.
- Nếu muốn bỏ qua chapter lỗi cục bộ đã xác định để tiếp tục phần còn lại: thêm `--continue-on-error` (lỗi toàn cục như exit `3`, exit `4` do `503`/`507`, exit `6`, exit `10` vẫn dừng toàn batch và giữ mã thoát ưu tiên).
- Nếu dùng `--no-wait-scan`, file `.cbz` tạm vẫn được giữ lại cho tới khi server xác nhận quét `completed` (dù truyền `--no-keep-pack`).

### Bước 5 — Kiểm tra trạng thái, phục hồi & báo kết quả
```powershell
$prev = $env:PYTHONPATH
$env:PYTHONPATH = (Resolve-Path ".\tools\kannimy-uploader\src").Path
try {
  # Đọc trạng thái cục bộ (chỉ đọc, tự ẩn upload_id không an toàn/nhiễm bí mật)
  python -m kannimy_uploader.cli status "<series_dir>" --chapter <ch> --output-ns <ns> --service <service> --json
  if ($LASTEXITCODE -ne 0) { throw "status failed (exit $LASTEXITCODE)" }

  # Chỉ chạy resume cho SESSION_OPEN / SCAN_PENDING / FAILED_RETRYABLE còn upload_id hợp lệ
  python -m kannimy_uploader.cli resume "<series_dir>" --chapter <ch> --output-ns <ns> --service <service> --profile <profile> --server <server> --target <target> --json
  if ($LASTEXITCODE -ne 0) { throw "resume failed (exit $LASTEXITCODE)" }
} finally {
  $env:PYTHONPATH = $prev
}
```
- **`SESSION_OPEN` / `SCAN_PENDING` / `FAILED_RETRYABLE` có `upload_id` hợp lệ:** chạy `resume` với **đúng đích và cùng cờ `--overwrite` như lần đầu** (không tạo upload mới ngầm).
- **`CONFLICT` (`409` hoặc bản đã hoàn tất nhưng khác dữ liệu):** dừng và hỏi rõ người dùng trước khi dùng `--overwrite`.
- **`UNCERTAIN` (exit `6`) — gồm cả `scan_failed` đã tới server và `upload_id` lỗi/dính bí mật (đã bị xóa thành `null`):** dừng ngay, không tự upload/resume lại; hướng dẫn người dùng kiểm tra trạng thái thực tế trên Comi Read trước khi xử lý tiếp.
- Báo rõ từng chapter: `UPLOADED`, `DUPLICATE`, `SKIPPED`, `FAILED`, `UNCERTAIN`, hoặc `NOT_ATTEMPTED`.
