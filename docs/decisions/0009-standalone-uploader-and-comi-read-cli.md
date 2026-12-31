# ADR-0009: Uploader độc lập dạng plugin, external CLI Comi Read & ranh giới bảo mật

- **Status:** Accepted
- **Date:** 2026-12-31

## Context
Sau khi hoàn tất dịch và render một hoặc nhiều chapter trong cấu trúc `kannimy-series/1.0`, người dùng cần tùy chọn upload lên dịch vụ đọc truyện bên ngoài (trước mắt là **Comi Read** qua `comiread-cli >= 0.4.2`) mà không khóa cứng engine dịch `kannimy` vào một dịch vụ cụ thể, không làm hỏng dữ liệu `chapters/` hoặc output đã render, và không để lọt khóa cloud (`MODAL_*`, `KAGGLE_*`, `HF_TOKEN`) sang tiến trình uploader.

Ngoài ra, upload trực tiếp từ thư mục qua CLI dễ mất dấu `uploadId` khi đứt mạng giữa chừng, và cần ngăn chặn upload nhầm bản dịch `mock`, bản chạy `--pages` một phần, bản `test_report.json` cũ sau `submit --replace`, hoặc bản `NEEDS_REVIEW` chưa được người dùng duyệt.

## Decision
1. **Package độc lập (`tools/kannimy-uploader/`):** triển khai `kannimy-uploader` (`GPL-3.0-only`), **zero import** `kannimy.*`, `kannan.*`, `kannimy_crawler.*` trong runtime (phản chiếu ranh giới cô lập của `tools/kannimy-crawler/`).
2. **Provider-agnostic core + plugin registry:** `runner.py` chỉ làm việc với `UploadProvider`, `UploadDestination`, `ValidatedChapter`, `PreparedArtifact`, `UploadResult` — tuyệt đối không biết CBZ, Comi Read, `comiread-cli` hay mã HTTP riêng.
3. **Tích hợp `comi_read` qua external CLI 2 pha (`>= 0.4.2`, không bundle binary):**
   - `comiread-cli pack --mode kannimy --chapter-dir <ch> --variant <ns> --out <staging> --json` → kiểm chứng ZIP/`ComicInfo.xml`/SHA-256 từng trang và cover → `comiread-cli upload --mode cbz --input <archive.cbz> --wait-scan --json` (hoặc `resume --session <uploadId>`).
   - Giữ bản archive cache trong `output/<ch>/<ns>/uploads/staging/comi_read/<destination_key>/<sha256>.cbz` mặc định (`--keep-pack`; `--no-keep-pack` chỉ xóa sau khi `UPLOADED`/`DUPLICATE`).
4. **Unified Upload Flow:** một pipeline duy nhất cho `--chapter`, `--chapters`, và `--all` (sắp xếp `Decimal`, cảnh báo `GAP_DETECTED`, fail-closed Pre-Upload Gate toàn batch trước mọi mutation, lock độc quyền `upload.lock`, ledger nguyên tử `kannimy-upload-state/1.0`, idempotent skip theo `destination_key` + fingerprint + SHA-256 archive, trạng thái `UNCERTAIN` không tự retry).
5. **Cô lập bảo mật & xác thực:**
   - Mặc định dùng `comiread-cli auth login` (Windows Credential Manager).
   - Không đọc `COMI_INGEST_KEY` từ `.env` của Kannimy; chỉ allowlist `COMI_INGEST_KEY` từ môi trường shell riêng cho provider `comi_read` trên các lệnh gọi server khi server đích khớp profile đã lưu hoặc biến shell `KANNIMY_COMIREAD_KEY_SERVER` (không truyền sang `pack`/`config show`, luôn redact trong lỗi/log, không kế thừa `defaultLibraryId` sang server khác).
   - Chạy subprocess với `shell=False`, `stdin=DEVNULL`, `cwd` cách ly, timeout hữu hạn dương (chặn `bool`/`NaN`/`Inf`), Windows `CreateProcessW(CREATE_SUSPENDED)` → `AssignProcessToJobObject` → `ResumeThread` (giới hạn handle kế thừa qua `PROC_THREAD_ATTRIBUTE_HANDLE_LIST`, kiểm lỗi Win32 wait/exit-code, `finally` dọn trực tiếp khi chưa gán Job, fallback `System32\taskkill.exe`), POSIX `start_new_session=True` + `killpg` trên mọi đường thoát, giới hạn buffer output, từ chối output bị truncate/lỗi UTF-8, strict JSON parser từ chối duplicate keys và `NaN`/`Infinity`, redact mọi secret không rỗng trước khi cắt và sanitize đệ quy toàn bộ receipt/ledger/error JSON.
   - `NEEDS_REVIEW` mặc định bị chặn (chỉ vượt qua cảnh báo QA bằng `--allow-needs-review`; không cờ nào vượt qua lỗi integrity).
6. **Upload luôn opt-in trong `/kannimy-use`:** không bao giờ tự upload ngầm sau khi dịch xong.

## Alternatives Considered
- **Đặt uploader trực tiếp trong `src/kannimy/`:** bị loại vì tăng coupling giữa engine dịch và phụ thuộc/bảo mật của dịch vụ ngoài.
- **Upload trực tiếp từ folder qua `comiread-cli upload --input <series_dir>`:** bị loại vì không lọc chắc chắn 1 chapter/revision trước khi đóng gói và xóa file `.cbz` tạm ngay khi thoát khiến `resume` thiếu `sha256` cố định.
- **Import `kannimy.local_agent.continuity` trực tiếp để kiểm tra toàn vẹn:** bị loại để giữ `tools/kannimy-uploader/` hoàn toàn độc lập; thay vào đó port chính xác thuật toán digest và khóa bằng golden parity test qua subprocess.
- **Tự động thêm database/daemon/queue server:** không cần thiết cho công cụ CLI cá nhân (`v1`), gây over-engineering.

## Consequences
- **Lợi ích:** dễ bổ sung provider mới (S3, R2, GDrive, WebDAV...) mà không sửa `runner.py`; fail-closed chống upload nhầm bản lỗi/cũ/partial; tách biệt hoàn toàn credential cloud và uploader; hỗ trợ resume bền vững và batch lớn.
- **Đánh đổi:** phải giữ golden parity test giữa `kannimy_uploader/integrity.py` và engine nếu schema `regions.json` / `handoff/state.json` / `render_overrides.json` thay đổi; `comiread-cli` hiện chỉ chạy trên Windows (`Qt 6` + Credential Manager).
- **Giới hạn đã biết:** lượt live upload lên server Comi Read thật chưa được chạy trong task này; cần người dùng duyệt đích/library cụ thể khi kiểm chứng thực tế.
