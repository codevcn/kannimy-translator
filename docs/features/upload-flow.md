# Luồng Upload (`upload-flow`)

> **Áp dụng cho:** `tools/kannimy-uploader/` (`kannimy-uploader` `v0.1.0`, external CLI `comiread-cli >= 0.4.2`)
> **ADR liên quan:** [ADR-0009](../decisions/0009-standalone-uploader-and-comi-read-cli.md), [ADR-0010](../decisions/0010-uploader-fail-closed-recovery-and-secret-hygiene.md)

Package độc lập **`kannimy-uploader`** (`GPL-3.0-only`, **zero import** `kannimy.*` / `kannan.*` / `kannimy_crawler.*`) dùng để kiểm định toàn vẹn bản dịch và upload truyện từ cấu trúc `kannimy-series/1.0` lên dịch vụ bên ngoài theo kiến trúc plugin. Chi tiết quyết định kiến trúc và hợp đồng nghiệp vụ fail-closed xem [ADR-0009](../decisions/0009-standalone-uploader-and-comi-read-cli.md) và [ADR-0010](../decisions/0010-uploader-fail-closed-recovery-and-secret-hygiene.md).

## 1. Kiến trúc & Nguyên tắc

- **Unified Upload Flow:** dùng **một pipeline duy nhất** cho cả `1` chapter (`--chapter`) và nhiều chapter (`--chapters` / `--all`), sắp xếp bằng `Decimal(chapter_number)` (hỗ trợ `12` → `12.5` → `13`), phát cảnh báo `GAP_DETECTED` khi thiếu số nguyên giữa chuỗi (không tự tải thêm).
- **Fail-closed Pre-Upload Gate toàn batch:** trước khi lock, pack hoặc gọi mạng cho bất kỳ chapter nào, mọi chapter được chọn phải qua đủ lớp kiểm tra: `series.json` (+ cover và metadata đưa vào `input_fingerprint`), `chapter.json` + ảnh nguồn SHA-256, `input_snapshot.json` (`COMPLETED`, đối chiếu `logical_job_key`/`provider`, hỗ trợ `reuse-vision` khi `vision_reuse.json` khớp SHA-256 + `metadata.reused_vision`, và chặn `selected_pages` không đầy đủ), `vision_meta.json` (nếu có), `regions.json` (đối chiếu 1-to-1 `source_filename`/`source_sha256`/kích thước/`page_index` `0..N-1` với `chapter.json`) + `clean/` + `masks/`, `handoff/state.json` (`total_chunks` int đúng, đủ `request_file` & `response_file`, `SUBMITTED` đủ chunk + active revision), `test_report.json` (`cpu_resume`, không phải `mock`, đủ số trang, hai cờ integrity `true`, `errors: []`, khớp `handoff_revision_sha256`), `translated/` (đúng tập file, không file thừa/symlink, PNG decode được & đúng kích thước), và `render_overrides.json` (tái tính mask `TR-07` khớp SHA-256). Dưới lock cũng đối chiếu lại `input_fingerprint` so với bản đã duyệt ở batch gate.
- **Chính sách `NEEDS_REVIEW`:** các chapter có `needs_review: true`, `empty_ocr_regions > 0`, hoặc `batchctl_*/checkpoint*.json` (`ordered_chapters` + `output_ns` cấp root theo `kannimy-batch-checkpoint/1.0`, hoặc `chapters` cũ) ghi `NEEDS_REVIEW` (bảo thủ cả khi thiếu namespace/provenance; digest sai định dạng hoặc dư newline cuối chuỗi — kiểm tra bằng `\A[0-9a-fA-F]{64}\Z` + `fullmatch()` — JSON lỗi hoặc namespace mâu thuẫn luôn fail-closed) bị chặn mặc định. Chỉ cờ `--allow-needs-review` (khi user duyệt) mới vượt qua cảnh báo QA — **không bao giờ vượt qua lỗi integrity**.
- **Ledger & Staging cô lập theo đích:**
  ```text
  output/<chapter>/<output-ns>/uploads/
  ├── upload.lock
  ├── comi_read_state.json                  # schema kannimy-upload-state/1.0
  └── staging/comi_read/<destination_key>/<archive-sha256>.cbz
  ```
  - `destination_key` chuẩn hóa `scheme`/`host`/default port nhưng **giữ nguyên hoa-thường của URL path** (từ chối query/fragment/userinfo).
  - `upload.lock` dùng `O_CREAT | O_EXCL` kèm thông tin owner (`pid`, `hostname`, `created_at`, `token`); không tự xóa lock theo tuổi file.
  - `load_upload_state()` từ chối duplicate JSON keys và kiểm tra identity của từng destination record.
  - Mặc định giữ archive cache (`--keep-pack`). Khi bật `--no-keep-pack`, uploader **commit bền vững trạng thái `UPLOADED`/`DUPLICATE` trước**, sau đó mới xóa archive trong thư mục staging và ghi commit thứ hai (`archive_pruned: true`, `archive_relative_path: null`).
  - State machine tường minh: mọi `upload_id` trong ledger được kiểm tra qua hook `is_session_id_unsafe` (nếu provider có) ngay trước mọi nhánh xử lý sớm (`UPLOADED`, `DUPLICATE`, `UNCERTAIN`, `CONFLICT`, `FAILED_PERMANENT`, `UPLOADING`, `missing_archive`, `overwrite_mismatch`, `resume`); ID lỗi/dính bí mật bị xóa `upload_id: null` và nâng thành `UNCERTAIN` (exit `6`, không gọi mạng). `SESSION_OPEN`, `SCAN_PENDING`, `FAILED_RETRYABLE` có `upload_id` hợp lệ phải `resume` đúng session (không đổi `--overwrite` giữa chừng, không fresh upload ngầm); `FAILED_PERMANENT` đã có `upload_id`/`scan_status`/`remote_receipt` (vd `scan_failed`) chuyển `UNCERTAIN` yêu cầu đối soát (không blind re-upload); `UPLOADING` bị ngắt giữa chừng hoặc lỗi ghi ledger cuối chuyển `UNCERTAIN` (không tự resume); `CONFLICT` hoặc bản đã hoàn tất nhưng lệch fingerprint/archive bị chặn nếu thiếu `--overwrite`; `UNCERTAIN` (exit `6`) dừng toàn batch và **không tự retry**. Lệnh `status` (chỉ đọc) che bí mật hiện hành và ẩn `upload_id` không an toàn mà không sửa file ledger.

## 2. Provider mặc định: `comi_read`

- Gọi external CLI **`comiread-cli >= 0.4.2`** (không bundle vào repo). Có thể override qua `KANNIMY_COMIREAD_BIN` (fail-closed nếu đặt sai path, không fallback `PATH`).
- **Luồng 2 pha cố định SHA-256:**
  1. `comiread-cli pack --mode kannimy --input <series_dir> --chapter-dir <ch> --variant <ns> --out <exclusive_pack_tmp> --json` → verifier allowlist chặt (chỉ `ComicInfo.xml` <= 2 MiB với root `ComicInfo`, đúng `<Series>`, `<Number>` thập phân, `<PageCount>`, chặn DTD/ENTITY; đúng tập ảnh dịch + cover nếu khai báo; từ chối file lạ, thư mục, special file, tên trùng NFC/casefold; hash stream 1 MiB). Không bao giờ unlink `outputPath` untrusted từ subprocess — chỉ dọn thư mục tạm độc quyền do uploader tự tạo.
  2. `comiread-cli upload --mode cbz --input <archive.cbz> --library <id> --profile <p> --server <url> --wait-scan --json` (hoặc `resume --session <uploadId>`). Bộ kiểm tra response dùng chung cho **cả exit `0`, exit `5` và nhánh lỗi**: bắt buộc `exitCode` (nếu có) là `int` nghiêm ngặt (chặn `bool`) khớp mã thoát thực, `libraryId` khớp đích, `sha256` (nếu server trả) khớp archive local, `uploadId` (khi resume exit `0` bắt buộc có mặt) khớp session, không `ok=true`/`duplicate=true`/`jobStatus="completed"` trên exit lỗi, và `jobStatus` phân biệt rõ vắng mặt với rỗng/`null`/sai kiểu (chặn `failed`/`error`/`pending`/`queued`/`running` làm thành công). Riêng exit `5` (`duplicate: true` + `finalPath`) được phép thực sự lược bỏ `jobStatus` và `uploadId` (theo `comiread-cli 0.4.2 README §6`); chỉ **`exit 1`** không mâu thuẫn kèm `uploadId` sạch mới được chuyển `SESSION_OPEN` (mã thoát ngoài hợp đồng như `137` luôn giữ `UNCERTAIN`/exit `6`); với `--no-wait-scan`, nếu scan chưa `completed` thì ghi `SCAN_PENDING` (hoặc `UNCERTAIN`) và **không prune archive**. Không sao chép SHA-256 local thành `serverSha256`, và không dùng redaction tạo `upload_id` giả.
- **Xác thực:**
  - Mặc định dùng `comiread-cli auth login` (Windows Credential Manager).
  - Tùy chọn headless: biến môi trường shell `COMI_INGEST_KEY` được allowlist **riêng cho provider `comi_read`** trên lệnh gọi server (không đọc từ `.env`, không truyền sang `pack`/`config show`, luôn che trong log/JSON) và **chỉ gửi khi server đích khớp `serverUrl` của profile hoặc biến shell `KANNIMY_COMIREAD_KEY_SERVER`**. Khi `--server` khác profile, uploader không kế thừa `defaultLibraryId` cũ mà bắt buộc truyền `--target`.
- **Chính sách URL:** bắt buộc `https://` với server không phải loopback (`localhost`, `127.0.0.1`, `::1`).

## 3. Lệnh CLI & Exit Codes

Hỗ trợ `6` lệnh CLI (`7` tên gồm alias `libraries`, gọi qua `kannimy-uploader` khi cài bằng `uv tool` hoặc `python -m kannimy_uploader.cli`): `providers`, `auth-status`, `targets` *(alias `libraries`)*, `status`, `upload`, `resume`.

```powershell
$prev = $env:PYTHONPATH
$env:PYTHONPATH = (Resolve-Path ".\tools\kannimy-uploader\src").Path
try {
  python -m kannimy_uploader.cli providers --json
  python -m kannimy_uploader.cli auth-status --profile default --server https://<server> --json
  python -m kannimy_uploader.cli targets --profile default --server https://<server> --json
  python -m kannimy_uploader.cli status "<series_dir>" --chapter chapter_01 --output-ns modal_v1 --json
  python -m kannimy_uploader.cli upload "<series_dir>" --chapters chapter_12 chapter_12_5 --output-ns modal_v1 --target <library_id> --dry-run --json
  python -m kannimy_uploader.cli upload "<series_dir>" --chapter chapter_01 --output-ns modal_v1 --target <library_id> --json
  python -m kannimy_uploader.cli resume "<series_dir>" --chapter chapter_01 --output-ns modal_v1 --target <library_id> --json
} finally {
  $env:PYTHONPATH = $prev
}
```

| Exit | Ý nghĩa |
| :---: | :--- |
| `0` | Thành công / duplicate hợp lệ (exit `5` đã xác minh `libraryId` & `finalPath`) / idempotent skip / dry-run đạt kèm đích hợp lệ |
| `1` | Lỗi runtime, chapter đang bị lock, hoặc `PARTIAL_FAILURE` cục bộ |
| `2` | Sai tham số, `dry-run` chưa xác định được đích, hoặc Pre-Upload Gate fail (gồm `NEEDS_REVIEW` khi chưa có `--allow-needs-review`) |
| `3` | Chưa đăng nhập / lỗi quyền (`401`/`403`) — dừng toàn batch, ưu tiên giữ exit `3` ngay cả khi chap trước đã thành công |
| `4` | Bị từ chối (`400`/`409`/`413`/`422`) hoặc lỗi toàn cục (`503`/`507`), ưu tiên giữ exit `4` |
| `6` | Trạng thái `UNCERTAIN` — ưu tiên cao nhất, dừng toàn batch để đối soát trước khi upload lại |
| `10` | `comiread-cli` báo có bản cập nhật mới (không tự cập nhật) |

## 4. File nguồn & kiểm thử chính

- `tools/kannimy-uploader/src/kannimy_uploader/{__init__,cli,contracts,errors,integrity,ledger,paths,preflight,registry,runner}.py`
- `tools/kannimy-uploader/src/kannimy_uploader/backends/subprocess_runner.py`
- `tools/kannimy-uploader/src/kannimy_uploader/providers/comi_read/{__init__,backend,provider}.py`
- `tools/kannimy-uploader/tests/unit/` (`test_comi_read_backend.py`, `test_isolation_and_contracts.py`, `test_ledger_and_unified_runner.py`, `test_paths_and_subprocess_security.py`, `test_preflight_and_integrity_parity.py`, `test_r1_review_regressions.py`, `test_r2_review_regressions.py`, `test_r3_review_regressions.py`, `test_r4_review_regressions.py`) và `tools/kannimy-uploader/tests/integration/test_comiread_real_pack.py`
- **Tài liệu & Skill liên quan:** [tools/kannimy-uploader/README.md](../../tools/kannimy-uploader/README.md), [external-services.md](../specs/external-services.md), [.agents/skills/kannimy-upload-flow/SKILL.md](../../.agents/skills/kannimy-upload-flow/SKILL.md)
