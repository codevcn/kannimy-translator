# ADR-0010: Hợp đồng nghiệp vụ fail-closed, đối soát trạng thái và vệ sinh bí mật cho Uploader

- **Status:** Accepted
- **Date:** 2026-12-31
- **Relates to:** [ADR-0009](./0009-standalone-uploader-and-comi-read-cli.md)

## Context
Trong quá trình triển khai và rà soát bảo mật/nghiệp vụ 5 vòng cho `tools/kannimy-uploader/` (`KANNIMY-UPLOADER-001`, mức `L5`), các kiểm thử đối kháng cho thấy rủi ro lớn nhất của luồng upload không nằm ở đường chạy thành công, mà ở **các tình huống mơ hồ, mâu thuẫn hoặc dữ liệu hỏng**:

- Checkpoint `NEEDS_REVIEW` có digest rỗng, sai định dạng hoặc dư ký tự xuống dòng cuối chuỗi (`\n`).
- Phản hồi lỗi hoặc biên nhận (`receipt`) từ CLI ngoài chứa thông tin mâu thuẫn (`libraryId` khác đích, `sha256` sai, `ok=true` trên exit lỗi, `exitCode` kiểu `bool`, `jobStatus` rỗng/sai kiểu, thiếu `uploadId` khi `resume`) hoặc mã thoát ngoài hợp đồng (như `137`).
- Đưa `upload_id` lỗi hoặc chứa bí mật (`COMI_INGEST_KEY` / mẫu khóa) vào `argv` của lệnh `resume`, trả về trên các nhánh lỗi sớm (`missing_archive`, `overwrite_mismatch`, `status`), hoặc dùng chuỗi đã che `[REDACTED]` làm ID phiên mới.
- Lệch ranh giới xác thực khi người dùng chỉ định `--server` khác với profile đã lưu.

Nếu các tình huống này bị phân loại nhẹ tay (bỏ qua cảnh báo QA, tự chuyển thành `SESSION_OPEN` để retry, hoặc xóa `.cbz` cache sớm), công cụ có thể upload trùng, ghi đè nhầm thư viện, bỏ sót bản `NEEDS_REVIEW`, làm mất bản archive cần đối soát hoặc rò rỉ khóa truy cập.

## Decision
Bổ sung các bất biến nghiệp vụ bắt buộc sau cho toàn bộ uploader (mở rộng [ADR-0009](./0009-standalone-uploader-and-comi-read-cli.md)):

1. **Không đánh đồng provenance hỏng với checkpoint cũ (`NEEDS_REVIEW`):**
   - Trong `batchctl_*/checkpoint*.json` (hỗ trợ cả `kannimy-batch-checkpoint/1.0` dùng `ordered_chapters` + `output_ns` cấp root và định dạng `chapters` cũ), chỉ bỏ qua mục `NEEDS_REVIEW` khi `artifact_sha256` / `handoff_revision_sha256` là **chuỗi 64 ký tự hex chuẩn tuyệt đối** (`\A[0-9a-fA-F]{64}\Z`, kiểm tra bằng `fullmatch()`, không phân biệt hoa/thường, chặn `\n` cuối chuỗi) và thực sự khác digest hiện hành.
   - Giá trị hiện diện nhưng sai định dạng/rỗng/sai kiểu bắt buộc ném `IntegrityError` (fail-closed); trường vắng mặt/`null` trên mục `NEEDS_REVIEW` hoặc thiếu namespace luôn bị chặn bảo thủ (`NeedsReviewError`). JSON lỗi (`NaN`/`Infinity`, cú pháp hỏng) hoặc xung đột `output_ns` cấp root và cấp chapter luôn fail-closed.

2. **`UNCERTAIN` là chốt chặn cứng — không suy diễn khả năng `resume`:**
   - Mọi kết quả mâu thuẫn hoặc không thể kiểm chứng (sai `libraryId`, sai `sha256`, thiếu/sai `uploadId` khi resume, `ok=true` trên exit lỗi, `exitCode` sai kiểu/mâu thuẫn, `jobStatus` hỏng hoặc `completed` trên exit lỗi, output bị cắt/lỗi UTF-8/JSON lỗi, lỗi ghi ledger cuối, `FAILED_PERMANENT` đã chạm server như `scan_failed`, hoặc `UPLOADING` còn sót do gián đoạn) phải **lưu bền vững `UNCERTAIN`**, **giữ nguyên archive cache** (kể cả với `--no-keep-pack`), **dừng toàn bộ batch với exit `6`** (kể cả với `--continue-on-error`), và **không bao giờ tự động upload/resume lại** ở lần chạy kế tiếp.
   - Cấm hạ cấp `UncertainStateError` thành `SESSION_OPEN` chỉ vì có `upload_id` hoặc `fallback_upload_id`. Chỉ mã lý do tường minh `resumable_session_open` (từ lỗi chuyển tiếp hợp lệ, không mâu thuẫn, mang `upload_id` sạch) mới được phép chuyển sang `SESSION_OPEN`.

3. **Hợp đồng biên nhận và mã thoát bám chặt đặc tả `comiread-cli 0.4.2`:**
   - `exitCode` trong JSON bắt buộc là số nguyên nghiêm ngặt (`type(x) is int`, loại trừ `bool`) và khớp mã thoát tiến trình.
   - Phân biệt rõ `jobStatus` **thực sự vắng mặt** với **hiện diện nhưng `null`/rỗng/sai kiểu** (`dict`/`list`/`int`/`bool`).
   - Ngoại lệ theo hợp đồng `comiread-cli 0.4.2 README §6`: `duplicate` (`exit 5`, `ok=true`, `duplicate=true`, `libraryId` khớp đích, `finalPath` không rỗng) được phép thực sự lược bỏ `jobStatus` và `uploadId` vì bản ghi đã có sẵn trên server; nếu có mặt thì bắt buộc hợp lệ và khớp phiên.
   - Khi `resume` trả `exit 0`, **bắt buộc** có mặt `uploadId` khớp chính xác phiên yêu cầu.
   - Theo `comiread-cli 0.4.2 README §7`, **chỉ `exit 1`** (không có trường mâu thuẫn và kèm `uploadId` sạch hợp lệ) là mã lỗi chuyển tiếp được phép tạo `SESSION_OPEN`. Mọi mã thoát ngoài hợp đồng (như `137`, `-1`, `255`) luôn giữ `UNCERTAIN` (exit `6`).
   - Với `--no-wait-scan`, khi chưa có xác nhận `jobStatus="completed"` thì giữ `SCAN_PENDING`/`UNCERTAIN` và tuyệt đối không xóa archive cache.

4. **Bảo toàn mã lỗi ưu tiên & kết quả các chapter đã xong:**
   - Khi batch dừng giữa chừng (`PARTIAL_FAILURE`), giữ nguyên toàn bộ kết quả chapter đã hoàn tất trong `results[]` và ưu tiên mã thoát theo thứ tự: `6` (`UNCERTAIN`) > `3` (auth/quyền) > `10` (có bản cập nhật CLI) > `4` (từ chối/conflict/503/507) > `2` (tham số/gate) > `1` (lỗi cục bộ).

5. **Ràng buộc đích cho xác thực tự động & URL đích:**
   - Không đọc `COMI_INGEST_KEY` từ `.env` của Kannimy; chỉ allowlist từ môi trường shell riêng cho `comi_read` trên lệnh gọi server và **chỉ gửi khi server đích khớp `serverUrl` của profile đã lưu hoặc biến shell `KANNIMY_COMIREAD_KEY_SERVER`** (không gửi sang lệnh offline `pack`/`config show`).
   - Khi `--server` khác server của profile, **không kế thừa `defaultLibraryId`** — bắt buộc truyền `--target` tường minh.
   - `destination_key` chuẩn hóa `scheme`/`host`/cổng mặc định nhưng **giữ nguyên hoa-thường của đường dẫn URL** và từ chối query/fragment/userinfo.

6. **Không biến bí mật đã che thành ID phiên giả; chặn sớm trên mọi bề mặt:**
   - Cấm dùng `redact_secrets()` để đổi `upload_id` dính bí mật thành chuỗi giả (như `sess-[REDACTED]`) rồi lưu hoặc truyền lại làm ID phiên.
   - `runner.py` tái sử dụng hai hook provider-agnostic tùy chọn (`is_session_id_unsafe`, `redact_for_display`) **ngay sau khi đọc ledger** — trước mọi nhánh xử lý sớm (`UPLOADED`, `DUPLICATE`, `UNCERTAIN`, `CONFLICT`, `FAILED_PERMANENT`, `UPLOADING`, `missing_archive`, `overwrite_mismatch`, `resume`). Khi phát hiện `upload_id` hỏng/dính bí mật: xóa `upload_id=None`, lưu `UNCERTAIN`, trả exit `6`, dừng batch với 0 lệnh gọi từ xa.
   - Lệnh `status` (chỉ đọc) và các nhánh báo lỗi CLI luôn che bí mật hiện hành của provider và ẩn `upload_id` không an toàn mà không tự sửa file ledger trên đĩa.

7. **Tách biệt nghiệm thu offline và kiểm chứng server thật (`UP-01`):**
   - `KANNIMY-UPLOADER-001` được nghiệm thu bằng kiểm thử offline/mocked xuyên lớp (`122 passed`, branch coverage `75%`), real-pack offline với `comiread-cli 0.4.2`, wheel smoke ngoài repo và audit ranh giới file bảo vệ.
   - Kiểm chứng live upload/resume trên server Comi Read thật (`UP-01`) và kiểm chứng dọn cây tiến trình POSIX trên Linux thật nằm ở backlog riêng, chỉ chạy khi người dùng cấp quyền rõ ràng.

## Alternatives Considered
- **Coi digest checkpoint sai định dạng là "checkpoint cũ":** bị loại vì mở đường bỏ qua cảnh báo `NEEDS_REVIEW` khi dữ liệu bị hỏng hoặc có newline thừa.
- **Tự `resume` mọi lỗi không thuộc `0/2/3/4/5/10` nếu có `uploadId`:** bị loại vì mã thoát bất thường (như `137`) hoặc biên nhận mâu thuẫn không đảm bảo tính toàn vẹn của phiên.
- **Che `upload_id` bằng `[REDACTED]` rồi tiếp tục giữ lại trong ledger:** bị loại vì tạo ra mã phiên giả không khớp server và vẫn tiềm ẩn nguy cơ lộ giá trị gốc qua `argv` trước khi nhận phản hồi.
- **Nhân đôi logic bí mật `COMI_INGEST_KEY` trực tiếp vào `runner.py` hoặc `cli.py`:** bị loại để giữ core hoàn toàn độc lập với provider `comi_read`.
- **Chờ live upload (`UP-01`) mới chốt thiết kế offline:** bị loại vì rủi ro thao tác trên server thật trước khi khóa chặt các bất biến an toàn.

## Consequences
- **Lợi ích:** giảm tối đa nguy cơ upload trùng/nhầm thư viện/mất dấu archive/lộ khóa trong các kịch bản lỗi biên; giữ core provider-agnostic trong khi vẫn bám sát hợp đồng thật của `comiread-cli 0.4.2`; mọi nhánh lỗi đều có đường đối soát tường minh.
- **Đánh đổi:** một số tình huống bất thường (mã thoát ngoài contract, `scan_failed`, `UPLOADING` dở dang) sẽ dừng chủ động ở `UNCERTAIN` (exit `6`) và đòi hỏi con người đối soát thay vì tự động thử lại; khi tích hợp phiên bản `comiread-cli` mới hoặc provider mới cần cập nhật hợp đồng mã thoát/biên nhận tương ứng và giữ nguyên các bài kiểm thử xuyên lớp.
- **Theo dõi tiếp:** thực hiện `UP-01` (live upload/resume trên server Comi Read thật khi người dùng duyệt đích) và kiểm chứng POSIX `killpg` trên Linux thật nếu mở rộng đa nền tảng.
