# ADR-0006: Quản lý font cá nhân cô lập, bảo toàn `Be Vietnam Pro` & mượn 7 dấu câu hiếm

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

Người dùng muốn dùng font truyện tranh riêng (`.ttf`/`.otf`) thay cho font mặc định khi vẽ thoại tiếng Việt. Tuy nhiên, thực tế triển khai lộ ra 3 vấn đề cốt lõi:
1. Ghi font cá nhân thẳng vào `assets/fonts/` hoặc gói wheel đã cài sẽ làm bẩn repo, mất font khi nâng cấp bản cài và gây rủi ro hỏng font mặc định duy nhất.
2. Nhiều font truyện tranh Việt hóa thực tế (ví dụ `000_WildWords2_TB_Roman.ttf`) phủ đủ 100% chữ cái có dấu tiếng Việt, chữ số và dấu câu ASCII cơ bản (`211/211`), nhưng lại thiếu 1–2 dấu câu hiếm như `—` (`U+2014`) hoặc `–` (`U+2013`). Quy tắc cũ đòi hỏi đủ `218/218` ký tự nên loại oan các font tốt này.
3. Nếu nới lỏng kiểm tra hoặc cho phép bỏ qua SHA-256 trên font dự phòng/font cá nhân, lỗi mất dấu, glyph rỗng (tofu), biến dạng bố cục hoặc file bị sửa đổi có thể lọt âm thầm vào ảnh dịch.

## Decision

- **Kho lưu cô lập theo người dùng (`kannimy fonts`):** Lưu font cá nhân ngoài repo/wheel theo chuẩn HĐH (override qua `KANNIMY_USER_FONTS_DIR`), đồng bộ ghi bằng `registry.lock`, kiểm định chặt file tĩnh `.ttf`/`.otf` (`<=32 MiB`, chặn symlink/reparse trước khi normalize `..`, khớp magic bytes ↔ bảng outline `glyf`/`CFF`, từ chối variable font `fvar`, kiểm tra giới hạn `cmap`), lưu content-addressed (`<weight>-<sha12><ext>`) và commit `registry.json` nguyên tử. Khi `add` bị từ chối: không ghi đè, giữ `be_vietnam_pro` nếu chưa có font cá nhân nào hoặc giữ nguyên font cá nhân đang hoạt động ổn định.
- **Luôn giữ `be_vietnam_pro` làm font dự phòng an toàn không thể xóa/ghi đè:** CLI (`remove`/`add`) và `FontRegistry` chặn xóa hoặc ghi đè `builtin_font_ids` (`be_vietnam_pro`). Khi `registry.json` cá nhân hỏng, thiếu weight hoặc lệch hash ở bất kỳ weight nào, `default_font_id` tự rơi về `be_vietnam_pro` kèm `fallback_notice` / `metadata.font_fallback_notice`.
- **Bắt buộc xác minh SHA-256 64-hex không thể tắt (`verify_sha256=False` không áp dụng cho `user` và `be_vietnam_pro`):** `verify_and_read_font_bytes()` luôn kiểm tra hash và đọc exact bytes **trước** khi phân tích `cmap`, mở Pillow hoặc chọn fallback (kể cả nhánh fallback toàn vùng và `load_pillow_font()` trực tiếp). Lỗi `OSError`/thiếu/sai hash/`PermissionError` trên font dự phòng tại `verify`/`add` trả `builtin_fallback_unavailable` kèm `warnings: []`, `borrowed_from_font_id: null` và giữ nguyên trạng thái cũ.
- **Chỉ cho mượn nhóm 7 dấu câu truyện tranh hiếm (`BORROWABLE_COMIC_PUNCT`: `… — – “ ” ‘ ’`):** Giữ bắt buộc 100% `REQUIRED_VIETNAMESE_CHARSET` (`211` ký tự chữ Việt/dấu thanh/chữ số/ASCII cơ bản) và giữ nguyên `FontCoverageReport.passed` nghiêm ngặt trên đủ `218` ký tự. Với 7 dấu câu hiếm bị thiếu hoặc có trong `cmap` nhưng render rỗng/tofu, Kannimy tự tách run mượn đúng dấu thiếu từ `be_vietnam_pro` ở **cùng `font_size`**, căn **baseline** theo `primary_ascent - run_ascent`, và vẽ **2 pass stroke → fill** khi `stroke_w > 0` (phủ cả bố cục thẳng, `safe_rect`, `OBB`, dọc `90°`, `compact`; ghi `metadata.font_borrowed_chars`).

## Alternatives Considered

- **Nới lỏng độ phủ chữ cái tiếng Việt hoặc cho phép mượn cả chữ có dấu:** Gây tình trạng "chữ nọ font kia" ngay trong cùng một từ/bóng thoại, phá hỏng thẩm mỹ truyện tranh và che giấu font lỗi.
- **Đổi cứng `—`/`–` thành dấu gạch ngang ASCII `-`:** Làm thay đổi nội dung văn bản dịch và mất phân biệt ngữ nghĩa gạch ngang dài/ngắn tiếng Việt, không đáp ứng mong muốn giữ nguyên dấu chuẩn từ `Be Vietnam Pro`.
- **Tự co tỷ lệ `cap-height` ngay từ phiên bản đầu:** Phức tạp hơn và dễ gây lệch độ dày nét ở các cỡ chữ nhỏ (`10–14px`); chọn cùng `font_size` + căn baseline để kiểm chứng trực quan trước (đã kiểm chứng hài hòa trên ảnh đối chiếu nền sáng và nền tối có viền stroke).
- **Cho phép chỉ nới gate ở `user_fonts.py` mà giữ `ensure_text_supported()` toàn vùng:** Thiếu 1 dấu `—` sẽ khiến cả bóng thoại bị đổi sang `Be Vietnam Pro` thay vì chỉ mượn riêng dấu `—`.

## Consequences

- **Lợi ích:** Các font truyện tranh Việt hóa đẹp chỉ thiếu vài dấu câu hiếm vẫn dùng được an toàn và đồng nhất nét; `be_vietnam_pro` luôn là lưới an toàn không bị xóa hay sửa lén; không phát sinh phụ thuộc runtime mới (`fontTools` chỉ dùng trong test). (`KANNIMY-CUSTOM-FONTS-001` `APPROVED` R4/6; `KANNIMY-CUSTOM-FONTS-BORROW-001` `APPROVED` R3/6.)
- **Đánh đổi:** Dấu `—`/`–` mượn từ `Be Vietnam Pro` có thể rộng hơn một chút so với chữ hẹp của một số font comic (đã chấp nhận ở v1; có thể xem xét cân tỷ lệ ở bản sau nếu thực tế đọc cần). Cần tiếp tục giữ nguyên `assets/fonts/be-vietnam-pro/` trong bản đóng gói. Chi tiết hành vi sống xem tại [../features/translation-pipeline.md](../features/translation-pipeline.md).
