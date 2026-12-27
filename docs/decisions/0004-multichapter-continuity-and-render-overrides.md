# ADR-0004: Continuity nhiều chapter, bảo tồn pixel gốc tường minh & giữ mặc định ổn định

- **Status:** Accepted
- **Date:** 2026-12-27

## Context

Khi mở rộng sang dịch lô 5–10 chapter trong 1 lượt prompt và xử lý các trang khó trên `murcielago` (`chapter_12_5..17`), dự án gặp 4 quyết định thiết kế dài hạn:
1. Truyền ngữ cảnh xưng hô/glossary/tóm tắt giữa các chapter mà không làm bẩn `lore.txt` hoặc copy trực tiếp `handoff/state.json`.
2. Giữ `modal run` hay chuyển sang `modal deploy` cho các lô 5–10 chapter.
3. Giải quyết các hộp chữ nhỏ/chữ bìa/chữ nền trên `murcielago` mà không hạ `min_font_size` toàn chapter dưới `10` và không làm hồi quy chất lượng render/chống va chạm (`FIX004-R2-A01`).
4. Xử lý các cụm thoại vẽ tay bị `detector = "default"` bỏ sót (`ch13 p012`, `p015`, `ch16 p006`) mà không sửa `upstream/` hay thêm heuristic OpenCV rộng gây rủi ro xóa nhầm tranh.

## Decision

- **Hợp đồng continuity bất biến theo chapter (`kannimy-series-continuity/1.0`):** `continuity-export` chỉ ghi độc quyền (`O_CREAT | O_EXCL`) trong đúng namespace của chapter đã hoàn tất QA (`COMPLETED`, không mock/partial, `errors == []`, khớp SHA-256 ảnh dịch và revision handoff). `prepare --continuity` xác minh lại toàn bộ nguồn trên disk, phát hiện thiếu chương bằng `Decimal`, bao rào `story_summary` trong `<UNTRUSTED_REFERENCE_DATA>`. Điều phối lô dùng `kannimy-use` với checkpoint nhẹ tại `output/<first_chapter>/batchctl_<batch_id>/checkpoint.json`; không tự sửa `lore.txt`.
- **Giữ `modal run` (không chuyển `modal deploy`):** cân bằng chi phí và độ đơn giản cho các đợt chạy theo lô không liên tục (`scaledown_window = 60`, `min_containers = 0`).
- **Giữ `min_font_size = 10` & `overflow_policy = "error"`, bổ sung cơ chế tường minh ở CPU (`TR-07` Phần A):** fallback đo hộp mực thực tế (`render_compact_ink_aware_layer`), mở rộng khoảng trắng đồng nhất bảo thủ kiểm chứng trên cả ảnh gốc lẫn `clean/`, opt-in `preserve_source` qua `kannimy-render-overrides/1.0` có audit SHA-256, và lệnh CPU-only `reuse-vision` (`incremental_gpu_cost_usd: 0.0`).
- **Không sửa `upstream/`, không mở rộng heuristic rộng cho `ENG` trước khi có bằng chứng:** giữ `configs/default.toml` ở `text_threshold = 0.50`, `box_threshold = 0.70` (chưa đổi mặc định toàn cục). Loại `--detector ctd` trên `murcielago` vẽ tay; cung cấp hướng opt-in `--text-threshold 0.35 --box-threshold 0.50` (kèm kẹp biên `bbox_xyxy`/`polygons` về `[0, width]×[0, height]` trong `pipeline_worker.py`).

## Alternatives Considered

- **Hạ `--min-font-size` xuống `6`–`7` toàn chapter:** Làm chữ khó đọc trên mọi bóng thoại khác chỉ vì vài vùng tín dụng/đốm nhiễu cục bộ.
- **Bật thẳng `find_missed_speech_bubble_candidates()` cho `ENG`:** Đo trên `132` trang `murcielago` sinh `136` ứng viên (>1/trang, dính cả trang bìa `ch12_5/p001`); kết hợp regex `[A-Za-z0-9]` có rủi ro cao xóa nhầm nét vẽ qua `_recover_bubble_ink_mask()`.
- **Sửa trực tiếp `upstream/manga-image-translator/`:** Thư mục này nằm trong `.gitignore` và pin cứng tại `UPSTREAM_COMMIT`; sửa trực tiếp không được lưu trong repo Kannimy và không xử lý được điểm yếu trọng số `detect-20241225.ckpt`.
- **Chuyển `modal run` sang `modal deploy`:** Giảm một phần cold-start/lifecycle nhưng tăng gánh nặng quản trị app triển khai và rủi ro chi phí nền không cần thiết cho tần suất dùng hiện tại.

## Consequences

- **Lợi ích:** Nối chuỗi nhiều chapter an toàn và truy vết được; giữ độ đọc tốt ở `min_font_size = 10`; tái sử dụng artifact vision miễn phí GPU; sửa được thoại vẽ tay `ENG` qua cờ CLI sẵn có mà không đụng lõi nhận diện/inpaint.
- **Đánh đổi:** Ngưỡng `0.35 / 0.50` có thể bắt thêm một ít chữ nền/báo/biển tường (xử lý gọn bằng `preserve_source` tường minh); một số lỗi lẻ (gộp ngang 2 cột `p012-r006`, viền bóng gai `TR-01`) tiếp tục theo dõi tại [../roadmap.md](../roadmap.md).
