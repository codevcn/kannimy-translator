# ADR-0002: Modal L4 (`bf16`) làm GPU chính, Kaggle T4 (`fp32`) dự phòng, cấm auto-fallback

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

Pipeline cần GPU cloud cho Detection, OCR và LaMa inpainting, nhưng ngân sách hạn chế và khác biệt phần cứng giữa Modal L4 (hỗ trợ `BF16` native) và Kaggle T4 (không hỗ trợ `BF16` native). Ngoài ra, nếu tự động fallback sang provider khác sau khi batch 1 đã chạy GPU thì dễ gây trùng chi phí và trộn artifact không nhất quán.

## Decision

- Dùng **Modal L4** (`configs/modal.toml`, `app_name = "kannimy-vision"`, `volume_name = "kannimy-models"`, `lama = "bf16"`) làm GPU provider chính với auto-batching (`max_batch_pages = 24`, `max_batch_bytes = 40 MiB`).
- Dùng **Kaggle T4** (`configs/kaggle.toml`, `gpu_count = 1`, `lama = "fp32"` bắt buộc) làm phương án dự phòng chạy batch.
- Đặt `allow_auto_fallback = false` — không tự chuyển provider khi lỗi; mọi lượt chạy cloud GPU cần được người dùng chấp thuận và dùng `--output-ns` riêng.
- Cô lập credentials trong `.env` theo allowlist từng provider; không forward chéo token giữa Modal/Kaggle/Hugging Face.

## Alternatives Considered

- **Dùng `fp16`/`bf16` đồng nhất trên cả T4:** Upstream tự chuyển `fp16 → bf16` trên nhánh LaMa, dễ sai số/lỗi trên T4 không hỗ trợ `BF16`.
- **Auto-fallback sang Kaggle khi Modal lỗi giữa chừng:** Có thể kích hoạt 2 phiên GPU cho cùng chapter và phá tính truy vết chi phí/precision.
- **Các nền tảng inference-only (Groq, Cloudflare Workers AI, ZeroGPU):** Không chạy được custom CV pipeline hoặc quota quá hẹp.

## Consequences

- **Lợi ích:** Tối ưu chi phí và tốc độ trên L4, an toàn số học trên T4, minh bạch chi phí theo từng `--output-ns`.
- **Đánh đổi:** Người dùng phải chủ động chọn provider khác nếu một bên gặp sự cố.
- **Theo dõi:** Cấu hình `[billing].gpu_rate_usd_per_s` trong `configs/modal.toml` (xem [../roadmap.md](../roadmap.md)).
