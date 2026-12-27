# Pipeline Dịch & Render Tiếng Việt (`translation-pipeline`)

> **Áp dụng cho:** `src/kannimy/` (`kannimy` `v0.2.0`, upstream `manga-image-translator` commit `35bb0de1effe55e795188c072655808dad1b14c7`)
> **ADR liên quan:** [ADR-0001](../decisions/0001-upstream-flow-and-local-agent-handoff.md), [ADR-0002](../decisions/0002-gpu-providers-and-precision-policy.md)

## 1. Hành vi hiện hành

- Chuyển đổi truyện tranh đã tải sẵn theo chuẩn `kannimy-series/1.0` / `kannimy-chapter/1.0` sang tiếng Việt (`VIN`) qua 7 lệnh CLI: `validate`, `status`, `vision`, `prepare`, `submit`, `resume`, `kaggle-collect` (`python -m kannimy.cli`).
- **`chapters/` bất biến:** toàn bộ artifact tạm, `input_snapshot.json`, `vision_meta.json`, `regions.json`, `clean/`, `handoff/`, `effective_reading_order.json`, `translated/`, `compare/`, `test_report.json` đều ghi trong `output/<chapter>/[output-ns/]`.
- **Gộp Detection + OCR + Inpaint trong 1 lượt GPU** (mặc định `one_pass`; có tùy chọn `--two-pass`). Vùng nền phẳng được xử lý bằng OpenCV (`flat_background`), chỉ gửi vùng phức tạp sang `lama_large_512px`.
- **Dịch tuần tự qua Local Agent (`antigravity_handoff`):** chia chunk theo ranh giới hội thoại (`chunk_target_size = 40`), khóa xưng hô xuyên chunk qua `handoff/state.json`, kiểm tra 1-to-1 nghiêm ngặt theo `region_id` (`kannimy-translation-response/1.0`). Hỗ trợ sửa lời văn chunk đã nộp bằng `submit --replace --request-id <id>` (dùng file revision bất biến trong `handoff/revisions/` + atomic flip `state.json`, cấm đổi `pronoun_updates`/`semantic_continuations`).
- **Render thuần CPU (`resume`):** không bao giờ gọi lại GPU; dùng `Be Vietnam Pro` (`SIL OFL 1.1`), hỗ trợ xoay chữ dọc 90°, OBB/polygon-aware `safe_rect`, bỏ `stroke_w` dư trên nền tối đồng nhất, và tùy chọn xuất ảnh đối chiếu 3 cột (`--compare`).

## 2. Hợp đồng, Cấu hình & Giới hạn

- **Ngôn ngữ nguồn v1 (`configs/default.toml`):** `JPN`, `CHS`, `CHT`, `ENG`, `KOR` → `VIN`. Hiện mới live-test GPU trên `ENG` và `KOR`; `JPN`/`CHS`/`CHT` mới có unit test.
- **Font & tràn chữ (`configs/default.toml` & `assets/fonts/registry.json`):** `default_font_id = "be_vietnam_pro"`, `normalize_nfc = true`, `hyphenate = false`, `min_font_size = 10`, `max_font_size = 64`, `overflow_policy = "error"` (không tự động cắt chữ âm thầm).
- **GPU providers:**
  - `configs/modal.toml`: Modal L4 (`app_name = "kannimy-vision"`, `volume_name = "kannimy-models"`), `lama = "bf16"`, auto-batching `max_batch_pages = 24`, `max_batch_bytes = 40 MiB`, `allow_auto_fallback = false`. Từ chối ghi đè namespace Modal đã hoàn tất trước khi chạm `input_snapshot.json`.
  - `configs/kaggle.toml`: Kaggle `GPU T4 x2` (Kaggle đã ngừng P100 từ `2026-09-15`; worker ghim `CUDA_VISIBLE_DEVICES=0`), `lama = "fp32"` bắt buộc (T4 không hỗ trợ `BF16` native). `KaggleGpuProvider` parse chặt `KernelWorkerStatus.*`, pre-flight chặn ghi đè kernel chung khi đang `QUEUED`/`RUNNING`, tách timeout 2 pha (`queue_timeout_s = 600`, `run_timeout_s = 1800`, giữ `batch_timeout_s` làm fallback), log heartbeat ra `stderr`, retry lỗi CLI trạng thái (`status_cli_error_retries = 3`), hỗ trợ thu hồi kết quả chạy muộn qua `kaggle-collect` (chỉ nhận khi khớp `job_id` + fingerprint + SHA-256; `--mark-failed` khi muốn đồng bộ job đã hủy/lỗi). `workers/kaggle_worker.py` tự dùng `--find-links` nếu có `wheels/*.whl` trong `kannimy-vision-cache`.
  - `_jobs_ledger.json`: khi rơi vào `UNCERTAIN` (`GpuUncertainStateError`), `registry.py` lưu thêm `error` (và `last_status` nếu provider cung cấp) để truy vết nguyên nhân timeout.
  - `mock`: chạy offline phục vụ kiểm thử.
- **OCR retry & guard:** đa ngôn ngữ có `expand=2..4px`, script validator, budget `5`/trang, truyền `needs_review`; bản vá mới nhất (Fix 1 & Fix 2 cho `ENG` chữ đơn hẹp đứng và viền gợn sát biên — xem [báo cáo lưu trữ](../archive/fix-murcielago-ocr-v3-report.md)). Guard bỏ qua số trang fail-closed khi `zones=[]`.
- **Kiểm thử gần nhất:** `pytest` trên Windows Python `3.12.0` đạt `122 passed, 1 warning` (gồm `tests/unit/test_kaggle_lifecycle.py`; warning duy nhất là `DeprecationWarning` từ `google/protobuf`).
- **Tồn đọng & billing:** `[billing].gpu_rate_usd_per_s` chưa đặt trong `configs/modal.toml` (nên `estimated_cost_usd` trả `null`); các hạng mục chất lượng/layout P2 theo dõi tại [roadmap.md](../roadmap.md).
- **Hướng dẫn vận hành AI Agent:** xem [.agents/skills/kannimy-translate-flow/SKILL.md](../../.agents/skills/kannimy-translate-flow/SKILL.md).

## 3. File nguồn & kiểm thử chính

- `src/kannimy/cli.py`, `src/kannimy/pipeline.py`, `src/kannimy/workspace.py`, `src/kannimy/contracts.py`, `src/kannimy/config.py`
- `src/kannimy/vision/{detection,ocr,flat_background,inpainting,precision,reading_layout,regions,pipeline_worker,upstream_bridge}.py`
- `src/kannimy/local_agent/{strict_validator,characters,chunking,glossary,vi_pack,registry,base}.py` và `src/kannimy/local_agent/adapters/antigravity_handoff.py`
- `src/kannimy/providers/gpu/{base,registry,modal_provider,kaggle_provider,mock_provider}.py`
- `src/kannimy/rendering/{font_registry,layout,renderer}.py`, `src/kannimy/reporting/compare.py`
- `assets/vi_pack/` (`master_vi_rules.md`, `native_vi_phrasing.md`), `assets/fonts/registry.json`
- `configs/{default,modal,kaggle}.toml`, `configs/models.lock.json`
- `tests/unit/test_m1_foundation.py`, `tests/unit/test_m8_fix004.py` (cùng toàn bộ `tests/`)
