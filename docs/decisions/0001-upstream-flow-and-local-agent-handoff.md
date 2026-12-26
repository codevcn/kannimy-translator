# ADR-0001: Theo luồng `manga-image-translator` upstream & dịch qua Local Agent file-handoff

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

Máy local là Windows CPU-only (iGPU tích hợp, không eGPU), không phù hợp chạy detection/OCR/inpainting nặng hay LLM local lớn. Đồng thời dự án đã có bộ quy tắc dịch tiếng Việt và tri thức `VI-*` kiểm chứng sẵn (`MIT`), trong khi `zyddnys/manga-image-translator` (`GPL-3.0-only`) xử lý thị giác mạnh nhưng `--save-text`/`--load-text` gốc chỉ dùng mảng JSON trần dễ lệch index khi thiếu/thừa bóng thoại.

## Decision

- Bám theo luồng xử lý thị giác của `upstream/manga-image-translator/` (pin tại commit `35bb0de1effe55e795188c072655808dad1b14c7`, giữ nguyên không sửa upstream).
- Đóng gói riêng tri thức & quy tắc tiếng Việt `MIT` tại `assets/vi_pack/` (`master_vi_rules.md` §1–20, `native_vi_phrasing.md`), gộp một chiều vào repo `GPL-3.0-only`.
- Gộp `Detect + OCR + Inpaint` (lọc nền phẳng bằng OpenCV trước, vùng phức tạp sang `lama_large_512px`) vào 1 lượt GPU xuất `clean/` + `regions.json` có `region_id` ổn định (`p001-r001`...).
- Tách phần dịch sang Local AI Agent (`local_agent/adapters/antigravity_handoff.py`) dùng file-handoff JSON tuần tự + `strict_validator.py` (ánh xạ 1-to-1 theo `region_id`, cấm prose rác/lệch index).
- Render tiếng Việt hoàn toàn trên CPU local (`Be Vietnam Pro`, `SIL OFL 1.1`), giữ `chapters/` bất biến.

## Alternatives Considered

- **Mang nguyên kiến trúc `ComicIR` / DAG cache / MCP server từ `kannan-translator`:** Quá phức tạp, trái mục tiêu bám gọn luồng `manga-image-translator`.
- **Chạy LLM dịch trực tiếp trên GPU cloud:** Tốn thêm chi phí GPU/VRAM và cold start; tách sang local agent giúp GPU tắt ngay sau khi inpaint xong.
- **Dùng `--save-text`/`--load-text` gốc của upstream:** Thiếu ID ổn định, rủi ro lệch dòng nghiêm trọng.

## Consequences

- **Lợi ích:** GPU chỉ chạy phần thị giác (scale-to-zero), chi phí thấp, render/re-translate lặp lại miễn phí trên CPU, mở rộng được adapter agent khác (`codex_cli`, `generic_cmd`) mà không sửa core.
- **Đánh đổi:** Cần bước handoff trung gian (`prepare`/`submit`/`resume`) và strict validation cho response từ agent.
- **Theo dõi:** Xem các mục adapter tương lai và live-test `JPN`/`CHS`/`CHT` tại [../roadmap.md](../roadmap.md).
