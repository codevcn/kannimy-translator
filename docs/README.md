# Mục lục Tài liệu (`docs/`)

Cấu trúc tài liệu 2 lớp theo chuẩn `project-docs-organization`, tách rõ **tài liệu sống** (sự thật hiện hành) và **tài liệu lưu trữ lịch sử**.

## 1. Tài liệu sống (Living Documentation — Source of Truth)

- **Tổng quan & bắt đầu nhanh:** [../README.md](../README.md)
- **Quy tắc cho AI Agent:** [../AGENTS.md](../AGENTS.md)
- **Lộ trình & backlog:** [roadmap.md](./roadmap.md)
- **Hướng dẫn kiểm thử:** [testing.md](./testing.md)
- **Giấy phép & nguồn gốc bên thứ ba:** [../THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md), [../LICENSE](../LICENSE)

### Đặc tả tính năng (`docs/features/`)

| Tài liệu | Phạm vi |
| :--- | :--- |
| [translation-pipeline.md](./features/translation-pipeline.md) | Pipeline dịch & render tiếng Việt (`validate`, `status`, `vision`, `reuse-vision`, `prepare`, `submit`, `resume`, `kaggle-collect`, `continuity-export`, `fonts`), cấu hình GPU, font tùy chỉnh, handoff, continuity nhiều chapter và OCR/detection |
| [crawler.md](./features/crawler.md) | Crawler đa nguồn độc lập (`mangadex`, `webtoons`, `comix`), hợp đồng provider, exit codes, guard bảo mật và ranh giới `AGPL-3.0` |
| [upload-flow.md](./features/upload-flow.md) | Uploader độc lập dạng plugin (`tools/kannimy-uploader/`), Unified Upload Flow, Pre-Upload Gate fail-closed, ledger nguyên tử & tích hợp `comiread-cli >= 0.4.2` |

### Quyết định kiến trúc (`docs/decisions/`)

Xem bảng chỉ mục và template tại [decisions/README.md](./decisions/README.md).

### Đặc tả kỹ thuật (`docs/specs/`)

| Tài liệu | Phạm vi |
| :--- | :--- |
| [external-services.md](./specs/external-services.md) | SSOT các dịch vụ bên ngoài (Modal, Kaggle, Hugging Face, MangaDex API/OAuth, Webtoons/Comix, Comi Read / `comiread-cli`, kho model/build), ranh giới credential và phụ thuộc không dùng trực tiếp |
| [lore-txt-format.md](./specs/lore-txt-format.md) | Đặc tả cấu trúc tối ưu, ràng buộc checker, ngân sách context và quy trình biên soạn `lore.txt` đa thể loại cho AI Agent |

### Hướng dẫn bảo trì (`docs/guides/`)

| Tài liệu | Phạm vi |
| :--- | :--- |
| [documentation-map.md](./guides/documentation-map.md) | Bản đồ định tuyến `No-Doc / Fix / Update / Scale`, bảng loại thay đổi → file SSOT cần đồng bộ, quy tắc chống phình và checklist trước khi hoàn tất |

### Tài liệu cục bộ giữ nguyên vị trí (Package-local & Tool-required)

- [../tools/kannimy-crawler/README.md](../tools/kannimy-crawler/README.md) — README gói crawler độc lập
- [../tools/kannimy-uploader/README.md](../tools/kannimy-uploader/README.md) — README gói uploader độc lập
- [../assets/vi_pack/README.md](../assets/vi_pack/README.md) — Danh mục và SHA-256 gói tri thức tiếng Việt
- Project Skills (`.agents/skills/`):
  - [kannimy-crawl-flow](../.agents/skills/kannimy-crawl-flow/SKILL.md) (`v2.2.0`) — luồng cào truyện đa nguồn
  - [kannimy-series-check](../.agents/skills/kannimy-series-check/SKILL.md) (`v1.2.0`) — kiểm tra độ đầy đủ kỹ thuật, cover, metadata & lore trước khi dịch
  - [kannimy-translate-flow](../.agents/skills/kannimy-translate-flow/SKILL.md) (`v1.3.1`) — luồng dịch & render sau khi có folder truyện
  - [kannimy-upload-flow](../.agents/skills/kannimy-upload-flow/SKILL.md) (`v1.2.0`) — upload tùy chọn bản dịch hoàn chỉnh lên dịch vụ ngoài (mặc định Comi Read)
  - [kannimy-add-text-font](../.agents/skills/kannimy-add-text-font/SKILL.md) (`v1.1.0`) — thêm/kiểm tra/đổi/xóa font tùy chỉnh `.ttf`/`.otf` cho người dùng (văn phong non-tech)
  - [kannimy-use](../.agents/skills/kannimy-use/SKILL.md) (`v1.1.0`) — orchestrator đầu cuối (crawl → translate → upload tùy chọn, đơn hoặc nhiều chapter)
  - [kannimy-user-guide](../.agents/skills/kannimy-user-guide/SKILL.md) (`v1.3.0`) — cẩm nang hướng dẫn người dùng cuối (non-tech) & vai trò từng skill

## 2. Tài liệu lưu trữ lịch sử (`docs/archive/` — Reference Only)

Xem ghi chú tại [archive/README.md](./archive/README.md).

| Tài liệu | Ngày lưu trữ | Ghi chú |
| :--- | :--- | :--- |
| `archive/master-initial-prompt.md` *(local-only, gitignored)* | 2026-12-26 | Prompt khởi tạo ban đầu (`MASTER_INITIAL_PROMPT.md` cũ); giữ local, không đưa lên repo public |
| [archive/kannimy-crawler-v2-spec.md](./archive/kannimy-crawler-v2-spec.md) | 2026-12-26 | Đặc tả thiết kế & kế hoạch milestone M0–M4 của `TASK-KANNIMY-CRAWLER-V2` (đã `APPROVED` Round 4/6) |
| [archive/fix-murcielago-ocr-v3-report.md](./archive/fix-murcielago-ocr-v3-report.md) | 2026-12-26 | Báo cáo điều tra & kiểm chứng OCR Fix 1 & Fix 2 trên `murcielago/chapter_09` (`modal_v3`) |
