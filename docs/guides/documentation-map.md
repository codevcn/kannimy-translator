# Bản đồ Tài liệu & Quy trình Bảo trì (`docs/guides/documentation-map.md`)

> **Đối tượng:** Người đóng góp và AI coding agent.
> **Mục đích:** Một nguồn định tuyến duy nhất (SSOT) trả lời *có cần sửa tài liệu không*, *sửa đúng file nào*, và *giữ gọn thế nào* cho repo đa gói `kannimy-translator` (`kannimy`, `kannimy-crawler`, `kannimy-uploader`, `7` Project Skills).
> **Lưu ý:** Repo chưa có `CHANGELOG.md`, `PRIVACY.md`, `SECURITY.md`, `docs/vision.md` hay script tự động kiểm tra độ lệch (`Tier 3`). Không tạo stub rỗng hoặc dẫn link tới các file chưa tồn tại.

## 1. Phân loại thay đổi trước tiên

Chọn mức cao nhất áp dụng cho tác vụ:

| Mức | Ví dụ | Tài liệu cần cập nhật |
| :--- | :--- | :--- |
| **No-Doc** | Refactor nội bộ, format, sửa lỗi chính tả comment, chỉnh test không đổi hành vi/API/cấu hình | **Không.** Bỏ qua cập nhật tài liệu sống. |
| **Fix (Patch)** | Sửa bug, sửa crash, sửa lệch tài liệu nhỏ, sửa help text CLI | Chỉ sửa tài liệu SSOT nếu hành vi/mô tả đang ghi bị sai hoặc thiếu. |
| **Update (Feature)** | Thêm/đổi hành vi, lệnh CLI, cờ, biến env, cấu hình, bump phiên bản gói/skill, thêm/đổi test/marker, hoàn tất mục backlog | Cập nhật đúng hàng tương ứng ở Mục 2 và đóng mục đã xong trong `docs/roadmap.md`. |
| **Scale (Architecture)** | Thêm gói/module/provider mới, đổi schema/hợp đồng dữ liệu, đổi ranh giới bất biến/bảo mật, quyết định kiến trúc lớn | Mọi mục của **Update** + ADR mới trong `docs/decisions/` + cập nhật `PROJECT_CONTEXT.md` (+ `AGENTS.md` nếu là ranh giới bắt buộc); cân nhắc tách `docs/features/<slug>.md` mới. |

## 2. Loại thay đổi → File SSOT cần cập nhật

Chỉ sửa đúng hàng bị tác động. Dẫn link sang file SSOT thay vì sao chép nội dung qua lại.

| Thứ vừa thay đổi | File SSOT cần đồng bộ |
| :--- | :--- |
| **Hành vi / module engine dịch** (`src/kannimy/`, `workers/`) | [docs/features/translation-pipeline.md](../features/translation-pipeline.md); nếu thêm/bỏ module cấp thư mục → [PROJECT_CONTEXT.md](../../PROJECT_CONTEXT.md) (Mục 3.1) |
| **Hành vi / provider crawler** (`tools/kannimy-crawler/`) | [docs/features/crawler.md](../features/crawler.md); nếu thêm/đổi provider → `.agents/skills/kannimy-crawl-flow/SKILL.md` + `references/providers/<site>.md` và [PROJECT_CONTEXT.md](../../PROJECT_CONTEXT.md) |
| **Hành vi / provider uploader** (`tools/kannimy-uploader/`) | [docs/features/upload-flow.md](../features/upload-flow.md); nếu đổi luồng dùng → `.agents/skills/kannimy-upload-flow/SKILL.md` và [PROJECT_CONTEXT.md](../../PROJECT_CONTEXT.md) |
| **Hợp đồng dữ liệu / `schema_version`** (`contracts.py`, `kannimy_crawler/contracts.py`, `continuity.py`, `overrides.py`, uploader contracts) | `docs/features/<slug>.md` tương ứng, reference CLI của skill liên quan, và [PROJECT_CONTEXT.md](../../PROJECT_CONTEXT.md) (Mục 4) |
| **Biến môi trường / cấu hình TOML / lockfile** (`configs/*.toml`, `.env.example`, `requirements/*.lock.txt`, `configs/models.lock.json`) | File cấu hình/lockfile gốc, `.env.example` (chỉ tên biến), `docs/features/<slug>.md` nếu đổi mặc định/giới hạn. Chỉ sửa [docs/specs/external-services.md](../specs/external-services.md) khi đổi dịch vụ, auth, chi phí/quota hoặc biên dữ liệu gửi ra ngoài (bump version dependency thường lệ trong lockfile không cần sửa doc) |
| **Lệnh CLI / cờ / exit code** | Bảng đầy đủ đặt tại reference của skill tương ứng (`SCHEMA_AND_CLI.md`, `HANDOFF_AND_OPTIONS.md`) hoặc README gói; `PROJECT_CONTEXT.md` (Mục 5.1) chỉ giữ danh sách tên lệnh — **không** chép cả bảng cờ |
| **Dịch vụ ngoài / binary tách rời** (`modal`, `kaggle`, `huggingface`, `mangadex`, `manga-downloader`, `comiread-cli`) | [docs/specs/external-services.md](../specs/external-services.md) (tách required / optional / không dùng trực tiếp; **không** ghi secrets, username cá nhân hoặc đường dẫn máy riêng) |
| **Cơ chế nạp/kiểm `lore.txt` hoặc `check_series_completeness.py`** | [docs/specs/lore-txt-format.md](../specs/lore-txt-format.md) |
| **Tri thức dịch tiếng Việt** (`assets/vi_pack/`) | `assets/vi_pack/README.md` (đồng bộ SHA-256 khi file nguồn thay đổi) |
| **Bump phiên bản gói `kannimy`** | Lockstep: `pyproject.toml`, `src/kannimy/__init__.py`, [README.md](../../README.md), [PROJECT_CONTEXT.md](../../PROJECT_CONTEXT.md), [docs/features/translation-pipeline.md](../features/translation-pipeline.md) (và `docs/roadmap.md` nếu chốt milestone mới) |
| **Bump phiên bản gói `kannimy-crawler`** | Lockstep: `tools/kannimy-crawler/pyproject.toml`, [PROJECT_CONTEXT.md](../../PROJECT_CONTEXT.md), [docs/features/crawler.md](../features/crawler.md) (và `docs/roadmap.md` nếu chốt milestone mới; `__init__.py` hiện không khai báo `__version__`) |
| **Bump phiên bản gói `kannimy-uploader`** | Lockstep: `tools/kannimy-uploader/pyproject.toml`, `tools/kannimy-uploader/src/kannimy_uploader/__init__.py`, [PROJECT_CONTEXT.md](../../PROJECT_CONTEXT.md), [docs/features/upload-flow.md](../features/upload-flow.md) (và `docs/roadmap.md` nếu chốt milestone mới) |
| **Bump phiên bản / quy trình Project Skill** (`.agents/skills/*/SKILL.md`) | `SKILL.md` (kèm `references/*.md` bị ảnh hưởng), [docs/README.md](../README.md), `docs/roadmap.md` nếu là mốc chính, và `PROJECT_CONTEXT.md` (Mục 5.2, nơi nào có ghi version inline như `kannimy-translate-flow`) |
| **Thêm / đổi tên / xóa test, marker hoặc factory** | [docs/testing.md](../testing.md) — **không** liệt kê tay danh sách `test_*.py` trong `docs/features/*.md` hay `PROJECT_CONTEXT.md` |
| **Quyết định kiến trúc lớn / đổi ranh giới bất biến** | ADR mới `docs/decisions/NNNN-<slug>.md` + chỉ mục [docs/decisions/README.md](../decisions/README.md) + [PROJECT_CONTEXT.md](../../PROJECT_CONTEXT.md) (Mục 8) + [AGENTS.md](../../AGENTS.md) (nếu là ranh giới bắt buộc) |
| **Backlog / câu hỏi thiết kế mở / hoàn tất milestone** | [docs/roadmap.md](../roadmap.md) |
| **Tài liệu mới ở `docs/`** (spec, feature, guide) | Đăng ký 1 dòng vào [docs/README.md](../README.md) (và [README.md](../../README.md) nếu là đặc tả cốt lõi người dùng/dev hay mở) |
| **Kế hoạch cũ / báo cáo PoC / bản vá theo mốc thời gian** | Đưa vào `docs/archive/` kèm archive banner + cập nhật `docs/archive/README.md` và mục **Tài liệu lưu trữ** trong [docs/README.md](../README.md) |

## 3. Quy tắc chống phình & mở rộng theo loại tài liệu

- **`PROJECT_CONTEXT.md`:** *Thay thế tại chỗ, không nối đuôi.* Chỉ giữ bản đồ kiến trúc, module, schema, tên lệnh CLI, bất biến và giới hạn kiểm chứng lớn; không chép changelog, số pass từng lượt test hay tiểu tiết heuristic (`px`, `%` ngưỡng nội bộ).
- **`AGENTS.md`:** Giữ thật ngắn: ranh giới bất biến, lệnh chuẩn, danh sách skill, giới hạn kiểm chứng chính và con trỏ về bản đồ này.
- **`docs/features/*.md`:** Sửa tại chỗ khi mở rộng năng lực hiện có; tách `<slug>.md` mới khi hình thành subsystem độc lập (module/hợp đồng/bất biến riêng) hoặc khi file hiện tại khó quét. Không biến feature doc thành nhật ký chạy test nhiều đời.
- **`.agents/skills/*/references/*.md`:** Giữ đúng trách nhiệm từng file (`SCHEMA_AND_CLI.md` chỉ mô tả CLI/schema; `TROUBLESHOOTING.md` / `HANDOFF_AND_OPTIONS.md` chỉ viết triệu chứng → hành động; `providers/*.md` chỉ ghi đặc thù provider).
- **`docs/decisions/` (ADR):** Bất biến — không xóa hay ghi đè ADR `Accepted`. Khi đổi hướng, tạo ADR mới và cập nhật trạng thái ADR cũ thành `Superseded by ADR-XXXX`.
- **`docs/roadmap.md`:** Mỗi mốc hoàn tất tự đứng độc lập, không viết tham chiếu chéo rườm rà giữa các dòng; xóa/chuyển mục khỏi bảng backlog khi hoàn tất.
- **`docs/specs/*.md`:** Dẫn link sang file cấu hình/lockfile/ADR gốc thay vì sao chép nguyên bảng dài.
- **Đường dẫn bất biến / không tự ý sửa:** `upstream/manga-image-translator/` (pin commit `35bb0de1effe55e795188c072655808dad1b14c7`), các module protected liệt kê tại [AGENTS.md](../../AGENTS.md), `LICENSE` và `THIRD_PARTY_NOTICES.md` ở root, thư mục `chapters/` trong dữ liệu truyện và các output namespace đã chốt.

## 4. Checklist ngắn trước khi hoàn tất tác vụ

1. Kiểm tra mọi relative Markdown link trong các file vừa tạo/sửa đều trỏ tới file tồn tại (bỏ qua `upstream/`, `archive/`, `.git/`).
2. Xác nhận không có secrets, nội dung `.env`, token, username cá nhân, đường dẫn máy riêng hoặc số liệu/trạng thái chưa kiểm chứng.
3. Nêu trung thực giới hạn kiểm chứng local (ví dụ: test GPU/cloud/live upload chưa chạy, hoặc chỉ chạy subset unit test).
4. Kiểm tra `git diff --stat` chỉ chứa đúng các file phục vụ tác vụ hiện tại.
