# Kannimy Vietnamese Localization Pack (`assets/vi_pack/`)

Gói này đóng gói riêng các **thế mạnh dịch tiếng Việt** được trích xuất từ `D:\D-Personal\projects-ver-later\comic-translator\kannan-translator` (giấy phép `MIT`) để tích hợp vào **kannimy** (luồng `zyddnys/manga-image-translator`, giấy phép `GPL-3.0-only`).

> **Lưu ý giấy phép:** `kannan-translator` là `MIT`, `manga-image-translator` là `GPL-3.0-only` (trừ `pip-modules/mit-renderer` là `MIT`). Việc gộp code `MIT` của Kannan vào bản fork `GPL-3.0` hợp lệ một chiều (giữ dùng cá nhân hoặc phân phối theo `GPL-3.0`).

---

## 1. Danh mục file đóng gói & SHA-256

### Tài liệu quy tắc & tri thức tiếng Việt (nạp trực tiếp)
| File | Kích thước | SHA-256 | Vai trò |
| :--- | ---: | :--- | :--- |
| `master_vi_rules.md` | 12,542 B | `E2DA730466AD4C0AD2C470388D80DF15E321DC455A0D7E7DBD76FB3886ABD14B` | **Bản chuẩn dùng cho Kannimy.** Tách từ `master_v1.md` **§1–20**, đổi header sang `kannimy-vi-rules/v1.0`, chỉnh mục 7 để không khóa vào JSON schema riêng của Kannan, và **đã cắt bỏ §21–22**. |
| `master_v1_original.md` | 14,711 B | `1246701AE521DC6A3AAFF646DC656B5ED46B5F4AD3096961BC348AC919D38813` | Bản gốc nguyên vẹn từ `prompts/translation/master_v1.md` (chỉ để đối chiếu/audit). **KHÔNG** nạp trực tiếp §21–22 vào prompt của Kannimy. |
| `native_vi_phrasing.md` | 14,224 B | `080100F9A90293327CD01C6214B1E19F3918C321E4D5B3648F0111960E34EEA7` | Bản gốc nguyên vẹn từ `knowledge/native_vi_phrasing.md` gồm **30 rule `VI-*`** (`VI-PRONOUN-001..010`, `VI-ANGER-001..005`, `VI-ROMANCE-001..005`, `VI-ROYAL-001..005`, `VI-SFX-001..005`). |
| `lore_template.txt` | — | — | Mẫu `lore.txt` sạch theo chuẩn `kannimy` (tương ứng cấu trúc thư mục truyện test). |

### Module Python tham khảo (`reference_modules/`)
Được sao chép **nguyên bản** từ `src/kannan/translation/` để AI Agent đọc hiểu logic đã kiểm chứng rồi chuyển thể gọn sang `local_agent/` (không mang `ComicIR` vào):

| File | Nguồn trong `kannan-translator` | SHA-256 | Điểm giá trị cần giữ | Import `kannan.*` cần gỡ khi chuyển thể |
| :--- | :--- | :--- | :--- | :--- |
| `knowledge_models.py` | `src/kannan/translation/knowledge/models.py` | `4B00CD6076E459243AC4414DD22D4AAD33689B052100DB8AB01414AD80B897DF` | 5 trạng thái KB (`AVAILABLE`, `EMPTY`, `MISSING`, `INVALID`, `NO_RELEVANT_ENTRIES`) + Pydantic models. | Không có |
| `knowledge_loader.py` | `src/kannan/translation/knowledge/loader.py` | `159D2780B354448508ED4AA479BC99DFCE45B7D3D8A7F8758EA8A98FF49C864B` | Parser markdown `VI-*`, fallback không văng lỗi, tính `revision_sha256`. | `kannan.translation.knowledge.models` |
| `knowledge_index.py` | `src/kannan/translation/knowledge/index.py` | `521E3A6CD49B0B818BA67525205A06C20D5CD7AF6A83E9849E49C8503D6D00DE` | Inverted index theo ID / category / tag. | `kannan.translation.knowledge.models` |
| `knowledge_retriever.py` | `src/kannan/translation/knowledge/retriever.py` | `DA5F1FF707A0B03AFEB157EE7FBA043A090A80D2678A38A4ED0190284C76D263` | Chấm điểm tag/category/content, tự fallback khi thiếu KB. | `kannan.translation.knowledge.{index,loader,models}` |
| `prompt_loader.py` | `src/kannan/translation/prompts/loader.py` | `E62B40602F2FEE9D2D2199CD4862F6810F36E99A3F4499D21D1846E64ED9EEC5` | Nạp prompt + version + SHA-256. (Đổi đường dẫn ứng viên sang `assets/vi_pack/master_vi_rules.md`.) | Không có |
| `characters.py` | `src/kannan/translation/characters.py` | `3B8A6C59486F0607705CFEA2DA00B45063A2F5AF96E2AD156145FAB1951867E4` | `PronounRelationshipRegistry` có hướng (`speaker -> listener`), `RECIPROCAL_PRONOUN_MAP`, transition guard có lý do hợp lệ & audit history. | `kannan.comic_ir.models` (chỉ dùng trong `ingest_documents` — bỏ đi!), `kannan.translation.contracts` |
| `glossary.py` | `src/kannan/translation/glossary.py` | `E8BFA6D325D512783930714C285C2DF5316C53242F60CE38ECC4476D160F537B` | `GlossaryManager` giữ thuật ngữ cố định ưu tiên hơn phong cách chung. | `kannan.translation.contracts` |
| `strict_validator.py` | `src/kannan/translation/validation.py` | `884A4D34FC4F23DC60D8D0B52B7DDD82CDFED2CA8705074DA8A2DCCE7AEA5FB3` | `StrictTranslationValidator`: 0 missing, 0 unknown, 0 duplicate, chặn prose rác & sai kiểu, cấm map theo index mảng. | `kannan.translation.contracts` |
| `chunking.py` | `src/kannan/translation/chunking.py` | `75BF4FE3B17AED587F44AC411404AC172BE039493D90D90D9BA9C1F17AD4078C` | `DialogueBoundaryChunker` (tách theo chuyển trang/caption, phạt cắt giữa lời thoại xen kẽ) + `ChunkStatePropagator` (truyền xưng hô đã khóa + 3 bóng thoại đuôi chunk trước). | `kannan.translation.{base,characters,contracts,validation}` |

*(Ghi chú: hash đầy đủ có thể tự kiểm tra lại bằng `Get-FileHash`.)*

---

## 2. Những thứ CỐ Ý KHÔNG ĐÓNG GÓI từ Kannan

- **Không mang kiến trúc Kannan:** `ComicIR`, DAG cache, Flow 2 pause/resume, MCP server 14 tools, Editorial `<1s` patch layer, `kannan_crawler`, `modal_app/` cũ.
- **Không mang §21–22 của `master_v1.md`:** schema `kannan-translation-request/1.0` và `kannan-translation-response/1.0` không phù hợp trực tiếp với adapter của `manga-image-translator` / `local_agent`.
- **Không copy font Windows bản quyền:** `assets/fonts/arial.ttf` và `assets/fonts/tahoma.ttf` của Kannan là font độc quyền Windows (`redistributable: false`). Đồng thời lưu ý `comic.ttf` (Comic Sans MS) **chỉ phủ 0.378 tiếng Việt** (thiếu `ơ`, `ư`, `Ơ`, `Ư`). Khi render tiếng Việt trong Kannimy, hãy dùng font mã nguồn mở `SIL OFL` (ví dụ họ Noto Sans / Be Vietnam Pro / Patrick Hand / Nunito đã kiểm chứng đủ glyph NFC tiếng Việt).

---

## 3. Thứ tự ưu tiên dịch (trích từ `master_vi_rules.md` §20)

`Source meaning > Story/scene context > Character relationships > Glossary > Master Prompt principles > Retrieved knowledge > General style`

Nếu `native_vi_phrasing.md` thiếu, rỗng, hỏng hoặc không khớp tag (`MISSING` / `EMPTY` / `INVALID` / `NO_RELEVANT_ENTRIES`), hệ thống **phải tiếp tục dịch bình thường** bằng `master_vi_rules.md`, tuyệt đối không crash job.
