# Kannimy Vietnamese Localization Pack (`assets/vi_pack/`)

Gói này chứa các quy tắc dịch tiếng Việt và cơ sở tri thức phrasing `VI-*` được nạp trực tiếp bởi `src/kannimy/local_agent/` (`GPL-3.0-only`).

---

## 1. Danh mục file & SHA-256

| File | Kích thước | SHA-256 | Vai trò |
| :--- | ---: | :--- | :--- |
| `master_vi_rules.md` | 13,096 B | `F9D68D759322194A3D3F6812733B599E85BFAEF8614BFA338F24F6C697CA669A` | **Bản chuẩn dùng cho Kannimy** (`kannimy-vi-rules/v1.0`, **§1–20**). Trình nạp `vi_pack.py` chặn mọi file có mục §21–22 hoặc thiếu bất kỳ mục nào trong §1–20. |
| `native_vi_phrasing.md` | 14,215 B | `9A9D06767260A815D2155D80825A184D71D44D3F93249C4B3AA18442C0F35029` | Cơ sở tri thức `kannimy-native-vi-knowledge/v1.0` gồm **30 rule `VI-*`** (`VI-PRONOUN-001..010`, `VI-ANGER-001..005`, `VI-ROMANCE-001..005`, `VI-ROYAL-001..005`, `VI-SFX-001..005`). |
| `lore_template.txt` | 928 B | `F8933DA6EE77A567E9B20A238281F34F06AD7755509E2FA6C5085EAACB341DE5` | Mẫu `lore.txt` sạch theo chuẩn `kannimy`. |

*(Hash đầy đủ có thể kiểm tra lại bằng `Get-FileHash -Algorithm SHA256`.)*

---

## 2. Thứ tự ưu tiên dịch (trích từ `master_vi_rules.md` §20)

`Source meaning > Story/scene context > Character relationships > Glossary > Master Prompt principles > Retrieved knowledge > General style`

Nếu `native_vi_phrasing.md` thiếu, rỗng, hỏng hoặc không khớp tag (`MISSING` / `EMPTY` / `INVALID` / `NO_RELEVANT_ENTRIES`), hệ thống **phải tiếp tục dịch bình thường** bằng `master_vi_rules.md`, tuyệt đối không crash job.

---

## 3. Lưu ý font tiếng Việt

Không phân phối font Windows độc quyền (`arial.ttf`, `tahoma.ttf`). Lưu ý `comic.ttf` (Comic Sans MS) **chỉ phủ 0.378 tiếng Việt** (thiếu `ơ`, `ư`, `Ơ`, `Ư`). Khi render tiếng Việt trong Kannimy, dùng font mã nguồn mở `SIL OFL 1.1` đã kiểm chứng đủ glyph NFC tiếng Việt qua `assets/fonts/registry.json` (mặc định: `Be Vietnam Pro`).
