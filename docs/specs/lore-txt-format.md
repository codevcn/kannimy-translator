# Đặc tả `lore.txt` cho AI Agent (`lore-txt-format`)

> **Phạm vi:** Chuẩn biên soạn `<series_dir>/lore.txt` làm ngữ cảnh dịch tiếng Việt (`VIN`) cho mọi bộ truyện trong `kannimy-translator`.
> **Liên quan:** [translation-pipeline.md](../features/translation-pipeline.md) · [external-services.md](./external-services.md) · [ADR-0004](../decisions/0004-multichapter-continuity-and-render-overrides.md) · [assets/vi_pack/README.md](../../assets/vi_pack/README.md) · [docs/README.md](../README.md)

Mô tả đúng hành vi thực tế của repo (không giả định parser chưa tồn tại). `lore.txt` không giao thoa với `tools/kannimy-uploader/` hay dịch vụ upload ngoài.

## 1. Cơ chế thực thi & phân vai nguồn

```mermaid
flowchart LR
  L["lore.txt"] --> W["load_lore_text()"] --> J["*_request.json"]
  W --> M["*_prompt.md (&lt;UNTRUSTED_REFERENCE_DATA&gt;)"]
  J --> A["AI Agent (đọc cả 2 / chunk)"]
  M --> A
  A --> V["strict_validator.py"] --> S["handoff/state.json"]
```

| Cơ chế / Nguồn | Engine xử lý? | Hành vi thực tế |
| :--- | :---: | :--- |
| Đọc `lore.txt` ([workspace.py](../../src/kannimy/workspace.py)) | **Có** | Đọc raw UTF-8 NFC; không strip `#`, không bỏ dòng trống, không truncate, không parse. |
| Handoff ([antigravity_handoff.py](../../src/kannimy/local_agent/adapters/antigravity_handoff.py)) | **Có** | Nhúng nguyên văn vào cả `*_request.json` và `*_prompt.md`. Theo [kannimy-translate-flow](../../.agents/skills/kannimy-translate-flow/SKILL.md) (Rule 6), Agent đọc cả 2 ⇒ **đọc lặp 2×/chunk**. Sửa `lore.txt` sau `prepare` không cập nhật request cũ. |
| Cách ly dữ liệu ([contract.py](../../src/kannimy/local_agent/contract.py)) | **Giảm thiểu** | Bọc `<UNTRUSTED_REFERENCE_DATA label="lore_txt">` và escape thẻ đóng; giúp giảm rủi ro prompt injection, **không phải** hàng rào tuyệt đối. |
| GPU cloud ([external-services.md](./external-services.md)) | **Có** | Không gửi lên Modal/Kaggle; tuy nhiên vẫn có thể đi qua dịch vụ AI mà local agent sử dụng. |
| `series.json` | **Có** | Metadata gốc (`tags`, `description`...). Không copy synopsis dài sang `lore.txt`. |
| `lore.txt` | **Tham khảo** | Vai vế, alias, giọng từng người, xưng hô phi mặc định, glossary tham chiếu và phong cách chung. |
| `glossary.json` (`--glossary`) | **Có điều kiện** | Nạp `request.glossary`, kế thừa & kiểm xung đột khi merge ([glossary.py](../../src/kannimy/local_agent/glossary.py)). Không parse từ `lore.txt`; `strict_validator.py` không kiểm bản dịch theo glossary. Tách file khi cần nhất quán/continuity (dù ít mục); không bảo đảm giảm token nếu vẫn nhúng mỗi chunk. |
| `continuity.json` (`--continuity`) | **Có điều kiện** | Nạp `pronoun_state`, `glossary`, `story_summary` (`<= 1500` ký tự) ([characters.py](../../src/kannimy/local_agent/characters.py)). `lore.txt` không tự seed `locked_pronouns`. |
| [master_vi_rules.md](../../assets/vi_pack/master_vi_rules.md) | **Có** | Luật dịch Việt dùng chung (`§1–20`). Không lặp lại trong `lore.txt`. |
| [native_vi_phrasing.md](../../assets/vi_pack/native_vi_phrasing.md) | **Có điều kiện** | Truy xuất theo `series.json.tags` ([retriever.py](../../src/kannimy/local_agent/knowledge/retriever.py)). Sửa `tags` trong `lore.txt` không đổi kết quả; khi trả `NO_RELEVANT_ENTRIES`, `§2` và `§5` cung cấp ngữ cảnh giọng điệu đặc thù của bộ truyện. |

## 2. Hợp đồng & ngân sách kích thước

- **Engine cưỡng chế:** file thường tại `<series_dir>/lore.txt` (không symlink/reparse), đọc được UTF-8 (normalize NFC); `strict_validator.py` chỉ kiểm JSON 1-to-1 theo `region_id`, schema, khóa trùng, chuỗi không rỗng.
- **Checker ([check_series_completeness.py](../../.agents/skills/kannimy-series-check/scripts/check_series_completeness.py)) kiểm:** nhận diện template qua `## 1.` kèm `- Thể loại / Tags:` hoặc `- Tóm tắt:` (thiếu → `LORE_FREEFORM`); `§1` rỗng tags/summary → `INCOMPLETE`; `§2..§5` rỗng → `optional_notes` (lên `INCOMPLETE` với `--strict-lore`); dòng `- ` kết thúc bằng `:` và hai dòng rỗng `- Phong cách hội thoại:` / `- Lưu ý khác:` tính là trống. **`READY` / `0 lore issues` chỉ xác nhận cấu trúc**, không chứng minh lore đúng ngữ nghĩa.
- **Quy ước biên soạn (code không chặn cứng):** UTF-8 NFC + LF (`\n`), tối đa 1 dòng trống giữa các mục, không comment `# FORMAT` hay placeholder `<...>`, không triple backtick.
- **Ranh giới an toàn:** *cho phép* quy ước dịch (tên riêng, xưng hô, sắc thái, *"giữ X"*, *"không dịch thành Y"*); *cấm* thẻ đóng `</UNTRUSTED_REFERENCE_DATA>` hoặc mệnh lệnh phá system rules, đổi schema, chạy lệnh, sửa file ngoài phạm vi.

| Quy mô truyện | Mục tiêu mềm `lore.txt` (LF) | Đọc lặp 2×/chunk (chưa tính JSON escape) |
| :--- | :---: | :--- |
| Oneshot / ngắn | `<= 2 KB` | 1 chunk: `<= 4 KB` · 5 chunk: `<= 20 KB` |
| Series tiêu chuẩn | `2–5 KB` *(không ép sàn)* | 1 chunk: `4–10 KB` · 5 chunk: `20–50 KB` · 10 chunk: `40–100 KB` |
| Series dài nhiều arc | `5–8 KB` | 1 chunk: `10–16 KB` · 5 chunk: `50–80 KB` · 10 chunk: `100–160 KB` |
| `> 10 KB` | *Cảnh báo loãng context* | Cắt comment, gộp mặc định xưng hô, bỏ NPC phụ |

## 3. Đặc tả 5 mục (`## 1.` → `## 5.`)

Giữ số `1..5` trên tiêu đề cấp 2.

### `## 1. Tổng quan`
`- Tên gốc:` (1 dòng) · `- Tên hiển thị:` (bỏ nếu trùng `Tên gốc`) · `- Thể loại / Tags:` (ngắn, để pass checker; retriever vẫn đọc `series.json.tags`) · `- Tóm tắt:` 1–2 câu tiếng Việt (bối cảnh, xung đột, sắc thái; không copy dài từ `series.json`).

### `## 2. Nhân vật chính` *(hoặc nhân vật cần nhận diện trong phạm vi dịch)*
`- <pronoun_key> | <Tên chuẩn> | <Giới, vai trò> | Giọng: <từ khóa riêng> | Alias: <nếu có> | Lưu ý: <nếu cần>`
- Chỉ điền `Alias:` / `Lưu ý:` khi có ích; không gắn alias mơ hồ dùng chung (như họ chung) cho 1 người.
- **`pronoun_key` (quy ước cho file mới, không phải ràng buộc cứng của registry):** duy nhất, ổn định, **lowercase ASCII `snake_case`** (`mika`, `dieu_ly`, `rei_kagawa`). Tên chuẩn giữ dấu/chính tả; alias không dùng thay key. **Series đã có `continuity.json`:** giữ nguyên key cũ, không tự đổi sang `snake_case`.
- Ghi `Lưu ý:` khi trùng họ, ngoại hình trung tính/giả trang, danh tính kép hoặc thiếu dữ kiện (`Chưa rõ`, cấm bịa). Dùng `###` khi dễ đọc hơn (không đặt ngưỡng cứng). `Giọng:` chỉ ghi cá tính từng người, không lặp lại ở `§5`.

### `## 3. Quy tắc xưng hô 2 chiều`
- Dòng 1 chốt đúng 1 `Khóa pronoun_updates:` khớp `§2` (`PronounRelationshipRegistry` tra cứu exact lowercase, không resolve alias).
- Dòng 2 (`Mặc định:`): gom cặp trung tính vào 1 dòng. Không dùng `|` trong giá trị (dùng dấu phẩy/`hoặc`), không dùng ngôi thứ ba (`hắn`) làm cách gọi trực tiếp, đúng thứ tự `xưng / gọi` (`tớ / cậu`, không đảo `cậu / tớ`).
- Chỉ liệt kê cặp phi mặc định/nhạy cảm vai vế theo hướng `speaker -> listener` (tránh `↔`), đặt ngoại lệ riêng **ngay cạnh cặp**:
  `- <speaker_key> -> <listener_key> | <xưng> / <gọi> | <ngữ cảnh & ngoại lệ riêng>`
- **Ổn định vs tạm thời:** chỉ gửi `pronoun_updates` khi xác lập/đổi quan hệ **ổn định lâu dài**; biến thể trêu chọc, tức giận, cải trang, công vụ, hồi tưởng **không** ghi đè `pronoun_state`. Nếu `lore.txt` mâu thuẫn `locked_pronouns` từ continuity: không tự ghi đè state, đối soát nguyên nhân trước.
- **Thời gian & Anti-spoil:** chỉ ghi quan hệ đang hiệu lực (tránh nhồi twist endgame vào chap đầu); arc mới ghi `[từ chap X]` tách bạch thời điểm cảnh (flashback). Giữa batch dùng `continuity-export` → `prepare --continuity`, không sửa tay `lore.txt`.
- `Ngoại lệ:` cuối mục chỉ giữ quy tắc áp dụng toàn truyện.

### `## 4. Thuật ngữ & tên riêng (Glossary)`
`- <Từ gốc / biến thể> -> <Tiếng Việt chuẩn> | <cố định hoặc theo ngữ cảnh>`
Phân biệt thuật ngữ cố định (tổ chức, địa danh, cấp bậc, biến thể chính tả) với danh xưng phụ thuộc ngữ cảnh. Không có thuật ngữ riêng thì giữ tối thiểu 1 dòng quy tắc tên riêng để pass `--strict-lore`.

### `## 5. Giọng điệu & lưu ý thêm`
- `- Phong cách hội thoại:` chỉ mô tả **phong cách chung toàn truyện** (không khí, khẩu ngữ/vùng miền, ngưỡng từ mạnh/slang), không lặp `Giọng:` từng nhân vật ở `§2`.
- `- Lưu ý khác:` SFX đặc trưng, chơi chữ, lược đại từ khi nguồn mơ hồ, mật độ chữ khung thoại. Không lặp `master_vi_rules.md`.

## 4. Tình huống đặc thù đa thể loại

| Tình huống | Cách ghi tối thiểu (không thêm mục thứ 6) |
| :--- | :--- |
| Đổi POV / người kể | Tách quy ước giọng kể & độc thoại nội tâm ở `§5`. |
| Đa nhân cách / thân phận kép | 1 danh tính ổn định = 1 key; tách key riêng chỉ khi có nhân cách/quan hệ độc lập, kèm `Lưu ý:`. |
| Tuyển tập / không có MC cố định | Liệt kê nhân vật cần nhận diện trong phạm vi đang dịch ở `§2`. |
| Series 100+ chương | Tách mốc xuất hiện `[từ chap X]` khỏi thời điểm cảnh (flashback); chỉ giữ nhân vật đang hoạt động. |
| Webtoon / 4-koma | Ghi ưu tiên cực gọn ở `§5`, không lược bỏ nghĩa cốt lõi/phủ định. |
| Nhiều biến thể tên nguồn | Gộp biến thể thực sự xuất hiện về tên chuẩn ở `§4` (hoặc `Alias:` cho 1 nhân vật). |
| Sửa `lore.txt` sau `prepare` | Handoff cũ không tự cập nhật; chỉ lượt `prepare` mới nạp bản mới. |

## 5. Khung mẫu copy-paste (Universal Skeleton)

Thay toàn bộ `<...>` và xóa nhãn tùy chọn (`Alias:`, `Lưu ý:`, `Tên hiển thị:`) nếu không dùng.

```text
## 1. Tổng quan
- Tên gốc: <Tên nguyên tác>
- Tên hiển thị: <Bỏ dòng này nếu trùng Tên gốc>
- Thể loại / Tags: <Tag 1, Tag 2>
- Tóm tắt: <1-2 câu: bối cảnh, xung đột chính, sắc thái.>

## 2. Nhân vật chính
- <pronoun_key> | <Tên chuẩn> | <Giới, vai trò> | Giọng: <từ khóa riêng> | Alias: <nếu có> | Lưu ý: <nếu dễ nhầm>

## 3. Quy tắc xưng hô 2 chiều
- Khóa pronoun_updates: lowercase ASCII snake_case (hoặc giữ nguyên key continuity hiện hữu) theo mục 2.
- Mặc định: <Quy tắc chung; dùng dấu phẩy hoặc "hoặc", đúng thứ tự xưng / gọi.>
- <speaker_key> -> <listener_key> | <xưng> / <gọi> | <ngữ cảnh & ngoại lệ riêng của cặp>
- Ngoại lệ: <Quy tắc áp dụng toàn truyện; chỉ gửi pronoun_updates khi xác lập hoặc thay đổi quan hệ xưng hô ổn định lâu dài, không cập nhật state vì biến thể tạm thời.>

## 4. Thuật ngữ & tên riêng (Glossary)
- <Thuật ngữ / biến thể gốc> -> <Tiếng Việt chuẩn> | <cố định hoặc theo ngữ cảnh>

## 5. Giọng điệu & lưu ý thêm
- Phong cách hội thoại: <Không khí chung, khẩu ngữ, ngưỡng từ mạnh/slang toàn truyện.>
- Lưu ý khác: <SFX, chơi chữ, lược chủ ngữ khi mơ hồ, mật độ thoại nếu cần.>
```

---

## 6. Ví dụ rút gọn đa thể loại (giả tưởng, trung lập)

### 6.1. Học đường / Slice-of-life / Romance hiện đại

```text
## 1. Tổng quan
- Tên gốc: Harukaze Notes
- Thể loại / Tags: Slice of Life, Romance, School Life
- Tóm tắt: Hai nữ sinh CLB nhiếp ảnh làm thân qua các buổi chụp ảnh sau giờ học. Nhẹ nhàng, đời thường, có chút hài hước vụng về.

## 2. Nhân vật chính
- mika | Mika Aoyama | Nữ, năm 2, chủ nhiệm CLB | Giọng: thẳng, hay trêu, ấm áp
- sora | Sora Tanabe | Nữ, năm 1, thành viên mới | Giọng: rụt rè, lịch sự, nội tâm nhiều
- ken | Ken Morita | Nam, năm 2, bạn cùng lớp Mika | Giọng: lầy, ngắn gọn, thoải mái

## 3. Quy tắc xưng hô 2 chiều
- Khóa pronoun_updates: lowercase ASCII snake_case theo mục 2 (mika, sora, ken).
- Mặc định: học sinh cùng khối dùng "tớ / cậu"; với giáo viên dùng "em / thầy hoặc cô".
- sora -> mika | em / chị | khóa dưới; hồi tưởng trước khi vào CLB dùng "em / đàn chị"
- mika -> sora | chị / em
- ken -> mika | tớ / cậu | khi trêu thân thiết tạm dùng "tao / mày" (không ghi pronoun_updates)
- mika -> ken | tớ / cậu | tương ứng như trên
- Ngoại lệ: chỉ gửi pronoun_updates khi xác lập hoặc thay đổi quan hệ xưng hô ổn định lâu dài; không cập nhật state vì biến thể tạm thời.

## 4. Thuật ngữ & tên riêng (Glossary)
- Photo Club -> CLB Nhiếp ảnh | cố định
- -senpai -> anh hoặc chị | danh xưng theo ngữ cảnh, bỏ hậu tố cứng; giữ nguyên tên riêng

## 5. Giọng điệu & lưu ý thêm
- Phong cách hội thoại: khẩu ngữ học đường tự nhiên; không dùng chửi thề hay slang mạng quá lố.
- Lưu ý khác: SFX máy ảnh và không gian tĩnh giữ gọn ("Tách.", "Xào xạc...").
```

### 6.2. Cổ trang / Hoàng thất / Fantasy

```text
## 1. Tổng quan
- Tên gốc: Ngọc Môn Lệnh
- Thể loại / Tags: Historical, Fantasy, Drama, Action
- Tóm tắt: Nữ cận vệ bị lưu đày quay về kinh thành phò tá tam hoàng tử giữa cuộc tranh đoạt ngai vàng. Trang nghiêm, giàu không khí cung đình và âm mưu.

## 2. Nhân vật chính
### Triều đình & hộ vệ
- dieu_ly | Diệu Ly | Nữ, cận vệ ám vệ | Giọng: trầm, dứt khoát, kính cẩn
- huyen_lam | Huyền Lâm | Nam, tam hoàng tử | Giọng: điềm đạm, ẩn ý, uy nghiêm
- thai_hanh | Thái Hành | Nam, đại tướng quân | Giọng: hào sảng, thẳng, ngắn | Lưu ý: không phải thân tộc của huyen_lam

## 3. Quy tắc xưng hô 2 chiều
- Khóa pronoun_updates: lowercase ASCII snake_case theo mục 2 (dieu_ly, huyen_lam, thai_hanh).
- Mặc định: quan lại hoặc dân thường ngang vai dùng "ta / ngươi" khi đối địch, "tôi / ngài" khi giữ lễ.
- dieu_ly -> huyen_lam | thuộc hạ / điện hạ | công vụ; riêng tư vẫn giữ lễ trừ khi đổi quan hệ ổn định
- huyen_lam -> dieu_ly | ta / ngươi | ra lệnh; lúc dịu giọng có thể gọi tên riêng
- thai_hanh -> huyen_lam | thần / điện hạ
- huyen_lam -> thai_hanh | ta / tướng quân
- Ngoại lệ: quan thần và cung nhân trước hoàng đế thường dùng "thần / bệ hạ" (hoàng đế dùng "trẫm / khanh"); người ngoài triều hoặc thân tộc tùy thân phận thực tế.

## 4. Thuật ngữ & tên riêng (Glossary)
- Jade Gate -> Ngọc Môn Quan | địa danh biên ải, cố định
- Shadow Guard -> Ám vệ | cố định, không đổi thành "sát thủ"
- Crown Prince -> Thái tử | phân biệt với "điện hạ" (danh xưng theo ngữ cảnh)

## 5. Giọng điệu & lưu ý thêm
- Phong cách hội thoại: cổ phong trang trọng nhưng dễ đọc, không nhồi Hán-Việt tối nghĩa; chiến trận ngắn và đanh thép.
- Lưu ý khác: tên chiêu thức và chức tước dài ưu tiên gọn vừa bóng thoại.
```

### 6.3. Hành động / Điều tra / Dark Comedy

```text
## 1. Tổng quan
- Tên gốc: Night Ledger
- Thể loại / Tags: Action, Mystery, Comedy, Crime
- Tóm tắt: Điều tra viên tư nhân lập dị cùng thực tập sinh phá các vụ án kỳ quái trong thành phố cảng. Đan xen đấu trí, bạo lực và hài đen.

## 2. Nhân vật chính
- rei_kagawa | Rei Kagawa | Nữ, điều tra viên chính | Giọng: cà khịa, tự tin, sắc | Alias: Rei, Kagawa
- nao_ishida | Nao Ishida | Nữ, thực tập sinh hỗ trợ | Giọng: nghiêm túc, hơi luống cuống, thật thà | Alias: Nao
- kenji_sato | Kenji Sato | Nam, thanh tra phụ trách | Giọng: cộc cằn, thực tế, ít nói | Lưu ý: trùng họ Sato với haru_sato, không tự suy diễn khi nguồn chỉ gọi "Sato"
- haru_sato | Haru Sato | Nữ, chuyên viên pháp y | Giọng: điềm tĩnh, lạnh | Lưu ý: trùng họ Sato với kenji_sato, chưa rõ quan hệ gia đình

## 3. Quy tắc xưng hô 2 chiều
- Khóa pronoun_updates: lowercase ASCII snake_case theo mục 2 (ví dụ: rei_kagawa -> nao_ishida).
- Mặc định: người lớn chưa thân dùng "tôi / anh, cô hoặc ông"; đối đầu căng thẳng mới chuyển "tao / mày" (tạm thời, không ghi pronoun_updates).
- rei_kagawa -> nao_ishida | chị / em | hồi tưởng thời mới lập văn phòng chưa áp quan hệ này
- nao_ishida -> rei_kagawa | em / chị
- kenji_sato -> rei_kagawa | tôi / cô | đồng nghiệp bất đắc dĩ
- rei_kagawa -> kenji_sato | tôi / thanh tra | khi trêu tạm dùng "tôi / ông"
- Ngoại lệ: chỉ gửi pronoun_updates khi xác lập hoặc thay đổi quan hệ xưng hô ổn định lâu dài; không cập nhật state vì biến thể tạm thời.

## 4. Thuật ngữ & tên riêng (Glossary)
- Port District 4 -> Quận Cảng 4 | cố định
- Harbor Watch -> Đội Tuần Cảng | cố định
- Kagawa / Kagava -> Kagawa | gộp biến thể chính tả về tên chuẩn
- Danh xưng -> giữ họ tên hoặc chuyển chức danh tự nhiên (thanh tra, bác sĩ pháp y) theo ngữ cảnh

## 5. Giọng điệu & lưu ý thêm
- Phong cách hội thoại: nhịp nhanh, khẩu ngữ hiện đại sắc gọn; cho phép chửi thề mức vừa phải khi đối đầu hoặc bị dồn ép.
- Lưu ý khác: lược chủ ngữ tự nhiên trong câu hỏi ngắn; SFX súng/va chạm/còi xe giữ gọn giàu sức gợi ("Đoàng!", "Rầm!", "Két...").
```

---

## 7. Quy trình & checklist kiểm định (AI Agent tự rà trước khi chốt)

1. Đọc `series.json` (`title`, `tags`, `description`), phạm vi chapter sắp dịch và `lore.txt` sẵn có (giữ nguyên các lựa chọn người dùng đã chốt). Kiểm tra nhanh `tags` so với [native_vi_phrasing.md](../../assets/vi_pack/native_vi_phrasing.md) — nếu dễ rơi `NO_RELEVANT_ENTRIES`, đầu tư kỹ `§5`.
2. Soạn `§1..§5` đúng bảng ngân sách tại mục 2, rồi chạy:
   ```powershell
   python .agents/skills/kannimy-series-check/scripts/check_series_completeness.py "<series_dir>" --strict-lore --json
   ```
3. Tự kiểm:
   - [ ] Đúng 5 tiêu đề `## 1.`..`## 5.`, UTF-8 NFC + LF, không symlink/reparse, không comment `# FORMAT` hay placeholder `<...>`.
   - [ ] `§1` có tags & tóm tắt 1–2 câu không rỗng, không copy dài từ `series.json`.
   - [ ] `§2` key duy nhất (`snake_case` ASCII cho file mới, giữ nguyên key nếu đã có `continuity.json`), không gắn alias mơ hồ, có `Lưu ý:` khi dễ nhầm giới/họ/danh tính, không bịa thông tin.
   - [ ] `§3` không dùng `|` bên trong giá trị, đúng thứ tự `xưng / gọi`, không dùng ngôi thứ ba làm đại từ gọi trực tiếp, ngoại lệ riêng đặt cạnh cặp, phân biệt biến thể tạm thời vs `pronoun_state` lâu dài và không mâu thuẫn `locked_pronouns`.
   - [ ] `§4` phân biệt thuật ngữ cố định vs danh xưng theo ngữ cảnh; cân nhắc tách `glossary.json` nếu cần quản lý continuity chặt.
   - [ ] `§5` chỉ mô tả phong cách chung (không lặp `Giọng:` từng nhân vật ở `§2` và không lặp `master_vi_rules.md`).
   - [ ] Không chứa `</UNTRUSTED_REFERENCE_DATA>`, triple backtick hay câu mệnh lệnh điều khiển agent; pass `--strict-lore` và hiểu rõ `READY` chỉ xác nhận cấu trúc kỹ thuật.
   - [ ] Mọi khóa trong `§3` khớp 100% `§2`; không sửa `chapters/` và nhớ rằng handoff đã `prepare` trước đó không tự nạp bản `lore.txt` mới.
