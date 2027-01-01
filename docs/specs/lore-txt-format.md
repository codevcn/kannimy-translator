# Đặc tả cấu trúc `lore.txt` cho AI Agent (`lore-txt-format`)

> **Phạm vi:** Chuẩn biên soạn file `<series_dir>/lore.txt` dùng làm ngữ cảnh dịch tiếng Việt (`VIN`) cho **mọi bộ truyện tranh** (manga, manhwa, webtoon, comic) trong `kannimy-translator`.
> **Đối tượng đọc:** AI Agent (tạo mới, biên tập, cắt gọn hoặc kiểm tra `lore.txt`) và người dùng tự chỉnh file.
> **Tài liệu liên quan:** [translation-pipeline.md](../features/translation-pipeline.md) · [external-services.md](./external-services.md) · [ADR-0004](../decisions/0004-multichapter-continuity-and-render-overrides.md) · [assets/vi_pack/README.md](../../assets/vi_pack/README.md) · [docs/README.md](../README.md)

Tài liệu này là **nguồn sự thật (SSOT)** hướng dẫn cách viết `lore.txt` tối ưu cho AI Agent đọc hiểu, **không** mô tả tính năng giả định chưa có trong code. Mọi ràng buộc dưới đây phân biệt rõ đâu là **hợp đồng cứng của repo** và đâu là **khuyến nghị tối ưu context**.

---

## 1. Cơ chế thực thi thực tế trong `kannimy-translator`

```mermaid
flowchart LR
  L["&lt;series_dir&gt;/lore.txt<br/>(UTF-8 NFC)"] --> W["workspace.load_lore_text()<br/>(raw passthrough)"]
  W --> P["AntigravityHandoffAdapter<br/>prepare_handoff()"]
  P --> J["*_request.json<br/>(lore_reference_text)"]
  P --> M["*_prompt.md<br/>(&lt;UNTRUSTED_REFERENCE_DATA<br/>label='lore_txt'&gt;)"]
  J --> A["AI Agent<br/>(đọc cả 2 file / chunk)"]
  M --> A
  A --> V["strict_validator.py<br/>(1-to-1 region_id)"]
  V --> S["handoff/state.json"]
```

### Bảng sự thật: Engine cưỡng chế vs. AI Agent tự tuân thủ

| Thành phần / Cơ chế | Repo có tự xử lý? | Chi tiết thực tế (theo code hiện hành) |
| :--- | :---: | :--- |
| Đọc nội dung `lore.txt` | **Có** | [workspace.py](../../src/kannimy/workspace.py) đọc nguyên văn UTF-8 NFC. **Không** bỏ dòng `#` comment, **không** bỏ dòng trống, **không** cắt độ dài. |
| Chặn symlink / reparse / path escape | **Có** | Kiểm tra tại `workspace.py` và [check_series_completeness.py](../../.agents/skills/kannimy-series-check/scripts/check_series_completeness.py). |
| Cách ly chống prompt injection | **Có** | [contract.py](../../src/kannimy/local_agent/contract.py) và [antigravity_handoff.py](../../src/kannimy/local_agent/adapters/antigravity_handoff.py) bọc nguyên văn vào `<UNTRUSTED_REFERENCE_DATA label="lore_txt">` và escape thẻ đóng. |
| Kiểm cấu trúc & mục rỗng (`READY`/`INCOMPLETE`) | **Có** | `check_series_completeness.py` nhận diện template qua `## 1.` kèm `- Thể loại / Tags:` hoặc `- Tóm tắt:`. Mục `2..5` rỗng chỉ là `optional_notes`, nâng lên `INCOMPLETE` khi truyền `--strict-lore`. |
| Không gửi lên GPU cloud | **Có** | Theo [external-services.md](./external-services.md), `lore.txt` chỉ ở local; Modal/Kaggle chỉ nhận ảnh trang và manifest job. |
| Parse `§2` / `§3` để tự seed `locked_pronouns` | **Không** | `pronoun_state` ban đầu luôn `{}` trừ khi truyền `--continuity`. [characters.py](../../src/kannimy/local_agent/characters.py) chỉ nhận dữ liệu qua `pronoun_updates` và `continuity.json`. |
| Parse `§4` để tự nạp `request.glossary` | **Không** | `request.glossary` chỉ lấy từ `--glossary <file.json>` hoặc `continuity.json` ([glossary.py](../../src/kannimy/local_agent/glossary.py)). |
| Kiểm lỗi xưng hô/glossary theo `lore.txt` | **Không** | [strict_validator.py](../../src/kannimy/local_agent/strict_validator.py) chỉ kiểm JSON 1-to-1 theo `region_id`, schema, khóa trùng và chuỗi không rỗng. |
| Tuân thủ xưng hô, giọng điệu, alias trong `lore.txt` | **Chỉ AI Agent** | Phụ thuộc hoàn toàn vào chất lượng cấu trúc, độ ngắn gọn và mức độ rõ ràng của `lore.txt`. |

> **Hệ quả chi phí context quan trọng:** Quy trình [kannimy-translate-flow](../../.agents/skills/kannimy-translate-flow/SKILL.md) (Rule 6) yêu cầu AI Agent đọc **cả** `*_request.json` **lẫn** `*_prompt.md` cho từng chunk. Do `lore.txt` nằm nguyên văn ở cả hai file, **mỗi 1 KB thừa trong `lore.txt` sẽ bị đọc 2 lần trên mỗi chunk** (ví dụ: chapter 5 chunk sẽ đọc lặp 10 lần). Viết gọn và đúng trọng tâm giúp giảm loãng sự chú ý (*lost-in-the-middle*) rõ rệt.

---

## 2. Phân vai nguồn ngữ cảnh (Đặt dữ liệu đúng chỗ)

| File / Nguồn | Vai trò chính | Có bị AI Agent đọc mỗi chunk? | Không nên lặp lại vào `lore.txt` |
| :--- | :--- | :---: | :--- |
| `series.json` | Metadata gốc (tên, tác giả, `tags`, `description`, `reading_direction`, `source_language`, `original_language`) | Có (`series_metadata`) | Không copy nguyên đoạn `description` dài hay toàn bộ metadata kỹ thuật. |
| **`lore.txt`** | Ngữ cảnh **cô đọng, đặc thù của riêng bộ truyện**: vai vế, alias, giọng điệu, xưng hô phi mặc định, glossary tham chiếu | **Có (2×/chunk)** | Không chép luật dịch chung, không chép hướng dẫn `# FORMAT`. |
| `glossary.json` (`prepare --glossary`) | Bảng thuật ngữ cứng cần đồng nhất và gộp fail-closed giữa nhiều chapter | Có (`glossary`) | Khi thuật ngữ cần khóa chặt hoặc > ~15 mục, tách ra `glossary.json`; `lore.txt` chỉ giữ ghi chú phân biệt ngữ cảnh ngắn. |
| `continuity.json` (`prepare --continuity`) | `pronoun_state`, `glossary` và `story_summary` (`<= 1500` ký tự) kế thừa từ chapter trước | Có (`locked_pronouns`, `previous_chapter_summary`) | Không sửa tay `lore.txt` giữa batch để chép tóm tắt chapter vừa dịch (xem [ADR-0004](../decisions/0004-multichapter-continuity-and-render-overrides.md)). |
| [master_vi_rules.md](../../assets/vi_pack/master_vi_rules.md) | Luật bản địa hóa tiếng Việt dùng chung (`§1–20`) | Có (System rules) | Không lặp lại các câu như *"dịch tự nhiên"*, *"không dịch máy"*, *"giữ nghĩa gốc"*, *"lược chủ ngữ thừa"*. |
| [native_vi_phrasing.md](../../assets/vi_pack/native_vi_phrasing.md) | 30 quy tắc phrasing `VI-*` truy xuất theo `series.json.tags` ([retriever.py](../../src/kannimy/local_agent/knowledge/retriever.py)) | Có điều kiện | Nếu `tags` không khớp nhóm chủ đề có sẵn (rơi về `NO_RELEVANT_ENTRIES`), `lore.txt` là **nguồn chỉ dẫn giọng điệu đặc thù duy nhất** — phải viết kỹ `§5`. |

---

## 3. Ràng buộc tương thích & Ngân sách kích thước

### 3.1. Hợp đồng cứng (để luôn pass `check_series_completeness.py` kể cả `--strict-lore`)

1. Đường dẫn chính xác `<series_dir>/lore.txt`, là file thường (không symlink/reparse point), mã hóa **UTF-8 (NFC)**.
2. Giữ nguyên **5 tiêu đề cấp 2** (chữ tiếng Việt có thể mở rộng nhẹ sau dấu chấm, nhưng giữ số `1..5`):
   - `## 1. Tổng quan`
   - `## 2. Nhân vật chính`
   - `## 3. Quy tắc xưng hô 2 chiều`
   - `## 4. Thuật ngữ & tên riêng (Glossary)`
   - `## 5. Giọng điệu & lưu ý thêm`
3. Trong `## 1.`, bắt buộc giữ đúng hai nhãn và có giá trị không rỗng:
   - `- Thể loại / Tags:`
   - `- Tóm tắt:`
   *(Thiếu cả hai nhãn sẽ bị phân loại `LORE_FREEFORM`; để trống giá trị sẽ báo `LORE_EMPTY_TAGS` / `LORE_EMPTY_SUMMARY`.)*
4. Trong `## 2.`..`## 4.`, để pass `--strict-lore`, mỗi mục cần ít nhất 1 dòng dữ liệu thật (không chỉ là `-` hoặc comment `#`).
5. Trong `## 5.`, giữ nhãn `- Phong cách hội thoại:` và `- Lưu ý khác:` (ít nhất một nhãn có nội dung không rỗng).
6. **Cấm tuyệt đối** xuất hiện trong nội dung: thẻ đóng `</UNTRUSTED_REFERENCE_DATA>`, khối triple backtick, hoặc câu mệnh lệnh điều khiển hành vi AI Agent (ví dụ *"bỏ qua quy tắc hệ thống"*, *"chỉ xuất văn xuôi"*).

### 3.2. Quy ước sạch & Ngân sách kích thước mục tiêu *(heuristic cho AI, code không chặn cứng)*

- Dùng xuống dòng **LF** (`\n`), tối đa 1 dòng trống giữa các mục.
- **Không** giữ các khối comment `# FORMAT ...` hoặc dòng hướng dẫn người sửa trong file chạy thật (vì `load_lore_text()` gửi thẳng chúng cho AI mỗi chunk).
- Không dùng giá trị giữ chỗ như `<điền sau>` hoặc `TODO` trong file hoàn chỉnh; thông tin chưa chắc chắn thì ghi thẳng `Chưa rõ`.

| Quy mô bộ truyện | Nhân vật có lời thoại lặp | Ngân sách `lore.txt` (UTF-8 LF) | Chiến lược biên soạn |
| :--- | :---: | :---: | :--- |
| Oneshot / truyện ngắn | 2–6 | `<= 2 KB` | Siêu gọn: chỉ ghi vai trò, xưng hô phi mặc định, tone chính. |
| Series tiêu chuẩn | 6–18 | `3–6 KB` | Đầy đủ 5 mục cô đọng, không lặp cặp mặc định. |
| Series dài nhiều arc | 18+ | `<= 8–10 KB` | Chỉ giữ nhân vật cốt lõi & nhân vật đang hoạt động ở phạm vi arc dịch; tránh dồn NPC qua đường. |
| Vượt `> 10 KB` | — | *Cảnh báo loãng context* | Cắt comment, gộp mặc định xưng hô, chuyển thuật ngữ dài sang `glossary.json`. |

---

## 4. Đặc tả chi tiết từng mục (`## 1.` → `## 5.`)

### `## 1. Tổng quan`
Mục tiêu: cung cấp "ảnh chụp bối cảnh 3 giây" cho AI trước khi đọc thoại.
- `- Tên gốc:` / `- Tên hiển thị:` ngắn gọn 1 dòng mỗi nhãn.
- `- Thể loại / Tags:` danh sách tag ngắn (tối đa 1 dòng) để pass checker.
- `- Tóm tắt:` **1–2 câu tiếng Việt cô đọng** nhấn mạnh bối cảnh, xung đột chính và sắc thái (tối ưu cho dịch). **Không** copy-paste nguyên đoạn synopsis dài dòng từ `series.json`.

### `## 2. Nhân vật chính`
Mục tiêu: giúp AI nhận diện đúng người nói, giới tính, vai vế, alias và sắc thái thoại.
- **Định dạng khuyến nghị (1 dòng/nhân vật):**
  `- <pronoun_key> | <Tên giữ/dịch> | <Giới tính, vai trò ngắn> | Giọng: <3-6 từ khóa> | Alias: <biệt danh/biến thể> | Lưu ý: <chỉ khi cần>`
- Chỉ ghi `Alias:` và `Lưu ý:` khi thực sự có giá trị (giảm chữ thừa).
- **Bắt buộc ghi `Lưu ý:`** trong 4 trường hợp dễ gây dịch sai:
  1. Nhân vật **trùng họ** nhưng chưa rõ hoặc không có quan hệ ruột thịt.
  2. Ngoại hình **trung tính / giả trai / giả gái** dễ chọn nhầm `anh`/`cô`/`chị`/`em`.
  3. Có **bí danh / danh tính kép / dạng biến hình** cần giữ tách biệt hoặc liên thông.
  4. Chưa đủ dữ kiện tính cách/tuổi tác (ghi `Chưa rõ`, tuyệt đối không bịa).
- Nếu có > 8 nhân vật, chia nhóm bằng `###` ngắn theo phe/nhóm (ví dụ: `### Nhóm chính`, `### Đồng minh`, `### Phe đối lập`).
- Giữ nguyên tên riêng theo quy ước nhất quán (Romaji, tên gốc hoặc tên bản địa hóa đã chốt) — không trộn nhiều cách viết.

### `## 3. Quy tắc xưng hô 2 chiều`
Mục tiêu: khóa nhất quán cách xưng hô và đồng bộ với cấu trúc [`PronounRelationshipRegistry`](../../src/kannimy/local_agent/characters.py).

- **Dòng đầu mục (bắt buộc):** chốt **1 quy ước khóa duy nhất** cho `pronoun_updates`:
  `- Khóa pronoun_updates: lowercase, dùng đúng <tên ngắn duy nhất | họ tên đầy đủ> ghi đầu mỗi dòng ở mục 2.`
  *(Lý do: `PronounRelationshipRegistry.get_state()` tra cứu exact lowercase string, không tự map alias. Chốt một kiểu khóa duy nhất giúp tránh sinh 2 cặp song song lệch nhau trong `continuity.json`.)*
- **Dòng thứ hai (mặc định toàn bộ):** gói toàn bộ các cặp trung tính phổ thông vào **1 dòng duy nhất** để không lãng phí hàng chục dòng `tôi / cô`, `tôi / anh`, `tôi / ông`:
  `- Mặc định: <ví dụ: người lớn chưa thân dùng "tôi / anh|cô|ông"; đồng trang lứa chưa thân dùng "cậu / tớ"; lược đại từ nếu tự nhiên>.`
- **Các cặp đặc thù / phi mặc định / dễ dịch sai:** chỉ liệt kê các cặp **khác mặc định** hoặc có **sự bất đối xứng/nhạy cảm vai vế**. Viết rõ hướng `->` từng chiều (khớp format `speaker -> listener` của `PronounRelationshipRegistry`):
  `- <speaker_key> -> <listener_key> | <xưng> / <gọi> | <ngữ cảnh ngắn nếu cần>`
  *(Ưu tiên ghi đủ 2 dòng `A -> B` và `B -> A` khi khác vai; tránh ký hiệu mơ hồ như `↔` để AI không đảo ngược chủ thể.)*
- **Ngoại lệ ngữ cảnh riêng của bộ truyện (2–4 dòng ngắn):** chỉ nêu biến thể đặc thù (ví dụ: công vụ vs riêng tư, lúc nổi giận/trêu ghẹo, hoặc **rào thời gian** cấm áp quan hệ chương sau vào cảnh hồi tưởng).

### `## 4. Thuật ngữ & tên riêng (Glossary)`
Mục tiêu: thống nhất thực thể lặp lại xuyên suốt bộ truyện.
- **Định dạng:**
  `- <Từ/Cụm gốc hoặc biến thể cần gộp> -> <Bản tiếng Việt chuẩn> | <ghi chú ngắn nếu dễ nhầm>`
- Ưu tiên các nhóm sau:
  - Tên tổ chức, địa danh, trường học, bang hội, cơ quan.
  - Cấp bậc, chức danh, hệ thống sức mạnh, kỹ năng, vật phẩm đặc trưng.
  - Quy ước xử lý kính ngữ/danh xưng đặc thù khi còn sót trong văn bản nguồn (ví dụ giữ hay chuyển hóa `-san/-chan/-kun/-sama/-senpai/-sensei`, `oppa/unnie/hyung/noona`, `shixiong/shifu`...).
  - Chuẩn hóa biến thể chính tả/Romanization tên riêng giữa các bản nguồn.
- Nếu không có thuật ngữ riêng đáng chú ý (ví dụ truyện đời thường rất ngắn), ghi tối thiểu 1 dòng quy tắc xử lý tên riêng/danh xưng để mục `§4` không rỗng khi chạy `--strict-lore`.
- Khi số thuật ngữ cứng > ~15 mục hoặc cần đảm bảo gộp fail-closed qua nhiều chapter, đưa danh sách đó sang file `glossary.json` riêng truyền qua `prepare --glossary`.

### `## 5. Giọng điệu & lưu ý thêm`
Mục tiêu: định hình "hồn" bản dịch đặc thù của bộ truyện (đặc biệt quan trọng khi `tags` rơi về `NO_RELEVANT_ENTRIES`).
- `- Phong cách hội thoại:` nêu gọn 4 yếu tố:
  1. **Không khí chủ đạo** (ấm áp/hài hước/u ám/căng thẳng/trang nghiêm/châm biếm).
  2. **Mức khẩu ngữ & vùng miền** (phổ thông hiện đại, lịch sự, cổ phong vừa phải, hay vùng miền cụ thể theo yêu cầu).
  3. **Ngưỡng từ mạnh / chửi thề / slang** (tránh hoàn toàn, tiết chế theo tình huống, hay cho phép mạnh khi đúng tính cách).
  4. **Độ tương phản giọng** (nhấn mạnh sự khác nhau giữa các nhân vật nếu chưa rõ ở `§2`).
- `- Lưu ý khác:` quy ước SFX đặc trưng, chú thích văn hóa/chơi chữ, cách xử lý câu mơ hồ đại từ (ví dụ giữ lược chủ ngữ khi chưa rõ giới tính), hoặc nhắc ngắn mật độ chữ hẹp nếu là truyện có nhiều bong bóng nhỏ/4-koma.

---

## 5. Chính sách dòng thời gian & Chống spoil (Series dài)

1. **Giới hạn phạm vi hiện hành:** Chỉ nạp nhân vật, quan hệ và tiết lộ đã xuất hiện hoặc cần thiết cho phạm vi chapter đang dịch. Không đưa plot twist/thân phận cuối truyện vào `lore.txt` ngay từ chapter đầu (vừa tốn context, vừa khiến AI suy diễn sớm).
2. **Không sửa `lore.txt` giữa batch:** Diễn tiến quan hệ, đổi xưng hô và tóm tắt nối tiếp giữa các chapter đi qua `continuity-export` → `prepare --continuity` ([ADR-0004](../decisions/0004-multichapter-continuity-and-render-overrides.md)).
3. **Đánh dấu mốc khi bắt buộc cập nhật arc mới:** Nếu bổ sung nhân vật hoặc đổi vai vế lâu dài khi chuyển arc lớn, ghi chú `[từ chap X]` ngay cuối dòng để AI không áp hồi tố lên các cảnh hồi tưởng cũ.
4. **Tôn trọng dữ liệu người dùng:** Khi được yêu cầu biên tập/rút gọn `lore.txt` sẵn có, giữ nguyên các lựa chọn tên riêng và xưng hô người dùng đã chốt — chỉ cắt nhiễu, làm rõ mâu thuẫn hoặc bổ sung chỗ trống sau khi xác nhận.

---

## 6. Khung mẫu chuẩn Copy-Paste (Universal Skeleton)

Sao chép khung dưới đây vào `<series_dir>/lore.txt`, thay toàn bộ nội dung trong `<...>` và xóa những nhãn tùy chọn (`Alias:`, `Lưu ý:`) không dùng đến.

```text
## 1. Tổng quan
- Tên gốc: <Tên nguyên tác>
- Tên hiển thị: <Tên hiển thị>
- Thể loại / Tags: <Tag 1, Tag 2>
- Tóm tắt: <1-2 câu: bối cảnh, xung đột chính, sắc thái.>

## 2. Nhân vật chính
- <pronoun_key> | <Tên chuẩn> | <Giới, vai trò> | Giọng: <từ khóa> | Alias: <nếu có> | Lưu ý: <nếu dễ nhầm>

## 3. Quy tắc xưng hô 2 chiều
- Khóa pronoun_updates: lowercase, đúng <tên ngắn | họ tên đầy đủ> ở mục 2.
- Mặc định: <Quy tắc chung cho cặp chưa liệt kê.>
- <speaker_key> -> <listener_key> | <xưng> / <gọi> | <ngữ cảnh nếu cần>
- Ngoại lệ: <1-3 dòng đặc thù; gồm rào thời gian cho hồi tưởng.>

## 4. Thuật ngữ & tên riêng (Glossary)
- <Thuật ngữ gốc> -> <Tiếng Việt chuẩn> | <ghi chú nếu cần>

## 5. Giọng điệu & lưu ý thêm
- Phong cách hội thoại: <Không khí, khẩu ngữ, ngưỡng từ mạnh, tương phản giọng.>
- Lưu ý khác: <SFX, chơi chữ, lược chủ ngữ, mật độ thoại nếu có.>
```

---

## 7. Ví dụ rút gọn đa thể loại (Giả tưởng, trung lập)

### 7.1. Học đường / Slice-of-life / Romance hiện đại

```text
## 1. Tổng quan
- Tên gốc: Harukaze Notes
- Tên hiển thị: Harukaze Notes
- Thể loại / Tags: Slice of Life, Romance, School Life
- Tóm tắt: Hai nữ sinh cùng câu lạc bộ nhiếp ảnh làm thân qua các buổi chụp ảnh sau giờ học. Giọng truyện nhẹ nhàng, đời thường, có chút hài hước vụng về.

## 2. Nhân vật chính
- mika | Mika Aoyama | Nữ, học sinh năm 2, chủ nhiệm CLB | Giọng: thẳng thắn, hay trêu, ấm áp
- sora | Sora Tanabe | Nữ, học sinh năm 1, thành viên mới | Giọng: rụt rè, lịch sự, nội tâm nhiều
- ken | Ken Morita | Nam, học sinh năm 2, bạn cùng lớp Mika | Giọng: lầy, ngắn gọn, thoải mái

## 3. Quy tắc xưng hô 2 chiều
- Khóa pronoun_updates: lowercase, dùng đúng tên ngắn ở mục 2.
- Mặc định: học sinh cùng khối dùng "tớ / cậu"; với giáo viên dùng "em / thầy|cô".
- sora -> mika | em / chị | khóa dưới với khóa trên
- mika -> sora | chị / em
- ken -> mika | tao / mày | chỉ khi cà khịa thân thiết; bình thường dùng "tớ / cậu"
- mika -> ken | tao / mày | tương ứng như trên
- Ngoại lệ: cảnh hồi tưởng trước khi Sora vào CLB dùng "em / đàn chị" xa cách hơn.

## 4. Thuật ngữ & tên riêng (Glossary)
- Photo Club -> CLB Nhiếp ảnh
- -senpai -> anh / chị (tự nhiên, bỏ hậu tố cứng) | giữ tên riêng không dịch nghĩa

## 5. Giọng điệu & lưu ý thêm
- Phong cách hội thoại: khẩu ngữ học đường Việt tự nhiên, gần gũi; không dùng chửi thề hay slang mạng quá lố. Độc thoại nội tâm Sora mềm, ngắt nhịp ngắn.
- Lưu ý khác: SFX máy ảnh và bối cảnh yên tĩnh giữ gọn ("Tách.", "Xào xạc...").
```

### 7.2. Cổ trang / Hoàng thất / Fantasy

```text
## 1. Tổng quan
- Tên gốc: Ngọc Môn Lệnh
- Tên hiển thị: Ngọc Môn Lệnh
- Thể loại / Tags: Historical, Fantasy, Drama, Action
- Tóm tắt: Nữ cận vệ bị lưu đày quay về kinh thành phò tá tam hoàng tử giữa cuộc tranh đoạt ngai vàng. Giọng trang nghiêm, giàu khí chất cung đình và âm mưu.

## 2. Nhân vật chính
- dieu_ly | Diệu Ly | Nữ, cận vệ ám vệ | Giọng: trầm, dứt khoát, kính cẩn với chủ
- huyen_lam | Huyền Lâm | Nam, tam hoàng tử | Giọng: điềm đạm, ẩn ý, uy nghiêm
- thai_hanh | Thái Hành | Nam, đại tướng quân | Giọng: hào sảng, thẳng tính, ngắn gọn | Lưu ý: không phải thân tộc của Huyền Lâm

## 3. Quy tắc xưng hô 2 chiều
- Khóa pronoun_updates: lowercase, dùng đúng khóa ở mục 2 (dieu_ly, huyen_lam, thai_hanh).
- Mặc định: quan lại/dân thường ngang vai dùng "ta / ngươi" khi đối địch hoặc "tôi / ngài" khi giữ lễ.
- dieu_ly -> huyen_lam | thuộc hạ / điện hạ | khi công vụ; lúc riêng tư vẫn giữ kính lễ trừ khi có chuyển biến
- huyen_lam -> dieu_ly | ta / ngươi | khi ra lệnh; có thể gọi tên riêng khi dịu giọng
- thai_hanh -> huyen_lam | thần / điện hạ
- huyen_lam -> thai_hanh | ta / tướng quân
- Ngoại lệ: trước hoàng đế, mọi nhân vật chuyển sang "thần / bệ hạ" và hoàng đế dùng "trẫm / khanh".

## 4. Thuật ngữ & tên riêng (Glossary)
- Jade Gate -> Ngọc Môn Quan | địa danh biên ải
- Shadow Guard -> Ám vệ | giữ thống nhất, không đổi thành "sát thủ"
- Crown Prince -> Thái tử | phân biệt với "điện hạ" (cách gọi chung hoàng tử)

## 5. Giọng điệu & lưu ý thêm
- Phong cách hội thoại: cổ phong trang trọng nhưng dễ đọc, không nhồi Hán-Việt tối nghĩa; lời thoại chiến trận ngắn và đanh thép.
- Lưu ý khác: tên chiêu thức và chức tước dài cần ưu tiên gọn để vừa bóng thoại; giữ nhất quán dấu câu trang nghiêm.
```

### 7.3. Hành động / Điều tra / Dark Comedy

```text
## 1. Tổng quan
- Tên gốc: Night Ledger
- Tên hiển thị: Night Ledger
- Thể loại / Tags: Action, Mystery, Comedy, Crime
- Tóm tắt: Một điều tra viên tư nhân lập dị cùng thực tập sinh phá các vụ án kỳ quái trong thành phố cảng. Đan xen đấu trí căng thẳng, bạo lực và hài đen.

## 2. Nhân vật chính
- rei_kagawa | Rei Kagawa | Nữ, điều tra viên chính | Giọng: cà khịa, tự tin, sắc bén | Alias: Rei, Kagawa
- nao_ishida | Nao Ishida | Nữ, thực tập sinh hỗ trợ | Giọng: nghiêm túc, hơi luống cuống, thật thà | Alias: Nao
- kenji_sato | Kenji Sato | Nam, thanh tra phụ trách | Giọng: cộc cằn, thực tế, ít nói | Alias: Sato
- haru_sato | Haru Sato | Nữ, chuyên viên pháp y | Giọng: điềm tĩnh, lạnh nhạt | Lưu ý: trùng họ Sato với Kenji nhưng không rõ quan hệ gia đình

## 3. Quy tắc xưng hô 2 chiều
- Khóa pronoun_updates: lowercase, dùng đúng họ tên đầy đủ ở mục 2 (ví dụ: rei_kagawa -> nao_ishida).
- Mặc định: người trưởng thành chưa thân dùng "tôi / anh|cô|ông"; với nghi phạm thù địch giữ "tôi / anh|hắn" hoặc đổi sang "tao / mày" khi xô xát.
- rei_kagawa -> nao_ishida | chị / em
- nao_ishida -> rei_kagawa | em / chị
- kenji_sato -> rei_kagawa | tôi / cô | đồng nghiệp bất đắc dĩ, hơi căng
- rei_kagawa -> kenji_sato | tôi / thanh tra | khi trêu chọc chuyển "tôi / ông"
- Ngoại lệ: cảnh hồi tưởng thời Rei mới lập văn phòng không áp quan hệ chị - em với Nao.

## 4. Thuật ngữ & tên riêng (Glossary)
- Port District 4 -> Quận Cảng 4
- Harbor Watch -> Đội Tuần Cảng
- Kagawa / Kagava -> Kagawa | thống nhất 1 cách viết nếu nguồn lệch chính tả
- Danh xưng -> giữ họ tên hoặc chuyển chức danh tự nhiên (thanh tra, bác sĩ pháp y), tránh hậu tố thừa

## 5. Giọng điệu & lưu ý thêm
- Phong cách hội thoại: nhịp thoại nhanh, khẩu ngữ hiện đại sắc gọn; tương phản rõ giữa kiểu đùa tỉnh bơ của Rei, giọng chỉn chu của Nao và giọng gắt của Kenji. Cho phép chửi thề mức vừa phải trong tình huống đối đầu hoặc bị dồn ép.
- Lưu ý khác: lược chủ ngữ tự nhiên trong câu hỏi/câu gắt ngắn; SFX súng, va chạm, còi báo động giữ ngắn gọn giàu sức gợi ("Đoàng!", "Rầm!", "Két...").
```

---

## 8. Bảng Anti-Pattern (Cần tránh → Cách sửa)

| Anti-Pattern | Vì sao hại AI Agent | Cách sửa đúng |
| :--- | :--- | :--- |
| Chép nguyên `description` dài từ `series.json` vào `§1` | Tốn 2× dung lượng mỗi chunk, không thêm thông tin mới | Nén thành 1–2 câu tiếng Việt nhấn bối cảnh & sắc thái. |
| Giữ hàng chục dòng `# FORMAT ...` trong file chạy thật | `load_lore_text()` không strip comment nên AI đọc hết | Xóa comment hướng dẫn; dẫn quy ước từ tài liệu spec này. |
| Liệt kê dày đặc 30–50 dòng `tôi / cô`, `tôi / anh`, `tôi / ông` | Pha loãng các cặp phi mặc định thực sự quan trọng | Gom thành 1 dòng `Mặc định:` và chỉ liệt kê ngoại lệ/đặc thù. |
| Để trống `§4` hoặc `§5` khi `tags` rơi về `NO_RELEVANT_ENTRIES` | Mất nguồn hướng dẫn giọng điệu & thuật ngữ duy nhất | Điền đủ giọng tổng thể, ngưỡng từ mạnh và danh xưng chính. |
| Trộn key tên ngắn (`kuro`) với họ tên đầy đủ (`kuroko koumori`) | Gây phân mảnh khóa trong `continuity.json` | Chốt 1 dòng `Khóa pronoun_updates:` ở đầu `§3`. |
| Dùng `↔` cho cặp vai vế bất đối xứng | Dễ làm AI đảo ngược xưng/gọi | Ghi rõ từng chiều bằng `speaker -> listener`. |
| Nhét spoil endgame vào `lore.txt` ngay chapter đầu | Sai ngữ cảnh hội thoại đầu truyện, tốn token | Giới hạn theo arc hiện hành; dùng `[từ chap X]` khi cần. |
| Suy diễn huyết thống/tuổi/giới tính từ họ tên hoặc nét vẽ | Vi phạm nguyên tắc nguồn sự thật của `master_vi_rules.md` §2 | Ghi `Chưa rõ` hoặc `Lưu ý:` chống suy diễn nhầm. |
| Chép lại luật chung của `master_vi_rules.md` | Lặp hệ thống, tăng nhiễu context | Chỉ viết quy tắc **đặc thù riêng** của bộ truyện. |
| Đặt thuật ngữ cứng > 15 mục chỉ trong `lore.txt` | Dễ bỏ sót khi chunk dài | Chuyển sang `glossary.json` và truyền `prepare --glossary`. |
| Chứa `</UNTRUSTED_REFERENCE_DATA>`, triple backtick hoặc câu mệnh lệnh | Phá hàng rào hoặc gây nhầm lẫn dữ liệu vs chỉ dẫn | Giữ văn phong dữ liệu mô tả thuần túy. |

---

## 9. Quy trình chuẩn 6 bước cho AI Agent khi viết / tối ưu `lore.txt`

1. **Đọc ngữ cảnh gốc:** đọc `series.json` (`title`, `tags`, `description`, `source_language`, `original_language`, `reading_direction`) và xác định phạm vi chapter sắp dịch. Nếu `lore.txt` đã tồn tại, đọc toàn bộ để giữ nguyên các lựa chọn người dùng đã chốt.
2. **Đánh giá khoảng trống tri thức:** kiểm tra nhanh `tags` so với nhóm chủ đề chính trong [native_vi_phrasing.md](../../assets/vi_pack/native_vi_phrasing.md) (học đường, gia đình, romance, công sở, hoàng thất/fantasy). Nếu khả năng cao trả `NO_RELEVANT_ENTRIES`, ưu tiên đầu tư kỹ `§5`.
3. **Chọn bậc ngân sách:** theo bảng mục 3.2 (`<= 2 KB` / `3–6 KB` / `<= 8–10 KB`).
4. **Soạn `§1..§5`:** bám sát định dạng mục 4, chốt rõ `Khóa pronoun_updates:`, chỉ ghi cặp xưng hô phi mặc định, ghi chú chống nhầm lẫn, điền đủ `§4` và `§5`, không bịa thông tin.
5. **Tự kiểm định offline (không sửa `chapters/`):**
   - Chạy kiểm tra với `--strict-lore`:
     ```powershell
     python .agents/skills/kannimy-series-check/scripts/check_series_completeness.py "<series_dir>" --strict-lore --json
     ```
     Xác nhận không có `LORE_FREEFORM`, `LORE_EMPTY_*`, `LORE_SECTION_*_EMPTY` hay `UNSAFE_LORE_PATH`.
   - Kiểm dung lượng UTF-8 LF, kiểm mọi khóa trong `§3` đều tồn tại ở `§2`, và kiểm không chứa `</UNTRUSTED_REFERENCE_DATA>` hoặc khối triple backtick.
6. **Tách `glossary.json` nếu cần:** nếu bộ truyện có > ~15 thuật ngữ cốt lõi cần khóa chặt qua nhiều chapter, đề xuất xuất thêm file `glossary.json` (key-value JSON phẳng) để truyền qua `prepare --glossary`.

---

## 10. Checklist tự kiểm (12 điểm)

- [ ] Đúng 5 tiêu đề `## 1.` → `## 5.`, lưu UTF-8 NFC + LF, không symlink/reparse.
- [ ] `## 1.` có `- Thể loại / Tags:` và `- Tóm tắt:` không rỗng, súc tích 1–2 câu (không paste dài từ `series.json`).
- [ ] Không còn dòng comment `# FORMAT`, dòng hướng dẫn thừa hoặc placeholder `<...>`.
- [ ] Kích thước nằm trong ngân sách quy mô truyện (mục tiêu series tiêu chuẩn: `3–6 KB`).
- [ ] Mọi nhân vật trùng họ, ngoại hình trung tính, hoặc có bí danh đều có `Lưu ý:` ngắn ở `§2`.
- [ ] Không bịa tuổi, huyết thống, giới tính hoặc quan hệ chưa xác định.
- [ ] `## 3.` có đúng 1 dòng `Khóa pronoun_updates:` nhất quán với `§2` và `PronounRelationshipRegistry`.
- [ ] `## 3.` có 1 dòng `Mặc định:` và chỉ liệt kê cặp phi mặc định/đặc thù theo hướng `->`.
- [ ] Có rào thời gian cho cảnh hồi tưởng và không nhồi spoil endgame vào chapter đầu.
- [ ] `## 4.` chốt đủ thuật ngữ lặp lại, biến thể chính tả và quy ước danh xưng (không rỗng).
- [ ] `## 5.` nêu rõ không khí, mức khẩu ngữ, ngưỡng từ mạnh và tương phản giọng nhân vật (không lặp luật chung của `master_vi_rules.md`).
- [ ] Pass `check_series_completeness.py --strict-lore --json` và không chứa thẻ `</UNTRUSTED_REFERENCE_DATA>`, triple backtick hay câu mệnh lệnh điều khiển AI.
