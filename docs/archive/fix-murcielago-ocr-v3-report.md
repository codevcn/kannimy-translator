> **ARCHIVED (Historical Reference Only — 2026-12-26)**
> Báo cáo điều tra & kiểm chứng bản vá OCR Fix 1 & Fix 2 trên `murcielago/chapter_09` (`modal_v3`).
> Xem tài liệu sống hiện hành tại [docs/features/translation-pipeline.md](../features/translation-pipeline.md) và tồn đọng tại [docs/roadmap.md](../roadmap.md).

---

# Báo cáo sửa lỗi OCR biên & chữ đơn `ENG` (`murcielago` `chapter_09` — `modal_v3`)

- **Ngày thực hiện:** `2026-12-26`
- **Bộ truyện kiểm thử:** `murcielago` (`chapter_09`, `29` trang, `ENG → VIN`)
- **Namespace kết quả mới:** `modal_v3` (giữ nguyên `modal_test`, `modal_v2` và `7/7` protected hashes)
- **Job ID:** `murcielago-chapter_09-modal_v3-1798293024-2830efd9`
- **Artifact SHA-256 (`modal_v3/regions.json`):** `faf1c2fac3b4c0c9bb05fe7b328bab11324a7f791b45facdc10db0e9e2d79060`
- **Ngoài phạm vi đợt này (hoãn sửa sau):** `p017.png` (`"sắp đặt để cái chết xảy ra thôi."` cắt đường cong viền bóng thoại trái — thuộc bubble-aware layout P2).

---

## 1. Root cause đã xác minh trên Modal L4

Probe độc lập `ap-33naS4DXmHsL7iiwPxF01C` (`52s` wall, `stopped`, `cfg.ocr.prob = 0.0`, ước tính `~$0.005–$0.008` base rate) xác định nguyên nhân gốc cho 3 vùng sót chữ Anh trên `modal_v2` (cả 3 đều có `diff_px(modal_test vs modal_v2) = 0`, không phải regression từ `TASK-KANNIMY-004`):

| Vùng | Biến thể crop probe | `dir` upstream | Raw OCR text | Raw `prob` | Nguyên nhân |
|---|---|---|---|---|---|
| `p020-r004` (`"I"`, `15×20` px) | `orig` / `pad4` | `v` | `"그"` | `0.1041` / `0.0934` | Box cao hơn rộng (`h > w`) khiến upstream `_generate_text_direction()` tự gán `dir='v'` và xoay 90° trước khi đưa vào `ocr_ar_48px`. |
| `p020-r004` | `wide_h` (ép `dir='h'`) | `h` | **`"I"`** | **`0.9990`** | Ép đọc ngang khắc phục triệt để. |
| `p028-r001` (`"I"`, `13×16` px) | `orig` | `v` | `"콰"` | `0.0887` | Vừa bị xoay `dir='v'`, vừa bị C6 skip cứng do `bw=13 < 14`. |
| `p028-r001` | `wide_h` (ép `dir='h'`) | `h` | **`"I"`** | **`0.9993`** | Mở khóa `bw >= 8` + ép đọc ngang khắc phục triệt để. |
| `p024-r003` (`"WHERE'S"`, `157×51` px) | `orig` / `poly` / `pad4` | `h` | `"WHERE'SIS"` / `"WHERE'SE"` | `0.1215` / `0.0681` / `0.1153` | Polygon dính đường viền đen gợn sóng bên phải bóng thoại → model đọc nhầm thành ký tự thừa, rớt dưới `threshold=0.2`. |
| `p024-r003` | `trimR15` / `trimR22` | `h` | **`"WHERE'S"`** | `0.3542` / **`0.9805`** | Cắt bỏ component viền cao sát biên phải (`x=137..157`, `h_ratio=0.78`) loại bỏ nhiễu. |

---

## 2. Thay đổi đã triển khai

Chỉ sửa 1 file production và bổ sung 2 unit test (không đụng `upstream/`, `strict_validator.py`, `contracts.py`, `configs/default.toml`, `regions.py`, `registry.py`, `base.py`):

- **[`src/kannimy/vision/ocr.py`](../../src/kannimy/vision/ocr.py):**
  - **Fix 1 (`ENG` narrow-tall single-letter retry):** trong `recover_empty_ocr_regions()`, chỉ riêng với `source_language == "ENG"` và box `bw < bh`, `bw <= 24`, `bh <= 36`: cho phép `bw >= 8, bh >= 12` (giữ nguyên `bw >= 14` cho `KOR`/`JPN`/`CHS`/`CHT`); crop sát `pad_xy = 1` để tránh dính dòng lân cận rồi đặt vào canvas nền đồng nhất (`_make_uniform_padded_canvas`) với `rel_box` được nới ngang (`rel_w > rel_h`) để upstream gán `dir='h'`. Ghi log `KANNIMY_OCR_DIRH_RECOVERED`.
  - **Fix 2 (`ENG` edge-border trim retry):** thêm `_detect_edge_border_trim_x()` dùng `cv2.connectedComponentsWithStats` tìm component hẹp (`cw <= min(32, 0.25*bw)`), cao (`ch >= 0.72*bh`), chạm biên trái/phải và chạm trên/dưới trên nền sáng (`bg >= 150`), đảm bảo còn tối thiểu `20px`, `>= 40%` mực và ít nhất 1 glyph cao `>= 0.40*bh`. Chỉ chạy khi `ENG` empty stub vẫn rỗng sau retry thường, và **chỉ chấp nhận** khi pass script validator + `rec_prob >= 0.5`. Ghi log `KANNIMY_OCR_TRIM_RECOVERED`.
- **[`tests/unit/test_m8_fix004.py`](../../tests/unit/test_m8_fix004.py):**
  - `test_fix1_eng_narrow_tall_single_letter_forced_horizontal_and_non_eng_unchanged`: kiểm tra `13×16` `ENG` ép `rel_w > rel_h`, không kéo mực dòng dưới vào canvas; `KOR`/`JPN` `13×16` vẫn bị bỏ qua.
  - `test_fix2_eng_edge_border_trim_recovery_and_prob_threshold`: kiểm tra synthetic crop có viền gợn, crop sạch không bị trim, nền tối không bị trim, reject `prob=0.45`, accept `prob=0.95`, và check read-only trên ảnh thật `024.png` cho `trim == (0, 137)`.

---

## 3. Kết quả kiểm chứng

### 3.1 Unit test (Windows Python 3.12.0)
- `python -m pytest -v`: **`113 passed, 1 warning in 46.26s`** (`exit 0`, warning duy nhất là `DeprecationWarning` của `google/protobuf`).

### 3.2 Live Modal L4 (`murcielago` `chapter_09` → `modal_v3`, 29 trang, 2 auto-batch)

| Chỉ số | `modal_test` (gốc) | `modal_v2` (sau Round 3) | `modal_v3` (sau Fix 1 & 2) |
|---|---:|---:|---:|
| Số batch auto-split | `1` | `2` | `2` |
| Tổng regions | `214` | `213` | **`211`** *(2 stub đã gộp vào bóng thoại gốc)* |
| **`empty_ocr_regions`** | `11` | `8` | **`5`** *(giảm thêm 3/3 vùng lỗi)* |
| `lama_large` / `opencv_flat` | `111` / `92` | `113` / `92` | `114` / `92` |
| Clean PNG / Mask PNG SHA-256 | `29/29` / *(chưa lưu v1)* | `29/29` / `29/29` | **`29/29` / `29/29`** (`True`) |
| `gpu_time_s` / `gpu_page_time_s` | `62.2s` / — | `139.038s` / `74.079s` | `136.42s` / `73.904s` |
| `provider_wall_time_s` | `149s` | `241.54s` | `241.46s` |
| `cpu_render_s` (`--min-font-size 7 --compare`) | `17.5s` | `15.961s` | `18.179s` (`errors: []`) |
| `p002` & `p017` pixel diff (`v2` vs `v3`) | — | — | **`0` px** / **`0` px** *(không hồi quy)* |

### 3.3 Kết quả chi tiết 3 vùng mục tiêu trên `modal_v3`

- **`p020-r004`** (`[721, 542, 736, 562]`): OCR **`"I"`** (`conf=1.0`, `lama_large`), đã xóa sạch chữ Anh gốc và dịch thành `"Tôi"`.
- **`p024-r003`** (`[9, 1160, 167, 1306]`): OCR và merge trọn thành **`"WHERE'S THE PARTY!?"`** (`conf=0.98`, `lama_large`), xóa sạch `"WHERE'S"` không hỏng viền gợn sóng và dịch thành `"Buổi tiệc đâu rồi!?"`.
- **`p028-r001`** (`[416, 131, 479, 220]`): OCR và merge trọn thành **`"I WON'T GET INVOL VED."`** (`conf=0.987`, `lama_large`), xóa sạch `"I"` và dịch thành `"Tôi sẽ không xen vào."`.
- **Đối chiếu bản dịch `v2` vs `v3`:** `203` vùng khớp chính xác tuyệt đối; đúng `3` vùng thay đổi là 3 vùng được sửa ở trên.
- **5 `empty_ocr_regions` còn lại** (không thuộc phạm vi Fix 1/2): `p010-r005`, `p011-r008`, `p011-r009`, `p017-r005`, `p017-r006`.

---

## 4. Modal App IDs & ước tính chi phí

Tất cả app đều đã ở trạng thái `stopped` (`0` task):
- Probe OCR v2: `ap-33naS4DXmHsL7iiwPxF01C` (`52s` wall, ước tính `~$0.005–$0.008` base rate)
- `murcielago/modal_v3` (2 batch): `ap-wWSFhjfqQUamJe2yGOghdr`, `ap-fMdz8g8mpTOfmCv2KElr8F`
  - `gpu_time_s = 136.42s` → ước tính **`~$0.0281`** theo base rate L4 `$0.000206/s`
  - `provider_wall_time_s = 241.46s` → trần wall **`~$0.0497`**
  - Billing thực tế do dashboard Modal quyết định (`estimated_cost_usd` trong JSON giữ `null` vì `configs/modal.toml` chưa cấu hình rate).

---

## 5. Giới hạn thẩm mỹ nhỏ còn lại (ghi nhận trung thực)

1. **`p020-r004` (`"Tôi"` cỡ nhỏ riêng phía trên bóng thoại):** OCR đã đọc chuẩn `"I"` (`conf=1.0`) và xóa sạch chữ Anh, nhưng upstream `textline_merge` không gộp box `15×20` px rời này vào cụm `"GUESS THE JAMMER WENT DOWN."`, nên `"Tôi"` render cỡ nhỏ (`7px`) tách phía trên `"Chắc máy phá sóng hỏng rồi."`. Nếu muốn đẹp hơn về sau có thể bổ sung heuristic gộp đại từ đơn (`"I"`/`"A"`) nằm ngay trên đỉnh bóng thoại trước khi dịch.
2. **`p024-r003` (`"Buổi tiệc đâu rồi!?"`):** chữ `'u'` của `"đâu"` hơi chạm nhẹ đường cong trong của viền gợn sóng bên phải vì bbox tới `x=167` — cùng giới hạn nhận diện viền bóng thoại P2 như `p017.png`.
3. **`p017.png`:** cố ý giữ nguyên (`diff_px=0` so với `modal_v2`) theo đúng chốt phạm vi; xử lý sau cùng nhóm bubble-aware layout (P2).
4. **`p028-r005` (`60×37` px):** vẫn cần `--min-font-size 7` như các lượt trước.
5. **Tác động chéo:** chưa chạy lại `dakaretai` (`47` trang) cho Fix 1 & 2 (mới chạy `murcielago` `modal_v3` theo yêu cầu + `113/113` unit tests).
