# Hướng dẫn Kiểm thử (`docs/testing.md`)

Tài liệu ngắn gọn mô tả cách chạy, cô lập môi trường, phân tầng marker và quy ước viết test mới cho `kannimy-translator` (dành cho cả dev/tester và mọi AI Agent). Với đợt kiểm chứng bài bản có cổng chất lượng (`DESIGN_GATE` / `VERIFICATION_GATE`), dùng kèm skill `software-testing`.

## 1. Cấu trúc & tiện ích dùng chung

- **`tests/`** *(engine dịch, `pythonpath = ["src", "tests"]` trong [pyproject.toml](../pyproject.toml))*
  - `tests/conftest.py`: tự động cô lập `KANNIMY_USER_FONTS_DIR` về thư mục tạm rỗng (ngăn font cá nhân trên máy host làm lệch test render).
  - `tests/factories.py`: **SSOT dựng dữ liệu giả** `kannimy-series/1.0` & `kannimy-chapter/1.0` (`make_series`, `make_multi_chapter_series`). Test mới phải tái sử dụng module này thay vì copy-paste hàm tạo `series.json` / `chapter.json`.
  - `tests/unit/` (helper dùng chung đặt riêng như `font_test_helpers.py`, `layout_test_helpers.py`), `tests/contract/`, `tests/integration/`.
- **`tools/kannimy-crawler/tests/`** *(crawler độc lập — zero import `kannimy.*` trong `src/`)*
- **`tools/kannimy-uploader/tests/`** *(uploader độc lập — zero import `kannimy.*`/`kannan.*`/`kannimy_crawler.*` trong `src/`; marker `integration` cho bài test gọi `comiread-cli >= 0.4.2 pack` offline trên thư mục tạm, không upload thật)*

## 2. Phân tầng marker & biến môi trường opt-in

| Marker | Phạm vi | Biến env bật | Mặc định |
| :--- | :--- | :--- | :--- |
| *(không gắn)* | Unit, contract, mock E2E, CLI smoke, `series-check` | Không cần | **Chạy** (offline, `\$0`) |
| `slow` | Build/cài wheel non-editable & chạy ngoài repo (`test_packaging_wheel.py`) | Không cần | Bỏ qua khi `-m "not slow"` |
| `live_local_data` | Đọc dữ liệu truyện cục bộ ngoài repo | `KANNIMY_REAL_TEST_SERIES_ROOT` | Skip nếu chưa đặt env |
| `live_cloud_readonly` | Kiểm tra CLI Kaggle chỉ đọc (`\$0`, không push GPU) | `KANNIMY_ALLOW_LIVE_KAGGLE_READONLY=1` | Skip nếu chưa đặt env |
| `gpu` | Gọi thật Modal L4 (trả phí) / Kaggle T4 (quota GPU) | `KANNIMY_ALLOW_LIVE_MODAL_GPU=1` / `KANNIMY_ALLOW_LIVE_KAGGLE_GPU=1` | **Cấm tự chạy** nếu chưa được người dùng duyệt chi phí/quota |

## 3. Lệnh chạy chuẩn (Windows PowerShell 5.1)

Luôn dùng `;` (không dùng `&&`/`||`) và lưu/khôi phục `$env:PYTHONPATH`:

```powershell
# 1. Engine nhanh (offline, bỏ slow/gpu/live_cloud_readonly)
$prev = $env:PYTHONPATH
try {
  $env:PYTHONPATH = (Resolve-Path ".\src").Path
  python -m pytest -m "not gpu and not slow and not live_cloud_readonly" -W error::pytest.PytestUnknownMarkWarning -v
} finally { $env:PYTHONPATH = $prev }

# 2. Đóng gói wheel non-editable (chạy trước khi release / khi sửa setup.py, MANIFEST.in, resources.py)
$prev = $env:PYTHONPATH
try {
  $env:PYTHONPATH = (Resolve-Path ".\src").Path
  python -m pytest -m slow tests/integration/test_packaging_wheel.py -v
} finally { $env:PYTHONPATH = $prev }

# 3. Crawler độc lập
$prev = $env:PYTHONPATH
try {
  $env:PYTHONPATH = (Resolve-Path ".\tools\kannimy-crawler\src").Path
  python -m pytest tools/kannimy-crawler/tests -v
} finally { $env:PYTHONPATH = $prev }

# 4. Uploader độc lập (gồm golden digest parity qua subprocess + real comiread-cli pack offline)
$prev = $env:PYTHONPATH
try {
  $env:PYTHONPATH = (Resolve-Path ".\tools\kannimy-uploader\src").Path
  python -m pytest tools/kannimy-uploader/tests -v --cov=kannimy_uploader --cov-branch --cov-report=term-missing
} finally { $env:PYTHONPATH = $prev }

# 5. Đo branch coverage (tạo file tạm .coverage đã gitignore)
# Engine: thêm --cov=kannimy --cov-branch --cov-report=term-missing
# Crawler: thêm --cov=kannimy_crawler --cov-branch --cov-report=term-missing
```

*(Lưu ý: `pytest --cov=kannimy` chỉ đo tiến trình Python cha — các test subprocess như `test_cli_smoke.py`, `test_packaging_wheel.py`, và script standalone `test_series_check.py` không cộng thêm vào % in-process.)*

## 4. Lưu ý thực tế khi bảo trì

- **Đặt tên theo tính năng:** file test mới đặt theo domain/chức năng (`test_<feature>.py`), không đặt theo mã milestone hay vòng review (`test_m*_`, `test_round*_`, `test_r*_`). *(Ngoại lệ lịch sử đang giữ: `tools/kannimy-uploader/tests/unit/test_r1..r4_review_regressions.py`.)* Giữ mỗi file test gọn (~300–700 dòng); tách helper dùng chung vào `*_helpers.py` hoặc `tests/factories.py`.
- **Kiểm tra `VG-15` sau `pip wheel`:** `test_packaging_wheel.py` chạy `pip wheel tools/kannimy-crawler`, có thể làm setuptools làm mới file cache đã gitignore `tools/kannimy-crawler/src/kannimy_crawler.egg-info/SOURCES.txt` — đây không phải thay đổi mã nguồn sản xuất.
- **Test live GPU:** với `Kaggle`, `test_tc03_kaggle_live_gpu_roundtrip_with_tight_timeout` ghi cấu hình tạm `queue_timeout_s = 240`, `run_timeout_s = 600` (không sửa `configs/kaggle.toml`) để tránh treo chờ hàng đợi GPU.
