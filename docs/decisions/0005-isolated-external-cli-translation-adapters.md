# ADR-0005: Cô lập AI CLI ngoài (`TR-06`: `generic_cmd` & preset `codex_cli`)

- **Status:** Superseded by [ADR-0008](./0008-remove-generic-cmd-translate.md) *(trước đó gỡ `codex_cli` theo [ADR-0007](./0007-remove-codex-cli-preset.md); nay đã gỡ toàn bộ `TR-06`)*
- **Date:** 2026-12-28

## Context

Sau khi chốt định hướng phát hành bản **Local CLI / Open-source** trước (trì hoãn Backend/Web/App), Kannimy cần cho phép người dùng chạy bước dịch tự động bằng bất kỳ công cụ AI CLI nào đã cài trên máy (`codex`, CLI nội bộ, script Python, v.v.) mà vẫn giữ nguyên `StrictTranslationValidator`, `handoff/state.json`, tính bất biến của `chapters/` và ranh giới bảo mật của bản GPU cloud.

Gọi trực tiếp chuỗi shell (`shell=True`) hoặc gắn cứng SDK của một nhà cung cấp LLM sẽ gây 3 rủi ro lớn: command injection / thoát ký tự trên Windows batch (`.cmd`/`.bat`/`.ps1`), rò rỉ token GPU cloud (`MODAL_*`, `KAGGLE_*`, `HF_TOKEN`) từ `.env` sang tiến trình bên thứ ba, và khóa chặt dự án vào một hãng LLM kèm chi phí/khóa API riêng.

## Decision

- **Không đọc `.env` khi chạy `kannimy translate`:** `cli.py` bỏ qua `load_kannimy_env()` đối với lệnh `translate`. Tiến trình AI CLI con chỉ nhận env theo allowlist tối thiểu với denylist luôn ưu tiên (`MODAL_*`, `KAGGLE_*`, `HF_TOKEN`, `PYTHONPATH`, `PYTHONHOME`, `NODE_OPTIONS`, `NODE_PATH`, `BASH_ENV`, `ENV`, `LD_PRELOAD`, `DYLD_*`), kèm redaction thống nhất (kể cả biến `pass_env` nghi chứa secret) trong log, thông báo lỗi và `--dry-run`.
- **Dùng file cấu hình argv JSON (`--cmd-file`) + `shell=False`:** `GenericCmdAdapter` cấm placeholder ở `argv[0]`, yêu cầu placeholder (`{prompt_file}`, `{output_file}`) chiếm trọn một phần tử argv, kiểm tra SHA-256 trên đúng bytes đã đọc, cô lập `cwd` tạm (lưu ý: không phải OS-level filesystem sandbox cho executable tùy ý), dùng khóa `translate.lock` tách khỏi `state.lock`, timeout hữu hạn kèm Windows Job Object `KILL_ON_JOB_CLOSE` (POSIX kill process group).
- **Chặn `.cmd`/`.bat`/`.ps1` trên Windows cả trước lẫn sau `resolve()`:** ngăn command injection qua shell wrapper và chặn bypass qua symlink trỏ tới script batch. Riêng preset `CodexCliAdapter` resolve trực tiếp native `codex.exe` (hoặc `node.exe` + `@openai/codex/bin/codex.js`) và truyền cờ an toàn (`--sandbox read-only`, `--ephemeral`, `--skip-git-repo-check`, `--ignore-user-config`, stdin `-`, `--output-last-message`).
- **Tái sử dụng `AntigravityHandoffAdapter` (composition):** `translate` không tự gọi `vision`, `resume` hay `continuity-export`, giữ tương thích hoàn toàn với quy trình `submit` / `resume` hiện hành và chỉ retry tối đa `1` lần mặc định cho lỗi validation/format/pronoun với thông báo cố định theo lớp lỗi.

## Alternatives Considered

- **Gọi chuỗi lệnh shell (`shell=True`):** Dễ viết hơn nhưng mở rộng nguy cơ command injection, vỡ escaping khi đường dẫn/lời thoại chứa dấu tiếng Việt hoặc khoảng trắng, và khó quản lý cây tiến trình con khi timeout.
- **Tích hợp cứng SDK/API của một hãng LLM (OpenAI/Gemini/Anthropic SDK):** Tạo phụ thuộc trực tiếp vào API key, billing và điều khoản của một nhà cung cấp; trùng lặp với mục tiêu Local CLI tận dụng công cụ AI sẵn có trên máy người dùng.
- **Cho phép chạy shim `.cmd`/`.bat`/`.ps1` của npm trên Windows:** Tiện lúc resolve `codex.cmd` nhưng buộc qua `cmd.exe`/PowerShell, làm yếu rào chống injection; resolve thẳng native binary hoặc `node.exe` + entrypoint JS an toàn hơn.

## Consequences

- **Lợi ích:** Cô lập sạch credential GPU khỏi AI CLI bên ngoài; mở rộng được cho mọi AI CLI tương lai mà không thêm SDK hãng LLM; giữ nguyên kiểm định 1-to-1 và tính bất biến `chapters/`. (`KANNIMY-TR06-CLI-ADAPTERS-001` đã `APPROVED` Round 4/6.)
- **Đánh đổi / Giới hạn:** `cwd` tạm không thay thế OS sandbox cho binary tùy ý do người dùng chọn; `codex_cli` hiện mới kiểm chứng bằng fixture subprocess và lệnh không suy luận (`--version`/`exec --help`), chưa chạy live model inference; đường cleanup POSIX mới kiểm tra qua mock trên Windows. Chi tiết hành vi sống xem tại [../features/translation-pipeline.md](../features/translation-pipeline.md).
