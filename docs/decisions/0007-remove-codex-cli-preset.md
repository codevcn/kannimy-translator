# ADR-0007: Gỡ preset `codex_cli`, giữ nguyên `generic_cmd` cho `kannimy translate`

- **Status:** Superseded by [ADR-0008](./0008-remove-generic-cmd-translate.md)
- **Date:** 2026-12-28

## Context

Sau khi triển khai `TR-06` ([ADR-0005](./0005-isolated-external-cli-translation-adapters.md)), luồng sử dụng chính của dự án vẫn là mở trực tiếp các coding agent (Antigravity, Codex, Claude Code, Cursor...) đọc `AGENTS.md` / `.agents/skills/` và phối hợp với `antigravity_handoff` (`prepare` → dịch JSON → `submit` → `resume`). Riêng preset `codex_cli` (`CodexCliAdapter`, `resolve_codex_argv`, cờ `--model`/`--codex-exe`) chưa từng chạy live model inference thật, dễ gây nhầm lẫn với việc dùng Codex app làm agent điều phối, và làm tăng bề mặt mã nguồn riêng theo một công cụ cụ thể.

## Decision

- **Gỡ bỏ hoàn toàn preset `codex_cli`:** xóa `src/kannimy/local_agent/adapters/codex_cli.py`, gỡ khỏi `AgentRegistry`, `cli.py` (đặt `--agent` mặc định và duy nhất là `generic_cmd`, bỏ `--model` và `--codex-exe`), `pipeline.py`, và gỡ các helper riêng cho Codex (`_windows_codex_target_pairs`, `resolve_codex_argv`, `CODEX_HOME`) trong `src/kannimy/local_agent/subprocess_runner.py`.
- **Giữ nguyên toàn bộ nền tảng cô lập `generic_cmd` của [ADR-0005](./0005-isolated-external-cli-translation-adapters.md):** `kannimy translate` không nạp `.env`, dùng `--cmd-file` + `shell=False`, chặn `.cmd`/`.bat`/`.ps1` trên Windows cả trước lẫn sau `resolve()`, env allowlist/denylist ưu tiên denylist, redaction thống nhất (kể cả biến `pass_env`), `cwd` tạm (không phải OS sandbox cho executable tùy ý), `translate.lock`, guard SHA-256 trên bytes đã đọc, Windows Job Object `KILL_ON_JOB_CLOSE` (POSIX `os.killpg`), kiểm tra `chapters/` bất biến trước/sau mọi attempt và retry tối đa `1` lần theo lớp lỗi cố định.
- Nếu cần gọi `codex.exe` hoặc bất kỳ AI CLI nào khác trong chế độ headless sau này, người dùng có thể cấu hình qua `--agent generic_cmd --cmd-file <argv.json>` mà không phải bảo trì preset riêng trong core.

## Alternatives Considered

- **Giữ nguyên `codex_cli` dù chưa live-test:** Không tốn tài nguyên khi không gọi, nhưng vẫn tạo thêm nhánh code/test phải bảo trì và gây hiểu nhầm rằng Kannimy gắn riêng với Codex CLI.
- **Xóa luôn cả `kannimy translate` và `generic_cmd`:** Thu hẹp quá mức; `generic_cmd` trung lập với mọi công cụ và giữ nguyên hạ tầng cô lập bảo mật đã được kiểm chứng.

## Consequences

- **Lợi ích:** Mã nguồn và bề mặt CLI gọn hơn, trung lập với mọi AI agent/CLI; giảm nhầm lẫn giữa hai chế độ dùng Codex app và `kannimy translate`.
- **Đánh đổi:** Người dùng muốn gọi Codex CLI ở chế độ `kannimy translate` sẽ tự khai báo argv trong file `--cmd-file` với `generic_cmd`. Nhánh cleanup POSIX của `subprocess_runner.py` vẫn mới được kiểm tra qua mock trên Windows.
