# ADR-0008: Gỡ bỏ hoàn toàn `kannimy translate` và adapter `generic_cmd`

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

Sau khi gỡ preset `codex_cli` ([ADR-0007](./0007-remove-codex-cli-preset.md)), `kannimy translate` / `generic_cmd` vẫn giữ lại hơn 2.700 dòng mã nguồn và test cô lập subprocess (Windows Job Object, `posix_pgid`, `translate.lock`, redaction riêng, guard `expected_handoff_guard`), trong khi luồng thực chiến chính là dùng trực tiếp các coding agent (Antigravity, Codex, Claude Code, Cursor...) với `antigravity_handoff` (`prepare` → dịch JSON → `submit` → `resume`). Ngoài ra, nhánh cleanup POSIX của `subprocess_runner.py` vẫn chỉ mới được kiểm thử qua mock trên Windows.

## Decision

- **Gỡ bỏ hoàn toàn `kannimy translate` và `generic_cmd` (`TR-06`):**
  - Xóa `src/kannimy/local_agent/adapters/generic_cmd.py`, `src/kannimy/local_agent/subprocess_runner.py` và `tests/unit/test_cli_adapters.py`.
  - Gỡ đăng ký `generic_cmd` khỏi `AgentRegistry` (`registry.py`), xóa subparser `translate` và nhánh xử lý/redaction riêng trong `cli.py`, xóa `run_translate_stage()` và nhánh `generic_cmd` trong `pipeline.py`.
  - Gỡ `ConcurrentHandoffError` và tham số `expected_handoff_guard` vốn chỉ phục vụ `GenericCmdAdapter` trong `antigravity_handoff.py`.
- **Giữ nguyên `LocalAgentAdapter` (`base.py`) và `AgentRegistry` (`registry.py`):** nếu sau này cần tự động hóa không qua chat agent hoặc triển khai backend trên VPS, dự án sẽ ưu tiên viết **adapter REST API LLM trực tiếp** thay vì subprocess CLI tùy ý.

## Alternatives Considered

- **Giữ nguyên `generic_cmd` làm cổng cắm dự phòng:** Không tốn tài nguyên khi không dùng, nhưng duy trì bề mặt code lớn/phức tạp (`~2.700` dòng code & test) và nợ kiểm chứng cleanup POSIX mà chưa có nhu cầu thực tế.

## Consequences

- **Lợi ích:** Mã nguồn gọn và dễ bảo trì hơn đáng kể; engine còn đúng `10` lệnh CLI rõ ràng; loại bỏ `translate.lock` và giới hạn kiểm chứng mock POSIX của `subprocess_runner.py`.
- **Đánh đổi:** Không còn cơ chế gắn script/CLI dịch ngoài qua `--cmd-file`; muốn chạy dịch tự động headless trong tương lai cần bổ sung adapter mới triển khai `LocalAgentAdapter` (khuyến nghị REST API LLM).
- **Quan hệ ADR:** Thay thế [ADR-0005](./0005-isolated-external-cli-translation-adapters.md) và [ADR-0007](./0007-remove-codex-cli-preset.md) (hai ADR cũ vẫn được giữ nguyên làm hồ sơ lịch sử).
