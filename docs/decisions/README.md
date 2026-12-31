# Architecture Decision Records (ADRs)

ADR ghi lại **lý do** dự án chọn một hướng kiến trúc thay vì các phương án khác. Các ADR đã `Accepted` **không bao giờ bị xóa hoặc viết đè để xóa lịch sử** — khi đổi hướng, tạo ADR mới và cập nhật trạng thái ADR cũ thành `Superseded by ADR-XXXX`.

## Chỉ mục quyết định

| Số | Quyết định | Trạng thái | Ngày |
| :--- | :--- | :--- | :--- |
| [0001](./0001-upstream-flow-and-local-agent-handoff.md) | Theo luồng `manga-image-translator` upstream + dịch tiếng Việt qua local agent file-handoff | Accepted | 2026-12-23 |
| [0002](./0002-gpu-providers-and-precision-policy.md) | Modal L4 (`bf16`) làm GPU chính, Kaggle T4 (`fp32`) dự phòng, không auto-fallback | Accepted | 2026-12-23 |
| [0003](./0003-multi-provider-crawler-and-external-agpl-binary.md) | Crawler đa nguồn dạng plugin từng website, tách rời binary `manga-downloader` (`AGPL-3.0`) | Accepted | 2026-12-26 |
| [0004](./0004-multichapter-continuity-and-render-overrides.md) | Continuity nhiều chapter, bảo tồn pixel gốc tường minh & giữ mặc định ổn định (`modal run`, `min_font_size = 10`, `0.50/0.70`) | Accepted | 2026-12-27 |
| [0005](./0005-isolated-external-cli-translation-adapters.md) | Cô lập AI CLI ngoài (`TR-06`: `generic_cmd` & preset `codex_cli`, không đọc `.env`, `shell=False`, chặn batch Windows) | Superseded by ADR-0008 | 2026-12-28 |
| [0006](./0006-user-fonts-and-rare-punctuation-borrowing.md) | Quản lý font cá nhân cô lập, bảo toàn `be_vietnam_pro`, SHA-256 bắt buộc & mượn 7 dấu câu hiếm cùng cỡ chữ căn baseline | Accepted | 2026-12-28 |
| [0007](./0007-remove-codex-cli-preset.md) | Gỡ preset `codex_cli`, giữ nguyên `generic_cmd` và toàn bộ cơ chế cô lập `TR-06` | Superseded by ADR-0008 | 2026-12-28 |
| [0008](./0008-remove-generic-cmd-translate.md) | Gỡ hoàn toàn `kannimy translate` và adapter `generic_cmd` (`TR-06`), giữ `antigravity_handoff` và plugin registry | Accepted | 2026-12-28 |
| [0009](./0009-standalone-uploader-and-comi-read-cli.md) | Uploader độc lập dạng plugin (`tools/kannimy-uploader/`), external CLI `comiread-cli >= 0.4.2`, luồng hợp nhất & ranh giới bảo mật | Accepted | 2026-12-31 |
| [0010](./0010-uploader-fail-closed-recovery-and-secret-hygiene.md) | Hợp đồng nghiệp vụ fail-closed, đối soát `UNCERTAIN`, kiểm định receipt & vệ sinh bí mật cho Uploader | Accepted | 2026-12-31 |

## Template (`NNNN-short-title.md`)

```markdown
# ADR-NNNN: <Short Title>

- **Status:** Proposed | Accepted | Superseded by ADR-XXXX
- **Date:** YYYY-MM-DD

## Context
Vấn đề, ràng buộc hoặc trade-off thực tế dẫn tới quyết định này.

## Decision
Phương án được chọn và các bất biến bắt buộc phải giữ.

## Alternatives Considered
Các phương án khác đã cân nhắc và lý do không chọn.

## Consequences
Lợi ích, đánh đổi/rủi ro và việc cần theo dõi tiếp theo.
```
