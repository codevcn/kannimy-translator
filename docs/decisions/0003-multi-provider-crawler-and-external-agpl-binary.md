# ADR-0003: Crawler đa nguồn dạng plugin từng website & tách rời binary `manga-downloader` (`AGPL-3.0`)

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

Crawler ban đầu chỉ phục vụ `mangadex.org`, nhưng dự án cần mở rộng sang nhiều website khác (`webtoons.com`, `comix.li`, và các site tương lai) với cùng định dạng đầu vào (URL) và đầu ra (`kannimy-series/1.0`, `kannimy-chapter/1.0`). Các công cụ ngoài có sẵn như `elboletaire/manga-downloader` (`Go`) hỗ trợ nhiều site nhưng mang giấy phép `AGPL-3.0`, khác với `GPL-3.0-only` của `tools/kannimy-crawler`.

## Decision

- Refactor `tools/kannimy-crawler` quanh **1 base contract duy nhất** (`CrawlerProvider`), tách riêng từng website thành một provider plugin (`mangadex`, `webtoons`, `comix`).
- Giữ **`mangadex`** dùng API v5 gốc (`url_plan`, `priority = 100`).
- Triển khai **`webtoons`** và **`comix`** (`staging_fetch`, `priority = 80`) dùng chung backend `backends/manga_downloader.py` + cổng kiểm định `staging.py`.
- **Không bundle/vendor** binary `AGPL-3.0` trong repo; người dùng tự cài bên ngoài và khai báo qua `KANNIMY_MANGA_DOWNLOADER_BIN` hoặc `PATH` (sai đường dẫn cấu hình thì báo lỗi rõ, không âm thầm fallback sang `PATH`).
- Cho phép thiếu `cover_url`/`authors` từ `manga-downloader` hoàn tất với `warnings` (không tự bịa metadata).
- Hoãn `SuwayomiProvider` và `WebtoonDownloaderProvider` sang giai đoạn sau.

## Alternatives Considered

- **Bundle sẵn binary `manga-downloader` trong repo:** Rủi ro giấy phép `AGPL-3.0` và làm phình repo.
- **Một generic fallback provider dùng chung cho mọi URL:** Dễ chọn nhầm chapter/nhóm dịch và khó kiểm soát đặc thù từng site (`ttb`, browser check, disambiguation).
- **Dùng `gallery-dl` ngay:** Hỗ trợ MangaDex/Webtoons nhưng không có extractor generic phù hợp cho `comix`.
- **Tách `UrlPlanProvider`/`StagingFetchProvider` từ đầu:** Premature abstraction khi chỉ có 3 provider.

## Consequences

- **Lợi ích:** Mở rộng website mới chỉ cần thêm 1 thư mục provider + đăng ký trong `registry.py` + 1 file reference trong skill `kannimy-crawl-flow`; ranh giới giấy phép sạch.
- **Đánh đổi:** Người dùng phải tự cài binary ngoài cho nhóm `staging_fetch`; request HTTP của binary Go nằm ngoài bộ lọc SSRF của `ImageDownloader`.
- **Theo dõi:** Xem đặc tả sống tại [../features/crawler.md](../features/crawler.md) và biên bản kế hoạch cũ tại [../archive/kannimy-crawler-v2-spec.md](../archive/kannimy-crawler-v2-spec.md).
