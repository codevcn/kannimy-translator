# Provider: `mangadex` (`mangadex.org`)

- **Backend:** Official MangaDex REST API v5 + MangaDex@Home (`url_plan`, priority `100`).
- **Supported URLs:** `https://mangadex.org/chapter/<uuid>`, `https://mangadex.org/title/<uuid>/...`, or raw UUIDs.
- **Capabilities:** `list_chapters`, `inspect_series`, `cover` (`original` / `512` / `256`), `language_filter`, `group_filter`, `data_saver`, `auth` (optional OAuth 2.0 Personal API Client).
- **Identity:** Chapter UUID (`provider_chapter_id`).
- **Auth commands:**
  - `python -m kannimy_crawler auth mangadex status --verify --json` (or legacy `auth status`)
  - User runs `auth login --save-client` directly in their own terminal (never paste password/secret in chat).
- **Notes:** Never forward `Authorization` headers to CDN/image nodes. Skip chapters with `external_url != null`.
