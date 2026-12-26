"""CLI entrypoint for kannimy-crawler (provider-agnostic)."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Sequence

from kannimy_crawler.contracts import CrawlOptions, UrlMatch
from kannimy_crawler.errors import (
    EXIT_AMBIGUOUS,
    EXIT_ERROR,
    EXIT_OK,
    AmbiguousTargetError,
    CrawlerError,
    InvalidArgumentError,
    UnsupportedCapabilityError,
)
from kannimy_crawler.importer import KannimyFolderImporter, slugify_series_title
from kannimy_crawler.paths import (
    ensure_no_reparse_ancestors,
    safe_rmtree,
    validate_safe_chapter_folder,
    validate_safe_slug,
)
from kannimy_crawler.registry import get_crawler_registry


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def _emit(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for k, v in payload.items():
            print(f"{k}: {v}")


async def _cmd_inspect(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    registry = get_crawler_registry()
    provider, match = registry.resolve_target(args.url, provider_id=args.provider)
    provider.set_anonymous(bool(args.anonymous))
    async with provider:
        if match.kind == "series":
            series_desc = await provider.inspect_series(match.canonical_url)
            return {"status": "OK", "provider": provider.provider_id, "kind": "series", "series": series_desc.model_dump()}, EXIT_OK
        chapter_desc = await provider.inspect(match.canonical_url)
        return {"status": "OK", "provider": provider.provider_id, "kind": "chapter", "chapter": chapter_desc.model_dump()}, EXIT_OK


async def _cmd_list_chapters(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    registry = get_crawler_registry()
    provider, match = registry.resolve_target(args.url, provider_id=args.provider)
    if not provider.capabilities.supports_list_chapters:
        raise UnsupportedCapabilityError(
            f"Provider '{provider.provider_id}' does not support list-chapters.",
            provider=provider.provider_id,
        )
    series_url = match.series_url or (match.canonical_url if match.kind == "series" else None)
    if not series_url:
        raise InvalidArgumentError(
            f"Cannot derive series URL from '{args.url}' for provider '{provider.provider_id}'.",
            provider=provider.provider_id,
        )
    provider.set_anonymous(bool(args.anonymous))
    async with provider:
        series, chapters = await provider.list_chapters(
            series_url,
            language=args.lang,
            chapter_number=args.chapter,
            group=args.group,
        )
        return {
            "status": "OK",
            "provider": provider.provider_id,
            "series": series.model_dump(),
            "total_matching": len(chapters),
            "chapters": [
                {
                    "provider_chapter_id": c.provider_chapter_id,
                    "chapter_number": c.chapter_number,
                    "volume": c.volume,
                    "title": c.title,
                    "language": c.language,
                    "pages": c.page_count,
                    "scanlation_groups": c.scanlation_groups,
                    "release_date": c.release_date,
                    "external_url": c.external_url,
                    "source_url": c.source_url,
                }
                for c in chapters
            ],
        }, EXIT_OK


async def _cmd_acquire(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    registry = get_crawler_registry()
    provider, match = registry.resolve_target(args.url, provider_id=args.provider)
    provider.set_anonymous(bool(args.anonymous))

    options = CrawlOptions(
        data_saver=bool(args.data_saver),
        max_retries=args.max_retries,
        request_timeout=args.timeout,
        image_concurrency=args.concurrency,
        anonymous=bool(args.anonymous),
        group_filter=args.group,
        max_image_pixels=args.max_image_pixels,
        max_image_dimension=args.max_image_dimension,
        max_image_bytes=args.max_image_bytes,
    )

    if args.slug is not None:
        validate_safe_slug(args.slug)
    if args.chapter_folder is not None:
        validate_safe_chapter_folder(args.chapter_folder)

    # Validate destination path BEFORE creating staging dirs or starting network/backend acquisition.
    if args.series_dir:
        raw_dest = Path(args.series_dir)
        ensure_no_reparse_ancestors(raw_dest, label="series directory")
        validated_series_dir: Path | None = raw_dest.expanduser().resolve()
        validated_out_root: Path | None = None
    else:
        raw_out_root = Path(args.out_root)
        ensure_no_reparse_ancestors(raw_out_root, label="out-root directory")
        validated_series_dir = None
        validated_out_root = raw_out_root.expanduser().resolve()

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if args.staging_dir:
        raw_st = Path(args.staging_dir)
        ensure_no_reparse_ancestors(raw_st, label="staging directory")
        staging_dir = raw_st.expanduser().resolve()
        staging_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="kannimy_crawler_")
        staging_dir = Path(temp_ctx.name)

    slug = args.slug or "comic-series"
    chapter_num = args.chapter or match.chapter_number or "unknown"

    try:
        async with provider:
            target = match
            if match.kind == "series":
                if not args.chapter:
                    raise InvalidArgumentError(
                        "Series URL requires --chapter <num>. Use 'list-chapters' first to inspect available chapters and languages.",
                        provider=provider.provider_id,
                    )
                if not provider.capabilities.supports_list_chapters:
                    raise UnsupportedCapabilityError(
                        f"Provider '{provider.provider_id}' cannot resolve --chapter from a series URL.",
                        provider=provider.provider_id,
                    )
                series, matches = await provider.list_chapters(
                    match.canonical_url,
                    language=args.lang,
                    chapter_number=args.chapter,
                    group=args.group,
                )
                downloadable = [c for c in matches if not c.external_url]
                if not matches:
                    raise FileNotFoundError(
                        f"No chapter '{args.chapter}' found (lang={args.lang or 'any'}, group={args.group or 'any'}) for '{series.title}'."
                    )
                if not downloadable:
                    raise ValueError(
                        f"Chapter '{args.chapter}' exists only as external links: {[c.external_url for c in matches]}"
                    )
                if len(downloadable) > 1:
                    candidates = [
                        {
                            "provider_chapter_id": c.provider_chapter_id,
                            "language": c.language,
                            "pages": c.page_count,
                            "scanlation_groups": c.scanlation_groups,
                            "source_url": c.source_url,
                        }
                        for c in downloadable
                    ]
                    raise AmbiguousTargetError(
                        "Multiple chapters match. Re-run with --lang, --group, or the exact chapter URL.",
                        provider=provider.provider_id,
                        details={"candidates": candidates},
                    )
                selected = downloadable[0]
                reparsed = provider.match(selected.source_url)
                if reparsed is not None and reparsed.kind == "chapter":
                    target = reparsed
                else:
                    target = UrlMatch(
                        kind="chapter",
                        provider_id=provider.provider_id,
                        canonical_url=match.canonical_url,
                        series_url=match.series_url or match.canonical_url,
                        series_id=match.series_id,
                        chapter_id=selected.provider_chapter_id,
                        chapter_number=selected.chapter_number,
                        language=selected.language,
                        confidence=100,
                    )

            crawl_res = await provider.acquire_chapter(
                target,
                options,
                staging_dir,
                include_cover=not bool(args.no_cover),
                cover_size=args.cover_size,
            )

        chapter_desc = crawl_res.manifest.chapter
        chapter_num = chapter_desc.chapter_number
        series_title = crawl_res.manifest.series.title or "comic-series"
        slug = args.slug or slugify_series_title(series_title)
        if validated_series_dir is not None:
            ensure_no_reparse_ancestors(Path(args.series_dir), label="series directory")
            target_series_dir = validated_series_dir
        else:
            assert validated_out_root is not None
            ensure_no_reparse_ancestors(Path(args.out_root), label="out-root directory")
            target_series_dir = validated_out_root / slug
            ensure_no_reparse_ancestors(target_series_dir, stop_at=validated_out_root, label="series directory")

        import_res = KannimyFolderImporter.import_acquisition(
            crawl_res,
            target_series_dir,
            chapter_folder_name=args.chapter_folder,
            source_language=args.source_lang,
            target_language=args.target_lang,
            slug=slug,
            overwrite_chapter=bool(args.overwrite),
            overwrite_cover=bool(args.overwrite_cover or args.overwrite),
        )
        for warning in crawl_res.warnings:
            if warning not in import_res.warnings:
                import_res.warnings.append(warning)

        return {
            "status": "OK",
            "provider": provider.provider_id,
            "series_title": series_title,
            "chapter_number": chapter_desc.chapter_number,
            "language": chapter_desc.language,
            "scanlation_groups": chapter_desc.scanlation_groups,
            "downloaded_pages": crawl_res.downloaded_pages,
            "total_pages": crawl_res.total_pages,
            "cover_filename": import_res.cover_filename,
            "cover_sha256": import_res.cover_sha256,
            "elapsed_time_s": crawl_res.elapsed_time_s,
            "warnings": import_res.warnings,
            "import": import_res.model_dump(),
        }, EXIT_OK
    finally:
        if temp_ctx is not None and not args.keep_staging:
            temp_ctx.cleanup()
        elif temp_ctx is not None and args.keep_staging:
            safe_slug = validate_safe_slug(slugify_series_title(slug))
            safe_ch = validate_safe_chapter_folder(KannimyFolderImporter.format_chapter_folder_name(chapter_num))
            tmp_root = Path(tempfile.gettempdir())
            kept = tmp_root / f"kannimy_staging_{safe_slug}_{safe_ch}"
            if kept.exists() or kept.is_symlink():
                safe_rmtree(kept, allowed_parent=tmp_root, label="kept staging directory")
            shutil.copytree(staging_dir, kept)
            temp_ctx.cleanup()


async def _cmd_fetch_cover(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    registry = get_crawler_registry()
    provider, match = registry.resolve_target(args.url, provider_id=args.provider)
    if not provider.capabilities.supports_cover:
        raise UnsupportedCapabilityError(
            f"Provider '{provider.provider_id}' does not support standalone cover download.",
            provider=provider.provider_id,
        )
    provider.set_anonymous(bool(args.anonymous))
    temp_ctx = tempfile.TemporaryDirectory(prefix="kannimy_cover_")
    staging_dir = Path(temp_ctx.name)
    try:
        async with provider:
            if match.kind == "chapter":
                chapter = await provider.inspect(match.canonical_url)
                series = chapter.series
            else:
                series = await provider.inspect_series(match.canonical_url)
            if series is None or not series.cover_url:
                raise FileNotFoundError(f"No cover URL found for '{args.url}'.")

            options = CrawlOptions(
                max_retries=args.max_retries,
                request_timeout=args.timeout,
                anonymous=bool(args.anonymous),
            )
            cover_asset = await provider.download_cover(
                series,
                staging_dir,
                options=options,
                cover_size=args.cover_size,
            )
            if cover_asset is None:
                raise FileNotFoundError(f"Could not resolve cover image target for '{series.title}'.")

        raw_series_dir = Path(args.series_dir)
        ensure_no_reparse_ancestors(raw_series_dir, label="series directory")
        series_dir = raw_series_dir.expanduser().resolve()
        filename, sha256_hex, copied = KannimyFolderImporter.import_cover(
            staging_dir / cover_asset.filename,
            cover_asset,
            series_dir,
            overwrite_cover=bool(args.overwrite),
        )
        return {
            "status": "OK",
            "provider": provider.provider_id,
            "series_title": series.title,
            "cover_filename": filename,
            "cover_path": str(series_dir / filename),
            "cover_sha256": sha256_hex,
            "width": cover_asset.width,
            "height": cover_asset.height,
            "size_bytes": cover_asset.size_bytes,
            "cover_size": args.cover_size,
            "copied": copied,
        }, EXIT_OK
    finally:
        temp_ctx.cleanup()


async def _cmd_mangadex_auth(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    from kannimy_crawler.providers.mangadex.auth import MangaDexAuthError, MangaDexTokenManager
    from kannimy_crawler.providers.mangadex.client import MangaDexClient

    tm = MangaDexTokenManager()
    action = args.auth_command

    if action == "login":
        username = args.username or os.environ.get("MANGADEX_USERNAME")
        password = os.environ.get("MANGADEX_PASSWORD")
        client_id = args.client_id or os.environ.get("MANGADEX_CLIENT_ID")
        client_secret = os.environ.get("MANGADEX_CLIENT_SECRET")

        if not all((username, password, client_id, client_secret)):
            if not sys.stdin.isatty():
                raise MangaDexAuthError(
                    "Missing credentials in non-interactive session. Run 'auth login' directly in your terminal "
                    "(hidden prompt) or set MANGADEX_USERNAME, MANGADEX_PASSWORD, MANGADEX_CLIENT_ID, MANGADEX_CLIENT_SECRET."
                )
            if not username:
                username = input("MangaDex username: ").strip()
            if not password:
                password = getpass.getpass("MangaDex password (hidden): ")
            if not client_id:
                client_id = input("MangaDex Personal Client ID (personal-client-...): ").strip()
            if not client_secret:
                client_secret = getpass.getpass("MangaDex Personal Client Secret (hidden): ")

        st = await tm.login_with_password(
            username=username or "",
            password=password or "",
            client_id=client_id or "",
            client_secret=client_secret or "",
            save_client=bool(args.save_client),
        )
        return {"status": "OK", "provider": "mangadex", "auth": st}, EXIT_OK

    if action == "status":
        st = tm.status()
        payload: dict[str, Any] = {"status": "OK", "provider": "mangadex", "auth": st}
        if args.verify:
            client = MangaDexClient(token_manager=tm, use_auth=True)
            try:
                check = await client.check_auth()
                payload["server_authenticated"] = bool(check.get("isAuthenticated"))
                payload["permissions_count"] = len(check.get("permissions") or [])
            except Exception as exc:
                payload["server_authenticated"] = False
                payload["verify_error"] = str(exc)
            finally:
                await client.close()
        return payload, EXIT_OK

    if action == "refresh":
        await tm.refresh_access_token()
        return {"status": "OK", "provider": "mangadex", "auth": tm.status()}, EXIT_OK

    if action == "logout":
        out = tm.logout(clear_client=bool(args.clear_client))
        out["provider"] = "mangadex"
        return out, EXIT_OK

    raise InvalidArgumentError(f"Unknown auth command: {action}", provider="mangadex")


async def _cmd_auth(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    target_provider = (args.auth_provider or "mangadex").strip().lower()
    registry = get_crawler_registry()
    try:
        provider = registry.get(target_provider)
    except KeyError as exc:
        raise InvalidArgumentError(str(exc)) from exc
    if not provider.capabilities.supports_auth:
        raise UnsupportedCapabilityError(
            f"Provider '{target_provider}' does not support authentication.",
            provider=target_provider,
        )
    if target_provider == "mangadex":
        return await _cmd_mangadex_auth(args)
    raise UnsupportedCapabilityError(
        f"Auth CLI is not configured for provider '{target_provider}'.",
        provider=target_provider,
    )


def _add_auth_action_subparsers(auth_sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_login = auth_sub.add_parser("login", help="Log in via interactive hidden prompt (never stores password).")
    p_login.add_argument("--username", default=None, help="Account username (or provider env var).")
    p_login.add_argument("--client-id", default=None, help="Personal Client ID (or provider env var).")
    p_login.add_argument(
        "--save-client",
        action="store_true",
        help="Save client_id & client_secret outside repo (~/.kannimy/) for auto-refresh.",
    )
    p_login.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_status = auth_sub.add_parser("status", help="Show non-secret auth state.")
    p_status.add_argument("--verify", action="store_true", help="Verify token live with provider API.")
    p_status.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_refresh = auth_sub.add_parser("refresh", help="Refresh access token using stored refresh_token.")
    p_refresh.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_logout = auth_sub.add_parser("logout", help="Delete local tokens.")
    p_logout.add_argument("--clear-client", action="store_true", help="Also delete saved client credentials file.")
    p_logout.add_argument("--json", action="store_true", help="Emit JSON output.")


def _normalize_auth_argv(argv: Sequence[str]) -> list[str]:
    """Allow both `auth <provider> <action> ...` and legacy `auth <action> ...` (defaults to mangadex)."""
    items = list(argv)
    legacy_actions = {"login", "status", "refresh", "logout"}
    if len(items) >= 2 and items[0] == "auth" and items[1] not in legacy_actions and not items[1].startswith("-"):
        provider_name = items[1]
        return ["auth", "--provider", provider_name, *items[2:]]
    return items


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kannimy-crawler",
        description="Standalone multi-provider comic acquisition CLI producing kannimy-series/1.0 and kannimy-chapter/1.0 folders.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prov = sub.add_parser("providers", help="List registered acquisition providers.")
    p_prov.add_argument("--details", action="store_true", help="Include priority, capabilities, and runtime availability.")
    p_prov.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_insp = sub.add_parser("inspect", help="Inspect a series or chapter URL without downloading images.")
    p_insp.add_argument("url", help="Comic series or chapter URL (or provider-supported ID).")
    p_insp.add_argument("--provider", default=None, help="Explicitly select a provider ID.")
    p_insp.add_argument("--anonymous", action="store_true", help="Ignore saved auth tokens for this call.")
    p_insp.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_list = sub.add_parser("list-chapters", help="List chapters for a comic series URL.")
    p_list.add_argument("url", help="Comic series URL (or chapter URL if provider can derive series).")
    p_list.add_argument("--provider", default=None, help="Explicitly select a provider ID.")
    p_list.add_argument("--lang", default=None, help="Filter by translated language code (e.g. en, vi, ja).")
    p_list.add_argument("--chapter", default=None, help="Filter by chapter number (e.g. 1, 56, 1.5).")
    p_list.add_argument("--group", default=None, help="Filter by scanlation group name.")
    p_list.add_argument("--anonymous", action="store_true", help="Ignore saved auth tokens for this call.")
    p_list.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_acq = sub.add_parser("acquire", help="Download a chapter and import into kannimy folder layout.")
    p_acq.add_argument("url", help="Chapter URL, or series URL combined with --chapter.")
    dest_group = p_acq.add_mutually_exclusive_group(required=True)
    dest_group.add_argument("--out-root", help="Parent directory; creates <out-root>/<kebab-slug>/.")
    dest_group.add_argument("--series-dir", help="Exact series folder path.")
    p_acq.add_argument("--provider", default=None, help="Explicitly select a provider ID.")
    p_acq.add_argument("--chapter", default=None, help="Chapter number (required when URL is a series URL).")
    p_acq.add_argument("--lang", default=None, help="Language filter when resolving a series URL (e.g. en).")
    p_acq.add_argument("--group", default=None, help="Scanlation group filter when disambiguating chapters.")
    p_acq.add_argument("--slug", default=None, help="Override kebab-case series slug.")
    p_acq.add_argument("--chapter-folder", default=None, help="Override chapter folder name (default chapter_XX).")
    p_acq.add_argument("--source-lang", default=None, help="Override source_language in series.json/chapter.json.")
    p_acq.add_argument("--target-lang", default="vi", help="Target language in series.json (default vi).")
    p_acq.add_argument("--data-saver", action="store_true", help="Use compressed images when supported by provider.")
    p_acq.add_argument("--cover-size", choices=("original", "512", "256"), default="original", help="Cover image size (default original).")
    p_acq.add_argument("--no-cover", action="store_true", help="Skip downloading the series cover image.")
    p_acq.add_argument("--overwrite-cover", action="store_true", help="Overwrite existing cover.<ext> at series root.")
    p_acq.add_argument("--concurrency", type=int, default=4, help="Max concurrent image downloads (default 4).")
    p_acq.add_argument("--max-retries", type=int, default=4, help="Max retry attempts per request (default 4).")
    p_acq.add_argument("--timeout", type=float, default=30.0, help="Request timeout seconds (default 30).")
    p_acq.add_argument("--max-image-pixels", type=int, default=None, help="Override max allowed pixels per image.")
    p_acq.add_argument("--max-image-dimension", type=int, default=None, help="Override max allowed width/height per image.")
    p_acq.add_argument("--max-image-bytes", type=int, default=None, help="Override max allowed bytes per image.")
    p_acq.add_argument("--staging-dir", default=None, help="Optional persistent staging dir.")
    p_acq.add_argument("--keep-staging", action="store_true", help="Retain temporary staging directory copy.")
    p_acq.add_argument("--overwrite", action="store_true", help="Overwrite existing chapter directory and cover if present.")
    p_acq.add_argument("--anonymous", action="store_true", help="Ignore saved auth tokens for this call.")
    p_acq.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_cov = sub.add_parser("fetch-cover", help="Download only the series cover image to <series_dir>/cover.<ext>.")
    p_cov.add_argument("url", help="Series URL or chapter URL.")
    p_cov.add_argument("--provider", default=None, help="Explicitly select a provider ID.")
    p_cov.add_argument("--series-dir", required=True, help="Exact series root folder where cover.<ext> will be saved.")
    p_cov.add_argument("--cover-size", choices=("original", "512", "256"), default="original", help="Cover image size (default original).")
    p_cov.add_argument("--overwrite", action="store_true", help="Overwrite existing cover.<ext> if present.")
    p_cov.add_argument("--max-retries", type=int, default=4, help="Max retry attempts per request (default 4).")
    p_cov.add_argument("--timeout", type=float, default=30.0, help="Request timeout seconds (default 30).")
    p_cov.add_argument("--anonymous", action="store_true", help="Ignore saved auth tokens for this call.")
    p_cov.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_auth = sub.add_parser("auth", help="Manage provider authentication (syntax: auth [provider] <login|status|refresh|logout>).")
    p_auth.add_argument("--provider", dest="auth_provider", default="mangadex", help="Provider ID (default mangadex).")
    auth_sub = p_auth.add_subparsers(dest="auth_command", required=True)
    _add_auth_action_subparsers(auth_sub)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_utf8_stdio()
    parser = build_parser()
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    args = parser.parse_args(_normalize_auth_argv(raw_argv))

    try:
        if args.command == "providers":
            registry = get_crawler_registry()
            payload: dict[str, Any] = {"status": "OK", "providers": registry.list_providers()}
            if args.details:
                payload["details"] = registry.describe_providers()
            _emit(payload, as_json=args.json)
            return EXIT_OK
        if args.command == "inspect":
            payload, code = asyncio.run(_cmd_inspect(args))
            _emit(payload, as_json=args.json)
            return code
        if args.command == "list-chapters":
            payload, code = asyncio.run(_cmd_list_chapters(args))
            _emit(payload, as_json=args.json)
            return code
        if args.command == "acquire":
            payload, code = asyncio.run(_cmd_acquire(args))
            _emit(payload, as_json=args.json)
            return code
        if args.command == "fetch-cover":
            payload, code = asyncio.run(_cmd_fetch_cover(args))
            _emit(payload, as_json=args.json)
            return code
        if args.command == "auth":
            payload, code = asyncio.run(_cmd_auth(args))
            _emit(payload, as_json=args.json)
            return code
        parser.error(f"Unknown command: {args.command}")
    except CrawlerError as exc:
        _emit(exc.to_payload(), as_json=bool(getattr(args, "json", False)))
        return exc.exit_code
    except Exception as exc:
        err_payload = {
            "status": "ERROR",
            "error_type": type(exc).__name__,
            "retryable": False,
            "message": str(exc),
        }
        _emit(err_payload, as_json=bool(getattr(args, "json", False)))
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
