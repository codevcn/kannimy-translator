"""Standalone CLI entrypoint for `kannimy-uploader`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from kannimy_uploader import __version__
from kannimy_uploader.backends.subprocess_runner import redact_secrets, redact_value, validate_timeout_s
from kannimy_uploader.contracts import ChapterSelection, UploadOptions
from kannimy_uploader.errors import EXIT_INVALID, EXIT_OK, EXIT_RUNTIME, UploaderError
from kannimy_uploader.integrity import load_json_no_duplicates
from kannimy_uploader.ledger import load_upload_state
from kannimy_uploader.paths import ensure_contained_path
from kannimy_uploader.providers.comi_read.provider import ComiReadProvider
from kannimy_uploader.registry import UploadRegistry
from kannimy_uploader.runner import run_unified_upload

DEFAULT_SERVICE = "comi_read"


def _configure_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def build_default_registry() -> UploadRegistry:
    reg = UploadRegistry()
    reg.register(ComiReadProvider())
    return reg


def _emit_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _emit_text_batch(batch: dict[str, Any]) -> None:
    s = batch["summary"]
    print(
        f"[{batch['status']}] service={batch['service']} ns={batch['output_ns']} "
        f"requested={s['requested']} uploaded={s['uploaded']} duplicate={s['duplicate']} "
        f"skipped={s['skipped']} failed={s['failed']} uncertain={s['uncertain']} "
        f"not_attempted={s['not_attempted']} planned={s['planned']}"
    )
    ds = batch.get("destination_summary")
    if isinstance(ds, dict):
        print(f"  DEST: server={ds.get('server')} profile={ds.get('profile')} target={ds.get('target_id')}")
    for w in batch.get("warnings") or []:
        print(f"  WARN: {w}")
    for r in batch.get("results") or []:
        extra = f" ({r['reason_code']})" if r.get("reason_code") else ""
        msg = f": {r['message']}" if r.get("message") else ""
        print(f"  - {r['chapter_id']} (ch.{r['chapter_number']}): {r['status']}{extra}{msg}")


def _add_dest_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--service", default=DEFAULT_SERVICE, help=f"Upload service ID (default: {DEFAULT_SERVICE})")
    parser.add_argument("--server", default=None, help="Target server URL (https:// required outside loopback)")
    parser.add_argument("--profile", default="default", help="Provider profile name (default: default)")
    parser.add_argument("--target", "--library", dest="target", default=None, help="Target library/destination ID")


def _add_selection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("series_dir", help="Path to kannimy-series/1.0 folder")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--chapter", dest="chapter_id", help="Single chapter folder under chapters/")
    group.add_argument("--chapters", nargs="+", dest="chapter_ids", help="Multiple chapter folders under chapters/")
    group.add_argument("--all", action="store_true", dest="select_all", help="Select all chapters under chapters/")
    parser.add_argument("--output-ns", required=True, help="Explicit output namespace (e.g. modal_v1)")


def _add_upload_option_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dry-run", action="store_true", help="Validate & plan without packing, ledger writes, or network")
    parser.add_argument("--continue-on-error", action="store_true", help="Continue remaining chapters after local errors")
    parser.add_argument("--allow-needs-review", action="store_true", help="Allow QA NEEDS_REVIEW flags (never bypasses integrity)")
    parser.add_argument("--overwrite", action="store_true", help="Request remote overwrite if supported by provider")
    scan_group = parser.add_mutually_exclusive_group()
    scan_group.add_argument("--wait-scan", dest="wait_scan", action="store_true", default=True, help="Wait for remote scan completion (default)")
    scan_group.add_argument("--no-wait-scan", dest="wait_scan", action="store_false", help="Do not wait for remote scan completion")
    keep_group = parser.add_mutually_exclusive_group()
    keep_group.add_argument("--keep-pack", dest="keep_pack", action="store_true", default=True, help="Retain staged archive after success (default)")
    keep_group.add_argument("--no-keep-pack", dest="keep_pack", action="store_false", help="Delete staged archive after confirmed success")
    parser.add_argument("--timeout-pack", type=float, default=300.0, help="Pack timeout in seconds")
    parser.add_argument("--timeout-upload", type=float, default=1800.0, help="Upload/resume timeout in seconds")
    parser.add_argument("--json", action="store_true", help="Emit JSON output on stdout")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kannimy-uploader",
        description="Standalone provider-agnostic uploader for kannimy-series/1.0 translated outputs.",
    )
    parser.add_argument("--version", action="version", version=f"kannimy-uploader {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prov = sub.add_parser("providers", help="List registered upload providers and capabilities")
    p_prov.add_argument("--json", action="store_true")

    p_auth = sub.add_parser("auth-status", help="Check authentication status for a provider")
    _add_dest_args(p_auth)
    p_auth.add_argument("--json", action="store_true")

    for alias in ("targets", "libraries"):
        p_tgt = sub.add_parser(alias, help="List remote upload targets / libraries")
        _add_dest_args(p_tgt)
        p_tgt.add_argument("--json", action="store_true")

    p_stat = sub.add_parser("status", help="Read local upload ledger status for a chapter namespace")
    p_stat.add_argument("series_dir", help="Path to kannimy-series/1.0 folder")
    p_stat.add_argument("--chapter", required=True, dest="chapter_id")
    p_stat.add_argument("--output-ns", required=True)
    p_stat.add_argument("--service", default=DEFAULT_SERVICE)
    p_stat.add_argument("--json", action="store_true")

    p_up = sub.add_parser("upload", help="Run Unified Upload Flow for 1 or N chapters")
    _add_selection_args(p_up)
    _add_dest_args(p_up)
    _add_upload_option_args(p_up)

    p_res = sub.add_parser("resume", help="Resume open upload session(s) using the unified runner")
    _add_selection_args(p_res)
    _add_dest_args(p_res)
    _add_upload_option_args(p_res)

    return parser


def main(argv: Sequence[str] | None = None, *, registry: UploadRegistry | None = None) -> int:
    _configure_utf8_streams()
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_INVALID

    reg = registry if registry is not None else build_default_registry()
    want_json = bool(getattr(args, "json", False))
    active_provider = None

    def _scrub_out(value):
        if active_provider is not None:
            scrubber = getattr(active_provider, "redact_for_display", None)
            if callable(scrubber):
                return scrubber(value)
        return redact_value(value)

    try:
        if args.command == "providers":
            rows = reg.describe_providers()
            if want_json:
                _emit_json({"schema_version": 1, "providers": rows})
            else:
                for row in rows:
                    av = row["availability"]
                    print(f"- {row['provider_id']}: available={av['available']} compatible={av['compatible']} version={av.get('version')}")
            return EXIT_OK

        if args.command == "auth-status":
            provider = reg.get(args.service)
            active_provider = provider
            dest = provider.resolve_destination(
                server=args.server, profile=args.profile, target=args.target, require_target=False
            )
            st = provider.auth_status(dest)
            if want_json:
                _emit_json({"schema_version": 1, "service": provider.provider_id, **_scrub_out(st.model_dump(mode="json"))})
            else:
                print(f"service={provider.provider_id} authenticated={st.authenticated} user={st.username} server={st.server_url}")
            return EXIT_OK if st.authenticated else 3

        if args.command in ("targets", "libraries"):
            provider = reg.get(args.service)
            active_provider = provider
            dest = provider.resolve_destination(
                server=args.server, profile=args.profile, target=args.target, require_target=False
            )
            items = provider.list_targets(dest)
            payload = {"schema_version": 1, "service": provider.provider_id, "targets": _scrub_out([t.model_dump(mode="json") for t in items])}
            if want_json:
                _emit_json(payload)
            else:
                for t in items:
                    print(f"- {t.target_id}: {t.name}")
            return EXIT_OK

        if args.command == "status":
            provider = reg.get(args.service)
            active_provider = provider
            sdir = Path(args.series_dir)
            series_path = ensure_contained_path(sdir, "series.json", label="series.json")
            series_json = load_json_no_duplicates(series_path, label="series.json")
            if not isinstance(series_json, dict) or not str(series_json.get("slug") or "").strip():
                raise UploaderError("series.json missing valid slug.", exit_code=EXIT_INVALID, reason_code="integrity_violation")
            state = load_upload_state(
                sdir,
                args.chapter_id,
                args.output_ns,
                provider_id=provider.provider_id,
                series_slug=str(series_json["slug"]),
            )
            validator = getattr(provider, "is_session_id_unsafe", None)
            safe_dests = {}
            for key, rec in state.destinations.items():
                uid = rec.upload_id
                if uid is not None and (
                    (callable(validator) and bool(validator(uid))) or redact_secrets(uid) != uid
                ):
                    uid = None
                safe_rec = rec.model_copy(
                    update={
                        "upload_id": uid,
                        "last_error": _scrub_out(rec.last_error) if rec.last_error else None,
                        "remote_receipt": _scrub_out(rec.remote_receipt) if rec.remote_receipt is not None else None,
                    }
                )
                safe_dests[key] = safe_rec
            safe_state = state.model_copy(update={"destinations": safe_dests})
            payload = _scrub_out(safe_state.model_dump(mode="json"))
            if want_json:
                _emit_json(payload)
            else:
                if not safe_state.destinations:
                    print(f"No upload records for {args.chapter_id} ({args.output_ns}).")
                for key, rec in safe_state.destinations.items():
                    print(f"- [{key}] status={rec.status} target={rec.target_id} upload_id={rec.upload_id} archive={rec.archive_sha256}")
            return EXIT_OK

        if args.command in ("upload", "resume"):
            active_provider = reg.get(args.service)
            selection = ChapterSelection(
                series_dir=Path(args.series_dir),
                output_ns=args.output_ns,
                chapter_id=args.chapter_id,
                chapter_ids=args.chapter_ids,
                select_all=bool(args.select_all),
            )
            options = UploadOptions(
                wait_scan=bool(args.wait_scan),
                overwrite=bool(args.overwrite),
                keep_pack=bool(args.keep_pack),
                continue_on_error=bool(args.continue_on_error),
                allow_needs_review=bool(args.allow_needs_review),
                dry_run=bool(args.dry_run),
                timeout_pack_s=validate_timeout_s(args.timeout_pack),
                timeout_upload_s=validate_timeout_s(args.timeout_upload),
            )
            batch = run_unified_upload(
                reg,
                service=args.service,
                selection=selection,
                server=args.server,
                profile=args.profile,
                target=args.target,
                options=options,
                resume_only=(args.command == "resume"),
            )
            data = _scrub_out(batch.model_dump(mode="json"))
            if want_json:
                _emit_json(data)
            else:
                _emit_text_batch(data)
            return batch.exit_code

        parser.error(f"Unknown command: {args.command}")
        return EXIT_INVALID

    except UploaderError as exc:
        safe_payload = _scrub_out(exc.to_payload())
        if want_json:
            _emit_json({"schema_version": 1, "status": "ERROR", **safe_payload})
        else:
            sys.stderr.write(f"ERROR [{exc.reason_code}]: {safe_payload['message']}\n")
        return exc.exit_code
    except ValueError as exc:
        safe_msg = str(_scrub_out(str(exc)))
        if want_json:
            _emit_json({"schema_version": 1, "status": "ERROR", "reason_code": "invalid_argument", "message": safe_msg})
        else:
            sys.stderr.write(f"ERROR [invalid_argument]: {safe_msg}\n")
        return EXIT_INVALID
    except Exception as exc:
        safe_msg = str(_scrub_out(str(exc)))
        if want_json:
            _emit_json({"schema_version": 1, "status": "ERROR", "reason_code": "runtime_error", "message": safe_msg})
        else:
            sys.stderr.write(f"ERROR [runtime_error]: {safe_msg}\n")
        return EXIT_RUNTIME


if __name__ == "__main__":
    raise SystemExit(main())
