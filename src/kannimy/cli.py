"""CLI entrypoint for kannimy-translator (vision -> prepare -> submit -> resume)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .config import CredentialError, load_kannimy_env, redact_secrets
from .pipeline import (
    get_chapter_status,
    run_continuity_export,
    run_kaggle_collect,
    run_prepare_stage,
    run_resume_stage,
    run_reuse_vision_stage,
    run_submit_stage,
    run_vision_stage,
    validate_workspace,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kannimy",
        description="Vietnamese comic localization pipeline (manga-image-translator + vi_pack + local agent).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate series.json, lore.txt, chapter.json, and image SHA-256.")
    p_val.add_argument("series_dir", help="Path to series root folder.")
    p_val.add_argument("--chapter", required=True, help="Chapter folder name (e.g. chapter_56).")
    p_val.add_argument("--skip-hash", action="store_true", help="Skip image SHA-256 verification.")

    p_stat = sub.add_parser("status", help="Show output artifact status for a chapter (no GPU).")
    p_stat.add_argument("series_dir", help="Path to series root folder.")
    p_stat.add_argument("--chapter", required=True, help="Chapter folder name (e.g. chapter_56).")
    p_stat.add_argument("--output-ns", default=None, help="Optional output sub-namespace (e.g. modal, kaggle).")

    p_vis = sub.add_parser("vision", help="Run Detect + OCR + OpenCV/LaMa inpainting via GPU provider.")
    p_vis.add_argument("series_dir")
    p_vis.add_argument("--chapter", required=True)
    p_vis.add_argument("--provider", default="modal", choices=("modal", "kaggle", "mock"))
    p_vis.add_argument("--output-ns", default=None, help="Output sub-namespace (defaults to provider name for isolation).")
    p_vis.add_argument("--two-pass", action="store_true", help="Split detect+OCR from inpainting pass.")
    p_vis.add_argument("--pages", default=None, help="Optional comma-separated page filenames (e.g. 001.png,002.png).")
    p_vis.add_argument("--detector", default="default", choices=("default", "ctd"))
    p_vis.add_argument("--reading-layout", default="standard", choices=("standard", "four_koma", "auto"))
    p_vis.add_argument("--text-threshold", type=float, default=None, help="Optional detector text_threshold override.")
    p_vis.add_argument("--box-threshold", type=float, default=None, help="Optional detector box_threshold override.")

    p_prep = sub.add_parser("prepare", help="Prepare local agent handoff chunk request(s) from regions.json.")
    p_prep.add_argument("series_dir")
    p_prep.add_argument("--chapter", required=True)
    p_prep.add_argument("--output-ns", default=None, help="Optional output sub-namespace (e.g. modal, kaggle, mock).")
    p_prep.add_argument("--agent", default="antigravity_handoff")
    p_prep.add_argument("--continuity", default=None, help="Optional prior chapter continuity snapshot JSON path.")
    p_prep.add_argument("--glossary", default=None, help="Optional glossary JSON file mapping source -> target.")

    p_cexp = sub.add_parser(
        "continuity-export",
        help="Export a verified series continuity snapshot from a completed, rendered chapter.",
    )
    p_cexp.add_argument("series_dir")
    p_cexp.add_argument("--chapter", required=True)
    p_cexp.add_argument("--output-ns", default=None)
    p_cexp.add_argument("--out", required=True, help="Output JSON path under <series_dir>/output/.")
    sum_group = p_cexp.add_mutually_exclusive_group()
    sum_group.add_argument("--summary", default=None, help="Short story summary (<= 1500 chars).")
    sum_group.add_argument("--summary-file", default=None, help="UTF-8 text file containing short story summary.")
    p_cexp.add_argument("--glossary-file", default=None, help="Optional glossary JSON to merge (fail-closed on conflict).")

    p_sub = sub.add_parser("submit", help="Validate and store a local agent translation response JSON.")
    p_sub.add_argument("series_dir")
    p_sub.add_argument("--chapter", required=True)
    p_sub.add_argument("--response", required=True, help="Path to response JSON file.")
    p_sub.add_argument("--output-ns", default=None)
    p_sub.add_argument("--agent", default="antigravity_handoff")
    p_sub.add_argument("--request-id", default=None)
    p_sub.add_argument("--replace", action="store_true", help="Replace an already SUBMITTED chunk (requires --request-id).")

    p_res = sub.add_parser("resume", help="Render translated chapter on CPU from saved clean artifacts (never invokes GPU).")
    p_res.add_argument("series_dir")
    p_res.add_argument("--chapter", required=True)
    p_res.add_argument("--output-ns", default=None)
    p_res.add_argument("--font", default=None, help="Font ID from assets/fonts/registry.json.")
    p_res.add_argument("--compare", action="store_true", help="Also emit 3-column Original|Clean|Translated images.")
    p_res.add_argument("--min-font-size", type=int, default=None, help="Override [rendering].min_font_size from configs/default.toml.")
    p_res.add_argument("--render-overrides", default=None, help="Optional kannimy-render-overrides/1.0 JSON for explicit source preservation.")

    p_rv = sub.add_parser("reuse-vision", help="CPU-only copy of a verified completed vision artifact into a fresh namespace.")
    p_rv.add_argument("series_dir")
    p_rv.add_argument("--chapter", required=True)
    p_rv.add_argument("--from-ns", required=True, help="Existing completed source output namespace.")
    p_rv.add_argument("--output-ns", required=True, help="Fresh target output namespace (refuses overwrite).")

    p_kcol = sub.add_parser(
        "kaggle-collect",
        help="Check and collect a late-completing Kaggle vision job (or reconcile a terminated run).",
    )
    p_kcol.add_argument("series_dir")
    p_kcol.add_argument("--chapter", required=True)
    p_kcol.add_argument("--output-ns", default="kaggle", help="Target output namespace holding input_snapshot.json.")
    p_kcol.add_argument("--job-id", default=None, help="Override expected job_id (defaults to input_snapshot.json).")
    p_kcol.add_argument("--kernel-ref", default=None, help="Optional Kaggle kernel ref '<owner>/<slug>'.")
    p_kcol.add_argument("--two-pass", action="store_true")
    p_kcol.add_argument("--pages", default=None, help="Optional comma-separated page filenames matching original run.")
    p_kcol.add_argument("--detector", default="default", choices=("default", "ctd"))
    p_kcol.add_argument("--reading-layout", default="standard", choices=("standard", "four_koma", "auto"))
    p_kcol.add_argument("--text-threshold", type=float, default=None)
    p_kcol.add_argument("--box-threshold", type=float, default=None)
    p_kcol.add_argument(
        "--mark-failed",
        action="store_true",
        help="Update local ledger/snapshot to FAILED if remote kernel is ERROR/CANCEL_ACKNOWLEDGED.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # T1-B02: Fail-closed credential loading!
    # Missing .env returns {} cleanly; malformed/conflicting credentials MUST block cloud execution
    # and fail fast instead of being silently swallowed.
    try:
        load_kannimy_env()
    except CredentialError as exc:
        print(json.dumps({"status": "CREDENTIAL_ERROR", "error": redact_secrets(str(exc))}, ensure_ascii=False), file=sys.stderr)
        return 2
    except FileNotFoundError:
        # Offline commands without repository root discovery still work when no .env exists.
        if args.command == "vision" and args.provider in ("modal", "kaggle"):
            print(
                json.dumps({"status": "CREDENTIAL_ERROR", "error": "Cannot locate project root/.env for cloud provider."}),
                file=sys.stderr,
            )
            return 2
        if args.command == "kaggle-collect":
            print(
                json.dumps({"status": "CREDENTIAL_ERROR", "error": "Cannot locate project root/.env for Kaggle."}),
                file=sys.stderr,
            )
            return 2

    try:
        if args.command == "validate":
            loaded = validate_workspace(args.series_dir, args.chapter, verify_hashes=not args.skip_hash)
            summary = {
                "status": "OK",
                "series_slug": loaded.series.slug,
                "chapter_id": loaded.chapter_id,
                "language": loaded.chapter.language,
                "reading_direction": loaded.series.reading_direction,
                "page_count": len(loaded.image_paths),
                "has_lore": bool(loaded.lore_text.strip()),
                "hashes_verified": not args.skip_hash,
            }
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0

        if args.command == "status":
            print(json.dumps(get_chapter_status(args.series_dir, args.chapter, output_ns=args.output_ns), ensure_ascii=False, indent=2))
            return 0

        if args.command == "vision":
            selected = [s.strip() for s in args.pages.split(",") if s.strip()] if args.pages else None
            ns = args.output_ns if args.output_ns is not None else args.provider
            res = run_vision_stage(
                args.series_dir,
                args.chapter,
                provider=args.provider,
                detector=args.detector,
                two_pass=args.two_pass,
                selected_pages=selected,
                output_ns=ns,
                reading_layout=args.reading_layout,
                text_threshold=args.text_threshold,
                box_threshold=args.box_threshold,
            )
            print(
                json.dumps(
                    {
                        "status": "OK",
                        "job_id": res.job_id,
                        "provider": res.provider,
                        "output_ns": ns,
                        "mode": res.mode,
                        "pages": len(res.artifact.pages),
                        "regions": len(res.artifact.regions),
                        "artifact_sha256": res.artifact.artifact_sha256,
                        "regions_path": str(res.regions_path),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        if args.command == "prepare":
            reqs = run_prepare_stage(
                args.series_dir,
                args.chapter,
                agent_name=args.agent,
                output_ns=args.output_ns,
                continuity_path=args.continuity,
                glossary_path=args.glossary,
            )
            payload: dict[str, object] = {
                "status": "OK",
                "chunks": len(reqs),
                "request_ids": [r.request_id for r in reqs],
            }
            if args.continuity:
                state_parts = [args.chapter] + ([args.output_ns] if args.output_ns else []) + ["handoff", "state.json"]
                state_file = Path(args.series_dir) / "output" / Path(*state_parts)
                if state_file.is_file():
                    prov = json.loads(state_file.read_text(encoding="utf-8")).get("continuity_provenance")
                    if prov:
                        payload["continuity_provenance"] = prov
                        if prov.get("gap_warning"):
                            payload["gap_warning"] = prov["gap_warning"]
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0

        if args.command == "continuity-export":
            result = run_continuity_export(
                args.series_dir,
                args.chapter,
                output_ns=args.output_ns,
                out_path=args.out,
                summary=args.summary,
                summary_file=args.summary_file,
                glossary_file=args.glossary_file,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "submit":
            raw_text = Path(args.response).read_text(encoding="utf-8")
            resp = run_submit_stage(
                args.series_dir,
                args.chapter,
                raw_text,
                agent_name=args.agent,
                request_id=args.request_id,
                output_ns=args.output_ns,
                replace=args.replace,
            )
            print(
                json.dumps(
                    {
                        "status": "OK",
                        "request_id": resp.request_id,
                        "translations": len(resp.translations),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        if args.command == "resume":
            report = run_resume_stage(
                args.series_dir,
                args.chapter,
                font_id=args.font,
                emit_compare=args.compare,
                min_font_size=args.min_font_size,
                output_ns=args.output_ns,
                render_overrides_path=args.render_overrides,
            )
            print(json.dumps(report.model_dump(), ensure_ascii=False, indent=2))
            return 0

        if args.command == "reuse-vision":
            summary = run_reuse_vision_stage(
                args.series_dir,
                args.chapter,
                from_ns=args.from_ns,
                output_ns=args.output_ns,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0

        if args.command == "kaggle-collect":
            selected = [s.strip() for s in args.pages.split(",") if s.strip()] if args.pages else None
            summary = run_kaggle_collect(
                args.series_dir,
                args.chapter,
                output_ns=args.output_ns,
                job_id=args.job_id,
                kernel_ref=args.kernel_ref,
                detector=args.detector,
                two_pass=args.two_pass,
                selected_pages=selected,
                reading_layout=args.reading_layout,
                text_threshold=args.text_threshold,
                box_threshold=args.box_threshold,
                mark_failed=args.mark_failed,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0 if summary["status"] in ("COLLECTED", "RECONCILED_FAILED") else 1

        return 2
    except Exception as exc:
        print(json.dumps({"status": "ERROR", "error": redact_secrets(str(exc))}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
