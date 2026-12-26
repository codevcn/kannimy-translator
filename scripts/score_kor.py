"""Reproducible Korean OCR / Detection / Reading-Order scoring script (KOR-R1-A03).

Explicitly distinguishes:
- ws_only_chars: len(re.sub(r"\\s+", "", NFC(text))) — matches raw 1604-char ground truth count.
- alnum_chars:   len(re.sub(r"[\\s…\\.!?,\\-\\—~♪♥※·\\(\\)\\[\\]\\*\\\"']+", "", NFC(text))) — matches 1375-char stripped count.

Emits a JSON report containing exact GT <-> predicted region_id matches, bbox/panel identifiers,
split-sentence matches, missed items, and both spatial-RTL and GT-narrative inversion counts.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

_WS_ONLY_RE = re.compile(r"\s+")
_PUNCT_STRIP_RE = re.compile(r"[\s…\.!?,\-\—~♪♥※·\(\)\[\]\*\"']+")


def norm_ws_only(text: str) -> str:
    return _WS_ONLY_RE.sub("", unicodedata.normalize("NFC", text))


def norm_punct_stripped(text: str) -> str:
    return _PUNCT_STRIP_RE.sub("", unicodedata.normalize("NFC", text))


def levenshtein(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ca == cb else 1))
            prev = cur
    return dp[-1]


def score_run(regions_json: Path, gt_json: Path, *, page_mid_x: float = 834.0) -> dict:
    art = json.loads(regions_json.read_text(encoding="utf-8"))
    gt_pages = json.loads(gt_json.read_text(encoding="utf-8"))["pages"]

    by_page: dict[str, list[dict]] = {}
    for r in art["regions"]:
        by_page.setdefault(r["page_id"], []).append(r)
    for pid in by_page:
        by_page[pid].sort(key=lambda x: x["reading_order"])

    total_gt = 0
    matched_cnt = 0
    ws_total = 0
    ws_matched = 0
    ws_missed = 0
    ws_edits = 0
    strip_total = 0
    strip_matched = 0
    strip_missed = 0
    strip_edits = 0
    col_transitions: dict[str, int] = {}
    gt_inversions = 0
    cross_col_inversions = 0
    matches_table: list[dict] = []
    missed_items: list[dict] = []

    for pid, pinfo in sorted(gt_pages.items()):
        gt_items = pinfo["clear_text"]
        regs = [
            r for r in by_page.get(pid, [])
            if not r.get("ocr_empty")
            and r.get("semantic_role") != "page_number"
            and r.get("source_text", "").strip()
        ]
        if pinfo["layout"] == "four_koma_2col_rtl":
            cols = [("R" if (r["bbox_xyxy"][0] + r["bbox_xyxy"][2]) / 2.0 >= page_mid_x else "L") for r in regs]
            col_transitions[pid] = sum(1 for a, b in zip(cols, cols[1:]) if a != b)

        used: set[int] = set()
        page_matched: list[tuple[int, int, str, str]] = []

        for gi, gt_s in enumerate(gt_items):
            total_gt += 1
            gt_ws = norm_ws_only(gt_s)
            gt_st = norm_punct_stripped(gt_s)
            ws_total += len(gt_ws)
            strip_total += len(gt_st)

            # Match primary best unused region; also collect adjacent split-region fragments when applicable.
            best = None
            for ri, r in enumerate(regs):
                if ri in used:
                    continue
                nr = norm_punct_stripped(r["source_text"])
                if not nr or not gt_st:
                    if not gt_st and norm_ws_only(r["source_text"]) == gt_ws and gt_ws:
                        best = ((1.0, -ri), ri, r, [r])
                    continue
                ratio = SequenceMatcher(None, gt_st, nr).ratio()
                min_ratio = 0.70 if min(len(gt_st), len(nr)) <= 2 else 0.45
                substr_ok = (len(gt_st) >= 3 and gt_st in nr) or (len(nr) >= 3 and nr in gt_st)
                if ratio >= min_ratio or substr_ok:
                    sc = (ratio, -ri)
                    if best is None or sc > best[0]:
                        best = (sc, ri, r, [r])

            if best is not None:
                _, ri, primary, group = best
                used.add(ri)
                # Merge immediately following fragment(s) if combined text improves match to a split GT line.
                cur_text = primary["source_text"]
                cur_ratio = SequenceMatcher(None, gt_st, norm_punct_stripped(cur_text)).ratio() if gt_st else 1.0
                for ri2 in range(ri + 1, min(len(regs), ri + 3)):
                    if ri2 in used:
                        continue
                    cand_text = cur_text + " " + regs[ri2]["source_text"]
                    cand_ratio = SequenceMatcher(None, gt_st, norm_punct_stripped(cand_text)).ratio() if gt_st else 0.0
                    if cand_ratio >= cur_ratio + 0.12:
                        used.add(ri2)
                        group.append(regs[ri2])
                        cur_text = cand_text
                        cur_ratio = cand_ratio

                matched_cnt += 1
                pred_ws = norm_ws_only(cur_text)
                pred_st = norm_punct_stripped(cur_text)
                ws_matched += len(gt_ws)
                strip_matched += len(gt_st)
                ws_edits += levenshtein(gt_ws, pred_ws)
                strip_edits += levenshtein(gt_st, pred_st)

                col = "R" if (primary["bbox_xyxy"][0] + primary["bbox_xyxy"][2]) / 2.0 >= page_mid_x else "L"
                page_matched.append((gi, primary["reading_order"], col, primary["region_id"]))
                matches_table.append({
                    "page_id": pid,
                    "gt_index": gi,
                    "gt_text": gt_s,
                    "region_ids": [g["region_id"] for g in group],
                    "reading_order": primary["reading_order"],
                    "column": col,
                    "bbox_xyxy": primary["bbox_xyxy"],
                    "pred_text": cur_text,
                    "norm_ratio": round(cur_ratio, 4),
                    "split_merged": len(group) > 1,
                })
            else:
                ws_missed += len(gt_ws)
                strip_missed += len(gt_st)
                missed_items.append({"page_id": pid, "gt_index": gi, "gt_text": gt_s})

        for i in range(len(page_matched)):
            for j in range(i + 1, len(page_matched)):
                if page_matched[i][1] > page_matched[j][1]:
                    gt_inversions += 1
                    if pinfo["layout"] == "four_koma_2col_rtl" and page_matched[i][2] != page_matched[j][2]:
                        cross_col_inversions += 1

    return {
        "job_id": art.get("job_id"),
        "artifact_sha256": art.get("artifact_sha256"),
        "normalization_rules": {
            "ws_only": "NFC + strip whitespace only (explains 1604 chars on bad-girl GT)",
            "punct_stripped": "NFC + strip whitespace and punctuation/symbols (explains 1375 chars on bad-girl GT)",
        },
        "gt_total_items": total_gt,
        "matched_items": matched_cnt,
        "recall_pct": round(100.0 * matched_cnt / max(1, total_gt), 2),
        "ws_only": {
            "total_gt_chars": ws_total,
            "matched_chars": ws_matched,
            "missed_chars": ws_missed,
            "edits_matched": ws_edits,
            "cer_matched_pct": round(100.0 * ws_edits / max(1, ws_matched), 2),
            "cer_e2e_pct": round(100.0 * (ws_edits + ws_missed) / max(1, ws_total), 2),
        },
        "punct_stripped": {
            "total_gt_chars": strip_total,
            "matched_chars": strip_matched,
            "missed_chars": strip_missed,
            "edits_matched": strip_edits,
            "cer_matched_pct": round(100.0 * strip_edits / max(1, strip_matched), 2),
            "cer_e2e_pct": round(100.0 * (strip_edits + strip_missed) / max(1, strip_total), 2),
        },
        "col_transitions_4koma": col_transitions,
        "col_transitions_total": sum(col_transitions.values()),
        "pairwise_inversions_gt_order": gt_inversions,
        "pairwise_inversions_cross_column": cross_col_inversions,
        "missed_items": missed_items,
        "matches_table": matches_table,
    }


def _bbox_metrics(reg_box: list[int] | tuple[int, ...], gt_box: list[int] | tuple[int, ...]) -> tuple[bool, float, float]:
    rx1, ry1, rx2, ry2 = reg_box
    gx1, gy1, gx2, gy2 = gt_box
    cx, cy = (rx1 + rx2) / 2.0, (ry1 + ry2) / 2.0
    gcx, gcy = (gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0
    center_in = (gx1 <= cx <= gx2 and gy1 <= cy <= gy2)
    inter = max(0, min(rx2, gx2) - max(rx1, gx1)) * max(0, min(ry2, gy2) - max(ry1, gy1))
    r_area = max(1, (rx2 - rx1) * (ry2 - ry1))
    g_area = max(1, (gx2 - gx1) * (gy2 - gy1))
    iou = inter / float(max(1, r_area + g_area - inter))
    dist = ((cx - gcx) ** 2 + (cy - gcy) ** 2) ** 0.5
    return center_in, iou, -dist


def _center_in_or_overlaps(reg_box: list[int] | tuple[int, ...], gt_box: list[int] | tuple[int, ...]) -> bool:
    rx1, ry1, rx2, ry2 = reg_box
    gx1, gy1, gx2, gy2 = gt_box
    cx, cy = (rx1 + rx2) / 2.0, (ry1 + ry2) / 2.0
    if gx1 <= cx <= gx2 and gy1 <= cy <= gy2:
        return True
    inter = max(0, min(rx2, gx2) - max(rx1, gx1)) * max(0, min(ry2, gy2) - max(ry1, gy1))
    r_area = max(1, (rx2 - rx1) * (ry2 - ry1))
    return (inter / float(r_area)) >= 0.35


def score_run_spatial(
    regions_json: Path,
    gt_annotated_json: Path,
    *,
    page_mid_x: float = 834.0,
    semantic_state_json: Path | None = None,
    effective_order_json: Path | None = None,
) -> dict:
    """Position-aware scorer using GT bbox/panel annotations (KOR-R2-A02, KOR-R3-A04).

    Enforces strict one-to-one ownership per predicted region across GT items (each region_id
    maps to at most ONE GT item, chosen by best text+spatial match), while preserving multi-region
    split merges onto a single GT item (e.g. p002-r022 + p002-r023 -> GT #20).

    Cleanly separates:
    - spatial_detection_recall: GT item owns >=1 predicted region (incl. empty OCR).
    - ocr_nonempty_recall: GT item owns >=1 non-empty OCR region.
    - ws_only & punct_stripped CER on matched non-empty items and end-to-end.
    """
    art = json.loads(regions_json.read_text(encoding="utf-8"))
    gt_pages = json.loads(gt_annotated_json.read_text(encoding="utf-8"))["pages"]
    by_page: dict[str, list[dict]] = {}
    for r in art["regions"]:
        by_page.setdefault(r["page_id"], []).append(dict(r))

    if effective_order_json is not None and effective_order_json.is_file():
        eff_doc = json.loads(effective_order_json.read_text(encoding="utf-8"))
        if eff_doc.get("artifact_sha256") and art.get("artifact_sha256") and eff_doc["artifact_sha256"] != art["artifact_sha256"]:
            raise ValueError("effective_reading_order.json artifact_sha256 does not match regions.json!")
        eff_map = {item["region_id"]: int(item["effective_reading_order"]) for item in eff_doc.get("regions", [])}
        for pid in by_page:
            for r in by_page[pid]:
                if r["region_id"] in eff_map:
                    r["reading_order"] = eff_map[r["region_id"]]
            by_page[pid].sort(key=lambda x: x["reading_order"])
    else:
        continuations: dict[str, str] = {}
        if semantic_state_json is not None and semantic_state_json.is_file():
            st = json.loads(semantic_state_json.read_text(encoding="utf-8"))
            continuations = dict(st.get("semantic_continuations") or {})
        if continuations:
            import sys
            src_dir = str(Path(__file__).resolve().parents[1] / "src")
            if src_dir not in sys.path:
                sys.path.insert(0, src_dir)
            from kannimy.vision.reading_layout import apply_semantic_continuation_order
            for pid in by_page:
                reordered = apply_semantic_continuation_order(by_page[pid], continuations)
                for idx, r in enumerate(reordered):
                    r["reading_order"] = idx
                by_page[pid] = reordered
        else:
            for pid in by_page:
                by_page[pid].sort(key=lambda x: x["reading_order"])

    total_gt = spatial_hit = ocr_hit = 0
    ws_total = ws_matched = ws_missed = ws_edits = 0
    st_total = st_matched = st_missed = st_edits = 0
    gt_inversions = cross_col_inversions = 0
    col_transitions: dict[str, int] = {}
    matches_table: list[dict] = []
    missed_items: list[dict] = []
    assigned_region_ids: dict[str, list[tuple[str, int]]] = {}

    for pid, pinfo in sorted(gt_pages.items()):
        all_regs = [r for r in by_page.get(pid, []) if r.get("semantic_role") != "page_number"]
        nonempty_regs = [r for r in all_regs if not r.get("ocr_empty") and r.get("source_text", "").strip()]
        if pinfo["layout"] == "four_koma_2col_rtl":
            cols = [("R" if (r["bbox_xyxy"][0] + r["bbox_xyxy"][2]) / 2.0 >= page_mid_x else "L") for r in nonempty_regs]
            col_transitions[pid] = sum(1 for a, b in zip(cols, cols[1:]) if a != b)

        # Assign each predicted region on this page to AT MOST ONE GT item (best text + spatial score).
        gt_items = pinfo["items"]
        owned_all: dict[int, list[dict]] = {item["gt_index"]: [] for item in gt_items}
        owned_ok: dict[int, list[dict]] = {item["gt_index"]: [] for item in gt_items}
        for r in all_regs:
            is_nonempty = (not r.get("ocr_empty")) and bool(r.get("source_text", "").strip())
            r_st = norm_punct_stripped(r.get("source_text", "")) if is_nonempty else ""
            best_owner = None
            for item in gt_items:
                gt_box = item.get("bbox_xyxy")
                if not gt_box or not _center_in_or_overlaps(r["bbox_xyxy"], gt_box):
                    continue
                center_in, iou, neg_dist = _bbox_metrics(r["bbox_xyxy"], gt_box)
                if is_nonempty:
                    gt_st = norm_punct_stripped(item["text"])
                    if gt_st and r_st:
                        sim = SequenceMatcher(None, gt_st, r_st).ratio()
                        substr = int((len(r_st) >= 2 and r_st in gt_st) or (len(gt_st) >= 2 and gt_st in r_st))
                    else:
                        sim = 1.0 if (gt_st == r_st) else 0.0
                        substr = 0
                    score_key = (substr, round(sim, 4), int(center_in), round(iou, 4), neg_dist)
                else:
                    score_key = (0, 0.0, int(center_in), round(iou, 4), neg_dist)
                if best_owner is None or score_key > best_owner[0]:
                    best_owner = (score_key, item["gt_index"])
            if best_owner is not None:
                owner_gi = best_owner[1]
                owned_all[owner_gi].append(r)
                if is_nonempty:
                    owned_ok[owner_gi].append(r)
                    assigned_region_ids.setdefault(r["region_id"], []).append((pid, owner_gi))

        page_matched = []
        for item in gt_items:
            total_gt += 1
            gi = item["gt_index"]
            gt_s = item["text"]
            gt_box = item.get("bbox_xyxy")
            gt_ws = norm_ws_only(gt_s)
            gt_st = norm_punct_stripped(gt_s)
            ws_total += len(gt_ws)
            st_total += len(gt_st)

            hit_all = owned_all.get(gi, [])
            hit_ok = owned_ok.get(gi, [])

            if hit_all:
                spatial_hit += 1
            if hit_ok:
                ocr_hit += 1
                hit_ok.sort(key=lambda r: r["reading_order"])
                merged_text = " ".join(r["source_text"].strip() for r in hit_ok)
                pred_ws = norm_ws_only(merged_text)
                pred_st = norm_punct_stripped(merged_text)
                ws_matched += len(gt_ws)
                st_matched += len(gt_st)
                ws_edits += levenshtein(gt_ws, pred_ws)
                st_edits += levenshtein(gt_st, pred_st)
                primary = hit_ok[0]
                col = "R" if (primary["bbox_xyxy"][0] + primary["bbox_xyxy"][2]) / 2.0 >= page_mid_x else "L"
                page_matched.append((gi, primary["reading_order"], col))
                matches_table.append({
                    "page_id": pid, "gt_index": gi, "panel_id": item.get("panel_id"),
                    "gt_text": gt_s, "gt_bbox_xyxy": gt_box,
                    "region_ids": [r["region_id"] for r in hit_ok],
                    "reading_order": primary["reading_order"], "column": col,
                    "pred_text": merged_text, "split_merged": len(hit_ok) > 1,
                })
            else:
                ws_missed += len(gt_ws)
                st_missed += len(gt_st)
                missed_items.append({
                    "page_id": pid, "gt_index": gi, "panel_id": item.get("panel_id"),
                    "gt_text": gt_s, "gt_bbox_xyxy": gt_box,
                    "spatial_detected_empty_ocr": bool(hit_all),
                })

        for i in range(len(page_matched)):
            for j in range(i + 1, len(page_matched)):
                if page_matched[i][1] > page_matched[j][1]:
                    gt_inversions += 1
                    if pinfo["layout"] == "four_koma_2col_rtl" and page_matched[i][2] != page_matched[j][2]:
                        cross_col_inversions += 1

    dup_assignments = {rid: uses for rid, uses in assigned_region_ids.items() if len(uses) > 1}
    return {
        "mode": "spatial_bbox_annotated",
        "job_id": art.get("job_id"),
        "artifact_sha256": art.get("artifact_sha256"),
        "gt_total_items": total_gt,
        "duplicate_region_assignments": len(dup_assignments),
        "spatial_detected_items": spatial_hit,
        "spatial_detection_recall_pct": round(100.0 * spatial_hit / max(1, total_gt), 2),
        "ocr_matched_items": ocr_hit,
        "ocr_nonempty_recall_pct": round(100.0 * ocr_hit / max(1, total_gt), 2),
        "ws_only": {
            "total_gt_chars": ws_total, "matched_chars": ws_matched, "missed_chars": ws_missed,
            "edits_matched": ws_edits,
            "cer_matched_pct": round(100.0 * ws_edits / max(1, ws_matched), 2),
            "cer_e2e_pct": round(100.0 * (ws_edits + ws_missed) / max(1, ws_total), 2),
        },
        "punct_stripped": {
            "total_gt_chars": st_total, "matched_chars": st_matched, "missed_chars": st_missed,
            "edits_matched": st_edits,
            "cer_matched_pct": round(100.0 * st_edits / max(1, st_matched), 2),
            "cer_e2e_pct": round(100.0 * (st_edits + st_missed) / max(1, st_total), 2),
        },
        "col_transitions_4koma": col_transitions,
        "col_transitions_total": sum(col_transitions.values()),
        "pairwise_inversions_gt_order": gt_inversions,
        "pairwise_inversions_cross_column": cross_col_inversions,
        "missed_items": missed_items,
        "matches_table": matches_table,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Score kannimy regions.json against manual Korean GT.")
    ap.add_argument("--regions", required=True, type=Path)
    ap.add_argument("--gt", type=Path, default=None)
    ap.add_argument("--gt-annotated", type=Path, default=None)
    ap.add_argument("--semantic-state", type=Path, default=None)
    ap.add_argument("--effective-order", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--page-mid-x", type=float, default=834.0)
    args = ap.parse_args()
    if args.gt_annotated is not None:
        res = score_run_spatial(
            args.regions,
            args.gt_annotated,
            page_mid_x=args.page_mid_x,
            semantic_state_json=args.semantic_state,
            effective_order_json=args.effective_order,
        )
    elif args.gt is not None:
        res = score_run(args.regions, args.gt, page_mid_x=args.page_mid_x)
    else:
        raise SystemExit("Provide --gt or --gt-annotated")
    text = json.dumps(res, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
