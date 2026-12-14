"""Acceptance test suite for Closed-Loop Drum Benchmark Milestones M1-M2.

Verifies criteria A (CTgcCjyceuM), B (ofUPpBLmfPA), C (QrN9X6SF-Uk), and D (screening).
Prints a compact summary table with measured numbers, worst 5 bars for B,
long-page candidates for C, and contact sheet paths for D.

Usage:
    python check_m2.py [--run-local] [--force]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from common import REPO_ROOT, REPORTS_DIR, WORK_DIR, load_config, load_manifest
from loop import run_for_video
from test_staff import run_all_staff_tests

REF_VIDEO_DIR = REPO_ROOT / "experiments" / "adt_benchmark" / "reference_video"
REF_BAR_STARTS_PATH = REPO_ROOT / "experiments" / "adt_benchmark" / "out" / "link-song-7a3259" / "ref_bar_starts.json"

OFU_EXPECTED_PAGE_START_BARS = [
    1, 5, 9, 13, 17, 21, 25, 29, 33, 37,
    41, 45, 47, 51, 55, 59, 63, 67, 71, 75,
    79, 83, 87, 91, 95, 97, 101, 105, 109, 113,
    117, 121, 125, 129, 133, 137, 143, 147, 151, 155,
]


def _nearest_split(starts: list[float], target_s: float) -> tuple[float | None, float]:
    if not starts:
        return None, float("inf")
    best = min(starts, key=lambda s: abs(s - target_s))
    return best, abs(best - target_s)


def check_a() -> dict[str, Any]:
    vid = "CTgcCjyceuM"
    pj = WORK_DIR / vid / "pages" / "pages.json"
    cj = WORK_DIR / vid / "cursor.json"
    m = load_manifest(vid)
    if not pj.exists():
        return {"pass": False, "error": "pages.json missing"}
    pdata = json.loads(pj.read_text(encoding="utf-8"))
    cdata = json.loads(cj.read_text(encoding="utf-8")) if cj.exists() else {}
    pages = pdata["pages"]
    starts = [float(p["start_s"]) for p in pages]
    ends = [float(p["end_s"]) for p in pages]

    n_pages = len(pages)
    s27, e27 = _nearest_split(starts, 27.25)
    s155, e155 = _nearest_split(starts, 155.25)
    first_s = starts[0] if starts else None
    last_e = ends[-1] if ends else None
    cursor_flag = bool(cdata.get("cursor", False))

    checks = {
        "page_count_29": n_pages == 29,
        "split_27.25": e27 <= 0.5,
        "split_155.25": e155 <= 0.5,
        "first_start_1.5": first_s is not None and abs(first_s - 1.5) <= 0.5,
        "last_end_214.5": last_e is not None and abs(last_e - 214.5) <= 0.5,
        "no_cursor": not cursor_flag,
        "screen_pass": m.get("stages", {}).get("screen", {}).get("status") == "done",
    }
    return {
        "video_id": vid,
        "pass": all(checks.values()),
        "checks": checks,
        "page_count": n_pages,
        "split_27_25_found": s27,
        "split_155_25_found": s155,
        "first_start_s": first_s,
        "last_end_s": last_e,
        "cursor": cursor_flag,
        "thresholds": pdata.get("thresholds"),
    }


def check_b() -> dict[str, Any]:
    vid = "ofUPpBLmfPA"
    pj = WORK_DIR / vid / "pages" / "pages.json"
    cj = WORK_DIR / vid / "cursor.json"
    m = load_manifest(vid)
    if not pj.exists() or not cj.exists():
        return {"pass": False, "error": "pages.json or cursor.json missing"}

    pdata = json.loads(pj.read_text(encoding="utf-8"))
    cdata = json.loads(cj.read_text(encoding="utf-8"))
    ref_starts = json.loads(REF_BAR_STARTS_PATH.read_text(encoding="utf-8"))

    pages = pdata["pages"]
    starts = [float(p["start_s"]) for p in pages]
    n_pages = len(pages)

    s72, e72 = _nearest_split(starts, 72.0)
    s123, e123 = _nearest_split(starts, 123.6)
    s157, e157 = _nearest_split(starts, 157.9)

    cursor_flag = bool(cdata.get("cursor", False))
    cur_pages = cdata.get("pages", [])
    actual_page_start_bars = [cp["bars"][0]["bar_index"] for cp in cur_pages if cp.get("bars")]
    bar_starts_match = actual_page_start_bars == OFU_EXPECTED_PAGE_START_BARS

    all_bars = [b for cp in cur_pages for b in cp.get("bars", [])]
    paired_errs: list[dict[str, Any]] = []
    for b in all_bars:
        bi = int(b["bar_index"])
        if 1 <= bi <= len(ref_starts) and b["start_s"] is not None:
            err_ms = abs(float(b["start_s"]) - float(ref_starts[bi - 1])) * 1000.0
            signed_ms = (float(b["start_s"]) - float(ref_starts[bi - 1])) * 1000.0
            paired_errs.append({
                "bar": bi,
                "cursor_s": b["start_s"],
                "ref_s": ref_starts[bi - 1],
                "abs_err_ms": round(err_ms, 1),
                "signed_err_ms": round(signed_ms, 1),
                "method": b.get("method"),
            })

    abs_arr = np.array([e["abs_err_ms"] for e in paired_errs], dtype=np.float64) if paired_errs else np.array([])
    med_ms = float(np.median(abs_arr)) if len(abs_arr) else float("inf")
    p90_ms = float(np.percentile(abs_arr, 90)) if len(abs_arr) else float("inf")
    max_ms = float(np.max(abs_arr)) if len(abs_arr) else float("inf")
    worst5 = sorted(paired_errs, key=lambda x: x["abs_err_ms"], reverse=True)[:5]

    checks = {
        "page_count_40": n_pages == 40,
        "split_72.0": e72 <= 0.5,
        "split_123.6": e123 <= 0.5,
        "split_157.9": e157 <= 0.5,
        "cursor_detected": cursor_flag,
        "page_start_bars_exact": bar_starts_match,
        "cursor_median_le_50ms": med_ms <= 50.0,
        "cursor_p90_le_120ms": p90_ms <= 120.0,
        "screen_pass": m.get("stages", {}).get("screen", {}).get("status") == "done",
    }
    return {
        "video_id": vid,
        "pass": all(checks.values()),
        "checks": checks,
        "page_count": n_pages,
        "splits_found": {"72.0": s72, "123.6": s123, "157.9": s157},
        "bars_timed": len(paired_errs),
        "page_start_bars_match": bar_starts_match,
        "cursor_median_ms": round(med_ms, 1),
        "cursor_p90_ms": round(p90_ms, 1),
        "cursor_max_ms": round(max_ms, 1),
        "worst_5_bars": worst5,
        "cursor_wraps_matched": cdata.get("summary", {}).get("wraps_matched_to_pages"),
        "cursor_wraps_total": cdata.get("summary", {}).get("wrap_turns_count"),
        "thresholds": pdata.get("thresholds"),
    }


def check_c() -> dict[str, Any]:
    vid = "QrN9X6SF-Uk"
    pj = WORK_DIR / vid / "pages" / "pages.json"
    cj = WORK_DIR / vid / "cursor.json"
    m = load_manifest(vid)
    if not pj.exists():
        return {"pass": False, "error": "pages.json missing"}

    pdata = json.loads(pj.read_text(encoding="utf-8"))
    cdata = json.loads(cj.read_text(encoding="utf-8")) if cj.exists() else {}
    pages = pdata["pages"]
    durs = [float(p["duration_s"]) for p in pages]
    med_dur = float(np.median(durs)) if durs else 0.0
    long_thr = 1.5 * med_dur
    long_pages = [
        {
            "page": p["page"],
            "start_s": p["start_s"],
            "end_s": p["end_s"],
            "duration_s": p["duration_s"],
            "ratio_to_median": round(float(p["duration_s"]) / max(med_dur, 1e-6), 2),
        }
        for p in pages
        if float(p["duration_s"]) > long_thr
    ]
    screen_ok = m.get("stages", {}).get("screen", {}).get("status") == "done"
    return {
        "video_id": vid,
        "pass": screen_ok and len(pages) > 0,
        "screen_pass": screen_ok,
        "page_count": len(pages),
        "median_page_duration_s": round(med_dur, 2),
        "long_threshold_s": round(long_thr, 2),
        "long_pages": long_pages,
        "cursor": bool(cdata.get("cursor", False)),
    }


def check_d() -> dict[str, Any]:
    known_ids = ("CTgcCjyceuM", "ofUPpBLmfPA", "QrN9X6SF-Uk")
    known_status = {}
    for vid in known_ids:
        m = load_manifest(vid)
        st = m.get("stages", {}).get("screen", {})
        known_status[vid] = {
            "status": st.get("status"),
            "consistent": f"{st.get('metrics', {}).get('frames_consistent')}/{st.get('metrics', {}).get('frames_sampled')}",
            "sp360": st.get("metrics", {}).get("interline_spacing_360p_px"),
            "mode": st.get("metrics", {}).get("mode"),
            "perc": st.get("metrics", {}).get("percussion", {}).get("verdict"),
            "contact_sheet": st.get("outputs", {}).get("contact_sheet"),
        }

    screened_path = REPORTS_DIR / "screened.json"
    fresh_passed: list[dict[str, Any]] = []
    fresh_skipped: list[dict[str, Any]] = []
    fresh_failed: list[dict[str, Any]] = []
    if screened_path.exists():
        sdata = json.loads(screened_path.read_text(encoding="utf-8"))
        for v in sdata.get("videos", []):
            if v["id"] in known_ids:
                continue
            item = {
                "id": v["id"],
                "title": v.get("title"),
                "channel": v.get("channel"),
                "status": v.get("status"),
                "error": v.get("error"),
                "mode": v.get("metrics", {}).get("mode"),
                "sp360": v.get("metrics", {}).get("interline_spacing_360p_px"),
                "det": f"{v.get('metrics', {}).get('frames_consistent')}/{v.get('metrics', {}).get('frames_sampled')}",
                "perc": v.get("metrics", {}).get("percussion", {}).get("verdict"),
                "contact_sheet": v.get("contact_sheet"),
            }
            if v.get("status") == "done":
                fresh_passed.append(item)
            elif v.get("status") == "skipped":
                fresh_skipped.append(item)
            else:
                fresh_failed.append(item)

    all_known_pass = all(known_status[vid]["status"] == "done" for vid in known_ids)
    has_fresh = (len(fresh_passed) + len(fresh_skipped) + len(fresh_failed)) > 0
    return {
        "pass": all_known_pass and has_fresh,
        "all_known_pass": all_known_pass,
        "known": known_status,
        "fresh_total": len(fresh_passed) + len(fresh_skipped) + len(fresh_failed),
        "fresh_passed_count": len(fresh_passed),
        "fresh_skipped_scrolling_count": len(fresh_skipped),
        "fresh_failed_count": len(fresh_failed),
        "fresh_passed": fresh_passed,
        "fresh_skipped": fresh_skipped,
        "fresh_failed": fresh_failed,
    }


def print_table(
    a: dict[str, Any],
    b: dict[str, Any],
    c: dict[str, Any],
    d: dict[str, Any],
    u: dict[str, Any] | None = None,
) -> None:
    print("=" * 88)
    print(f"{'Test':<6} {'Video / Scope':<18} {'Status':<8} {'Key Measured Numbers'}")
    print("-" * 88)
    if u is not None:
        print(
            f"{'Unit':<6} {'Staff detection':<18} {'PASS' if u['pass'] else 'FAIL':<8} "
            f"synthetic={u['synthetic_passed']}/{u['synthetic_total']} real={u['real_passed']}/{u['real_total']}"
        )
    print(
        f"{'A':<6} {'CTgcCjyceuM':<18} {'PASS' if a['pass'] else 'FAIL':<8} "
        f"pages={a.get('page_count')}/29 splits=({a.get('split_27_25_found')},{a.get('split_155_25_found')}) "
        f"range=[{a.get('first_start_s')}..{a.get('last_end_s')}] cursor={a.get('cursor')}"
    )
    sp_b = b.get("splits_found", {})
    print(
        f"{'B':<6} {'ofUPpBLmfPA':<18} {'PASS' if b['pass'] else 'FAIL':<8} "
        f"pages={b.get('page_count')}/40 splits=({sp_b.get('72.0')},{sp_b.get('123.6')},{sp_b.get('157.9')}) "
        f"start_bars={'EXACT' if b.get('page_start_bars_match') else 'MISMATCH'} "
        f"med={b.get('cursor_median_ms')}ms p90={b.get('cursor_p90_ms')}ms"
    )
    print(
        f"{'C':<6} {'QrN9X6SF-Uk':<18} {'PASS' if c['pass'] else 'FAIL':<8} "
        f"pages={c.get('page_count')} med_len={c.get('median_page_duration_s')}s "
        f">1.5x_long={len(c.get('long_pages', []))} cursor={c.get('cursor')}"
    )
    print(
        f"{'D':<6} {'Screening':<18} {'PASS' if d['pass'] else 'FAIL':<8} "
        f"known={sum(1 for v in d['known'].values() if v['status']=='done')}/3 "
        f"fresh={d['fresh_passed_count']} pass / {d['fresh_skipped_scrolling_count']} scroll / {d['fresh_failed_count']} fail "
        f"(total={d['fresh_total']})"
    )
    print("=" * 88)

    if b.get("worst_5_bars"):
        print("\nB. Worst 5 bars (ofUPpBLmfPA cursor vs ref_bar_starts.json):")
        for w in b["worst_5_bars"]:
            print(
                f"  bar {w['bar']:3d}: cursor={w['cursor_s']:7.3f}s  ref={w['ref_s']:7.3f}s  "
                f"err={w['signed_err_ms']:+6.1f}ms (abs {w['abs_err_ms']:.1f}ms, {w['method']})"
            )

    print(f"\nC. QrN9X6SF-Uk pages longer than 1.5x median ({c.get('long_threshold_s')}s):")
    if c.get("long_pages"):
        for lp in c["long_pages"]:
            print(
                f"  page {lp['page']:2d}: {lp['start_s']:6.2f}s - {lp['end_s']:6.2f}s "
                f"({lp['duration_s']:.2f}s, {lp['ratio_to_median']}x median)"
            )
    else:
        print("  (none)")

    print("\nD. Screening contact sheets:")
    print("  Known 3:")
    for vid, info in d["known"].items():
        print(f"    {vid}: {info['status']} det={info['consistent']} sp360={info['sp360']} mode={info['mode']} perc={info['perc']} -> {info['contact_sheet']}")
    if d["fresh_passed"]:
        print(f"  Fresh PASSED ({len(d['fresh_passed'])}):")
        for x in d["fresh_passed"]:
            print(f"    {x['id']}: det={x['det']} sp360={x['sp360']} perc={x['perc']} -> {x['contact_sheet']}")
    if d["fresh_skipped"]:
        print(f"  Fresh SKIPPED scrolling ({len(d['fresh_skipped'])}):")
        for x in d["fresh_skipped"]:
            print(f"    {x['id']}: det={x['det']} sp360={x['sp360']} err={x['error']} -> {x['contact_sheet']}")
    if d["fresh_failed"]:
        print(f"  Fresh FAILED ({len(d['fresh_failed'])}):")
        for x in d["fresh_failed"]:
            print(f"    {x['id']}: det={x['det']} err={x['error']} -> {x['contact_sheet']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run M1-M2 acceptance checks.")
    ap.add_argument("--run-local", action="store_true", help="Run screen/fetch/pages/cursor on the 3 local reference videos first")
    ap.add_argument("--force", action="store_true", help="Force re-run stages when --run-local is set")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    if args.run_local:
        cfg = load_config()
        for vid in ("CTgcCjyceuM", "ofUPpBLmfPA", "QrN9X6SF-Uk"):
            vp = REF_VIDEO_DIR / f"{vid}.mp4"
            run_for_video(vid, cfg, stages=("screen", "fetch", "pages", "cursor"), local_video=vp, force=args.force)

    u = run_all_staff_tests()
    a = check_a()
    b = check_b()
    c = check_c()
    d = check_d()
    print_table(a, b, c, d, u=u)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({"Unit": u, "A": a, "B": b, "C": c, "D": d}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
