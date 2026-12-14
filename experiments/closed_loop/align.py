"""Page-anchored alignment and system-independent page quality gate for closed-loop OMR keys.

Imports 2 ms RMS DrumSep kick/snare stem onset extraction and one-to-one matching from
experiments/adt_benchmark/{reference,bench_common}.py (no duplication).

Two alignment axes:
  1) Cursor-primary (when cursor.json has bar times): cursor bar starts lock page/bar identity,
     then audio stem onsets calibrate global A/V (scale, offset) and optional +-60 ms within-page
     refinement, plus audio agreement check.
  2) Audio page-anchored DP (when no cursor, or --no-cursor): fits one global tempo scale over
     all pages (notated BPM * scale), constrains each page's playing interval to its display
     window [display_start - 0.5 s, display_end + 0.5 s] with cross-page continuity (penalizing
     discontinuity while allowing recovery if a prior page had a wrong bar count / was dropped),
     followed by optional +-60 ms within-page refinement.

Usage:
    python align.py <video_id> [--bpm 135] [--stems-dir PATH] [--engine gold|D] [--no-cursor]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from common import (
    REPO_ROOT,
    atomic_write_json,
    load_manifest,
    stage_is_completed,
    update_stage,
    video_work_dir,
)

_ADT_DIR = REPO_ROOT / "experiments" / "adt_benchmark"
if str(_ADT_DIR) not in sys.path:
    sys.path.insert(0, str(_ADT_DIR))

from bench_common import CLASSES, match  # noqa: E402
from reference import _near, stem_onsets  # noqa: E402

HAT_VOICES = {"HH", "HHh", "HO", "HX", "HF"}
VOICE_TO_CLASS = {
    "BD": "kick",
    "SD": "snare",
    "SR": "snare",
    "SG": "snare",
    "T1": "tom",
    "T2": "tom",
    "FT": "tom",
    "CR": "cymbal",
    "CR2": "cymbal",
    "RD": "cymbal",
    "RB": "cymbal",
    "RC": "cymbal",
}

DISPLAY_PAD_S = 0.5
REFINE_WINDOW_S = 0.060
REFINE_STEP_S = 0.002
GATE_MIN_KS_EVENTS = 8
GATE_TOL_S = 0.025
GATE_CONTROL_SHIFT_S = 0.100
GATE_BAD_MARGIN = 0.15
GATE_MAD_K = 3.0
GATE_MIN_SIGMA = 0.075


def voice_class(voice: str) -> str:
    return "hat" if voice in HAT_VOICES else VOICE_TO_CLASS.get(voice, "other")


def _extract_page_events(
    expanded: dict[str, Any],
    pages_meta: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Group expanded linear bars by page with display windows and local bar/slot coords."""
    meta_by_page = {int(p["page"]): p for p in pages_meta}
    stats_by_page = {int(p["page"]): p for p in expanded["pages"]}
    bars_by_page: dict[int, list[dict[str, Any]]] = {}
    for b in expanded["bars"]:
        bars_by_page.setdefault(int(b["page"]), []).append(b)

    out: list[dict[str, Any]] = []
    for p_stat in expanded["pages"]:
        pi = int(p_stat["page"])
        pm = meta_by_page.get(pi, {})
        pbars = bars_by_page.get(pi, [])
        ks_rel = {"kick": [], "snare": []}
        all_ev = []
        for bi, b in enumerate(pbars):
            for e in b.get("events", []):
                sl = e.get("slot")
                if sl is None:
                    continue
                v = e["voice"]
                c = voice_class(v)
                rel_bars = bi + float(sl) / 16.0  # in bar units relative to page start
                all_ev.append((rel_bars, c, v, bi, float(sl), b["bar"]))
                if c in ks_rel:
                    ks_rel[c].append(rel_bars)
        out.append({
            "page": pi,
            "n_bars": len(pbars),
            "first_bar": p_stat["first_bar"],
            "bars": pbars,
            "display_start_s": float(pm.get("start_s", 0.0)),
            "display_end_s": float(pm.get("end_s", 0.0)),
            "duration_s": p_stat.get("duration_s"),
            "sanity_ratio": p_stat.get("sanity_ratio"),
            "sanity_flag": bool(p_stat.get("sanity_flag", False)),
            "ks_rel": {c: np.sort(np.array(v, dtype=np.float64)) for c, v in ks_rel.items()},
            "all_ev": all_ev,
        })
    return out


def _page_match_count(
    ons: dict[str, np.ndarray],
    ks_rel: dict[str, np.ndarray],
    t0: float,
    bar_s: float,
    tol: float = 0.025,
) -> int:
    return (
        _near(ons["kick"], t0 + ks_rel["kick"] * bar_s, tol)
        + _near(ons["snare"], t0 + ks_rel["snare"] * bar_s, tol)
    )


def _page_one_to_one_rate(
    ons: dict[str, np.ndarray],
    al_ks: dict[str, np.ndarray],
    tol: float = GATE_TOL_S,
    shift_s: float = 0.0,
) -> tuple[float, int, int]:
    """One-to-one matched kick+snare share within tol (same metric as reference.align_reference)."""
    n_tot = len(al_ks["kick"]) + len(al_ks["snare"])
    if n_tot == 0:
        return 0.0, 0, 0
    tp = 0
    for c in ("kick", "snare"):
        arr = al_ks[c]
        if len(arr) > 0:
            tp += len(match(ons[c], np.sort(arr + shift_s), tol)[0])
    return tp / n_tot, tp, n_tot


def _candidate_starts_for_page(
    ons: dict[str, np.ndarray],
    pg: dict[str, Any],
    bar_s: float,
    step_s: float = 0.005,
    top_k: int = 12,
) -> list[tuple[float, int]]:
    """Find top_k local-maxima candidate start times inside [display_start - 0.5, display_end + 0.5]."""
    n_bars = pg["n_bars"]
    dur_est = n_bars * bar_s
    w_lo = max(0.0, pg["display_start_s"] - DISPLAY_PAD_S)
    w_hi = pg["display_end_s"] + DISPLAY_PAD_S
    t_lo = w_lo
    t_hi = w_hi - dur_est
    if t_hi < t_lo:
        # Page nominal length exceeds display window + 1s (e.g., extra bar misread or early page turn):
        # search around display_start within +-0.5*bar_s
        t_lo = max(0.0, pg["display_start_s"] - max(DISPLAY_PAD_S, 0.5 * bar_s))
        t_hi = pg["display_start_s"] + max(DISPLAY_PAD_S, 0.5 * bar_s)

    n_ks = len(pg["ks_rel"]["kick"]) + len(pg["ks_rel"]["snare"])
    if n_ks == 0:
        # Rest-only page: single candidate anchored to display_start
        return [(max(t_lo, min(t_hi, pg["display_start_s"])), 0)]

    grid = np.arange(t_lo, t_hi + 1e-6, step_s)
    if len(grid) == 0:
        grid = np.array([t_lo])
    scores = np.array([_page_match_count(ons, pg["ks_rel"], float(t), bar_s, tol=0.030) for t in grid], dtype=np.int32)

    # Non-maximum suppression with min separation of 0.20 * bar_s to keep distinct beat/bar candidates
    min_sep = max(1, int(round(0.20 * bar_s / step_s)))
    order = np.argsort(scores)[::-1]
    taken = np.zeros(len(grid), dtype=bool)
    cands: list[tuple[float, int]] = []
    for idx in order:
        if taken[idx]:
            continue
        lo = max(0, int(idx) - min_sep)
        hi = min(len(grid), int(idx) + min_sep + 1)
        taken[lo:hi] = True
        cands.append((float(grid[idx]), int(scores[idx])))
        if len(cands) >= top_k:
            break
    return cands


def _dp_page_starts(
    pages: list[dict[str, Any]],
    cands_per_page: list[list[tuple[float, int]]],
    bar_s: float,
    skip_pages: set[int] | None = None,
) -> tuple[list[float], float]:
    """Viterbi DP across pages maximizing audio matches while enforcing page-to-page continuity.

    Continuity: page k start ≈ page (k-1) end = t_{k-1} + n_bars_{k-1} * bar_s (+-0.5 bar).
    Allows recovery via a finite jump penalty if an earlier page had a wrong bar count or was skipped.
    """
    skip_set = skip_pages or set()
    P = len(pages)
    if P == 0:
        return [], 0.0

    # DP over candidate indices per page
    dp: list[np.ndarray] = []
    back: list[np.ndarray] = []

    # Page 0: small preference for starting close to display_start_s on ties
    c0 = cands_per_page[0]
    s0 = np.array([sc - 0.05 * abs(t - pages[0]["display_start_s"]) for t, sc in c0], dtype=np.float64)
    dp.append(s0)
    back.append(np.full(len(c0), -1, dtype=np.int32))

    # Median kick+snare count per page sets natural scale for continuity vs jump penalty
    ks_counts = [len(p["ks_rel"]["kick"]) + len(p["ks_rel"]["snare"]) for p in pages]
    med_ks = float(np.median([c for c in ks_counts if c > 0])) if any(ks_counts) else 16.0
    jump_pen = max(8.0, 0.55 * med_ks)
    cont_slope = max(6.0, 0.40 * med_ks)  # penalty per bar of drift within +-0.5 bar

    for k in range(1, P):
        ck = cands_per_page[k]
        cp = cands_per_page[k - 1]
        prev_nb = pages[k - 1]["n_bars"]
        prev_skipped = (pages[k - 1]["page"] in skip_set) or (prev_nb == 0)

        scores_k = np.full(len(ck), -1e12, dtype=np.float64)
        back_k = np.zeros(len(ck), dtype=np.int32)

        for j, (tj, sc_j) in enumerate(ck):
            best_v = -1e12
            best_i = 0
            for i, (ti, _) in enumerate(cp):
                if prev_skipped:
                    pen = 0.0
                else:
                    t_pred = ti + prev_nb * bar_s
                    err = abs(tj - t_pred)
                    if err <= 0.12 * bar_s:
                        # Tightly continuous: gentle linear pull toward exact global grid
                        pen = 2.0 * (err / bar_s)
                    elif err <= 0.50 * bar_s:
                        pen = cont_slope * (err / bar_s)
                    else:
                        # Beyond +-0.5 bar: large jump penalty (only used to recover from wrong bar count)
                        pen = jump_pen + 0.5 * (err / bar_s)
                val = dp[k - 1][i] + sc_j - pen
                if val > best_v:
                    best_v = val
                    best_i = i
            scores_k[j] = best_v
            back_k[j] = best_i
        dp.append(scores_k)
        back.append(back_k)

    # Backtrack
    idx = int(np.argmax(dp[-1]))
    total_score = float(dp[-1][idx])
    chosen = [0.0] * P
    for k in range(P - 1, -1, -1):
        chosen[k] = cands_per_page[k][idx][0]
        idx = int(back[k][idx])
    return chosen, total_score


def _fit_global_scale_and_pages(
    ons: dict[str, np.ndarray],
    pages: list[dict[str, Any]],
    bpm: float,
    scale_span: float = 0.005,
    skip_pages: set[int] | None = None,
) -> tuple[float, list[float]]:
    """Fit one global tempo scale over all pages and solve page start times via DP."""
    bar_s_nom = 240.0 / bpm
    # Precompute candidate peaks once at nominal scale (page length ~7-10s -> 0.005 scale is <20ms intra-page)
    cands_nom = [_candidate_starts_for_page(ons, pg, bar_s_nom, step_s=0.005, top_k=12) for pg in pages]

    # Coarse scale search (step 0.0005), then fine (step 0.0001) around top 2 coarse scales
    coarse_scales = np.arange(1.0 - scale_span, 1.0 + scale_span + 1e-6, 0.0005)
    coarse_res: list[tuple[float, float]] = []
    for sc in coarse_scales:
        _, tot = _dp_page_starts(pages, cands_nom, bar_s_nom * float(sc), skip_pages=skip_pages)
        coarse_res.append((tot, float(sc)))
    coarse_res.sort(reverse=True)
    top_sc = coarse_res[0][1]

    # Fine search around best coarse scale, re-evaluating exact page match counts at each scale
    fine_lo = max(1.0 - scale_span, top_sc - 0.0008)
    fine_hi = min(1.0 + scale_span, top_sc + 0.0008)
    fine_scales = np.arange(fine_lo, fine_hi + 1e-7, 0.0001)

    best_score = -1e12
    best_sc = top_sc
    best_starts: list[float] = []
    for sc in fine_scales:
        sc_f = float(sc)
        bar_s = bar_s_nom * sc_f
        # Re-score candidates at exact bar_s (25ms tol)
        cands_sc = [
            [(t0, _page_match_count(ons, pg["ks_rel"], t0, bar_s, tol=0.025)) for t0, _ in cands_nom[pi]]
            for pi, pg in enumerate(pages)
        ]
        starts, tot = _dp_page_starts(pages, cands_sc, bar_s, skip_pages=skip_pages)
        # Also evaluate exact continuous-grid score for tight pages to refine scale cleanly
        if tot > best_score:
            best_score = tot
            best_sc = sc_f
            best_starts = starts

    # Final linear scale refinement on all continuous pages (removes residual ~0.0001 drift)
    bar_s_best = bar_s_nom * best_sc
    refined_starts = _refine_pages_local(ons, pages, best_starts, bar_s_best, max_shift_s=REFINE_WINDOW_S)
    # Re-fit global scale from refined starts of consecutive continuous pairs
    pair_x: list[float] = []
    pair_y: list[float] = []
    for k in range(1, len(pages)):
        if (pages[k - 1]["page"] in (skip_pages or set())) or pages[k - 1]["n_bars"] == 0:
            continue
        n_ks_prev = len(pages[k - 1]["ks_rel"]["kick"]) + len(pages[k - 1]["ks_rel"]["snare"])
        n_ks_curr = len(pages[k]["ks_rel"]["kick"]) + len(pages[k]["ks_rel"]["snare"])
        if n_ks_prev < 6 or n_ks_curr < 6:
            continue
        dt_actual = refined_starts[k] - refined_starts[k - 1]
        dt_nom = pages[k - 1]["n_bars"] * bar_s_nom
        if abs(dt_actual - dt_nom * best_sc) <= 0.15 * bar_s_best:
            pair_x.append(dt_nom)
            pair_y.append(dt_actual)
    if len(pair_x) >= 3:
        # Median ratio is robust to any single-page outlier
        ratios = [y / x for x, y in zip(pair_x, pair_y)]
        sc_med = float(np.median(ratios))
        if abs(sc_med - 1.0) <= scale_span:
            best_sc = sc_med
            bar_s_best = bar_s_nom * best_sc
            # Re-solve DP with final exact global scale
            cands_final = [
                [(t0, _page_match_count(ons, pg["ks_rel"], t0, bar_s_best, tol=0.025)) for t0, _ in cands_nom[pi]]
                for pi, pg in enumerate(pages)
            ]
            best_starts, _ = _dp_page_starts(pages, cands_final, bar_s_best, skip_pages=skip_pages)

    return best_sc, best_starts


def _refine_pages_local(
    ons: dict[str, np.ndarray],
    pages: list[dict[str, Any]],
    page_starts: list[float],
    bar_s: float,
    max_shift_s: float = REFINE_WINDOW_S,
) -> list[float]:
    """Small within-page refinement (+-60 ms) maximizing 25 ms kick/snare stem onset matches."""
    shifts = np.arange(-max_shift_s, max_shift_s + 1e-7, REFINE_STEP_S)
    out: list[float] = []
    for pg, t0 in zip(pages, page_starts):
        n_ks = len(pg["ks_rel"]["kick"]) + len(pg["ks_rel"]["snare"])
        if n_ks < 4:
            out.append(t0)
            continue
        best_d = 0.0
        best_key = (-1, 0.0)
        for d in shifts:
            df = float(d)
            m = _page_match_count(ons, pg["ks_rel"], t0 + df, bar_s, tol=0.025)
            key = (m, -abs(df))
            if key > best_key:
                best_key = key
                best_d = df
        out.append(t0 + best_d)
    return out


def _align_with_cursor(
    ons: dict[str, np.ndarray],
    pages: list[dict[str, Any]],
    cursor_data: dict[str, Any],
    bpm: float,
    refine_local: bool = True,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Use cursor.json bar times as the primary axis; check & calibrate A/V clock against audio onsets."""
    bar_s_nom = 240.0 / bpm
    cur_by_page = {int(cp["page"]): cp for cp in cursor_data.get("pages", [])}

    # Estimate global cursor tempo from linear slope of (bar_index -> start_s) over all timed cursor bars
    cur_idx_pts: list[float] = []
    cur_t_pts: list[float] = []
    for cp in cursor_data.get("pages", []):
        for b in cp.get("bars", []):
            if b.get("start_s") is not None and b.get("bar_index") is not None:
                cur_idx_pts.append(float(b["bar_index"]))
                cur_t_pts.append(float(b["start_s"]))
    if len(cur_idx_pts) >= 4:
        slope, _ = np.polyfit(np.array(cur_idx_pts), np.array(cur_t_pts), 1)
        med_cur_bar_s = float(slope) if (0.5 * bar_s_nom <= slope <= 1.5 * bar_s_nom) else bar_s_nom
    else:
        med_cur_bar_s = bar_s_nom

    # 1) Primary axis: anchor each page's start at its first cursor bar start
    raw_page_starts: list[float] = []
    for pg in pages:
        pi = pg["page"]
        cp = cur_by_page.get(pi)
        cbars = [float(b["start_s"]) for b in (cp.get("bars", []) if cp else []) if b.get("start_s") is not None]
        raw_page_starts.append(cbars[0] if cbars else pg["display_start_s"])

    # 2) Audio check on raw cursor axis + fit global A/V clock (scale, offset)
    raw_ks = {"kick": [], "snare": []}
    for pg, t0 in zip(pages, raw_page_starts):
        for c in ("kick", "snare"):
            if len(pg["ks_rel"][c]) > 0:
                raw_ks[c].append(t0 + pg["ks_rel"][c] * med_cur_bar_s)
    raw_ks_arr = {
        c: np.sort(np.concatenate(v)) if v else np.array([], dtype=np.float64)
        for c, v in raw_ks.items()
    }
    raw_rate, _, _ = _page_one_to_one_rate(ons, raw_ks_arr, tol=GATE_TOL_S)
    raw_ctrl, _, _ = _page_one_to_one_rate(ons, raw_ks_arr, tol=GATE_TOL_S, shift_s=GATE_CONTROL_SHIFT_S)

    # Fit single global A/V clock calibration (removes container offset & cursor-vs-audio BPM clock drift)
    t_mid = float(np.median(raw_page_starts)) if raw_page_starts else 0.0
    o_best = max(
        np.arange(-0.25, 0.251, 0.004),
        key=lambda o: _near(ons["kick"], raw_ks_arr["kick"] + o, 0.030) + _near(ons["snare"], raw_ks_arr["snare"] + o, 0.030),
    )
    best_cal = (-1, 1.0, float(o_best))
    for sc in np.arange(0.996, 1.0041, 0.0001):
        for o in np.arange(o_best - 0.08, o_best + 0.081, 0.003):
            tk = (raw_ks_arr["kick"] - t_mid) * sc + t_mid + o
            ts = (raw_ks_arr["snare"] - t_mid) * sc + t_mid + o
            m = _near(ons["kick"], tk, 0.025) + _near(ons["snare"], ts, 0.025)
            if (m, -abs(o)) > (best_cal[0], -abs(best_cal[2])):
                best_cal = (m, float(sc), float(o))
    _, av_scale, av_offset = best_cal

    bar_s_cal = med_cur_bar_s * av_scale
    cal_page_starts = [(t0 - t_mid) * av_scale + t_mid + av_offset for t0 in raw_page_starts]

    # 3) Optional small within-page audio refinement (+-60 ms) around cursor page start
    if refine_local:
        final_page_starts = _refine_pages_local(ons, pages, cal_page_starts, bar_s_cal, max_shift_s=REFINE_WINDOW_S)
    else:
        final_page_starts = cal_page_starts

    final_bar_starts_per_page = [
        [t0 + i * bar_s_cal for i in range(pg["n_bars"])]
        for pg, t0 in zip(pages, final_page_starts)
    ]

    cal_info = {
        "axis": "cursor_primary",
        "notated_bpm": round(float(bpm), 3),
        "raw_cursor_hit_rate_25ms": round(raw_rate, 3),
        "raw_cursor_control_100ms": round(raw_ctrl, 3),
        "av_scale": round(av_scale, 5),
        "av_offset_ms": round(av_offset * 1000.0, 1),
        "effective_bar_s": round(bar_s_cal, 4),
        "global_scale_vs_notated_bpm": round(bar_s_cal / bar_s_nom, 5),
    }
    return final_bar_starts_per_page, cal_info


def _evaluate_page_quality_gate(
    ons: dict[str, np.ndarray],
    pages: list[dict[str, Any]],
    bar_starts_per_page: list[list[float]],
    bar_s: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute per-page system-independent audio onset agreement vs 100 ms shifted control."""
    raw_stats: list[dict[str, Any]] = []
    for pg, bstarts in zip(pages, bar_starts_per_page):
        nb = len(bstarts)
        al_ks = {"kick": [], "snare": []}
        for _, c, _, bi, sl, _ in pg["all_ev"]:
            if c not in al_ks or bi >= nb:
                continue
            b_dur = (bstarts[bi + 1] - bstarts[bi]) if (bi + 1 < nb) else bar_s
            if not (0.5 * bar_s <= b_dur <= 1.5 * bar_s):
                b_dur = bar_s
            al_ks[c].append(bstarts[bi] + (sl / 16.0) * b_dur)
        al_arr = {c: np.sort(np.array(v, dtype=np.float64)) for c, v in al_ks.items()}
        rate, tp, n_ks = _page_one_to_one_rate(ons, al_arr, tol=GATE_TOL_S, shift_s=0.0)
        ctrl, ctrl_tp, _ = _page_one_to_one_rate(ons, al_arr, tol=GATE_TOL_S, shift_s=GATE_CONTROL_SHIFT_S)
        raw_stats.append({
            "page": pg["page"],
            "n_bars": nb,
            "n_ks": n_ks,
            "ks_matched_25ms": tp,
            "hit_rate_25ms": round(rate, 4) if n_ks > 0 else None,
            "control_100ms": round(ctrl, 4) if n_ks > 0 else None,
            "sanity_ratio": pg["sanity_ratio"],
            "sanity_flag": pg["sanity_flag"],
            "display_start_s": pg["display_start_s"],
            "display_end_s": pg["display_end_s"],
            "bar_starts_s": [round(t, 4) for t in bstarts],
        })

    # Song-relative gate threshold: median - 3 * MAD (scaled to sigma) over pages with >= 8 kick+snare
    valid_rates = np.array([s["hit_rate_25ms"] for s in raw_stats if s["n_ks"] >= GATE_MIN_KS_EVENTS], dtype=np.float64)
    if len(valid_rates) > 0:
        med = float(np.median(valid_rates))
        mad = float(np.median(np.abs(valid_rates - med)))
        sigma = max(GATE_MIN_SIGMA, 1.4826 * mad)
        rel_thr = max(0.0, med - GATE_MAD_K * sigma)
    else:
        med = mad = sigma = rel_thr = 0.0

    for s in raw_stats:
        if s["n_ks"] < GATE_MIN_KS_EVENTS:
            s["gate_status"] = "insufficient_evidence"
            s["audio_gate_fail"] = False
            s["audio_gate_bad_fail"] = False
            s["dropped"] = False
            s["drop_reason"] = None
            s["flagged"] = True
            s["flag_reason"] = f"insufficient_evidence (ks={s['n_ks']}<{GATE_MIN_KS_EVENTS})"
        else:
            hr = float(s["hit_rate_25ms"])
            cr = float(s["control_100ms"])
            audio_fail = hr < rel_thr
            bad_fail = hr < (cr + GATE_BAD_MARGIN)
            drop = (s["sanity_flag"] and audio_fail) or bad_fail
            reasons = []
            if bad_fail:
                reasons.append(f"audio_bad_fail:{hr:.3f}<ctrl({cr:.3f})+{GATE_BAD_MARGIN}")
            if s["sanity_flag"] and audio_fail:
                reasons.append(f"sanity({s['sanity_ratio']})_and_audio_fail:{hr:.3f}<{rel_thr:.3f}")
            s["audio_gate_fail"] = audio_fail
            s["audio_gate_bad_fail"] = bad_fail
            s["dropped"] = drop
            s["drop_reason"] = "; ".join(reasons) if reasons else None
            flag_reasons = []
            if s["sanity_flag"] and not drop:
                flag_reasons.append(f"sanity_ratio={s['sanity_ratio']} (kept: audio gate passed)")
            if audio_fail and not drop:
                flag_reasons.append(f"audio_below_rel_thr:{hr:.3f}<{rel_thr:.3f} (kept: sanity ok & above control)")
            s["flagged"] = bool(flag_reasons) or drop
            s["flag_reason"] = "; ".join(flag_reasons) if flag_reasons else s["drop_reason"]
            s["gate_status"] = "dropped" if drop else ("flagged" if s["flagged"] else "pass")

    gate_summary = {
        "min_ks_events": GATE_MIN_KS_EVENTS,
        "median_hit_rate": round(med, 4),
        "mad": round(mad, 4),
        "sigma_mad": round(sigma, 4),
        "rel_threshold": round(rel_thr, 4),
        "control_margin": GATE_BAD_MARGIN,
        "pages_total": len(raw_stats),
        "pages_kept": sum(1 for s in raw_stats if not s["dropped"]),
        "pages_dropped": sum(1 for s in raw_stats if s["dropped"]),
        "pages_flagged_kept": sum(1 for s in raw_stats if s["flagged"] and not s["dropped"]),
    }
    return raw_stats, gate_summary


def align_expanded(
    expanded: dict[str, Any],
    pages_meta: list[dict[str, Any]],
    bpm: float,
    stems_dir: Path,
    cursor_data: dict[str, Any] | None = None,
    use_cursor: bool = True,
    refine_local: bool = True,
    scale_span: float = 0.005,
) -> dict[str, Any]:
    """Run page-anchored alignment + page quality gate.

    Returns dict with:
      - alignment_info, gate_summary, pages (per-page bar_starts_s & gate metrics),
      - bar_starts_s (flat list of bar start times for all bars in expanded),
      - events (aligned list of {time_sec, class5, voice, page, bar, dropped}).
    """
    pages = _extract_page_events(expanded, pages_meta)
    n_k = sum(len(p["ks_rel"]["kick"]) for p in pages)
    n_s = sum(len(p["ks_rel"]["snare"]) for p in pages)
    ons = {
        "kick": stem_onsets(stems_dir, "kick", max(50, int(1.3 * max(1, n_k)))),
        "snare": stem_onsets(stems_dir, "snare", max(50, int(1.3 * max(1, n_s)))),
    }

    has_cursor = bool(use_cursor and cursor_data and cursor_data.get("cursor"))
    bar_s_nom = 240.0 / bpm

    if has_cursor:
        bar_starts_per_page, align_info = _align_with_cursor(ons, pages, cursor_data, bpm, refine_local=refine_local)  # type: ignore[arg-type]
        eff_bar_s = float(align_info["effective_bar_s"])
        page_stats, gate_summary = _evaluate_page_quality_gate(ons, pages, bar_starts_per_page, eff_bar_s)
    else:
        # Pass 1: fit global scale and DP page starts
        global_scale, dp_starts = _fit_global_scale_and_pages(ons, pages, bpm, scale_span=scale_span)
        eff_bar_s = bar_s_nom * global_scale
        final_starts = _refine_pages_local(ons, pages, dp_starts, eff_bar_s, max_shift_s=REFINE_WINDOW_S) if refine_local else dp_starts
        bar_starts_per_page = [[t0 + i * eff_bar_s for i in range(pg["n_bars"])] for pg, t0 in zip(pages, final_starts)]
        page_stats, gate_summary = _evaluate_page_quality_gate(ons, pages, bar_starts_per_page, eff_bar_s)

        # Pass 2: if any page was dropped by the quality gate, re-run DP ignoring continuity from dropped pages
        dropped_set = {s["page"] for s in page_stats if s["dropped"]}
        if dropped_set:
            global_scale, dp_starts = _fit_global_scale_and_pages(ons, pages, bpm, scale_span=scale_span, skip_pages=dropped_set)
            eff_bar_s = bar_s_nom * global_scale
            final_starts = _refine_pages_local(ons, pages, dp_starts, eff_bar_s, max_shift_s=REFINE_WINDOW_S) if refine_local else dp_starts
            bar_starts_per_page = [[t0 + i * eff_bar_s for i in range(pg["n_bars"])] for pg, t0 in zip(pages, final_starts)]
            page_stats, gate_summary = _evaluate_page_quality_gate(ons, pages, bar_starts_per_page, eff_bar_s)

        align_info = {
            "axis": "audio_page_dp",
            "notated_bpm": bpm,
            "global_scale": round(global_scale, 5),
            "effective_bar_s": round(eff_bar_s, 4),
            "refine_local_ms": int(round(REFINE_WINDOW_S * 1000)) if refine_local else 0,
        }

    # Build flat aligned event list and bar start list
    flat_bar_starts: list[float] = []
    aligned_events: list[dict[str, Any]] = []
    for pg, bstarts, ps in zip(pages, bar_starts_per_page, page_stats):
        nb = len(bstarts)
        flat_bar_starts.extend(bstarts)
        is_dropped = bool(ps["dropped"])
        for _, c, v, bi, sl, gbar in pg["all_ev"]:
            if bi >= nb or c not in CLASSES:
                continue
            b_dur = (bstarts[bi + 1] - bstarts[bi]) if (bi + 1 < nb) else eff_bar_s
            if not (0.5 * eff_bar_s <= b_dur <= 1.5 * eff_bar_s):
                b_dur = eff_bar_s
            t_ev = bstarts[bi] + (sl / 16.0) * b_dur
            aligned_events.append({
                "time_sec": round(float(t_ev), 4),
                "class5": c,
                "voice": v,
                "page": pg["page"],
                "bar": gbar,
                "dropped": is_dropped,
            })

    aligned_events.sort(key=lambda e: (e["time_sec"], e["class5"], e["voice"]))
    return {
        "alignment_info": align_info,
        "gate_summary": gate_summary,
        "pages": page_stats,
        "bar_starts_s": [round(float(t), 4) for t in flat_bar_starts],
        "events": aligned_events,
    }


def validate_against_ref_bar_starts(
    bar_starts_s: list[float],
    ref_bar_starts_path: Path,
) -> dict[str, Any]:
    """Compare aligned bar starts against experiments/adt_benchmark/out/<song>/ref_bar_starts.json."""
    ref = json.loads(ref_bar_starts_path.read_text(encoding="utf-8"))
    n = min(len(bar_starts_s), len(ref))
    diffs_ms = np.array([(bar_starts_s[i] - ref[i]) * 1000.0 for i in range(n)], dtype=np.float64)
    abs_ms = np.abs(diffs_ms)
    worst = sorted(
        [(float(abs_ms[i]), i + 1, round(bar_starts_s[i], 4), round(ref[i], 4), round(float(diffs_ms[i]), 1)) for i in range(n)],
        reverse=True,
    )[:5]
    med = float(np.median(abs_ms)) if n else float("inf")
    p95 = float(np.percentile(abs_ms, 95)) if n else float("inf")
    mx = float(np.max(abs_ms)) if n else float("inf")
    return {
        "n_bars_compared": n,
        "median_abs_ms": round(med, 2),
        "p95_abs_ms": round(p95, 2),
        "max_abs_ms": round(mx, 2),
        "median_signed_ms": round(float(np.median(diffs_ms)), 2) if n else None,
        "pass": (med <= 10.0) and (p95 <= 40.0),
        "worst_5": [{"bar": b, "aligned_s": a, "ref_s": r, "signed_ms": s} for _, b, a, r, s in worst],
    }


def estimate_notated_bpm(
    expanded: dict[str, Any],
    pages_meta: list[dict[str, Any]],
    cursor_data: dict[str, Any] | None = None,
    pipeline_meta: dict[str, Any] | None = None,
) -> tuple[float, str]:
    """Estimate notated score BPM without manual input using pages, cursor, and Stage 2 BeatThis.

    Page/cursor durations resolve half-time / double-time octave ambiguity, while BeatThis
    (if within 8% of the page/cursor implied octave) provides sub-percent audio tempo precision.
    """
    meta_by_page = {int(p["page"]): p for p in pages_meta}
    all_page_bpms: list[float] = []
    interior_page_bpms: list[float] = []
    n_pages = len(expanded["pages"])
    for idx, ps in enumerate(expanded["pages"]):
        nb = int(ps.get("n_bars") or 0)
        pm = meta_by_page.get(int(ps["page"]), {})
        dur = float(pm.get("end_s", 0.0)) - float(pm.get("start_s", 0.0))
        if nb >= 2 and dur > 0.5:
            val = 240.0 * nb / dur
            if 30.0 <= val <= 320.0:
                all_page_bpms.append(val)
                if 0 < idx < n_pages - 1:
                    interior_page_bpms.append(val)
    page_pool = interior_page_bpms if len(interior_page_bpms) >= 3 else all_page_bpms
    bpm_pages = float(np.median(page_pool)) if page_pool else None

    bpm_cursor: float | None = None
    if cursor_data and cursor_data.get("cursor"):
        bar_diffs: list[float] = []
        for cp in cursor_data.get("pages", []):
            sts = [float(b["start_s"]) for b in cp.get("bars", []) if b.get("start_s") is not None]
            for a, b in zip(sts, sts[1:]):
                d = b - a
                if 0.6 <= d <= 6.0:
                    bar_diffs.append(d)
        if len(bar_diffs) >= 6:
            med_d = float(np.median(bar_diffs))
            clean_d = [d for d in bar_diffs if 0.75 * med_d <= d <= 1.25 * med_d]
            if clean_d:
                bpm_cursor = 240.0 / float(np.median(clean_d))

    ref_bpm = bpm_cursor if bpm_cursor is not None else bpm_pages
    ref_src = "cursor_median" if bpm_cursor is not None else "pages_median"

    bt_bpm = None
    if pipeline_meta and pipeline_meta.get("primary_bpm"):
        val = float(pipeline_meta["primary_bpm"])
        if 30.0 <= val <= 320.0:
            bt_bpm = val

    if bt_bpm is not None and ref_bpm is not None:
        cands = [bt_bpm * m for m in (0.5, 1.0, 2.0) if 35.0 <= bt_bpm * m <= 300.0]
        if cands:
            best = min(cands, key=lambda c: abs(c - ref_bpm) / ref_bpm)
            if abs(best - ref_bpm) / ref_bpm <= 0.08:
                return round(float(best), 3), f"beat_this_octave_matched(raw={bt_bpm:.2f},{ref_src}={ref_bpm:.2f})"

    if ref_bpm is not None:
        return round(float(ref_bpm), 3), ref_src
    if bt_bpm is not None:
        return round(float(bt_bpm), 3), "beat_this_only"
    raise ValueError("Cannot estimate notated BPM: no page durations, cursor bars, or pipeline primary_bpm available")


def run_align_for_video(
    video_id: str,
    *,
    engine: str = "D",
    bpm: float | None = None,
    stems_dir: Path | None = None,
    profile_override: str | None = None,
    use_cursor: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Run page-anchored alignment + quality gate for a video and persist to work/<id>/align/<engine>.json."""
    from expand import expand, gold_to_pages
    from notation import profile_for_video
    from omr_eval import load_engine_pages

    wdir = video_work_dir(video_id)
    out_path = wdir / "align" / f"{engine}.json"
    manifest = load_manifest(video_id)
    prev = manifest.get("stages", {}).get("align", {})
    if (
        not force
        and stage_is_completed(manifest, "align", force=False)
        and (prev.get("metrics") or {}).get("engine") == engine
        and out_path.exists()
    ):
        return prev

    try:
        pages_meta = json.loads((wdir / "pages" / "pages.json").read_text(encoding="utf-8"))["pages"]
        durs = {int(p["page"]): float(p["end_s"]) - float(p["start_s"]) for p in pages_meta}
        profile = profile_for_video(video_id, profile_override)

        if engine == "gold":
            exp = expand(gold_to_pages(video_id, durs), profile, "gold")
        else:
            eng_pages = load_engine_pages(video_id, engine)
            if eng_pages is None:
                raise FileNotFoundError(f"Incomplete OMR pages for {video_id}:{engine}")
            exp = expand(eng_pages, profile, engine)

        if stems_dir is None:
            stems_dir = wdir / "pipeline" / "stems"
        if not (stems_dir / "kick.wav").exists() or not (stems_dir / "snare.wav").exists():
            raise FileNotFoundError(f"DrumSep stems (kick.wav, snare.wav) missing in {stems_dir}")

        cur_path = wdir / "cursor.json"
        cur_data = json.loads(cur_path.read_text(encoding="utf-8")) if cur_path.exists() else None
        pmeta_path = wdir / "pipeline" / "meta.json"
        pmeta = json.loads(pmeta_path.read_text(encoding="utf-8")) if pmeta_path.exists() else None

        if bpm is None:
            bpm_val, bpm_source = estimate_notated_bpm(exp, pages_meta, cur_data, pmeta)
            scale_span = 0.08 if bpm_source == "pages_median" else 0.06
        else:
            bpm_val, bpm_source = float(bpm), "explicit"
            scale_span = 0.06

        res = align_expanded(
            exp,
            pages_meta,
            bpm=bpm_val,
            stems_dir=stems_dir,
            cursor_data=cur_data,
            use_cursor=use_cursor,
            scale_span=scale_span,
        )
        res["video_id"] = video_id
        res["engine"] = engine
        res["profile"] = profile["name"]
        res["alignment_info"]["bpm_source"] = bpm_source
        atomic_write_json(out_path, res)

        gs = res["gate_summary"]
        ctrl_vals = [p["control_100ms"] for p in res["pages"] if p.get("control_100ms") is not None]
        metrics = {
            "engine": engine,
            "profile": profile["name"],
            "axis": res["alignment_info"]["axis"],
            "notated_bpm": bpm_val,
            "bpm_source": bpm_source,
            "effective_bar_s": res["alignment_info"]["effective_bar_s"],
            "pages_total": gs["pages_total"],
            "pages_kept": gs["pages_kept"],
            "pages_dropped": gs["pages_dropped"],
            "pages_flagged_kept": gs["pages_flagged_kept"],
            "median_hit_rate": gs["median_hit_rate"],
            "median_control_100ms": round(float(np.median(ctrl_vals)), 4) if ctrl_vals else None,
            "n_bars": len(res["bar_starts_s"]),
            "n_events": len(res["events"]),
        }
        return update_stage(
            video_id,
            "align",
            "done",
            outputs={"align_json": str(out_path)},
            metrics=metrics,
        )["stages"]["align"]
    except Exception as exc:
        return update_stage(video_id, "align", "failed", error=f"{type(exc).__name__}: {exc}")["stages"]["align"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Page-anchored alignment and page quality gate.")
    ap.add_argument("video_id")
    ap.add_argument("--bpm", type=float, default=None, help="Notated BPM (auto-estimated if omitted)")
    ap.add_argument("--stems-dir", type=Path, default=None, help="DrumSep stems dir (defaults to work/<id>/pipeline/stems)")
    ap.add_argument("--engine", default="D", help="Engine name under work/<id>/omr/<engine> or 'gold'")
    ap.add_argument("--profile", default=None, help="Optional profile name override")
    ap.add_argument("--no-cursor", action="store_true", help="Force audio page-anchored DP even if cursor.json exists")
    ap.add_argument("--ref-bar-starts", type=Path, default=None, help="Optional ref_bar_starts.json to validate against")
    ap.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.out is None and args.ref_bar_starts is None:
        stage_res = run_align_for_video(
            args.video_id,
            engine=args.engine,
            bpm=args.bpm,
            stems_dir=args.stems_dir,
            profile_override=args.profile,
            use_cursor=not args.no_cursor,
            force=args.force,
        )
        print(json.dumps(stage_res, indent=2))
        return

    from expand import expand, gold_to_pages
    from notation import profile_for_video
    from omr_eval import load_engine_pages

    wdir = video_work_dir(args.video_id)
    pages_meta = json.loads((wdir / "pages" / "pages.json").read_text(encoding="utf-8"))["pages"]
    durs = {int(p["page"]): float(p["end_s"]) - float(p["start_s"]) for p in pages_meta}
    profile = profile_for_video(args.video_id, args.profile)

    if args.engine == "gold":
        exp = expand(gold_to_pages(args.video_id, durs), profile, "gold")
    else:
        eng_pages = load_engine_pages(args.video_id, args.engine)
        if eng_pages is None:
            raise SystemExit(f"Incomplete OMR pages for {args.video_id}:{args.engine}")
        exp = expand(eng_pages, profile, args.engine)

    stems_dir = args.stems_dir or (wdir / "pipeline" / "stems")
    cur_path = wdir / "cursor.json"
    cur_data = json.loads(cur_path.read_text(encoding="utf-8")) if cur_path.exists() else None
    pmeta_path = wdir / "pipeline" / "meta.json"
    pmeta = json.loads(pmeta_path.read_text(encoding="utf-8")) if pmeta_path.exists() else None
    if args.bpm is None:
        bpm_val, bpm_source = estimate_notated_bpm(exp, pages_meta, cur_data, pmeta)
    else:
        bpm_val, bpm_source = float(args.bpm), "explicit"

    res = align_expanded(
        exp,
        pages_meta,
        bpm=bpm_val,
        stems_dir=stems_dir,
        cursor_data=cur_data,
        use_cursor=not args.no_cursor,
    )
    res["alignment_info"]["bpm_source"] = bpm_source
    if args.ref_bar_starts:
        res["validation"] = validate_against_ref_bar_starts(res["bar_starts_s"], args.ref_bar_starts)
    if args.out:
        atomic_write_json(args.out, res)
    summary = {
        "video_id": args.video_id,
        "engine": args.engine,
        "alignment_info": res["alignment_info"],
        "gate_summary": res["gate_summary"],
        "validation": res.get("validation"),
        "dropped_or_flagged_pages": [
            {k: p[k] for k in ("page", "n_bars", "n_ks", "hit_rate_25ms", "control_100ms", "sanity_ratio", "gate_status", "flag_reason")}
            for p in res["pages"]
            if p["flagged"]
        ],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
