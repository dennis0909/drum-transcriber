"""M4 evaluation & systematic-error comparison against quality-gated aligned OMR keys.

Compares A_fusion (pipeline), B_adtof_mix, C_adtof_stem, and H_hybrid on kept pages only
(5 classes, no HF, +-50 ms), extracts song-independent systematic error diagnostics
(continuous crash runs, tom/snare->kick confusions, unexplained extra kicks / double-drums
indicator, metal confusions, fusion-exclusive net gains), and writes per-video JSON plus
cross-song reports (reports/m4_compare.{json,md}).

Usage:
    python compare.py <video_id> [<video_id> ...] [--engine D] [--force]
    python compare.py --all [--engine D]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from common import (
    REPO_ROOT,
    REPORTS_DIR,
    WORK_DIR,
    atomic_write_json,
    load_manifest,
    stage_is_completed,
    update_stage,
    video_work_dir,
)
from notation import video_channel
from omr_eval import _aligned_events_to_hit_rows, _filter_hits_to_kept_pages
from schema import engine_capabilities

_ADT_DIR = REPO_ROOT / "experiments" / "adt_benchmark"
if str(_ADT_DIR) not in sys.path:
    sys.path.insert(0, str(_ADT_DIR))

from bench_common import ADTOF_COL_CLASS, CLASSES, match, read_hits  # noqa: E402
from evaluate_ref import by_class as adt_by_class, prf as adt_prf  # noqa: E402

ADTOF_FPS = 100
CLASS_TO_COL = {c: i for i, c in enumerate(ADTOF_COL_CLASS)}


def _act_peak(act: np.ndarray | None, t_sec: float, col: int, half_win_s: float = 0.030) -> float:
    if act is None or len(act) == 0:
        return float("nan")
    lo = max(0, int(np.floor((t_sec - half_win_s) * ADTOF_FPS)))
    hi = min(len(act), int(np.ceil((t_sec + half_win_s) * ADTOF_FPS)) + 1)
    if lo >= hi:
        return 0.0
    return float(np.max(act[lo:hi, col]))


def _is_onbeat_rel_bar(t_sec: float, bar_starts: np.ndarray, eff_bar_s: float) -> bool:
    """True if t_sec is within 0.08 of a quarter-note beat (beats 0, 1, 2, 3) on the aligned bar grid."""
    if len(bar_starts) == 0 or eff_bar_s <= 0:
        return True
    idx = int(np.searchsorted(bar_starts, t_sec, side="right")) - 1
    idx = max(0, min(idx, len(bar_starts) - 1))
    b_dur = (bar_starts[idx + 1] - bar_starts[idx]) if (idx + 1 < len(bar_starts)) else eff_bar_s
    if not (0.5 * eff_bar_s <= b_dur <= 1.5 * eff_bar_s):
        b_dur = eff_bar_s
    beat_pos = ((t_sec - bar_starts[idx]) / b_dur) * 4.0
    dist_beat = abs(beat_pos - round(beat_pos))
    return dist_beat <= 0.18


def _diagnose_systematic_errors(
    aligned: dict[str, Any],
    kept_pages: set[int],
    ref_rows: list[tuple[float, str, str, int, float]],
    modes: dict[str, list[tuple[float, str, str, int, float]]],
    act_stem: np.ndarray | None,
    act_mix: np.ndarray | None,
    engine: str,
    tol: float = 0.050,
) -> dict[str, Any]:
    ref_cls = adt_by_class(ref_rows)
    a_rows = modes["A_fusion"]
    b_rows = modes["B_adtof_mix"]
    a_cls = adt_by_class(a_rows)
    b_cls = adt_by_class(b_rows)

    eff_bar_s = float(aligned["alignment_info"]["effective_bar_s"])
    beat_s = eff_bar_s / 4.0
    bar_starts = np.array(
        sorted(float(t) for p in aligned["pages"] if int(p["page"]) in kept_pages for t in (p.get("bar_starts_s") or [])),
        dtype=np.float64,
    )

    # 1. Continuous 8th-note crash runs (consecutive ref cymbal hits <= 0.65 * beat_s apart, run len >= 3)
    cym_ref = ref_cls["cymbal"]
    cym_a = a_cls["cymbal"]
    _, _, cym_missed_idx = match(cym_a, cym_ref, tol)
    cym_missed_set = set(cym_missed_idx)
    runs: list[list[int]] = []
    cur_run: list[int] = []
    for i in range(len(cym_ref)):
        if not cur_run:
            cur_run = [i]
        elif (cym_ref[i] - cym_ref[i - 1]) <= 0.65 * beat_s:
            cur_run.append(i)
        else:
            if len(cur_run) >= 3:
                runs.append(cur_run)
            cur_run = [i]
    if len(cur_run) >= 3:
        runs.append(cur_run)

    run_indices = [i for r in runs for i in r]
    on_found = on_miss = off_found = off_miss = 0
    act_found_s, act_miss_s, act_found_m, act_miss_m = [], [], [], []
    col_cy = CLASS_TO_COL["cymbal"]
    for i in run_indices:
        t = float(cym_ref[i])
        onb = _is_onbeat_rel_bar(t, bar_starts, eff_bar_s)
        missed = i in cym_missed_set
        as_v = _act_peak(act_stem, t, col_cy)
        am_v = _act_peak(act_mix, t, col_cy)
        if missed:
            if onb:
                on_miss += 1
            else:
                off_miss += 1
            if not np.isnan(as_v):
                act_miss_s.append(as_v)
            if not np.isnan(am_v):
                act_miss_m.append(am_v)
        else:
            if onb:
                on_found += 1
            else:
                off_found += 1
            if not np.isnan(as_v):
                act_found_s.append(as_v)
            if not np.isnan(am_v):
                act_found_m.append(am_v)

    crash_runs = {
        "n_runs": len(runs),
        "n_hits_in_runs": len(run_indices),
        "onbeat_found": on_found,
        "onbeat_missed": on_miss,
        "offbeat_found": off_found,
        "offbeat_missed": off_miss,
        "med_stem_act_found": round(float(np.median(act_found_s)), 3) if act_found_s else None,
        "med_stem_act_missed": round(float(np.median(act_miss_s)), 3) if act_miss_s else None,
        "med_mix_act_found": round(float(np.median(act_found_m)), 3) if act_found_m else None,
        "med_mix_act_missed": round(float(np.median(act_miss_m)), 3) if act_miss_m else None,
    }

    # 2. Extra kicks: tom-as-kick, snare+tom unison as kick, and unexplained extra kicks / double-drums
    _, extra_k_idx, _ = match(a_cls["kick"], ref_cls["kick"], tol)
    extra_k_times = a_cls["kick"][extra_k_idx]
    tom_ref = ref_cls["tom"]
    snare_ref = ref_cls["snare"]
    k_near_tom = 0
    k_near_snare_tom = 0
    k_unexplained_on = 0
    k_unexplained_off = 0
    k_unexplained_mix_acts = []
    col_bd = CLASS_TO_COL["kick"]
    for t in extra_k_times:
        near_t = len(tom_ref) > 0 and float(np.min(np.abs(tom_ref - t))) <= tol
        near_s = len(snare_ref) > 0 and float(np.min(np.abs(snare_ref - t))) <= tol
        if near_t:
            k_near_tom += 1
            if near_s:
                k_near_snare_tom += 1
        else:
            if _is_onbeat_rel_bar(float(t), bar_starts, eff_bar_s):
                k_unexplained_on += 1
            else:
                k_unexplained_off += 1
            am_v = _act_peak(act_mix, float(t), col_bd)
            if not np.isnan(am_v):
                k_unexplained_mix_acts.append(am_v)

    n_unexp = k_unexplained_on + k_unexplained_off
    unexp_rate = n_unexp / max(1, len(ref_cls["kick"]))
    med_unexp_mix_act = float(np.median(k_unexplained_mix_acts)) if k_unexplained_mix_acts else 0.0
    suspected_double_drums = (n_unexp >= 25) and (unexp_rate >= 0.15) and (med_unexp_mix_act >= 0.20)

    kick_errors = {
        "total_extra_kicks": int(len(extra_k_times)),
        "near_ref_tom": k_near_tom,
        "near_ref_snare_tom_unison": k_near_snare_tom,
        "unexplained_extra_kicks": n_unexp,
        "unexplained_onbeat": k_unexplained_on,
        "unexplained_offbeat": k_unexplained_off,
        "unexplained_rate_vs_ref_kicks": round(unexp_rate, 3),
        "med_mix_kick_act_at_unexplained": round(med_unexp_mix_act, 3) if k_unexplained_mix_acts else None,
        "suspected_double_drums": bool(suspected_double_drums),
    }

    # 3. Missed toms near A_fusion snare or kick (tom misrouted to snare/kick)
    _, _, missed_t_idx = match(a_cls["tom"], tom_ref, tol)
    missed_t_near_snare = 0
    missed_t_near_kick = 0
    for i in missed_t_idx:
        t = float(tom_ref[i])
        if len(a_cls["snare"]) > 0 and float(np.min(np.abs(a_cls["snare"] - t))) <= tol:
            missed_t_near_snare += 1
        if len(a_cls["kick"]) > 0 and float(np.min(np.abs(a_cls["kick"] - t))) <= tol:
            missed_t_near_kick += 1

    tom_errors = {
        "ref_toms": int(len(tom_ref)),
        "missed_toms": int(len(missed_t_idx)),
        "missed_near_A_snare": missed_t_near_snare,
        "missed_near_A_kick": missed_t_near_kick,
    }

    # 4. Metal class confusions & voice distribution
    metal_conf: dict[str, int] = {}
    for c_ref in ("hat", "cymbal"):
        for c_pred in ("hat", "cymbal"):
            metal_conf[f"ref_{c_ref}_to_A_{c_pred}"] = len(match(a_cls[c_pred], ref_cls[c_ref], tol)[0])

    hat_art_capable = engine_capabilities(engine).get("hat_articulation", True)
    a_hat_rows = sorted((r[0], r[2]) for r in a_rows if r[1] == "hat")
    r_hat_rows = sorted((r[0], r[2]) for r in ref_rows if r[1] == "hat")
    hat_pairs, _, _ = match(
        np.array([x[0] for x in a_hat_rows], dtype=np.float64),
        np.array([x[0] for x in r_hat_rows], dtype=np.float64),
        tol,
    )
    a_hat_dist = Counter(a_hat_rows[i][1] for i, _ in hat_pairs)
    hat_voice_info: dict[str, Any] = {
        "matched_pairs": len(hat_pairs),
        "A_voice_dist_on_matched_hats": dict(a_hat_dist),
        "A_HO_share_on_matched_hats": round(a_hat_dist.get("HO", 0) / max(1, len(hat_pairs)), 3),
        "articulation_evaluated": bool(hat_art_capable),
    }
    if hat_art_capable:
        conf = Counter(f"{r_hat_rows[j][1]}->{a_hat_rows[i][1]}" for i, j in hat_pairs)
        hat_voice_info["confusion_ref_to_A"] = dict(conf)
        hat_voice_info["HH_to_HO_count"] = int(conf.get("HH->HO", 0))

    # 5. Fusion-exclusive vs B_adtof_mix
    fusion_vs_b: dict[str, Any] = {}
    for c in CLASSES:
        _, ao, bo = match(a_cls[c], b_cls[c], tol)
        a_only = a_cls[c][ao]
        b_only = b_cls[c][bo]
        a_true = len(match(a_only, ref_cls[c], tol)[0])
        b_true = len(match(b_only, ref_cls[c], tol)[0])
        fusion_vs_b[c] = {
            "A_only": int(len(a_only)),
            "A_only_true": int(a_true),
            "A_only_false": int(len(a_only) - a_true),
            "B_only": int(len(b_only)),
            "B_only_true": int(b_true),
            "B_only_false": int(len(b_only) - b_true),
            "net_tp_gain_A_over_B": int(a_true - b_true),
        }

    return {
        "crash_8th_runs": crash_runs,
        "kick_errors": kick_errors,
        "tom_errors": tom_errors,
        "metal_confusion": metal_conf,
        "hat_voices": hat_voice_info,
        "fusion_exclusive_vs_B": fusion_vs_b,
    }


def compare_video(
    video_id: str,
    *,
    engine: str = "D",
    tol: float = 0.050,
    force: bool = False,
) -> dict[str, Any]:
    """Evaluate pipeline outputs against aligned OMR key for one video."""
    wdir = video_work_dir(video_id)
    out_path = wdir / "compare" / f"{engine}.json"
    manifest = load_manifest(video_id)
    prev = manifest.get("stages", {}).get("compare", {})
    pipe_rev = ((manifest.get("stages", {}).get("pipeline", {}) or {}).get("metrics") or {}).get("pipeline_rev")
    if (
        not force
        and stage_is_completed(manifest, "compare", force=False)
        and (prev.get("metrics") or {}).get("engine") == engine
        and (prev.get("metrics") or {}).get("pipeline_rev") == pipe_rev
        and out_path.exists()
    ):
        return prev

    try:
        align_path = wdir / "align" / f"{engine}.json"
        pipe_dir = wdir / "pipeline"
        if not align_path.exists():
            raise FileNotFoundError(f"Missing alignment file {align_path}; run align.py first")
        if not (pipe_dir / "hits_A_fusion.csv").exists():
            raise FileNotFoundError(f"Missing pipeline outputs in {pipe_dir}; run pipeline_run.py first")

        aligned = json.loads(align_path.read_text(encoding="utf-8"))
        pmeta = json.loads((pipe_dir / "meta.json").read_text(encoding="utf-8")) if (pipe_dir / "meta.json").exists() else {}
        kept_pages = {int(p["page"]) for p in aligned["pages"] if not p["dropped"]}
        ref_rows = _aligned_events_to_hit_rows(aligned, kept_pages)
        ref_cls = adt_by_class(ref_rows)

        raw_a = read_hits(pipe_dir / "hits_A_fusion.csv")
        raw_b = read_hits(pipe_dir / "hits_B_adtof_mix.csv")
        raw_c = read_hits(pipe_dir / "hits_C_adtof_stem.csv")
        raw_h = [r for r in raw_a if r[1] == "kick"] + [r for r in raw_b if r[1] != "kick"]

        modes = {
            "A_fusion": _filter_hits_to_kept_pages(raw_a, aligned, kept_pages),
            "B_adtof_mix": _filter_hits_to_kept_pages(raw_b, aligned, kept_pages),
            "C_adtof_stem": _filter_hits_to_kept_pages(raw_c, aligned, kept_pages),
            "H_hybrid": _filter_hits_to_kept_pages(raw_h, aligned, kept_pages),
        }

        scores: dict[str, Any] = {}
        for mname, mrows in modes.items():
            mcls = adt_by_class(mrows)
            per_c = {c: adt_prf(mcls[c], ref_cls[c], tol=tol) for c in CLASSES + ("metal",)}
            macro5 = round(float(np.mean([per_c[c]["F"] for c in CLASSES])), 4)
            macro4 = round(float(np.mean([per_c[c]["F"] for c in ("kick", "snare", "tom", "metal")])), 4)
            scores[mname] = {
                "macro5_F_noHF": macro5,
                "macro4_metal_F": macro4,
                "by_class": per_c,
            }

        act_stem = np.load(pipe_dir / "act_C_stem.npy") if (pipe_dir / "act_C_stem.npy").exists() else None
        act_mix = np.load(pipe_dir / "act_B_mix.npy") if (pipe_dir / "act_B_mix.npy").exists() else None
        diag = _diagnose_systematic_errors(aligned, kept_pages, ref_rows, modes, act_stem, act_mix, engine, tol=tol)

        ctrl_vals = [p["control_100ms"] for p in aligned["pages"] if p.get("control_100ms") is not None]
        ch = video_channel(video_id) or aligned.get("profile")
        report = {
            "video_id": video_id,
            "title": (manifest.get("meta") or {}).get("title") or pmeta.get("title") or video_id,
            "channel": ch,
            "profile": aligned.get("profile"),
            "engine": engine,
            "pipeline_rev": pmeta.get("pipeline_rev"),
            "alignment_info": aligned["alignment_info"],
            "gate_summary": {
                **aligned["gate_summary"],
                "median_control_100ms": round(float(np.median(ctrl_vals)), 4) if ctrl_vals else None,
            },
            "ref_counts": {c: int(len(ref_cls[c])) for c in CLASSES},
            "scores": scores,
            "delta_A_minus_B": round(scores["A_fusion"]["macro5_F_noHF"] - scores["B_adtof_mix"]["macro5_F_noHF"], 4),
            "systematic_errors": diag,
        }
        atomic_write_json(out_path, report)

        metrics = {
            "engine": engine,
            "pipeline_rev": pmeta.get("pipeline_rev"),
            "pages_kept": aligned["gate_summary"]["pages_kept"],
            "pages_total": aligned["gate_summary"]["pages_total"],
            "A_fusion_macro5_F": scores["A_fusion"]["macro5_F_noHF"],
            "B_adtof_mix_macro5_F": scores["B_adtof_mix"]["macro5_F_noHF"],
            "C_adtof_stem_macro5_F": scores["C_adtof_stem"]["macro5_F_noHF"],
            "H_hybrid_macro5_F": scores["H_hybrid"]["macro5_F_noHF"],
            "delta_A_minus_B": report["delta_A_minus_B"],
            "suspected_double_drums": diag["kick_errors"]["suspected_double_drums"],
        }
        return update_stage(
            video_id,
            "compare",
            "done",
            outputs={"compare_json": str(out_path)},
            metrics=metrics,
        )["stages"]["compare"]
    except Exception as exc:
        return update_stage(video_id, "compare", "failed", error=f"{type(exc).__name__}: {exc}")["stages"]["compare"]


def aggregate_compare_report(
    video_ids: list[str] | None = None,
    *,
    engine: str = "D",
    out_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Aggregate per-video compare JSONs into reports/m4_compare.{json,md}."""
    if video_ids is None:
        video_ids = sorted(
            p.name
            for p in WORK_DIR.iterdir()
            if p.is_dir() and (p / "compare" / f"{engine}.json").exists()
        )
    items: list[dict[str, Any]] = []
    for vid in video_ids:
        fp = video_work_dir(vid) / "compare" / f"{engine}.json"
        if fp.exists():
            items.append(json.loads(fp.read_text(encoding="utf-8")))

    # Aggregate metrics across songs
    agg_sys: dict[str, Any] = {}
    for mname in ("A_fusion", "B_adtof_mix", "C_adtof_stem", "H_hybrid"):
        macros = [it["scores"][mname]["macro5_F_noHF"] for it in items]
        by_c = {
            c: round(float(np.mean([it["scores"][mname]["by_class"][c]["F"] for it in items])), 4) if items else None
            for c in CLASSES
        }
        agg_sys[mname] = {
            "mean_macro5_F": round(float(np.mean(macros)), 4) if macros else None,
            "median_macro5_F": round(float(np.median(macros)), 4) if macros else None,
            "mean_by_class_F": by_c,
        }

    # Aggregate systematic errors
    tot_crash_runs = sum(it["systematic_errors"]["crash_8th_runs"]["n_runs"] for it in items)
    tot_on_f = sum(it["systematic_errors"]["crash_8th_runs"]["onbeat_found"] for it in items)
    tot_on_m = sum(it["systematic_errors"]["crash_8th_runs"]["onbeat_missed"] for it in items)
    tot_off_f = sum(it["systematic_errors"]["crash_8th_runs"]["offbeat_found"] for it in items)
    tot_off_m = sum(it["systematic_errors"]["crash_8th_runs"]["offbeat_missed"] for it in items)
    tot_k_tom = sum(it["systematic_errors"]["kick_errors"]["near_ref_tom"] for it in items)
    tot_k_st = sum(it["systematic_errors"]["kick_errors"]["near_ref_snare_tom_unison"] for it in items)
    tot_k_unexp = sum(it["systematic_errors"]["kick_errors"]["unexplained_extra_kicks"] for it in items)
    tot_tom_miss_sd = sum(it["systematic_errors"]["tom_errors"]["missed_near_A_snare"] for it in items)
    tot_hat_to_cym = sum(it["systematic_errors"]["metal_confusion"]["ref_hat_to_A_cymbal"] for it in items)
    tot_cym_to_hat = sum(it["systematic_errors"]["metal_confusion"]["ref_cymbal_to_A_hat"] for it in items)
    double_drum_songs = [it["video_id"] for it in items if it["systematic_errors"]["kick_errors"]["suspected_double_drums"]]

    fusion_net: dict[str, dict[str, int]] = {}
    for c in CLASSES:
        fusion_net[c] = {
            k: sum(it["systematic_errors"]["fusion_exclusive_vs_B"][c][k] for it in items)
            for k in ("A_only", "A_only_true", "A_only_false", "B_only", "B_only_true", "B_only_false", "net_tp_gain_A_over_B")
        }

    summary = {
        "engine": engine,
        "n_songs": len(items),
        "songs": items,
        "aggregate_systems": agg_sys,
        "aggregate_errors": {
            "crash_8th_runs": {
                "n_runs": tot_crash_runs,
                "onbeat_recall": round(tot_on_f / max(1, tot_on_f + tot_on_m), 3),
                "offbeat_recall": round(tot_off_f / max(1, tot_off_f + tot_off_m), 3),
                "onbeat_found_missed": [tot_on_f, tot_on_m],
                "offbeat_found_missed": [tot_off_f, tot_off_m],
            },
            "kick_near_ref_tom": tot_k_tom,
            "kick_near_ref_snare_tom_unison": tot_k_st,
            "unexplained_extra_kicks": tot_k_unexp,
            "suspected_double_drum_songs": double_drum_songs,
            "missed_tom_near_A_snare": tot_tom_miss_sd,
            "ref_hat_to_A_cymbal": tot_hat_to_cym,
            "ref_cymbal_to_A_hat": tot_cym_to_hat,
            "fusion_exclusive_vs_B": fusion_net,
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "m4_compare.json", summary)

    # Render concise markdown report
    lines = [
        f"# M4 Closed-Loop Comparison Report (engine={engine}, n={len(items)} songs)",
        "",
        "## Per-Song Scorecard (5 classes, no HF, ±50 ms, kept pages only)",
        "",
        "| Video | Channel | BPM | Axis | Kept Pages | Gate hit25 / ctrl | A_fusion F | B_mix F | C_stem F | H_hybrid F | Δ(A−B) | Double-drums? |",
        "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for it in items:
        ai = it["alignment_info"]
        gs = it["gate_summary"]
        sc = it["scores"]
        dd = "YES" if it["systematic_errors"]["kick_errors"]["suspected_double_drums"] else "no"
        lines.append(
            f"| {it['video_id']} | {it.get('channel') or '-'} | {ai.get('notated_bpm')} | {ai.get('axis')} "
            f"| {gs['pages_kept']}/{gs['pages_total']} | {gs.get('median_hit_rate')} / {gs.get('median_control_100ms')} "
            f"| {sc['A_fusion']['macro5_F_noHF']:.3f} | {sc['B_adtof_mix']['macro5_F_noHF']:.3f} "
            f"| {sc['C_adtof_stem']['macro5_F_noHF']:.3f} | {sc['H_hybrid']['macro5_F_noHF']:.3f} "
            f"| {it['delta_A_minus_B']:+.3f} | {dd} |"
        )

    lines += [
        "",
        "## Aggregate By System & Class (mean F across songs)",
        "",
        "| System | Mean Macro5 F | Median Macro5 F | Kick | Snare | Tom | Hat | Cymbal |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mname in ("A_fusion", "B_adtof_mix", "C_adtof_stem", "H_hybrid"):
        a = agg_sys[mname]
        bc = a["mean_by_class_F"]
        if a["mean_macro5_F"] is None:
            continue
        lines.append(
            f"| {mname} | {a['mean_macro5_F']:.3f} | {a['median_macro5_F']:.3f} "
            f"| {bc['kick']:.3f} | {bc['snare']:.3f} | {bc['tom']:.3f} | {bc['hat']:.3f} | {bc['cymbal']:.3f} |"
        )

    ae = summary["aggregate_errors"]
    cr = ae["crash_8th_runs"]
    lines += [
        "",
        "## Systematic Error Rollup",
        "",
        f"- **Continuous 8th-note crash runs**: {cr['n_runs']} runs — on-beat recall **{cr['onbeat_recall']:.3f}** "
        f"({cr['onbeat_found_missed'][0]}/{sum(cr['onbeat_found_missed'])}), off-beat recall **{cr['offbeat_recall']:.3f}** "
        f"({cr['offbeat_found_missed'][0]}/{sum(cr['offbeat_found_missed'])})",
        f"- **Extra kicks near ref tom**: {ae['kick_near_ref_tom']} (snare+tom unison: {ae['kick_near_ref_snare_tom_unison']})",
        f"- **Unexplained extra kicks**: {ae['unexplained_extra_kicks']} total; suspected double-drums songs: {ae['suspected_double_drum_songs'] or 'none'}",
        f"- **Missed ref toms near A_fusion snare**: {ae['missed_tom_near_A_snare']}",
        f"- **Metal class confusion**: ref hat → A cymbal = {ae['ref_hat_to_A_cymbal']}, ref cymbal → A hat = {ae['ref_cymbal_to_A_hat']}",
        "",
        "### Fusion-Exclusive Hits (`A_fusion` vs `B_adtof_mix`)",
        "",
        "| Class | A_only (TP / FP) | B_only (TP / FP) | Net TP Gain (A−B) |",
        "|---|---|---|---|",
    ]
    for c in CLASSES:
        fn = ae["fusion_exclusive_vs_B"][c]
        lines.append(
            f"| {c} | {fn['A_only']} ({fn['A_only_true']} / {fn['A_only_false']}) "
            f"| {fn['B_only']} ({fn['B_only_true']} / {fn['B_only_false']}) | {fn['net_tp_gain_A_over_B']:+d} |"
        )

    (out_dir / "m4_compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare pipeline outputs against aligned OMR keys (M4).")
    ap.add_argument("video_ids", nargs="*", help="YouTube video ID(s)")
    ap.add_argument("--all", action="store_true", help="Aggregate all videos with completed align+pipeline")
    ap.add_argument("--engine", default="D")
    ap.add_argument("--tol", type=float, default=0.050)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    vids = list(args.video_ids)
    if args.all:
        vids = sorted(
            p.name
            for p in WORK_DIR.iterdir()
            if p.is_dir()
            and (p / "align" / f"{args.engine}.json").exists()
            and (p / "pipeline" / "hits_A_fusion.csv").exists()
        )
    if not vids:
        ap.error("Provide video_ids or --all")

    per_vid = {}
    for vid in vids:
        res = compare_video(vid, engine=args.engine, tol=args.tol, force=args.force)
        per_vid[vid] = {"status": res["status"], "metrics": res.get("metrics"), "error": res.get("error")}
        print(
            f"[compare] {vid}: status={res['status']} A={res.get('metrics', {}).get('A_fusion_macro5_F')} "
            f"B={res.get('metrics', {}).get('B_adtof_mix_macro5_F')} "
            f"delta={res.get('metrics', {}).get('delta_A_minus_B')}",
            file=sys.stderr,
        )

    done_vids = [v for v, r in per_vid.items() if r["status"] == "done"]
    if done_vids:
        agg = aggregate_compare_report(done_vids, engine=args.engine)
        print(json.dumps({"per_video": per_vid, "aggregate_systems": agg["aggregate_systems"]}, indent=2))
    else:
        print(json.dumps({"per_video": per_vid}, indent=2))


if __name__ == "__main__":
    main()
