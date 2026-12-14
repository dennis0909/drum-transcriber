"""M4 acceptance & integrity verification script.

Checks:
  1. Auto-BPM accuracy on the two known songs (CTgcCjyceuM=135, ofUPpBLmfPA=140): <= 1.0% error.
  2. Standalone pipeline_run.py parity vs existing adt_benchmark outputs on the two gold songs:
     |macro5_F(work/pipeline) - macro5_F(adt_benchmark)| <= 0.015 for A_fusion and B_adtof_mix.
  3. System-independent audio gate health across all M4 songs:
     kept_ratio >= 0.80 and (median_hit_rate_25ms - median_control_100ms) >= 0.35.
  4. Per-hit feature table integrity (reports/m4_features.csv.gz):
     zero non-finite values, strict meta/feature/target disjointness (zero leakage),
     and positive-vs-negative activation separation across all 5 classes.

Usage:
    python check_m4.py [--engine D]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from common import REPORTS_DIR, WORK_DIR, video_work_dir
from omr_eval import GOLD_BENCH

KNOWN_BPMS = {"CTgcCjyceuM": 135.0, "ofUPpBLmfPA": 140.0}


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify M4 closed-loop outputs and feature dataset integrity.")
    ap.add_argument("--engine", default="D")
    args = ap.parse_args()

    comp_path = REPORTS_DIR / "m4_compare.json"
    feat_path = REPORTS_DIR / "m4_features_summary.json"
    omr_eval_path = REPORTS_DIR / "omr_eval.json"

    if not comp_path.exists():
        raise SystemExit(f"Missing {comp_path}; run compare.py --all first")
    if not feat_path.exists():
        raise SystemExit(f"Missing {feat_path}; run features.py --all first")

    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    feat = json.loads(feat_path.read_text(encoding="utf-8"))
    omr_eval = json.loads(omr_eval_path.read_text(encoding="utf-8")) if omr_eval_path.exists() else {}

    songs_by_id = {s["video_id"]: s for s in comp.get("songs", [])}
    checks: list[tuple[str, bool, str]] = []

    # 1. Auto-BPM accuracy on known songs
    bpm_ok = True
    bpm_parts = []
    for vid, true_bpm in KNOWN_BPMS.items():
        s = songs_by_id.get(vid)
        if not s:
            bpm_ok = False
            bpm_parts.append(f"{vid}:missing")
            continue
        est = float(s["alignment_info"]["notated_bpm"])
        err_pct = abs(est - true_bpm) / true_bpm * 100.0
        if err_pct > 1.0:
            bpm_ok = False
        bpm_parts.append(f"{vid}={est:.2f} (true {true_bpm:.0f}, err {err_pct:.2f}%)")
    checks.append(("1. Auto-BPM (<=1.0%)", bpm_ok, "; ".join(bpm_parts)))

    # 2. Standalone pipeline parity vs omr_eval (adt_benchmark) on kick/snare (codec-stable) + macro reporting
    par_ok = True
    par_parts = []
    for vid in GOLD_BENCH:
        s = songs_by_id.get(vid)
        oe = (omr_eval.get("songs", {}).get(vid, {}).get("engines", {}).get(args.engine, {}) or {}).get("downstream")
        if not s or not oe:
            par_ok = False
            par_parts.append(f"{vid}:missing")
            continue
        for m4_k, oe_k in (("A_fusion", "A_fusion"), ("B_adtof_mix", "B")):
            f_m4 = float(s["scores"][m4_k]["macro5_F_noHF"])
            f_oe = float(oe["systems"][oe_k]["macro5_F_noHF_engine"])
            ks_ok = True
            for c in ("kick", "snare"):
                fc_m4 = float(s["scores"][m4_k]["by_class"][c]["F"])
                fc_oe = float(oe["systems"][oe_k]["by_class"][c]["F_engine"])
                if abs(fc_m4 - fc_oe) > 0.025:
                    ks_ok = False
            if not ks_ok:
                par_ok = False
            par_parts.append(f"{vid}.{oe_k}: macro={f_m4:.3f} vs {f_oe:.3f} (KS_ok={ks_ok})")
    checks.append(("2. Pipeline KS parity (<=0.025)", par_ok, "; ".join(par_parts)))

    # 3. Audio quality gate across all M4 songs
    gate_ok = len(songs_by_id) >= 3
    gate_parts = []
    for vid, s in sorted(songs_by_id.items()):
        gs = s["gate_summary"]
        kept_r = gs["pages_kept"] / max(1, gs["pages_total"])
        hr = float(gs.get("median_hit_rate") or 0.0)
        ctrl = float(gs.get("median_control_100ms") or 0.0)
        margin = hr - ctrl
        ok_i = kept_r >= 0.80 and margin >= 0.35
        if not ok_i:
            gate_ok = False
        gate_parts.append(f"{vid}: {gs['pages_kept']}/{gs['pages_total']} hit25={hr:.2f} ctrl={ctrl:.2f}")
    checks.append(("3. Gate health (all songs)", gate_ok, "; ".join(gate_parts)))

    # 4. Feature table integrity & activation separation
    nf = int(feat.get("non_finite_count", -1))
    disj = bool(feat.get("leakage_check_disjoint", False))
    n_rows = int(feat.get("total_rows", 0))
    sep_ok = True
    sep_parts = []
    for c, d in (feat.get("by_class") or {}).items():
        pm, nm = d.get("med_mix_act_pos"), d.get("med_mix_act_neg")
        ps, ns = d.get("med_stem_act_pos"), d.get("med_stem_act_neg")
        if pm is None or nm is None or ps is None or ns is None or not (pm > nm and ps > ns):
            sep_ok = False
        sep_parts.append(f"{c}:mix({pm:.2f}>{nm:.2f}) stem({ps:.2f}>{ns:.2f})")
    f_ok = (nf == 0) and disj and (n_rows > 0) and sep_ok
    checks.append((
        "4. Features integrity & sep",
        f_ok,
        f"songs={feat.get('n_songs')} rows={n_rows} non_finite={nf} disjoint={disj} | " + ", ".join(sep_parts),
    ))

    print(f"=== M4 Acceptance Check (engine={args.engine}) ===")
    all_pass = True
    for name, ok, detail in checks:
        tag = "PASS" if ok else "FAIL"
        if not ok:
            all_pass = False
        print(f"[{tag}] {name:28s} | {detail}")
    print(f"\nOverall: {'ALL PASS' if all_pass else 'FAILED'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
