"""Score every variant against the aligned human reference (Songsterr MIDI drum track)."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

from bench_common import CLASSES, OFFICIAL_THRESHOLDS, OUT, match, read_hits
import adtof_pytorch as adtof
from app.pipeline.adtof_adapter import ADTOF_FPS

SONG_KEYS = {"link-song-b6bbf3": "hue 爛情歌", "link-song": "Slash Nothing to Say",
             "link-song-69a363": "五月天 傷心的人別聽慢歌 (video score)", "link-song-7a3259": "任賢齊&阿牛 再出發 (video score)"}
MODES = {"A": "hits_A_fusion.csv", "A_grid": "hits_A_fusion_grid.csv", "B": "hits_B_adtof_mix.csv",
         "C": "hits_C_adtof_stem.csv", "Cp": "hits_C_pipe_adtof_stem_projthr.csv",
         "D_stem": "hits_D_adtstr_stem.csv", "D_mix": "hits_D_adtstr_mix.csv"}
TOL = 0.05
RNG = np.random.default_rng(7)


def _merge(t, gap=0.015):
    """One onset per class: unisons like T1+FT or CR+RD written in the same chord count once."""
    t = np.sort(np.asarray(t, dtype=float))
    return t[np.r_[True, np.diff(t) > gap]] if len(t) else t


def by_class(rows):
    d = {c: _merge([r[0] for r in rows if r[1] == c]) for c in CLASSES}
    d["metal"] = np.sort(np.concatenate([d["hat"], d["cymbal"]]))
    return d


def prf(pred, ref, tol=TOL):
    pairs, _, _ = match(pred, ref, tol)
    tp = len(pairs); p = tp / max(1, len(pred)); r = tp / max(1, len(ref))
    return {"P": round(p, 3), "R": round(r, 3), "F": round(2 * p * r / max(1e-9, p + r), 3), "n": int(len(pred)), "tp": tp}


def main(keys):
    path = OUT / "ref_results.json"
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for key in keys or list(SONG_KEYS):
        name = SONG_KEYS[key]
        ref_rows = read_hits(OUT / key / "hits_REF.csv")
        lo, hi = min(r[0] for r in ref_rows) - 0.3, max(r[0] for r in ref_rows) + 0.3
        ref = by_class(ref_rows)
        modes = {m: [r for r in read_hits(OUT / key / f) if lo <= r[0] <= hi] for m, f in MODES.items() if (OUT / key / f).exists()}
        # H: hypothetical "ADTOF on the mix decides, fusion only for kick timing": A's kicks + B's other classes
        modes["H"] = [r for r in modes["A"] if r[1] == "kick"] + [r for r in modes["B"] if r[1] != "kick"]
        T = {m: by_class(rows) for m, rows in modes.items()}
        R = {"span_s": [round(lo, 2), round(hi, 2)], "ref_counts": {c: int(len(ref[c])) for c in CLASSES}}

        # alignment validation: hit-rate of each variant vs reference shifted by d
        val = {}
        for m in [m for m in ("A", "B", "C", "D_stem") if m in T]:
            curve = []
            for d in np.arange(-0.1, 0.1001, 0.005):
                tp = sum(len(match(T[m][c], ref[c] + d, 0.025)[0]) for c in ("kick", "snare"))
                curve.append((round(float(d) * 1000), tp))
            best = max(curve, key=lambda x: x[1])
            val[m] = {"best_shift_ms": best[0], "tp_at_0": dict(curve)[0], "tp_best": best[1],
                      "tp_at_+-50ms": [dict(curve)[-50], dict(curve)[50]]}
        R["alignment_check"] = val

        # per class P/R/F
        R["scores"] = {m: {c: prf(T[m][c], ref[c]) for c in CLASSES + ("metal",)} for m in T}
        for m in R["scores"]:
            R["scores"][m]["macro5_F"] = round(float(np.mean([R["scores"][m][c]["F"] for c in CLASSES])), 3)
            R["scores"][m]["macro4_metal_F"] = round(float(np.mean([R["scores"][m][c]["F"] for c in ("kick", "snare", "tom", "metal")])), 3)
            tp = sum(R["scores"][m][c]["tp"] for c in CLASSES); n = sum(R["scores"][m][c]["n"] for c in CLASSES)
            R["scores"][m]["all_P"] = round(tp / max(1, n), 3); R["scores"][m]["all_R"] = round(tp / max(1, sum(len(ref[c]) for c in CLASSES)), 3)
        # pedal hi-hat (HF) is notated but practically inaudible under the kick; score hats without it as well
        ref_nohf = by_class([r for r in ref_rows if r[2] != "HF"])
        R["macro5_F_noHF"] = {m: round(float(np.mean([prf(by_class([r for r in modes[m] if r[2] != "HF"])[c], ref_nohf[c])["F"]
                                                       for c in CLASSES])), 3) for m in T}
        R["hat_noHF"] = {m: prf(by_class([r for r in modes[m] if r[2] != "HF"])["hat"], ref_nohf["hat"]) for m in T}
        R["scores_tol30"] = {m: {c: prf(T[m][c], ref[c], 0.03)["F"] for c in CLASSES} for m in ("A", "B", "C")}

        # fusion-exclusive hits: in A but not in B (and not in Cp = fusion's own ADTOF input); true per reference?
        fx = {}
        fusion_only_false = []
        for other in ("B", "Cp", "C"):
            d = {}
            for c in CLASSES:
                _, ao, bo = match(T["A"][c], T[other][c])
                a_only = T["A"][c][ao]; b_only = T[other][c][bo]
                a_true = len(match(a_only, ref[c])[0]); b_true = len(match(b_only, ref[c])[0])
                d[c] = {"A_only": int(len(a_only)), "A_only_true": a_true, f"{other}_only": int(len(b_only)), f"{other}_only_true": b_true}
                if other == "B":
                    _, fo, _ = match(a_only, ref[c])
                    fusion_only_false += [(float(a_only[i]), c) for i in fo]
            fx[other] = d
        R["fusion_exclusive"] = fx
        pick = sorted(fusion_only_false[i] for i in RNG.choice(len(fusion_only_false), size=min(20, len(fusion_only_false)), replace=False))
        R["fusion_only_false_sample"] = pick
        (OUT / key / "fusion_only_false_sample.json").write_text(json.dumps(pick), encoding="utf-8")

        # articulation on matched pairs (A vs reference)
        art = {}
        for c in ("hat", "cymbal", "tom"):
            a_rows = sorted((r[0], r[2]) for r in modes["A"] if r[1] == c)
            r_rows = sorted((r[0], r[2]) for r in ref_rows if r[1] == c)
            pairs, _, _ = match(np.array([x[0] for x in a_rows]), np.array([x[0] for x in r_rows]))
            conf = Counter(f"{r_rows[j][1]}->{a_rows[i][1]}" for i, j in pairs)
            same = sum(v for k, v in conf.items() if k.split("->")[0] == k.split("->")[1])
            art[c] = {"pairs": len(pairs), "same_label": same, "confusion_ref->ours": dict(conf)}
        # class confusion: reference hits matched by A in a *different* class (any-class match)
        ref_any = sorted((r[0], r[1]) for r in ref_rows)
        a_any = sorted((r[0], r[1]) for r in modes["A"])
        b_any = sorted((r[0], r[1]) for r in modes["B"])
        for tag, rows in (("A", a_any), ("B", b_any)):
            conf = Counter()
            for c in ("hat", "cymbal"):
                rt = np.array([t for t, cc in ref_any if cc == c])
                for c2 in ("hat", "cymbal"):
                    pt = np.array([t for t, cc in rows if cc == c2])
                    conf[f"ref {c} -> {tag} {c2}"] = len(match(pt, rt)[0])
            art[f"metal_class_{tag}"] = dict(conf)
        R["articulation"] = art

        # threshold sweep vs reference
        sweep = {}
        for src, f in (("B_mix", "act_B_mix.npy"), ("C_stem", "act_C_stem.npy")):
            act = np.load(OUT / key / f); sweep[src] = {}
            for ci, c in enumerate(CLASSES):
                curve = []
                for th in np.round(np.arange(0.06, 0.62, 0.02), 2):
                    thr = list(OFFICIAL_THRESHOLDS); thr[ci] = float(th)
                    pk = adtof.PeakPicker(thresholds=thr, fps=ADTOF_FPS).pick(act[None], labels=adtof.LABELS_5, label_offset=0)[0]
                    ts = np.array(sorted(t for t in pk.get(int(adtof.LABELS_5[ci]), []) if lo <= t <= hi))
                    curve.append({"thr": float(th), **prf(ts, ref[c])})
                sweep[src][c] = curve
        R["sweep"] = sweep
        out[key] = R
        s = R["scores"]
        print(f"== {name}  ref {R['ref_counts']}  span {R['span_s']}")
        print("  alignment check:", val)
        for m in s:
            print(f"  {m:7s} macro5 {s[m]['macro5_F']:.3f} macro4 {s[m]['macro4_metal_F']:.3f} allP {s[m]['all_P']:.2f} allR {s[m]['all_R']:.2f} | " +
                  " ".join(f"{c}:{s[m][c]['P']:.2f}/{s[m][c]['R']:.2f}/{s[m][c]['F']:.2f}" for c in CLASSES + ("metal",)))
        print("  macro5 without HF:", R["macro5_F_noHF"], "| hat noHF:", {m: (v["P"], v["R"], v["F"]) for m, v in R["hat_noHF"].items()})
        print("  fusion-exclusive vs B:", fx["B"])
        print("  fusion-exclusive vs Cp:", fx["Cp"])
        print("  articulation:", art)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
