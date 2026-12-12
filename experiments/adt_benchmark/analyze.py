"""Agreement analysis between modes; sampling evidence for fusion-only hits; articulation; quantization; sweeps."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from bench_common import CLASSES, OFFICIAL_THRESHOLDS, OUT, SONGS, match, read_hits, times_by_class
import adtof_pytorch as adtof
from app.models.score import ScoreDocument
from app.pipeline.adtof_adapter import ADTOF_FPS

MODES = {
    "A": "hits_A_fusion.csv",
    "B": "hits_B_adtof_mix.csv",
    "C": "hits_C_adtof_stem.csv",
    "Cp": "hits_C_pipe_adtof_stem_projthr.csv",
    "D_stem": "hits_D_adtstr_stem.csv",
    "D_mix": "hits_D_adtstr_mix.csv",
    "R": "hits_R_adtof_drumtrack.csv",
    "A_dt": "hits_A_fusion_drumtrack.csv",
}
FAMILY_STEMS = {"kick": (["kick"], 40, 8000), "snare": (["snare"], 150, 6000), "tom": (["toms"], 60, 600),
                "hat": (["hh"], 6000, 16000), "cymbal": (["crash", "ride"], 3000, 16000)}
# Sustained metal: a new stroke on top of a ringing hat/cymbal shows only a short re-attack, so look back less.
PRE_WINDOW = {"kick": 0.06, "snare": 0.06, "tom": 0.06, "hat": 0.03, "cymbal": 0.03}
OFFICIAL = dict(zip(CLASSES, OFFICIAL_THRESHOLDS))
COL = {c: i for i, c in enumerate(CLASSES)}
RNG = np.random.default_rng(1234)


def in_span(t, spans):
    return any(a - 0.04 <= t < b + 0.04 for a, b in spans)


def load_modes(song_key, spans):
    res = {}
    for m, fn in MODES.items():
        p = OUT / song_key / fn
        if p.exists():
            rows = [r for r in read_hits(p) if in_span(r[0], spans)]
            res[m] = rows
    return res


def prf(pred: np.ndarray, ref: np.ndarray):
    pairs, _, _ = match(pred, ref)
    tp = len(pairs)
    p = tp / max(1, len(pred)); r = tp / max(1, len(ref))
    return round(p, 3), round(r, 3), round(2 * p * r / max(1e-9, p + r), 3)


class StemEvidence:
    """2 ms RMS band envelopes of a set of drum sub-stems; attack rise and level at a time."""

    def __init__(self, stems_dir):
        self.env = {}
        for fam, (names, lo, hi) in FAMILY_STEMS.items():
            y = None
            for n in names:
                d, sr = sf.read(str(stems_dir / f"{n}.wav"), always_2d=True)
                y = d.mean(1) if y is None else y + d.mean(1)
            yb = sosfiltfilt(butter(4, [lo, min(hi, sr / 2 - 100)], btype="band", fs=sr, output="sos"), y)
            hop = int(round(0.002 * sr)); n = len(yb) // hop
            self.env[fam] = (20 * np.log10(np.sqrt(np.mean(yb[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9), hop / sr)

    def rise(self, fam, t):
        e, fr = self.env[fam]; i = lambda x: max(0, int(round(x / fr)))
        att = float(e[i(t - 0.005): i(t + 0.025) + 1].max()); pre = float(e[i(t - PRE_WINDOW[fam]): i(t - 0.006) + 1].min())
        return att - pre, att


def control(ev: StemEvidence, fam, avoid: np.ndarray, spans, n=400):
    out = []
    lo, hi = spans[0][0], spans[-1][1]
    while len(out) < n:
        t = float(RNG.uniform(lo, hi))
        if not in_span(t, spans) or (len(avoid) and np.min(np.abs(avoid - t)) < 0.12):
            continue
        out.append(ev.rise(fam, t)[0])
    return np.array(out)


def main():
    results = {}
    for key, song in SONGS.items():
        score = ScoreDocument.model_validate_json((song.bench_dir / "score.json").read_text(encoding="utf-8"))
        spans = [(b.start_sec, b.end_sec) for b in score.bars if not b.is_tacet]
        modes = load_modes(key, spans)
        T = {m: times_by_class(rows) for m, rows in modes.items()}
        for m in T:
            T[m]["metal"] = np.sort(np.concatenate([T[m]["hat"], T[m]["cymbal"]]))
        CL = list(CLASSES) + ["metal"]
        R = {}

        # 1. counts
        R["counts"] = {m: {**{c: int(len(T[m][c])) for c in CLASSES}, "total": int(sum(len(T[m][c]) for c in CLASSES))} for m in modes}
        R["raw_counts_full_song"] = {m: len(read_hits(OUT / key / MODES[m])) for m in modes}
        # 2. agreement (pairs, a-only, b-only)
        agree = {}
        for a, b in (("A", "B"), ("C", "B"), ("A", "C"), ("A", "Cp"), ("D_stem", "B"), ("D_mix", "B"), ("D_stem", "C")):
            if a in T and b in T:
                agree[f"{a}~{b}"] = {}
                for c in CL:
                    pairs, ao, bo = match(T[a][c], T[b][c])
                    agree[f"{a}~{b}"][c] = {"common": len(pairs), "a_only": len(ao), "b_only": len(bo)}
        R["agreement"] = agree
        # vs references
        refs = {}
        for ref in ("R", "D_stem"):
            if ref not in T:
                continue
            refs[ref] = {m: {c: prf(T[m][c], T[ref][c]) for c in CL} for m in modes if m != ref}
        # hat/cymbal label confusion on metal hits both modes found
        lab = {}
        for a, b in (("A", "B"), ("A", "C"), ("C", "B"), ("B", "R"), ("A", "R")):
            if a not in modes or b not in modes:
                continue
            ra = sorted((r[0], r[1]) for r in modes[a] if r[1] in ("hat", "cymbal"))
            rb = sorted((r[0], r[1]) for r in modes[b] if r[1] in ("hat", "cymbal"))
            pairs, _, _ = match(np.array([x[0] for x in ra]), np.array([x[0] for x in rb]))
            lab[f"{a}~{b}"] = dict(Counter(f"{ra[i][1]}->{rb[j][1]}" for i, j in pairs))
        R["metal_label_confusion"] = lab
        R["vs_ref"] = refs

        # 3. sampling of A-only hits vs B (presence: hat and cymbal merged into "metal")
        ev_sep = StemEvidence(song.bench_dir / "stems")
        ev_ind = StemEvidence(song.clean_dir / "stems") if song.clean_dir else None
        a_rows = sorted(modes["A"])
        a_only = []
        for c in ("kick", "snare", "tom", "metal"):
            pairs, ao, _ = match(T["A"][c], T["B"][c])
            a_only += [(float(T["A"][c][i]), c) for i in ao]
        pop = Counter(c for _, c in a_only)
        quota = {c: max(2 if n >= 2 else n, round(20 * n / len(a_only))) for c, n in pop.items()}
        while sum(quota.values()) > 20:
            quota[max(quota, key=quota.get)] -= 1
        while sum(quota.values()) < min(20, len(a_only)):
            quota[max(pop, key=lambda c: pop[c] - quota[c])] += 1
        sample = []
        for c, q in quota.items():
            cand = [x for x in a_only if x[1] == c]
            sample += [cand[i] for i in RNG.choice(len(cand), size=q, replace=False)]
        sample.sort()
        act_b = np.load(OUT / key / "act_B_mix.npy"); act_c = np.load(OUT / key / "act_C_stem.npy")
        act_r = np.load(OUT / key / "act_R_drumtrack.npy") if (OUT / key / "act_R_drumtrack.npy").exists() else None

        def at(act, t, c):
            cols = [COL["hat"], COL["cymbal"]] if c == "metal" else [COL[c]]
            seg = act[max(0, int(round((t - 0.03) * ADTOF_FPS))): int(round((t + 0.03) * ADTOF_FPS)) + 1]
            return float(seg[:, cols].max())

        ctrl, hitlvl = {}, {}
        for evn, ev in (("sep", ev_sep), ("ind", ev_ind)):
            if ev is None:
                continue
            for c in CLASSES:
                all_t = np.sort(np.concatenate([T[m][c] for m in modes]))
                cr = control(ev, c, all_t, spans)
                ref_t = T["R"][c] if "R" in T else T["B"][c]
                ctrl[(evn, c)] = (float(np.percentile(cr, 80)), float(np.percentile(cr, 95)))
                hitlvl[(evn, c)] = float(np.median([ev.rise(c, t)[1] for t in ref_t])) if len(ref_t) else 0.0
        rows_out = []
        verdicts = Counter()
        for t, c in sample:
            ev_row = next(r for r in a_rows if abs(r[0] - t) < 1e-4 and (r[1] == c or (c == "metal" and r[1] in ("hat", "cymbal"))))
            fam, voice = ev_row[1], ev_row[2]
            bar = next((b.bar for b in score.bars if b.start_sec <= t < b.end_sec), None)
            row = {"time_sec": round(t, 3), "bar": bar, "class5": fam, "voice": voice,
                   "adtof_mix": round(at(act_b, t, c), 2), "adtof_stem": round(at(act_c, t, c), 2)}
            judge_ev = "ind" if ev_ind is not None else "sep"
            ev = ev_ind if ev_ind is not None else ev_sep
            rise, lvl = ev.rise(fam, t)
            p80, p95 = ctrl[(judge_ev, fam)]
            row.update({"evidence_stems": "original drum track" if judge_ev == "ind" else "Demucs->DrumSep",
                        "rise_db": round(rise, 1), "ctrl_p80": round(p80, 1), "ctrl_p95": round(p95, 1),
                        "level_vs_typical_hit_db": round(lvl - hitlvl[(judge_ev, fam)], 1)})
            thr = min(OFFICIAL["hat"], OFFICIAL["cymbal"]) if c == "metal" else OFFICIAL[c]
            if act_r is not None:
                r_act = at(act_r, t, c)
                row["adtof_drumtrack"] = round(r_act, 2)
                if rise >= p95 or r_act >= thr:
                    v = "real"
                elif rise < p80 and r_act < 0.5 * thr:
                    v = "false"
                else:
                    v = "uncertain"
            else:
                if rise >= p95 and lvl >= hitlvl[(judge_ev, fam)] - 15:
                    v = "real"
                elif rise < p80 or lvl < hitlvl[(judge_ev, fam)] - 25:
                    v = "false"
                else:
                    v = "uncertain"
            row["auto_verdict"] = v
            verdicts[v] += 1
            rows_out.append(row)
        with (OUT / key / "sample_A_only_vs_B.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
            w.writeheader(); w.writerows(rows_out)
        R["sample_A_only"] = {"population": len(a_only), "by_class_population": dict(pop), "quota": quota,
                              "verdicts": dict(verdicts), "rows": rows_out,
                              "controls": {f"{k[0]}/{k[1]}": v for k, v in ctrl.items()}}

        # 4. articulation (mode A) by section + placement
        art = {}
        for s in score.sections:
            cnt = Counter()
            for b in score.bars:
                if s.start_bar <= b.bar <= s.end_bar:
                    for sl in b.grid_16:
                        cnt.update(e.v for e in sl)
                    for tg in b.tuplets:
                        for sl in tg.hits:
                            cnt.update(e.v for e in sl)
            art[f"{s.code} B{s.start_bar}-{s.end_bar}"] = {v: cnt[v] for v in ("HH", "HO", "HF", "RD", "RB", "CR", "CR2", "RC", "SG", "SR") if cnt[v]}
        cr_total = cr_down = cr_beat = 0
        for b in score.bars:
            for k, sl in enumerate(b.grid_16):
                for e in sl:
                    if e.v in ("CR", "CR2"):
                        cr_total += 1; cr_down += k == 0; cr_beat += k % 4 == 0
            for tg in b.tuplets:
                for k, sl in enumerate(tg.hits):
                    for e in sl:
                        if e.v in ("CR", "CR2"):
                            cr_total += 1; cr_down += (tg.beat == 0 and k == 0); cr_beat += k == 0
        # articulation agreement A vs D_stem on matched cymbal/hat hits
        conf = {}
        for c in ("cymbal", "hat", "snare", "tom"):
            ra = [r for r in modes["A"] if r[1] == c]; rd = [r for r in modes.get("D_stem", []) if r[1] == c]
            pairs, _, _ = match(np.array([r[0] for r in ra]), np.array([r[0] for r in rd]))
            conf[c] = dict(Counter(f"{ra[i][2]}->{rd[j][2]}" for i, j in pairs))
        R["articulation"] = {"by_section": art, "crash_total": cr_total, "crash_on_bar_downbeat": cr_down,
                             "crash_on_a_beat": cr_beat, "A_vs_ADTSTR_matched": conf}

        # 5. quantization
        raw = {(r[1], r[2], i): r[0] for i, r in enumerate(sorted(read_hits(OUT / key / "hits_A_fusion.csv")))}
        g = sorted(read_hits(OUT / key / "hits_A_fusion_grid.csv"))
        r_ = sorted(read_hits(OUT / key / "hits_A_fusion.csv"))
        offs = []
        # same event order: both files written from the same bar/slot iteration, re-sorted by time -> pair by score order
        sa = [(t, c, v) for t, c, v, *_ in _score_order(score, grid=False)]
        sg = [(t, c, v) for t, c, v, *_ in _score_order(score, grid=True)]
        offs = np.array([(x[0] - y[0]) * 1000 for x, y in zip(sa, sg)])
        beat_dur = 60.0 / max(30.0, score.meta.primary_bpm)
        grace = {}
        for m in ("B", "C", "D_stem", "R", "A"):
            if m not in T:
                continue
            n = 0
            for c in CLASSES:
                d = np.diff(T[m][c])
                n += int(np.sum(d < 0.7 * beat_dur / 8))
            grace[m] = n
        div = Counter(tg.division for b in score.bars for tg in b.tuplets)
        R["quantization"] = {"n": int(len(offs)), "abs_offset_ms_p50": round(float(np.percentile(np.abs(offs), 50)), 1),
                             "abs_offset_ms_p90": round(float(np.percentile(np.abs(offs), 90)), 1),
                             "share_over_25ms": round(float(np.mean(np.abs(offs) > 25)), 3),
                             "share_over_half_32nd": round(float(np.mean(np.abs(offs) > 1000 * beat_dur / 16)), 3),
                             "mean_signed_ms": round(float(np.mean(offs)), 1),
                             "tuplet_beats_by_division": {str(k): v for k, v in div.items()},
                             "same_class_pairs_closer_than_0.7x32nd": grace, "beat_sec": round(beat_dur, 3)}

        # 6. threshold sweep (ADTOF activations) against references
        sweep = {}
        thr_grid = [round(x, 2) for x in np.arange(0.10, 0.61, 0.02)]
        for src, actfile in (("B_mix", "act_B_mix.npy"), ("C_stem", "act_C_stem.npy")):
            act = np.load(OUT / key / actfile)
            sweep[src] = {}
            for ci, c in enumerate(CLASSES):
                curves = []
                for th in thr_grid:
                    thr = list(OFFICIAL_THRESHOLDS); thr[ci] = th
                    picker = adtof.PeakPicker(thresholds=thr, fps=ADTOF_FPS)
                    pk = picker.pick(act[None], labels=adtof.LABELS_5, label_offset=0)[0]
                    ts = np.array(sorted(t for t in pk.get(int(adtof.LABELS_5[ci]), []) if in_span(t, spans)))
                    entry = {"thr": th, "n": int(len(ts))}
                    for ref in ("R", "D_stem", "C" if src == "B_mix" else "B"):
                        if ref in T:
                            entry[ref] = prf(ts, T[ref][c])
                    curves.append(entry)
                sweep[src][c] = curves
        R["sweep"] = sweep
        results[key] = R
        print(key, "done; sample verdicts", dict(verdicts))
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


def _score_order(score, grid):
    from run_modes import score_hits
    return score_hits(score, use_grid=grid)


if __name__ == "__main__":
    main()
