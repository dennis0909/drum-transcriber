"""M3 evaluation: engine OMR output vs hand-read gold. Writes reports/omr_eval.{md,json}.

Engines are discovered under work/<id>/omr/<engine>/page_NNN.json (D, A_<model>). Gold is expanded with the
same expand.py step as the engines. Usage: python omr_eval.py [--crops]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from common import REPORTS_DIR, atomic_write_json, video_work_dir
from expand import expand, gold_to_pages
from gold import GOLD
from notation import profile_for_video
from schema import parse_slot

CLASS = {"BD": "kick", "SD": "snare", "SG": "snare", "T1": "tom", "T2": "tom", "FT": "tom", "CR": "cymbal", "RD": "cymbal"}
HAT = {"HH", "HHh", "HO", "HX", "HF"}
CLASSES = ["kick", "snare", "tom", "hat", "cymbal"]
PRICE_PER_MTOK = {"claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}  # (input, output) USD, from the claude-api skill


def cls(v: str) -> str:
    return "hat" if v in HAT else CLASS.get(v, "other")


def _events(bar: dict[str, Any]) -> list[tuple[Fraction, str]]:
    return [(Fraction(e["slot"]).limit_denominator(1000), e["voice"]) for e in bar["events"] if e["slot"] is not None]


def load_engine_pages(video_id: str, engine: str) -> list[dict[str, Any]] | None:
    d = video_work_dir(video_id) / "omr" / engine
    files = sorted(d.glob("page_*.json"))
    meta = json.loads((video_work_dir(video_id) / "pages" / "pages.json").read_text(encoding="utf-8"))
    if len(files) < len(meta["pages"]):
        return None
    out = []
    for f, pg in zip(files, meta["pages"]):
        r = json.loads(f.read_text(encoding="utf-8"))
        out.append({"page": pg["page"], "bars": r["bars"], "duration_s": pg["end_s"] - pg["start_s"], "ok": r.get("ok", True),
                    "runtime_s": r.get("runtime_s"), "warnings": r.get("warnings", []), "n_boxes": r.get("n_boxes"),
                    "variant": r.get("variant")})
    return out


def by_page(exp: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    g: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for b in exp["bars"]:
        g[b["page"]].append(b)
    return g


class PRF:
    def __init__(self) -> None:
        self.tp = self.fp = self.fn = 0

    def add(self, tp: int, fp: int, fn: int) -> None:
        self.tp += tp; self.fp += fp; self.fn += fn

    def d(self) -> dict[str, float]:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "P": round(p, 4), "R": round(r, 4), "F": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def diff_bar(gold_ev: list[tuple[Fraction, str]], eng_ev: list[tuple[Fraction, str]]) -> list[tuple[str, str]]:
    """Error kinds for one bar: unmatched gold vs unmatched engine events (exact voice)."""
    g, e = Counter(gold_ev), Counter(eng_ev)
    miss = list((g - e).elements())
    extra = list((e - g).elements())
    errs: list[tuple[str, str]] = []
    for sl, v in list(miss):
        hit = next((x for x in extra if x[0] == sl), None)
        if hit:
            extra.remove(hit); miss.remove((sl, v))
            if v in HAT and hit[1] in HAT:
                errs.append((f"hat articulation {v} read as {hit[1]}", f"{sl}"))
            else:
                errs.append((f"{v} read as {hit[1]}", f"{sl}"))
    for sl, v in list(miss):
        hit = next((x for x in extra if x[1] == v and abs(x[0] - sl) <= 1), None)
        if hit:
            extra.remove(hit); miss.remove((sl, v))
            errs.append((f"{v} slot off by {float(hit[0] - sl):+g} (timing/beam)", f"{sl}"))
    errs += [(f"missed {v}" + (" (ghost)" if v == "SG" else ""), f"{sl}") for sl, v in miss]
    errs += [(f"extra {v}", f"{sl}") for sl, v in extra]
    return errs


def evaluate_engine(video_id: str, engine: str, pages: list[dict[str, Any]], gold_exp: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    exp = expand(pages, profile, engine)
    gp, ep = by_page(gold_exp), by_page(exp)
    by_cls = {c: PRF() for c in CLASSES}
    by_voice: dict[str, PRF] = defaultdict(PRF)
    art_ok = art_n = 0
    bars_total = bars_exact = 0
    count_ok = 0
    per_conf = {"high": [0, 0], "low": [0, 0]}
    kind_stats = Counter()
    errs: Counter = Counter()
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pages_out = []
    bar_sets: dict[tuple[int, int], Any] = {}
    for pi in sorted(gp):
        gb, eb = gp[pi], ep.get(pi, [])
        count_ok += len(gb) == len(eb)
        pages_out.append({"page": pi, "gold_bars": len(gb), "engine_bars": len(eb)})
        for i in range(max(len(gb), len(eb))):
            g = _events(gb[i]) if i < len(gb) else []
            e = _events(eb[i]) if i < len(eb) else []
            bars_total += 1
            exact = sorted(g) == sorted(e) and i < len(gb) and i < len(eb)
            bars_exact += exact
            if i < len(eb):
                per_conf[eb[i]["confidence"]][0] += exact
                per_conf[eb[i]["confidence"]][1] += 1
                if eb[i]["kind"] in ("repeat1", "repeat2", "multirest"):
                    kind_stats[(eb[i]["kind"], "correct" if exact else "wrong")] += 1
            for c in CLASSES:
                gc = Counter((s, cls(v)) for s, v in g if cls(v) == c)
                ec = Counter((s, cls(v)) for s, v in e if cls(v) == c)
                tp = sum((gc & ec).values())
                by_cls[c].add(tp, sum(ec.values()) - tp, sum(gc.values()) - tp)
            gv, ev = Counter(g), Counter(e)
            for v in {x[1] for x in g} | {x[1] for x in e}:
                a = Counter({k: n for k, n in gv.items() if k[1] == v}); b = Counter({k: n for k, n in ev.items() if k[1] == v})
                tp = sum((a & b).values())
                by_voice[v].add(tp, sum(b.values()) - tp, sum(a.values()) - tp)
            ge = {s: v for s, v in g if v in HAT and v != "HF"}
            for s, v in e:
                if v in HAT and v != "HF" and s in ge and ge[s] != "HX":
                    art_n += 1
                    art_ok += ge[s] == v
            bar_errs = diff_bar(g, e)
            if i < len(eb) and i < len(gb):
                bar_sets[(pi, i + 1)] = (sorted(map(str, e)), eb[i]["confidence"], [f"{k} @{sl}" for k, sl in bar_errs], sorted(map(str, g)))
            for kind, sl in bar_errs:
                errs[kind] += 1
                if len(examples[kind]) < 3:
                    examples[kind].append({"page": pi, "bar_on_page": i + 1, "slot": sl})
    top = [{"error": k, "count": n, "examples": examples[k]} for k, n in errs.most_common(10)]
    total_events = {c: by_cls[c].tp + by_cls[c].fn for c in CLASSES}
    micro = PRF()
    for c in CLASSES:
        micro.add(by_cls[c].tp, by_cls[c].fp, by_cls[c].fn)
    return {
        "engine": engine, "n_pages": len(gp), "bar_count_accuracy": round(count_ok / len(gp), 4), "pages": pages_out,
        "by_class": {c: by_cls[c].d() for c in CLASSES}, "event_F_by_class_micro": micro.d(),
        "by_voice": {v: by_voice[v].d() for v in sorted(by_voice)},
        "hat_articulation_acc": round(art_ok / art_n, 4) if art_n else None, "hat_articulation_n": art_n,
        "bars_exact": round(bars_exact / bars_total, 4), "bars_total": bars_total,
        "bars_exact_by_confidence": {k: {"exact": v[0], "n": v[1]} for k, v in per_conf.items()},
        "repeat_kind_results": {f"{k}:{r}": n for (k, r), n in kind_stats.items()},
        "failure_modes": top, "_bar_sets": bar_sets, "expand_flags": exp["flags"][:20], "total_events": total_events,
    }


def consensus_suspects(engines: dict[str, Any]) -> dict[str, Any]:
    """Bars where >=2 engine families (D*, A_<model>) agree with each other, with high confidence, against the gold."""
    fam: dict[str, dict[str, Any]] = {}
    for name, r in engines.items():
        if name == "D_noclean":
            continue
        fam[name] = r["_bar_sets"]
    if len(fam) < 2:
        return {"status": "needs >=2 engine families (only " + ", ".join(fam) + " available)", "bars": []}
    out = []
    for key in set.intersection(*[set(b) for b in fam.values()]):
        vals = [b[key] for b in fam.values()]
        if all(v[1] == "high" and v[2] for v in vals) and len({tuple(v[0]) for v in vals}) == 1:
            out.append({"page": key[0], "bar_on_page": key[1], "diff": vals[0][2]})
    out.sort(key=lambda x: (x["page"], x["bar_on_page"]))
    return {"status": "ok", "bars": out}


def engine_cost(video_id: str, engine: str) -> dict[str, Any] | None:
    f = video_work_dir(video_id) / "omr" / engine / "calls.jsonl"
    if not f.exists():
        return None
    model = engine.split("_", 1)[1]
    pin, pout = PRICE_PER_MTOK[model]
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    live = [r for r in rows if not r.get("cached")]
    tin = sum(r["input_tokens"] for r in live)
    tout = sum(r["output_tokens"] for r in live)
    return {"calls": len(live), "input_tokens": tin, "output_tokens": tout, "usd": round(tin / 1e6 * pin + tout / 1e6 * pout, 4)}


def write_crops(video_id: str, engine: str, res: dict[str, Any]) -> None:
    """Save bar crops for failure-mode examples (git-ignored work/<id>/omr/crops)."""
    from bars import load_page_bars

    pb = load_page_bars(video_id)
    out = video_work_dir(video_id) / "omr" / "crops"
    out.mkdir(parents=True, exist_ok=True)
    for fm in res["failure_modes"] + [{"examples": res.get("gold_suspects", [])[:40]}]:
        for ex in fm["examples"]:
            page = pb[ex["page"]]
            boxes = page["bars"]
            if ex["bar_on_page"] - 1 >= len(boxes):
                ex["crop"] = None
                continue
            b = boxes[ex["bar_on_page"] - 1]
            im = Image.open(page["png"]).convert("L")
            pad = int(page["spacing_px"])
            dst = out / f"{engine}_p{ex['page']:03d}_b{ex['bar_on_page']}.png"
            im.crop((max(0, int(b["x0"]) - pad), 0, min(im.width, int(b["x1"]) + pad), im.height)).save(dst)
            ex["crop"] = str(dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", action="store_true")
    a = ap.parse_args()
    report: dict[str, Any] = {"songs": {}, "engines_missing": []}
    for vid in GOLD:
        profile = profile_for_video(vid)
        meta = json.loads((video_work_dir(vid) / "pages" / "pages.json").read_text(encoding="utf-8"))
        durs = {p["page"]: p["end_s"] - p["start_s"] for p in meta["pages"]}
        gold_exp = expand(gold_to_pages(vid, durs), profile, "gold")
        song: dict[str, Any] = {"profile": profile["name"], "gold_bars": len(gold_exp["bars"]), "gold_flags": gold_exp["flags"][:10], "engines": {}}
        omr_dir = video_work_dir(vid) / "omr"
        engines = sorted(p.name for p in omr_dir.iterdir()) if omr_dir.exists() else []
        for eng in engines:
            if eng == "crops":
                continue
            pages = load_engine_pages(vid, eng)
            if pages is None:
                report["engines_missing"].append(f"{vid}:{eng} (incomplete)")
                continue
            res = evaluate_engine(vid, eng, pages, gold_exp, profile)
            res["runtime_s_total"] = round(sum(p["runtime_s"] or 0 for p in pages), 1)
            res["runtime_s_per_page"] = round(res["runtime_s_total"] / len(pages), 2)
            res["pages_failed"] = sum(not p["ok"] for p in pages)
            res["cost"] = engine_cost(vid, eng)
            if a.crops:
                write_crops(vid, eng, res)
            song["engines"][eng] = res
        song["gold_suspects"] = consensus_suspects(song["engines"])
        if a.crops and song["gold_suspects"]["bars"]:
            first = next(iter(song["engines"]))
            holder = {"failure_modes": [], "gold_suspects": song["gold_suspects"]["bars"]}
            write_crops(vid, "gold_suspect", holder)
        for r in song["engines"].values():
            r.pop("_bar_sets", None)
        report["songs"][vid] = song
    names = sorted({e for s in report["songs"].values() for e in s["engines"]})
    if not any(n.startswith("A_") for n in names):
        report["engines_missing"].append("A_claude-sonnet-5-5, A_claude-opus-5-5 (not run: no API key)")
    acc = {}
    for n in names:
        rs = [s["engines"][n] for s in report["songs"].values() if n in s["engines"]]
        if len(rs) == len(report["songs"]):
            f = min(r["event_F_by_class_micro"]["F"] for r in rs)
            b = min(r["bar_count_accuracy"] for r in rs)
            acc[n] = {"min_event_F": f, "min_bar_count_acc": b, "meets_M3": f >= 0.95 and b >= 0.98}
    report["m3_acceptance"] = acc
    atomic_write_json(REPORTS_DIR / "omr_eval.json", report)
    (REPORTS_DIR / "omr_eval.md").write_text(render_md(report), encoding="utf-8")
    print(render_md(report))


def render_md(rep: dict[str, Any]) -> str:
    L = ["# OMR evaluation (engine output vs hand-read gold)", "",
         "M3 acceptance (event F by class >= 0.95 and bar-count accuracy >= 0.98 on both songs):", ""]
    L += [f"- {n}: min F {a['min_event_F']:.3f}, min bar-count {a['min_bar_count_acc']:.3f} -> {'MET' if a['meets_M3'] else 'NOT MET'}" for n, a in rep["m3_acceptance"].items()]
    L.append("")
    for vid, s in rep["songs"].items():
        L += [f"## {vid} ({s['profile']}, gold bars {s['gold_bars']})", ""]
        if not s["engines"]:
            L += ["No engine output.", ""]
        for eng, r in s["engines"].items():
            c = r["by_class"]
            L += [f"### {eng}", "",
                  f"- bar-count accuracy per page: {r['bar_count_accuracy']:.3f}; bars exactly correct: {r['bars_exact']:.3f} ({r['bars_total']} bars)",
                  f"- event F by class (micro over classes): P {r['event_F_by_class_micro']['P']:.3f} R {r['event_F_by_class_micro']['R']:.3f} F {r['event_F_by_class_micro']['F']:.3f}",
                  "- by class: " + "; ".join(f"{k} P/R/F {v['P']:.3f}/{v['R']:.3f}/{v['F']:.3f}" for k, v in c.items()),
                  "- by voice: " + "; ".join(f"{k} {v['F']:.3f}" for k, v in r["by_voice"].items()),
                  f"- hat articulation accuracy on matched hats: {r['hat_articulation_acc']} (n={r['hat_articulation_n']})",
                  f"- exact bars by confidence: {r['bars_exact_by_confidence']}",
                  f"- repeat/multirest bars: {r['repeat_kind_results'] or 'none emitted'}",
                  f"- runtime: {r['runtime_s_per_page']} s/page, failed pages {r['pages_failed']}; cost: {r['cost'] or 'n/a (local)'}", "",
                  "| error | count | examples (page, bar, slot) |", "|---|---|---|"]
            for fm in r["failure_modes"]:
                ex = "; ".join(f"p{e['page']} b{e['bar_on_page']} @{e['slot']}" + (f" {e['crop']}" if e.get("crop") else "") for e in fm["examples"])
                L.append(f"| {fm['error']} | {fm['count']} | {ex} |")
            L.append("")
        gs = s["gold_suspects"]
        L += [f"Suspected gold errors (consensus of engine families, needs adjudication): {gs['status']}", ""]
        L += [f"- p{x['page']} b{x['bar_on_page']}: {'; '.join(x['diff'])}" + (f" {x['crop']}" if x.get("crop") else "") for x in gs["bars"][:30]]
        L.append("")
    if rep["engines_missing"]:
        L += ["Engines not evaluated: " + ", ".join(rep["engines_missing"]), ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
