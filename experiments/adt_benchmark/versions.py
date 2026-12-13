"""Accuracy of every historical pipeline version of xiangyang-sen (mix-based) against the silver reference R."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bench_common import CLASSES, OUT, ROOT, VOICE_CLASS, match, read_hits
from app.models.score import ScoreDocument
from run_modes import score_hits

PRJ = ROOT / "data/projects"
BEN = ROOT / "data/benchmarks"


def versions(song: str) -> list[tuple[str, str, Path]]:
    """(label, rev, path) in time order; projects/ backups before the drum track was attached, then benchmarks/."""
    out = []
    for f in sorted((PRJ / song / "backups").glob("score-*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d["meta"]["models_used"].get("drum_source") or f.name > "score-20261211-0632":
            continue
        out.append((f.name[6:19], d["meta"]["models_used"].get("pipeline_rev", "original"), f))
    for f in sorted((BEN / song / "backups").glob("score-*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        out.append((f.name[6:19], d["meta"]["models_used"].get("pipeline_rev", "-"), f))
    cur = BEN / song / "score.json"
    out.append(("current", json.loads(cur.read_text(encoding="utf-8"))["meta"]["models_used"]["pipeline_rev"], cur))
    return out


def evaluate(path: Path, ref: dict[str, np.ndarray], spans) -> dict:
    score = ScoreDocument.model_validate_json(path.read_text(encoding="utf-8"))
    rows = [r for r in score_hits(score, use_grid=False) if any(a - 0.04 <= r[0] < b + 0.04 for a, b in spans)]
    res = {"n": len(rows)}
    fs = []
    for c in list(CLASSES) + ["metal"]:
        cls = ("hat", "cymbal") if c == "metal" else (c,)
        pred = np.array(sorted(t for t, cc, *_ in rows if cc in cls))
        pairs, _, _ = match(pred, ref[c])
        p = len(pairs) / max(1, len(pred)); r = len(pairs) / max(1, len(ref[c])); f = 2 * p * r / max(1e-9, p + r)
        res[c] = (round(p, 3), round(r, 3), round(f, 3), int(len(pred)))
        if c != "metal":
            fs.append(f)
    res["macro5"] = round(float(np.mean(fs)), 3)
    res["macro4_metal"] = round(float(np.mean([res[c][2] for c in ("kick", "snare", "tom", "metal")])), 3)
    return res


def main() -> None:
    song = "xiangyang-sen"
    cur = ScoreDocument.model_validate_json((BEN / song / "score.json").read_text(encoding="utf-8"))
    spans = [(b.start_sec, b.end_sec) for b in cur.bars if not b.is_tacet]
    rref = [r for r in read_hits(OUT / song / "hits_R_adtof_drumtrack.csv") if any(a - 0.04 <= r[0] < b + 0.04 for a, b in spans)]
    ref = {c: np.array(sorted(t for t, cc, *_ in rref if cc == c)) for c in CLASSES}
    ref["metal"] = np.sort(np.concatenate([ref["hat"], ref["cymbal"]]))
    table = []
    for label, rev, path in versions(song):
        res = evaluate(path, ref, spans)
        table.append({"when": label, "rev": rev, "file": str(path.relative_to(ROOT)), **res})
    # link-song: no reference, only how much each version moved and how it agrees with ADTOF on the stem (C)
    ls = []
    cls_rows = read_hits(OUT / "link-song" / "hits_C_adtof_stem.csv")
    lcur = ScoreDocument.model_validate_json((BEN / "link-song" / "score.json").read_text(encoding="utf-8"))
    lspans = [(b.start_sec, b.end_sec) for b in lcur.bars if not b.is_tacet]
    cref = {c: np.array(sorted(t for t, cc, *_ in cls_rows if cc == c and any(a - 0.04 <= t < b + 0.04 for a, b in lspans))) for c in CLASSES}
    cref["metal"] = np.sort(np.concatenate([cref["hat"], cref["cymbal"]]))
    for label, rev, path in versions("link-song"):
        res = evaluate(path, cref, lspans)
        ls.append({"when": label, "rev": rev, "file": str(path.relative_to(ROOT)), **res})
    (OUT / "versions.json").write_text(json.dumps({"xiangyang_vs_R": table, "linksong_vs_C_agreement": ls}, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, t in (("xiangyang vs R (P/R/F)", table), ("link-song vs C (agreement only)", ls)):
        print("==", name)
        for x in t:
            print(f"  {x['when']:13s} {x['rev']:12s} n={x['n']:4d} macro5 {x['macro5']:.3f} macro4 {x['macro4_metal']:.3f} | " +
                  " ".join(f"{c}:{x[c][0]:.2f}/{x[c][1]:.2f}" for c in ("kick", "snare", "tom", "hat", "cymbal")))


if __name__ == "__main__":
    main()
