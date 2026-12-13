"""Diff the pipeline's own score (mode A) against a golden reference: what is missing, extra, or mislabeled, and where.

Writes out/<song>/diff_vs_ref.md and prints the summary. Times are matched per class within 50 ms (one-to-one);
matched pairs with a different voice (HH vs HO, T1 vs FT ...) are articulation errors.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

import numpy as np

from bench_common import CLASSES, OUT, SONGS, match, read_hits
from app.models.score import ScoreDocument

TOL = 0.05
NAMES = {"link-song-69a363": "五月天 傷心的人別聽慢歌", "link-song-7a3259": "任賢齊&阿牛 再出發", "link-song-74b71e": "ONE OK ROCK The Beginning"}


def mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def main(keys):
    for key in keys:
        ref = read_hits(OUT / key / "hits_REF.csv")
        lo, hi = min(r[0] for r in ref) - 0.3, max(r[0] for r in ref) + 0.3
        ours = [r for r in read_hits(OUT / key / "hits_A_fusion.csv") if lo <= r[0] <= hi]
        ref_bars = np.array(json.load(open(OUT / key / "ref_bar_starts.json")))
        score = ScoreDocument.model_validate_json((SONGS[key].bench_dir / "score.json").read_text(encoding="utf-8"))
        our_bar_t = np.array([b.start_sec for b in score.bars])

        def where(t):
            rb = int(np.searchsorted(ref_bars, t + 1e-6)); ob = int(np.searchsorted(our_bar_t, t + 1e-6))
            slot = (t - ref_bars[rb - 1]) / ((ref_bars[rb] - ref_bars[rb - 1]) / 16) if 0 < rb < len(ref_bars) else float("nan")
            return rb, ob, slot

        missing, extra, relabel = [], [], []
        for c in CLASSES:
            R = sorted((r[0], r[2]) for r in ref if r[1] == c)
            # unisons in one class (T1+FT, CR+RD) count once
            Rm = [x for i, x in enumerate(R) if i == 0 or x[0] - R[i - 1][0] > 0.015]
            O = sorted((r[0], r[2]) for r in ours if r[1] == c)
            pairs, o_un, r_un = match(np.array([x[0] for x in O]), np.array([x[0] for x in Rm]), TOL)
            missing += [(Rm[j][0], c, Rm[j][1]) for j in r_un]
            extra += [(O[i][0], c, O[i][1]) for i in o_un]
            for i, j in pairs:
                rv, ov = Rm[j][1], O[i][1]
                if rv in ("HHh", "HX", "SG") or rv == ov:
                    continue
                relabel.append((Rm[j][0], c, f"{rv}->{ov}"))

        # what was the reference doing at the time of an extra hit (any class)?
        ref_t = np.array([r[0] for r in ref]); ref_v = [r[2] for r in ref]
        def ref_at(t):
            k = np.flatnonzero(np.abs(ref_t - t) <= TOL)
            return "+".join(sorted({ref_v[i] for i in k})) or "nothing"

        lines = [f"# {NAMES.get(key, key)} — our score vs video score", "",
                 f"reference {len(ref)} notes, ours {len(ours)}; matching ±{int(TOL*1000)} ms per class", ""]
        lines.append("## Missing (in the answer, not in ours)")
        for (c, v), n in Counter((c, v) for _, c, v in missing).most_common():
            lines.append(f"- {v} ({c}): {n}")
        lines.append("\n## Extra (ours, not in the answer) — and what the answer has at that moment")
        for (c, v, a), n in Counter((c, v, ref_at(t)) for t, c, v in extra).most_common(15):
            lines.append(f"- ours {v} where answer has {a}: {n}")
        lines.append("\n## Wrong label (right time and class, wrong voice)")
        for (c, x), n in Counter((c, x) for _, c, x in relabel).most_common():
            lines.append(f"- {x}: {n}")
        # worst bars
        per_bar = defaultdict(list)
        for t, c, v in missing:
            per_bar[where(t)[:2]].append(f"-{v}@{where(t)[2]:.0f}")
        for t, c, v in extra:
            per_bar[where(t)[:2]].append(f"+{v}@{where(t)[2]:.0f}")
        for t, c, x in relabel:
            per_bar[where(t)[:2]].append(f"{x}@{where(t)[2]:.0f}")
        lines.append("\n## Bars with the most differences (answer bar / our bar / time; -missing +extra, @16th slot)")
        for (rb, ob), items in sorted(per_bar.items(), key=lambda kv: -len(kv[1]))[:25]:
            t0 = ref_bars[rb - 1] if 0 < rb <= len(ref_bars) else 0
            lines.append(f"- answer B{rb} / ours B{ob} / {mmss(t0)}: {len(items)}  " + " ".join(sorted(items, key=lambda s: float(s.split('@')[1]) if s.split('@')[1] != 'nan' else 0)))
        clean = sum(1 for b in range(1, len(ref_bars)) if not any(k[0] == b for k in per_bar))
        lines.insert(3, f"bars with no difference: {clean}/{len(ref_bars) - 1}")
        text = "\n".join(lines)
        (OUT / key / "diff_vs_ref.md").write_text(text + "\n", encoding="utf-8")
        print(text, "\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["link-song-69a363", "link-song-7a3259"])
