"""Golden references transcribed by hand (OMR) from the on-screen score of drum-cover videos.

bars.txt: one bar per line, `page | VOICE:slot,slot ...` with 16th-note slots (0-15), or `page | =N` to repeat bar N.
Tab time assumes the notated constant tempo; alignment to the audio reuses reference.align_reference (2 ms RMS
kick/snare stem onsets, global offset/scale + smoothed local warp). Writes out/<song>/hits_REF.csv.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from bench_common import OUT, SONGS, write_hits
from reference import align_reference

HERE = Path(__file__).resolve().parent
OMR = {
    "link-song-69a363": (HERE / "reference_tabs/mayday-sad-people/bars.txt", 135.0),
    "link-song-7a3259": (HERE / "reference_tabs/zai-chu-fa/bars.txt", 140.0),
}
VOICE = {"BD": ("kick", "BD"), "SD": ("snare", "SD"), "SG": ("snare", "SG"), "HH": ("hat", "HH"), "HHh": ("hat", "HHh"),
         "HO": ("hat", "HO"), "HF": ("hat", "HF"), "HX": ("hat", "HX"), "CR": ("cymbal", "CR"), "RD": ("cymbal", "RD"),
         "T1": ("tom", "T1"), "T2": ("tom", "T2"), "FT": ("tom", "FT")}


def parse_bars(path: Path) -> list[dict[str, list[float]]]:
    raw = [l.split("|", 1)[1].strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]

    def resolve(i: int) -> dict[str, list[float]]:
        body = raw[i]
        m = re.fullmatch(r"=(\d+)", body)
        if m:
            return resolve(int(m.group(1)) - 1)
        if body == "REST":
            return {}
        return {v: [float(x) for x in s.split(",")] for v, s in (tok.split(":") for tok in body.split())}

    return [resolve(i) for i in range(len(raw))]


def tab_events(bars, bpm: float, slots_per_bar: int = 16):
    slot = 60.0 / bpm / 4
    ev = []
    for b, bar in enumerate(bars):
        for v, slots in bar.items():
            for s in slots:
                ev.append(((b * slots_per_bar + s) * slot, v, b + 1))
    ev.sort()
    return ev


def main(keys: list[str]) -> None:
    path = OUT / "reference_alignment.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for key in keys or list(OMR):
        bars_txt, bpm = OMR[key]
        song = SONGS[key]
        bars = parse_bars(bars_txt)
        ev = tab_events(bars, bpm)
        t = np.array([e[0] for e in ev]); cls = np.array([VOICE[e[1]][0] for e in ev])
        warp, info = align_reference(song.bench_dir / "stems", t, cls, scale_span=0.004)
        t_al = warp(t)
        write_hits(OUT / key / "hits_REF.csv", [(float(ta), VOICE[v][0], VOICE[v][1], 60 if v == "SG" else 100, 1.0)
                                               for ta, (_, v, _) in zip(t_al, ev)])
        (OUT / key / "ref_bar_starts.json").write_text(json.dumps([round(float(x), 3) for x in warp(np.arange(len(bars) + 1) * 240.0 / bpm)]))
        counts = {c: int(np.sum(cls == c)) for c in ("kick", "snare", "tom", "hat", "cymbal")}
        report[key] = {"reference_file": str(bars_txt.relative_to(HERE)), "source": "manual OMR of on-screen video score",
                       "bars": len(bars), "bpm": bpm, "ref_notes": int(len(t)), "counts": counts,
                       "audio_length_s": round(sf.info(str(song.drum_stem)).duration, 2), **info,
                       "aligned_span_s": [round(float(t_al.min()), 2), round(float(t_al.max()), 2)]}
        print(key, json.dumps(report[key], ensure_ascii=False))
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
