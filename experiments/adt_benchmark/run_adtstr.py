"""Mode D: ADT_STR tau=0.8 (run with .venv-adtstr). Writes MIDI + unified hit list per song and input."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor" / "ADT_STR"))
ROOT = HERE.parents[1]

import pretty_midi  # noqa: E402
from adt_transcriber import ADTTranscriber  # noqa: E402

GM_MAP = {
    35: ("kick", "BD"), 36: ("kick", "BD"),
    37: ("snare", "SR"), 38: ("snare", "SD"), 39: ("snare", "SD"), 40: ("snare", "SD"),
    41: ("tom", "FT"), 43: ("tom", "FT"), 45: ("tom", "T2"), 47: ("tom", "T2"), 48: ("tom", "T1"), 50: ("tom", "T1"),
    42: ("hat", "HH"), 44: ("hat", "HF"), 46: ("hat", "HO"),
    49: ("cymbal", "CR"), 52: ("cymbal", "CR"), 55: ("cymbal", "CR"), 57: ("cymbal", "CR2"),
    51: ("cymbal", "RD"), 59: ("cymbal", "RD"), 53: ("cymbal", "RB"),
}
INPUTS = {
    "xiangyang-sen": {"stem": ROOT / "data/benchmarks/xiangyang-sen/stems/drums.wav", "mix": ROOT / "data/benchmarks/xiangyang-sen/source.mp3"},
    "link-song": {"stem": ROOT / "data/benchmarks/link-song/stems/drums.wav", "mix": ROOT / "data/benchmarks/link-song/source.mp3"},
    "link-song-b6bbf3": {"stem": ROOT / "data/benchmarks/link-song-b6bbf3/stems/drums.wav", "mix": ROOT / "data/benchmarks/link-song-b6bbf3/source.mp3"},
}

tr = ADTTranscriber.from_pretrained(str(HERE / "vendor" / "adt-str-weights"), variant="setting-tau-0.8")
print("device", tr.device)
meta_path = HERE / "out" / "adtstr_meta.json"
meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
for song, inputs in INPUTS.items():
    for kind, path in inputs.items():
        if (HERE / "out" / song / f"hits_D_adtstr_{kind}.csv").exists():
            continue
        out = HERE / "out" / song / f"adtstr_{kind}"
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        midi_path = tr.transcribe(str(path), output_dir=str(out))
        secs = time.time() - t0
        notes = pretty_midi.PrettyMIDI(str(midi_path)).instruments[0].notes
        unmapped: dict[int, int] = {}
        rows = []
        for n in notes:
            if n.pitch in GM_MAP:
                cls, art = GM_MAP[n.pitch]
                rows.append((n.start, cls, art, n.velocity, 1.0))
            else:
                unmapped[n.pitch] = unmapped.get(n.pitch, 0) + 1
        with (HERE / "out" / song / f"hits_D_adtstr_{kind}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["time_sec", "class5", "articulation13", "velocity", "confidence"])
            for t, c, a, v, p in sorted(rows):
                w.writerow([f"{t:.4f}", c, a, v, f"{p:.3f}"])
        meta[f"{song}/{kind}"] = {"seconds": round(secs, 1), "notes": len(notes), "mapped": len(rows), "unmapped_pitches": unmapped}
        print(song, kind, meta[f"{song}/{kind}"])
meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
