"""Shared paths, class maps, hit-list I/O and onset matching for the ADT benchmark (main backend venv)."""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
EXPORTS = HERE / "exports" / "benchmark"

CLASSES = ("kick", "snare", "tom", "hat", "cymbal")
# ADTOF LABELS_5 column order: BD, SD, TT, HH, CY(+RD)
ADTOF_COL_CLASS = ("kick", "snare", "tom", "hat", "cymbal")
OFFICIAL_THRESHOLDS = (0.22, 0.24, 0.32, 0.22, 0.30)  # adtof_pytorch FRAME_RNN_THRESHOLDS
VOICE_CLASS = {
    "BD": "kick",
    "SD": "snare", "SR": "snare", "SG": "snare",
    "T1": "tom", "T2": "tom", "FT": "tom",
    "HH": "hat", "HO": "hat", "HF": "hat",
    "RD": "cymbal", "RB": "cymbal", "CR": "cymbal", "CR2": "cymbal", "RC": "cymbal",
}
# Voice used to render / label a bare 5-class hit
CLASS_DEFAULT_VOICE = {"kick": "BD", "snare": "SD", "tom": "T2", "hat": "HH", "cymbal": "CR"}
# General MIDI drum pitch -> (class, articulation) for ADT_STR / MIDI outputs
GM_MAP = {
    35: ("kick", "BD"), 36: ("kick", "BD"),
    37: ("snare", "SR"), 38: ("snare", "SD"), 39: ("snare", "SD"), 40: ("snare", "SD"),
    41: ("tom", "FT"), 43: ("tom", "FT"), 45: ("tom", "T2"), 47: ("tom", "T2"), 48: ("tom", "T1"), 50: ("tom", "T1"),
    42: ("hat", "HH"), 44: ("hat", "HF"), 46: ("hat", "HO"),
    49: ("cymbal", "CR"), 52: ("cymbal", "CR"), 55: ("cymbal", "CR"), 57: ("cymbal", "CR2"),
    51: ("cymbal", "RD"), 59: ("cymbal", "RD"), 53: ("cymbal", "RB"),
}


@dataclass
class Song:
    key: str
    bench_dir: Path            # mix-based pipeline outputs (Demucs stems) = mode A source
    clean_dir: Path | None     # same song with the original drum track attached (silver reference), if any

    @property
    def mix(self) -> Path:
        return self.bench_dir / "source.mp3"

    @property
    def drum_stem(self) -> Path:
        return self.bench_dir / "stems" / "drums.wav"


SONGS = {
    "xiangyang-sen": Song("xiangyang-sen", ROOT / "data/benchmarks/xiangyang-sen", ROOT / "data/projects/xiangyang-sen"),
    "link-song": Song("link-song", ROOT / "data/benchmarks/link-song", None),
    "link-song-b6bbf3": Song("link-song-b6bbf3", ROOT / "data/benchmarks/link-song-b6bbf3", None),
    # drum covers with an on-screen score (golden reference transcribed from the video); read-only library projects
    "link-song-69a363": Song("link-song-69a363", ROOT / "data/projects/link-song-69a363", None),
    "link-song-74b71e": Song("link-song-74b71e", ROOT / "data/projects/link-song-74b71e", None),
    "link-song-7a3259": Song("link-song-7a3259", ROOT / "data/projects/link-song-7a3259", None),
}

HitRow = tuple[float, str, str, int, float]  # time_sec, class5, articulation, velocity, confidence


def write_hits(path: Path, rows: list[HitRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["time_sec", "class5", "articulation13", "velocity", "confidence"])
        for t, c, a, v, p in sorted(rows):
            w.writerow([f"{t:.4f}", c, a, int(v), f"{p:.3f}"])


def read_hits(path: Path) -> list[HitRow]:
    with path.open(encoding="utf-8") as fh:
        r = csv.DictReader(fh)
        return [(float(x["time_sec"]), x["class5"], x["articulation13"], int(x["velocity"]), float(x["confidence"])) for x in r]


def times_by_class(rows: list[HitRow]) -> dict[str, np.ndarray]:
    return {c: np.array(sorted(t for t, cc, *_ in rows if cc == c)) for c in CLASSES}


def match(a: np.ndarray, b: np.ndarray, tol: float = 0.05) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """One-to-one onset matching (closest pairs first) within ``tol``: (pairs, a-only idx, b-only idx)."""
    cand = []
    for i, t in enumerate(a):
        lo, hi = np.searchsorted(b, t - tol), np.searchsorted(b, t + tol, side="right")
        for j in range(lo, hi):
            cand.append((abs(b[j] - t), i, j))
    cand.sort()
    ua, ub, pairs = set(), set(), []
    for _, i, j in cand:
        if i in ua or j in ub:
            continue
        ua.add(i); ub.add(j); pairs.append((i, j))
    return pairs, [i for i in range(len(a)) if i not in ua], [j for j in range(len(b)) if j not in ub]


def active_span(score) -> list[tuple[float, float]]:
    return [(b.start_sec, b.end_sec) for b in score.bars if not b.is_tacet]
