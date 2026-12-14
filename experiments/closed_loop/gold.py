"""Hand-read gold (adt_benchmark reference_tabs) with page labels and per-page bar counts."""
from __future__ import annotations

import sys
from pathlib import Path

from common import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "experiments" / "adt_benchmark"))
from reference_omr import parse_bars  # noqa: E402

TABS = REPO_ROOT / "experiments" / "adt_benchmark" / "reference_tabs"
GOLD = {
    "CTgcCjyceuM": TABS / "mayday-sad-people" / "bars.txt",
    "ofUPpBLmfPA": TABS / "zai-chu-fa" / "bars.txt",
}
# Benchmark song keys and notated BPMs for downstream evaluation (data only)
GOLD_BENCH = {
    "CTgcCjyceuM": {"song_key": "link-song-69a363", "bpm": 135.0},
    "ofUPpBLmfPA": {"song_key": "link-song-7a3259", "bpm": 140.0},
}


def gold_page_labels(path: Path) -> list[str]:
    """Page label of each bar line, in file order (comment lines skipped, same filter as parse_bars)."""
    return [l.split("|", 1)[0].strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]


def gold_pages(video_id: str) -> list[dict]:
    """[{label, bars: [{voice: [slots]}...]}...] grouped by consecutive label, in file order."""
    path = GOLD[video_id]
    labels = gold_page_labels(path)
    bars = parse_bars(path)
    pages: list[dict] = []
    for lab, bar in zip(labels, bars):
        if not pages or pages[-1]["label"] != lab:
            pages.append({"label": lab, "bars": []})
        pages[-1]["bars"].append(bar)
    return pages
