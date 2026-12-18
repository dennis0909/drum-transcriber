"""Compare playback against a local, independently annotated CSV.

python -m tools.score_recall reference.csv before.json after.json
The CSV columns are time_sec, class5, articulation13. Excludes pedal hi-hat.
Only aggregate counts are printed. Never use a model prediction as the key.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

from app.models.score import ScoreDocument
from app.pipeline.stage4_audio import _collect_timed_events


FAMILY = {voice: name for name, voices in {
    "kick": ["BD"], "snare": ["SD", "SR", "SG"], "tom": ["FT", "T1", "T2"],
    "hat": ["HH", "HO"], "cymbal": ["RD", "RB", "CR", "CR2", "RC"],
}.items() for voice in voices}


def count_matches(reference, predicted, tolerance):
    """Maximum one-to-one matches on a time line at fixed tolerance."""
    values = iter(sorted(predicted))
    y = next(values, math.inf)
    matched = 0
    for x in sorted(reference):
        while y < x - tolerance:
            y = next(values, math.inf)
        if y <= x + tolerance:
            matched += 1
            y = next(values, math.inf)
    return matched


def metrics(n, predictions, tp):
    return dict(reference=n, predicted=predictions, matched=tp, missed=n-tp,
                extra=predictions-tp, precision=tp/predictions if predictions else None,
                recall=tp/n if n else None, f1=2*tp/(n+predictions) if n+predictions else None)


def compare(reference, doc, tolerance=.05):
    if not reference or not 0 < tolerance < 1:
        raise ValueError("Expected annotations and a tolerance between 0 and 1 second")
    truth, output = defaultdict(list), defaultdict(list)
    for t, k in reference:
        if k not in FAMILY.values() or not math.isfinite(t):
            raise ValueError("Invalid timestamp or instrument family")
        truth[k].append(t)
    start = min(t for t, _ in reference) - .3
    end = max(t for t, _ in reference) + .3
    for t, e in _collect_timed_events(doc):
        if e.v != "HF" and start <= t <= end:
            output[FAMILY[e.v]].append(t)
    counts = {k: (len(truth[k]), len(output[k]), count_matches(truth[k], output[k], tolerance))
              for k in sorted(set(FAMILY.values()))}
    counts["all"] = tuple(map(sum, zip(*counts.values())))
    return {k: metrics(*values) for k, values in counts.items()}


def evaluate(path, scores, tolerance=.05):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reference = [(float(row["time_sec"]), row["class5"]) for row in csv.DictReader(stream)
                     if row["articulation13"] != "HF"]
    return [compare(reference, ScoreDocument.model_validate_json(p.read_bytes()), tolerance) for p in scores]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("scores", nargs="+", type=Path)
    parser.add_argument("--tolerance-ms", type=float, default=50)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.annotations, args.scores, args.tolerance_ms / 1000), indent=2))
