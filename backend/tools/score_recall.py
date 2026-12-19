"""Compare playback against a local, independently annotated CSV.

python -m tools.score_recall reference.csv before.json after.json
The CSV columns are time_sec, class5, articulation13. Family results exclude foot hi-hat. --details also scores exact voices, including pedal.
Detailed results include per-bar counts. Never use a model prediction as the key.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

from app.models.score import ScoreDocument
from app.pipeline.stage4_audio import _collect_timed_events


FAMILY = {
    voice: name
    for name, voices in {
        "kick": ["BD"],
        "snare": ["SD", "SR", "SG"],
        "tom": ["FT", "T1", "T2"],
        "hat": ["HH", "HO", "HS"],
        "cymbal": ["RD", "RB", "CR", "CR2", "RC"],
    }.items()
    for voice in voices
}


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
    return dict(
        reference=n,
        predicted=predictions,
        matched=tp,
        missed=n - tp,
        extra=predictions - tp,
        precision=tp / predictions if predictions else None,
        recall=tp / n if n else None,
        f1=2 * tp / (n + predictions) if n + predictions else None,
    )


def compare(reference, doc, tolerance=0.05):
    if not reference or not 0 < tolerance < 1:
        raise ValueError("Expected annotations and a tolerance between 0 and 1 second")
    truth, output = defaultdict(list), defaultdict(list)
    for t, k in reference:
        if k not in FAMILY.values() or not math.isfinite(t):
            raise ValueError("Invalid timestamp or instrument family")
        truth[k].append(t)
    start = min(t for t, _ in reference) - 0.3
    end = max(t for t, _ in reference) + 0.3
    for t, e in _collect_timed_events(doc):
        if e.v != "HF" and start <= t <= end:
            output[FAMILY[e.v]].append(t)
    counts = {
        k: (
            len(truth[k]),
            len(output[k]),
            count_matches(truth[k], output[k], tolerance),
        )
        for k in sorted(set(FAMILY.values()))
    }
    counts["all"] = tuple(map(sum, zip(*counts.values())))
    return {k: metrics(*values) for k, values in counts.items()}


def details(rows, doc, tolerance=0.05):
    """Break out pedal, articulation, strict timing and measures requiring attention.

    Voice totals compare spellings, so use only with references that label the
    corresponding techniques. A reference with no notes in a class has no recall.
    """
    from bisect import bisect_right

    actual = [(float(row["time_sec"]), row["articulation13"]) for row in rows]
    if (
        not actual
        or not all(math.isfinite(t) for t, _ in actual)
        or not 0 < tolerance < 1
    ):
        raise ValueError(
            "Expected finite timestamps and a positive tolerance below one second"
        )
    start = min(t for t, _ in actual) - 0.3
    end = max(t for t, _ in actual) + 0.3
    played = [(t, e.v) for t, e in _collect_timed_events(doc) if start <= t <= end]
    by_voice = defaultdict(list)
    output = defaultdict(list)
    for t, v in actual:
        by_voice["HS" if v == "HHh" else v].append(t)
    for t, v in played:
        output[v].append(t)
    voices = {}
    for v in sorted(set(by_voice) | set(output)):
        voices[v] = metrics(
            len(by_voice[v]),
            len(output[v]),
            count_matches(by_voice[v], output[v], tolerance),
        )
    exact = metrics(
        len(actual), len(played), sum(x["matched"] for x in voices.values())
    )
    truth = [
        (float(row["time_sec"]), row["class5"])
        for row in rows
        if row["articulation13"] != "HF"
    ]
    measures = {}
    simultaneous = {}
    if truth:
        boundaries = [bar.start_sec for bar in doc.bars]

        def bar(t):
            return max(0, bisect_right(boundaries, t) - 1)

        active = {bar(t) for t, _ in truth}
        low, high = min(t for t, _ in truth) - 0.3, max(t for t, _ in truth) + 0.3
        missed, extra = Counter(), Counter()
        for key in sorted(set(FAMILY.values())):
            refs = sorted(t for t, k in truth if k == key)
            notes = sorted(t for t, v in played if low <= t <= high and FAMILY.get(v) == key)
            # Two or more members of one family at the same score position.
            pairs = [t for t, n in Counter(refs).items() if n >= 2]
            outputs = [t for t, n in Counter(notes).items() if n >= 2]
            simultaneous[key] = metrics(
                len(pairs), len(outputs), count_matches(pairs, outputs, tolerance)
            )
            predictions = iter(notes)
            y = next(predictions, math.inf)
            for x in refs:
                while y < x - tolerance:
                    extra[bar(y)] += 1
                    y = next(predictions, math.inf)
                if y <= x + tolerance:
                    y = next(predictions, math.inf)
                else:
                    missed[bar(x)] += 1
            if math.isfinite(y):
                extra[bar(y)] += 1
            extra.update(map(bar, predictions))
        differences = missed.keys() | extra.keys()
        measures = dict(
            active=len(active),
            affected=len(active & differences),
            differences=[
                dict(bar=doc.bars[i].bar, missed=missed[i], extra=extra[i],
                     flagged=doc.bars[i].needs_review)
                for i in sorted(differences)
            ],
        )
    return dict(
        voices=voices,
        exact=exact,
        measures=measures,
        simultaneous=simultaneous,
        strict20=compare(truth, doc, 0.02) if truth else None,
    )


def evaluate(path, scores, tolerance=0.05, detailed=False):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
        reference = [
            (float(row["time_sec"]), row["class5"])
            for row in rows
            if row["articulation13"] != "HF"
        ]
    results = []
    for p in scores:
        doc = ScoreDocument.model_validate_json(p.read_bytes())
        result = compare(reference, doc, tolerance) if reference or not detailed else {}
        if detailed:
            result["details"] = details(rows, doc, tolerance)
        results.append(result)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("scores", nargs="+", type=Path)
    parser.add_argument("--tolerance-ms", type=float, default=50)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(
                args.annotations, args.scores, args.tolerance_ms / 1000, args.details
            ),
            indent=2,
        )
    )
