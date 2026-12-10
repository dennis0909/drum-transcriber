"""Print the evidence report for transcribed projects (measurement baseline for Stage 2/3 changes).

Usage (from backend/):
    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m tools.diag_report                      # 4 benchmarks
    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m tools.diag_report --library <song_id>  # user library projects

Lower is better for every count; unison offset and on-beat offset should sit near 0 ms.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from app.models.score import ScoreDocument
from app.pipeline.adtof_adapter import run_adtof_on_drums
from app.pipeline.diagnostics import (
    CYMBAL_VOICES,
    ambiguous_rate,
    beat_grid_stats,
    dropped_confident_peaks,
    iter_events,
    strong_disagreements,
    unevidenced_events,
    unison_offset_ms,
)
from app.pipeline.orchestrator import BENCHMARKS_DIR, DATA_PROJECTS_DIR, pipeline_revision
from tools.regen_benchmarks import BENCHMARK_IDS


def report(project_id: str, root: Path = BENCHMARKS_DIR) -> None:
    project_dir = root / project_id
    score = ScoreDocument.model_validate_json((project_dir / "score.json").read_text(encoding="utf-8"))
    adtof = run_adtof_on_drums(project_dir / "stems" / "drums.wav")
    rev = score.meta.models_used.get("pipeline_rev", "-")
    print(f"=== {project_id}  ({score.meta.primary_bpm} BPM, rev {rev}{'' if rev == pipeline_revision() else ' STALE'})")

    counts = Counter(ev.v for _, _, _, ev in iter_events(score))
    print("  voices:", dict(counts.most_common()))
    if adtof is None:
        print("  ADTOF unavailable: evidence metrics skipped")
    else:
        dis = strong_disagreements(score, adtof.act)
        print("  family disagreements with ADTOF:", dict(dis.most_common()) or "none")
        dropped = dropped_confident_peaks(score, adtof.peaks)
        print("  confident ADTOF peaks missing from score:", {k: f"{d}/{n}" for k, (d, n) in dropped.items()})
        no_cym = unevidenced_events(score, adtof.act, CYMBAL_VOICES - {"RC"}, (3, 4), 0.06)
        no_sg = unevidenced_events(score, adtof.act, frozenset({"SG"}), (1,), 0.08)
        print(f"  cymbals without ADTOF HH/CY trace: {len(no_cym)}   ghost notes without SD trace: {len(no_sg)}")

    grid = beat_grid_stats(score)
    uni = unison_offset_ms(score)
    print(
        f"  unison (cym/snare - kick): {uni if uni is None else round(uni, 1)} ms | "
        f"beat |dIBI| med {grid['dibi_med_ms']:.1f} / p90 {grid['dibi_p90_ms']:.1f} ms | "
        f"on-beat BD/SD offset {grid['onbeat_offset_med_ms']:+.1f} ms (IQR {grid['onbeat_offset_iqr_ms']:.1f}) | "
        f"ambiguous 16ths {ambiguous_rate(score) * 100:.1f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ids", nargs="*", default=list(BENCHMARK_IDS))
    parser.add_argument("--library", action="store_true", help="report on projects in the user library (data/projects)")
    args = parser.parse_args()
    for project_id in args.ids:
        report(project_id, DATA_PROJECTS_DIR if args.library else BENCHMARKS_DIR)


if __name__ == "__main__":
    main()
