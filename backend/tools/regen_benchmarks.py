"""Regenerate projects with the current Stage 2-5 pipeline, reusing cached stems (no separation).

Usage (from backend/):
    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m tools.regen_benchmarks                      # 4 benchmarks (data/benchmarks)
    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m tools.regen_benchmarks --library <song_id>  # user library projects

Each score.json is copied to <project>/backups/ first; title and drum kit are preserved.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from app.pipeline.orchestrator import BENCHMARKS_DIR, DATA_PROJECTS_DIR, _find_source_audio, pipeline_revision, run_full_pipeline

BENCHMARK_IDS = ("xiangyang-sen", "link-song", "link-song-fe01a4", "link-song-b6bbf3")


def regen(project_id: str, root: Path = BENCHMARKS_DIR) -> None:
    project_dir = root / project_id
    score_path = project_dir / "score.json"
    meta = json.loads(score_path.read_text(encoding="utf-8"))["meta"]

    backup_dir = project_dir / "backups"
    backup_dir.mkdir(exist_ok=True)
    shutil.copy2(score_path, backup_dir / f"score-{time.strftime('%Y%m%d-%H%M%S')}.json")

    t0 = time.time()
    _, score = run_full_pipeline(
        _find_source_audio(project_dir),
        title=meta["title"],
        project_id=project_id,
        force_separate=False,
        projects_root=root,
        drum_kit=meta.get("drum_kit"),
    )
    print(
        f"{project_id}: {score.meta.total_bars} bars, {score.meta.primary_bpm} BPM, "
        f"rev {score.meta.models_used.get('pipeline_rev')} ({time.time() - t0:.0f}s)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ids", nargs="*", default=list(BENCHMARK_IDS))
    parser.add_argument("--library", action="store_true", help="regenerate projects in the user library (data/projects)")
    args = parser.parse_args()
    root = DATA_PROJECTS_DIR if args.library else BENCHMARKS_DIR
    print(f"pipeline rev {pipeline_revision()} · {root}")
    for project_id in args.ids:
        regen(project_id, root)


if __name__ == "__main__":
    main()
