"""CLI entry point for drum-transcriber analysis and export."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from app.pipeline.orchestrator import re_export_project, run_full_pipeline


def _print_progress(stage: int, msg: str, frac: float) -> None:
    pct = int(round(frac * 100))
    print(f"[{stage}/5] ({pct:3d}%) {msg}", flush=True)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(
        prog="drum-transcriber",
        description="AI drum separation, transcription, MIDI/MP3 audition & vector PDF engraving CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_analyze = sub.add_parser("analyze", help="Analyze an audio file from scratch (Stages 1-5)")
    p_analyze.add_argument("audio_path", type=Path, help="Input audio file (MP3/WAV/M4A/FLAC)")
    p_analyze.add_argument("--title", type=str, default=None, help="Song title for report/PDF")
    p_analyze.add_argument("--project-id", type=str, default=None, help="Project folder slug under data/projects/")
    p_analyze.add_argument(
        "--bpm-hint",
        choices=["auto", "1x", "2x"],
        default="auto",
        help="Tempo octave preference (auto, 1x, or 2x)",
    )
    p_analyze.add_argument(
        "--force-separate",
        action="store_true",
        help="Force re-running Demucs & DrumSep even if cached stems exist",
    )

    p_reexport = sub.add_parser("re-export", help="Re-export MIDI, MP3s, and PDF from existing score.json")
    p_reexport.add_argument("project_dir", type=Path, help="Path to data/projects/<song_id>")

    args = parser.parse_args(argv)

    if args.command == "analyze":
        project_dir, score = run_full_pipeline(
            audio_path=args.audio_path,
            title=args.title,
            project_id=args.project_id,
            bpm_hint=args.bpm_hint,
            force_separate=args.force_separate,
            progress_cb=_print_progress,
        )
        print("\n=== 完成分析 ===")
        print(f"專案目錄: {project_dir}")
        from app.pipeline.tempo import display_bpm
        print(f"主速度:   {display_bpm(score.meta.primary_bpm)} BPM (範圍 {display_bpm(score.meta.bpm_range[0])}–{display_bpm(score.meta.bpm_range[1])})")
        print(f"總小節:   {score.meta.total_bars} (演奏小節 {score.meta.active_drum_bars})")
        print(f"段落數:   {len(score.sections)}")
        for k, v in score.exports.items():
            print(f"  - {k}: {v}")
        return 0

    if args.command == "re-export":
        score = re_export_project(args.project_dir, progress_cb=_print_progress)
        print("\n=== 重新匯出完成 ===")
        for k, v in score.exports.items():
            print(f"  - {k}: {v}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
