"""Render every mode's hit list with the pipeline's own kit/renderer, then L/R comparisons (L=drum stem, R=synth)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from bench_common import EXPORTS, OUT, SONGS, read_hits
from app.models.score import HitEvent, ScoreDocument
import app.pipeline.stage4_audio as s4

RENDER = {
    "A_fusion_grid": "hits_A_fusion_grid.csv",   # what the app plays today (quantized)
    "A_fusion_unquantized": "hits_A_fusion.csv",
    "B_adtof_mix": "hits_B_adtof_mix.csv",
    "C_adtof_stem": "hits_C_adtof_stem.csv",
    "D_adtstr_stem": "hits_D_adtstr_stem.csv",
    "D_adtstr_mix": "hits_D_adtstr_mix.csv",
    "R_adtof_drumtrack": "hits_R_adtof_drumtrack.csv",
}


def render(score: ScoreDocument, rows, out_wav: Path) -> None:
    events = sorted(((t, HitEvent(v=a, vel=max(1, min(127, v)), time_sec=t)) for t, _, a, v, _ in rows), key=lambda e: e[0])
    orig = s4._collect_timed_events
    s4._collect_timed_events = lambda _score: events  # same samples, gains, chokes and bus processing for every mode
    try:
        s4._render_drums_wav(score, out_wav, drum_kit=score.meta.drum_kit or s4.DEFAULT_DRUM_KIT)
    finally:
        s4._collect_timed_events = orig


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def main() -> None:
    for key, song in SONGS.items():
        score = ScoreDocument.model_validate_json((song.bench_dir / "score.json").read_text(encoding="utf-8"))
        out = EXPORTS / key
        out.mkdir(parents=True, exist_ok=True)
        for name, fn in RENDER.items():
            src = OUT / key / fn
            if not src.exists():
                continue
            wav = out / f"{name}_synth.wav"
            render(score, read_hits(src), wav)
            ffmpeg("-i", str(wav), "-c:a", "libmp3lame", "-b:a", "192k", str(out / f"{name}_synth.mp3"))
            ffmpeg("-i", str(song.drum_stem), "-i", str(wav), "-filter_complex",
                   "[0:a]aformat=channel_layouts=stereo,pan=mono|c0=0.5*c0+0.5*c1[l];"
                   "[1:a]aformat=channel_layouts=stereo,pan=mono|c0=0.5*c0+0.5*c1[r];"
                   "[l][r]join=inputs=2:channel_layout=stereo[out]",
                   "-map", "[out]", "-c:a", "libmp3lame", "-b:a", "192k", str(out / f"{name}_LR_stem-vs-synth.mp3"))
            wav.unlink()
            print(key, name)


if __name__ == "__main__":
    main()
