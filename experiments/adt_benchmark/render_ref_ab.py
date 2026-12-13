"""A/B files against the human reference: reference/variants rendered with the app kit, over the mix and L/R."""

from __future__ import annotations

import subprocess

from bench_common import EXPORTS, OUT, SONGS, read_hits
from app.models.score import ScoreDocument
from render_ab import render

VARIANTS = {"REF_songsterr": "hits_REF.csv", "A_fusion_grid": "hits_A_fusion_grid.csv", "B_adtof_mix": "hits_B_adtof_mix.csv",
            "C_adtof_stem": "hits_C_adtof_stem.csv", "D_adtstr_stem": "hits_D_adtstr_stem.csv"}


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


for key in ("link-song-b6bbf3", "link-song"):
    song = SONGS[key]
    score = ScoreDocument.model_validate_json((song.bench_dir / "score.json").read_text(encoding="utf-8"))
    out = EXPORTS / key / "vs_reference"
    out.mkdir(parents=True, exist_ok=True)
    rows = {k: read_hits(OUT / key / f) for k, f in VARIANTS.items()}
    a, b = rows["A_fusion_grid"], rows["B_adtof_mix"]
    rows["H_hybrid_fusionKick_adtofMixRest"] = [r for r in read_hits(OUT / key / "hits_A_fusion.csv") if r[1] == "kick"] + [r for r in b if r[1] != "kick"]
    wavs = {}
    for name, rr in rows.items():
        wavs[name] = out / f"{name}_synth.wav"
        render(score, rr, wavs[name])
        ffmpeg("-i", str(song.mix), "-i", str(wavs[name]), "-filter_complex",
               "[0:a]volume=0.5[m];[1:a]volume=0.9[s];[m][s]amix=inputs=2:normalize=0[out]",
               "-map", "[out]", "-c:a", "libmp3lame", "-b:a", "192k", str(out / f"{name}_over_mix.mp3"))
    for name in rows:
        if name == "REF_songsterr":
            continue
        ffmpeg("-i", str(wavs["REF_songsterr"]), "-i", str(wavs[name]), "-filter_complex",
               "[0:a]aformat=channel_layouts=stereo,pan=mono|c0=0.5*c0+0.5*c1[l];"
               "[1:a]aformat=channel_layouts=stereo,pan=mono|c0=0.5*c0+0.5*c1[r];[l][r]join=inputs=2:channel_layout=stereo[out]",
               "-map", "[out]", "-c:a", "libmp3lame", "-b:a", "192k", str(out / f"LR_REF-left_vs_{name}-right.mp3"))
    for w in wavs.values():
        w.unlink()
    print(key, sorted(p.name for p in out.iterdir()))
