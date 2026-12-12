"""Contact sheet per song: drum-audio spectrogram +-250 ms around each sampled A-only hit, with stem waveforms."""

from __future__ import annotations

import csv
import sys

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw

from bench_common import OUT, SONGS

STEM_FOR = {"kick": "kick", "snare": "snare", "tom": "toms", "hat": "hh", "cymbal": "crash"}


def spec_tile(y, sr, t, W=340, H=170):
    i0, i1 = int((t - 0.25) * sr), int((t + 0.25) * sr)
    seg = y[max(0, i0): i1]
    nfft, hop = 1024, 96
    frames = 1 + max(0, (len(seg) - nfft) // hop)
    S = np.abs(np.fft.rfft(np.stack([seg[k * hop: k * hop + nfft] * np.hanning(nfft) for k in range(frames)]), axis=1)).T
    f = np.fft.rfftfreq(nfft, 1 / sr)
    logf = np.geomspace(40, 16000, 96)
    rows = np.stack([S[np.argmin(np.abs(f - lf))] for lf in logf])[::-1]
    D = 20 * np.log10(rows + 1e-7); D = np.clip((D - (D.max() - 65)) / 65, 0, 1)
    return Image.fromarray((255 * (1 - D)).astype(np.uint8)).resize((W, H)).convert("RGB")


for key, song in SONGS.items():
    rows = list(csv.DictReader((OUT / key / "sample_A_only_vs_B.csv").open(encoding="utf-8")))
    stems_dir = (song.clean_dir or song.bench_dir) / "stems"
    full, sr = sf.read(str(stems_dir / "drums.wav"), always_2d=True); full = full.mean(1)
    sub = {}
    for name in set(STEM_FOR.values()):
        d, _ = sf.read(str(stems_dir / f"{name}.wav"), always_2d=True); sub[name] = d.mean(1)
    W, H, cols = 340, 230, 4
    sheet = Image.new("RGB", (cols * W, ((len(rows) + cols - 1) // cols) * H), "white")
    for n, r in enumerate(rows):
        t = float(r["time_sec"]); x0, y0 = (n % cols) * W, (n // cols) * H
        tile = spec_tile(full, sr, t)
        sheet.paste(tile, (x0, y0 + 18))
        d = ImageDraw.Draw(sheet)
        d.line([(x0 + W // 2, y0 + 18), (x0 + W // 2, y0 + 188)], fill=(230, 0, 0))
        stem = sub[STEM_FOR[r["class5"]]]
        i0, i1 = int((t - 0.25) * sr), int((t + 0.25) * sr)
        w = stem[max(0, i0): i1]; ref = np.abs(full[max(0, i0): i1]).max() + 1e-9
        xs = np.linspace(x0, x0 + W - 1, len(w)); ys = y0 + 209 - np.clip(w / ref, -1, 1) * 18
        d.line(list(zip(xs.tolist(), ys.tolist())), fill=(30, 90, 200))
        d.text((x0 + 3, y0 + 2), f"#{n+1} B{r['bar']} {r['voice']} {t:.2f}s mix{r['adtof_mix']} stem{r['adtof_stem']}"
               + (f" dt{r['adtof_drumtrack']}" if 'adtof_drumtrack' in r else "") + f" [{r['auto_verdict']}]", fill=(0, 0, 0))
        d.text((x0 + 3, y0 + 192), f"{STEM_FOR[r['class5']]} stem (same scale as drums)", fill=(30, 90, 200))
    sheet.save(OUT / key / "sample_sheet.png")
    print(OUT / key / "sample_sheet.png", sheet.size)
