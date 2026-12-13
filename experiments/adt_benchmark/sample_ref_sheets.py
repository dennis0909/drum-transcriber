"""Spectrogram sheets for fusion-exclusive hits the reference does not have (A not in B, not in REF)."""

from __future__ import annotations

import json

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw

from bench_common import OUT, SONGS, read_hits
from app.pipeline.adtof_adapter import ADTOF_FPS

COL = {"kick": 0, "snare": 1, "tom": 2, "hat": 3, "cymbal": 4}
STEM = {"kick": "kick", "snare": "snare", "tom": "toms", "hat": "hh", "cymbal": "crash"}

for key in ("link-song-b6bbf3", "link-song"):
    song = SONGS[key]
    pick = json.loads((OUT / key / "fusion_only_false_sample.json").read_text())
    a = read_hits(OUT / key / "hits_A_fusion.csv"); ref = read_hits(OUT / key / "hits_REF.csv")
    act_b = np.load(OUT / key / "act_B_mix.npy"); act_c = np.load(OUT / key / "act_C_stem.npy")
    y, sr = sf.read(str(song.drum_stem), always_2d=True); y = y.mean(1)
    stems = {c: sf.read(str(song.bench_dir / "stems" / f"{STEM[c]}.wav"), always_2d=True)[0].mean(1) for c in STEM}
    W, H, cols = 340, 236, 4
    sheet = Image.new("RGB", (cols * W, ((len(pick) + cols - 1) // cols) * H), "white")
    for n, (t, c) in enumerate(pick):
        x0, y0 = (n % cols) * W, (n // cols) * H
        seg = y[max(0, int((t - 0.25) * sr)): int((t + 0.25) * sr)]
        nfft, hop = 1024, 96
        fr = 1 + max(0, (len(seg) - nfft) // hop)
        S = np.abs(np.fft.rfft(np.stack([seg[k * hop: k * hop + nfft] * np.hanning(nfft) for k in range(fr)]), axis=1)).T
        f = np.fft.rfftfreq(nfft, 1 / sr); lf = np.geomspace(40, 16000, 96)
        D = 20 * np.log10(np.stack([S[np.argmin(np.abs(f - q))] for q in lf])[::-1] + 1e-7); D = np.clip((D - (D.max() - 65)) / 65, 0, 1)
        sheet.paste(Image.fromarray((255 * (1 - D)).astype(np.uint8)).resize((W, 170)).convert("RGB"), (x0, y0 + 30))
        d = ImageDraw.Draw(sheet)
        X = lambda tt: x0 + (tt - t + 0.25) / 0.5 * (W - 1)
        d.line([(X(t), y0 + 30), (X(t), y0 + 200)], fill=(230, 0, 0), width=1)
        for rt, rc, ra, *_ in ref:
            if abs(rt - t) < 0.25:
                d.line([(X(rt), y0 + 18), (X(rt), y0 + 29)], fill=(0, 160, 0) if rc == c else (150, 150, 150), width=3)
        voice = next(v for tt, cc, v, *_ in a if cc == c and abs(tt - t) < 1e-4)
        i = int(round(t * ADTOF_FPS)); ab = float(act_b[max(0, i - 3): i + 4, COL[c]].max()); ac = float(act_c[max(0, i - 3): i + 4, COL[c]].max())
        st = stems[c][max(0, int((t - 0.25) * sr)): int((t + 0.25) * sr)]; ref_amp = np.abs(seg).max() + 1e-9
        xs = np.linspace(x0, x0 + W - 1, len(st)); ys = y0 + 218 - np.clip(st / ref_amp, -1, 1) * 16
        d.line(list(zip(xs.tolist(), ys.tolist())), fill=(30, 90, 200))
        d.text((x0 + 3, y0 + 2), f"#{n+1} {t:.2f}s {c}/{voice} ADTOFmix {ab:.2f} stem {ac:.2f}", fill=(0, 0, 0))
        nearby = sorted({rc for rt, rc, *_ in ref if abs(rt - t) < 0.05})
        d.text((x0 + 3, y0 + 202), f"{STEM[c]} stem | ref within 50ms: {','.join(nearby) or '-'}", fill=(30, 90, 200))
    sheet.save(OUT / key / "fusion_only_false_sheet.png")
    print(OUT / key / "fusion_only_false_sheet.png")
