"""Find score-strip page changes in a drum-cover video and save one full-resolution crop per page.

Usage: strips.py <video.mp4> <out_dir> [strip_top_fraction]
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image

video, out = Path(sys.argv[1]), Path(sys.argv[2])
top_frac = float(sys.argv[3]) if len(sys.argv) > 3 else 0.735
out.mkdir(parents=True, exist_ok=True)
W, H = 1920, 1080
y0 = int(H * top_frac) // 2 * 2  # even, so the crop height is not rounded by ffmpeg
fps = 4
raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(video), "-vf", f"fps={fps},crop={W}:{H - y0}:0:{y0},format=gray",
                      "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
fr = np.frombuffer(raw, np.uint8).reshape(-1, H - y0, W).astype(np.float32)
# page changes: many pixels change between consecutive frames (cursor/highlight moves touch a few hundred);
# a pixel count rather than a mean catches pages that differ in only one bar
diff = np.array([0] + [int(np.sum(np.abs(fr[i] - fr[i - 1]) > 80)) for i in range(1, len(fr))])
thr = 3000
cuts = [0] + [i for i in range(1, len(fr)) if diff[i] > thr and diff[i] >= diff[max(0, i - 1)] and diff[i] >= diff[min(len(fr) - 1, i + 1)]]
pages = []
for k, i in enumerate(cuts):
    j = cuts[k + 1] if k + 1 < len(cuts) else len(fr)
    mid = (i + j) // 2  # a frame well inside the page, after any fade
    t_mid = mid / fps
    png = out / f"page_{k:03d}.png"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t_mid:.3f}", "-i", str(video), "-frames:v", "1",
                    "-vf", f"crop={W}:{H - y0}:0:{y0}", str(png)], check=True)
    ink = float(np.mean(fr[mid] < 128))
    pages.append({"page": k, "start_s": round(i / fps, 2), "end_s": round(j / fps, 2), "png": png.name, "ink": round(ink, 4)})
(out / "pages.json").write_text(json.dumps(pages, indent=1))
print(len(pages), "pages; threshold", round(thr, 1))
for p in pages:
    print(p)
