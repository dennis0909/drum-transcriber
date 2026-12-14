"""Shared utilities for the closed-loop drum benchmark (M1-M2).

Provides manifest management, config loading, ffmpeg/ffprobe helpers,
resolution-invariant staff-band detection, and saturation overlay masking.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.ndimage import binary_dilation, maximum_filter1d

CLOSED_LOOP_DIR = Path(__file__).resolve().parent
REPO_ROOT = CLOSED_LOOP_DIR.parents[1]
WORK_DIR = CLOSED_LOOP_DIR / "work"
REPORTS_DIR = CLOSED_LOOP_DIR / "reports"
CONFIG_PATH = CLOSED_LOOP_DIR / "config.yaml"
YT_DLP_BIN = REPO_ROOT / "backend" / ".venv" / "bin" / "yt-dlp"
THROTTLE_STATE_PATH = WORK_DIR / ".last_download_ts"


def load_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def video_work_dir(video_id: str) -> Path:
    d = WORK_DIR / video_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def manifest_path(video_id: str) -> Path:
    return video_work_dir(video_id) / "manifest.json"


def load_manifest(video_id: str) -> dict[str, Any]:
    p = manifest_path(video_id)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"video_id": video_id, "stages": {}}


def save_manifest(video_id: str, manifest: dict[str, Any]) -> None:
    atomic_write_json(manifest_path(video_id), manifest)


def update_stage(
    video_id: str,
    stage: str,
    status: str,
    outputs: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    error: str | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    assert status in ("done", "failed", "skipped"), f"Invalid stage status: {status}"
    m = load_manifest(video_id)
    if meta:
        m.setdefault("meta", {}).update(meta)
    m.setdefault("stages", {})[stage] = {
        "status": status,
        "updated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "outputs": outputs or {},
        "metrics": metrics or {},
        "error": error,
    }
    save_manifest(video_id, m)
    return m


def stage_is_completed(manifest: dict[str, Any], stage: str, force: bool = False) -> bool:
    if force:
        return False
    st = manifest.get("stages", {}).get(stage, {}).get("status")
    return st in ("done", "skipped")


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def throttle_sleep(min_s: float, max_s: float, state_path: Path = THROTTLE_STATE_PATH) -> float:
    """Sleep enough so consecutive YouTube downloads are separated by random [min_s, max_s]."""
    target = random.uniform(min_s, max_s)
    slept = 0.0
    if state_path.exists():
        try:
            last_ts = float(state_path.read_text(encoding="utf-8").strip())
            elapsed = time.time() - last_ts
            if elapsed < target:
                slept = target - elapsed
                time.sleep(slept)
        except ValueError:
            pass
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(f"{time.time():.3f}\n", encoding="utf-8")
    return slept


def probe_media(path: Path) -> dict[str, Any]:
    """Run ffprobe to obtain stream geometry and duration."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,width,height,r_frame_rate,duration",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)
    fmt_dur = float(info.get("format", {}).get("duration") or 0.0)
    vstream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    astream = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
    out: dict[str, Any] = {"duration_s": fmt_dur}
    if vstream:
        out["width"] = int(vstream["width"])
        out["height"] = int(vstream["height"])
        fps_str = vstream.get("r_frame_rate", "0/1")
        if "/" in fps_str:
            num, den = fps_str.split("/")
            out["fps"] = float(num) / max(float(den), 1.0)
        else:
            out["fps"] = float(fps_str)
        if vstream.get("duration"):
            out["video_duration_s"] = float(vstream["duration"])
    if astream and astream.get("duration"):
        out["audio_duration_s"] = float(astream["duration"])
    return out


def extract_frame_rgb(
    video_path: Path,
    time_s: float,
    target_height: int | None = None,
) -> np.ndarray | None:
    """Extract a single RGB frame at time_s, optionally scaled to target_height (preserving aspect)."""
    vf_parts = []
    if target_height is not None:
        vf_parts.append(f"scale=-2:{target_height}")
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-ss",
        f"{time_s:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
    ]
    if vf_parts:
        cmd += ["-vf", ",".join(vf_parts)]
    cmd += ["-f", "image2pipe", "-vcodec", "png", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        return None
    from io import BytesIO
    from PIL import Image

    im = Image.open(BytesIO(proc.stdout)).convert("RGB")
    return np.asarray(im, dtype=np.uint8)


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB (H, W, 3) to uint8 luminance grayscale (H, W)."""
    return (
        0.299 * rgb[..., 0].astype(np.float32)
        + 0.587 * rgb[..., 1].astype(np.float32)
        + 0.114 * rgb[..., 2].astype(np.float32)
    ).astype(np.uint8)


def mask_colored_overlays(
    rgb: np.ndarray,
    sat_thr: float = 0.35,
    val_thr: float = 0.30,
    dilate_px: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Mask high-saturation moving overlays (cursors, highlights, arrows) to white.

    Returns (masked_gray_u8, dilated_mask_bool).
    """
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    sat = (mx.astype(np.float32) - mn.astype(np.float32)) / np.maximum(mx.astype(np.float32), 1.0)
    val = mx.astype(np.float32) / 255.0
    mask = (sat > sat_thr) & (val > val_thr)
    if dilate_px > 0 and np.any(mask):
        mask = binary_dilation(mask, iterations=dilate_px)
    gray = rgb_to_gray(rgb)
    if np.any(mask):
        gray = gray.copy()
        gray[mask] = 255
    return gray, mask


def _find_1d_peaks_subpixel(
    arr: np.ndarray,
    min_val: float,
    min_dist: int,
    weight_arr: np.ndarray | None = None,
) -> list[tuple[float, float]]:
    """Return list of (subpixel_index, peak_value) for local maxima above min_val.

    When weight_arr (e.g. continuous row contrast) is given, subpixel centroids are
    weighted by weight_arr instead of the binary projection arr so 2-px antialiased
    staff lines do not saturate to flat-top .5 centroids.
    """
    n = len(arr)
    w_src = weight_arr if weight_arr is not None else arr
    # Identify local maxima above min_val (breaking flat-top ties with w_src)
    raw_peaks: list[int] = []
    for y in range(1, n - 1):
        if arr[y] >= min_val and arr[y] >= arr[y - 1] and arr[y] >= arr[y + 1]:
            if arr[y] > arr[y - 1] or arr[y] > arr[y + 1]:
                raw_peaks.append(y)
            elif w_src[y] >= w_src[y - 1] and w_src[y] >= w_src[y + 1]:
                raw_peaks.append(y)

    # Greedy non-maximum suppression within min_dist (prioritize stronger peak & contrast)
    order = sorted(raw_peaks, key=lambda idx: (float(arr[idx]), float(w_src[idx])), reverse=True)
    taken = np.zeros(n, dtype=bool)
    chosen: list[int] = []
    for idx in order:
        lo = max(0, idx - min_dist + 1)
        hi = min(n, idx + min_dist)
        if np.any(taken[lo:hi]):
            continue
        taken[idx] = True
        chosen.append(idx)
    chosen.sort()

    merged: list[tuple[float, float]] = []
    for idx in chosen:
        # Refine center row within ±1 to the local contrast peak, then compute weighted centroid
        lo0 = max(0, idx - 1)
        hi0 = min(n, idx + 2)
        c_idx = lo0 + int(np.argmax(w_src[lo0:hi0]))
        lo = max(0, c_idx - 1)
        hi = min(n, c_idx + 2)
        if weight_arr is not None:
            w = np.maximum(weight_arr[lo:hi], 0.0)
        else:
            w = np.maximum(arr[lo:hi] - min_val * 0.5, 0.0)
        ys = np.arange(lo, hi, dtype=np.float64)
        total = float(w.sum())
        cy = float((ys * w).sum() / total) if total > 0 else float(c_idx)
        merged.append((cy, float(arr[idx])))
    return merged


def _local_above_below_bg(gray: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute vertical rolling max strictly above and strictly below each pixel."""
    H, W = gray.shape
    bg_above = np.zeros_like(gray)
    bg_below = np.zeros_like(gray)
    # Using maximum_filter1d on shifted slices
    if radius <= 1:
        bg_above[1:, :] = gray[:-1, :]
        bg_below[:-1, :] = gray[1:, :]
        return bg_above, bg_below
    # Rolling max over window of length `radius`:
    # For row y, above window is [y-radius .. y-1], below window is [y+1 .. y+radius].
    # maximum_filter1d with origin shifts the window cleanly.
    # For odd/even size, shift directly via loop over small radius (radius is 2..8, super fast in numpy).
    for k in range(1, radius + 1):
        bg_above[k:, :] = np.maximum(bg_above[k:, :], gray[:-k, :])
        bg_below[:-k, :] = np.maximum(bg_below[:-k, :], gray[k:, :])
    return bg_above, bg_below


def detect_staff_in_frame(
    gray: np.ndarray,
    spacing_tol: float = 0.15,
    min_spacing_frac: float = 0.010,
    max_spacing_frac: float = 0.075,
    min_span_frac: float = 0.35,
    expected_spacing_px: float | None = None,
    max_space_line_ratio: float = 0.5,
) -> dict[str, Any] | None:
    """Detect a 5-line musical staff and its enclosing white score band in a grayscale frame.

    Works across resolutions (360p to 1080p+) without hardcoded vertical positions.
    When called on an already-cropped band, pass expected_spacing_px from full-frame detection.
    Returns dict with staff line y-positions, interline spacing, band box, or None if not found.
    """
    H, W = gray.shape
    # Vertical radius to sample bright interline background strictly above and below a staff line.
    # At 360p: radius=2 (<= half of 4px spacing); at 1080p: radius=6 (<= half of 12px spacing).
    if expected_spacing_px is not None:
        radius = max(2, int(round(0.42 * expected_spacing_px)))
        min_dist = max(3, int(round(0.50 * expected_spacing_px)))
        s_min = max(3.5, 0.70 * expected_spacing_px)
        s_max = 1.35 * expected_spacing_px
    else:
        radius = max(2, int(round(H * 0.0055)))
        min_dist = max(3, int(round(H * 0.008)))
        s_min = max(3.5, H * min_spacing_frac)
        s_max = H * max_spacing_frac

    bg_above, bg_below = _local_above_below_bg(gray, radius)
    bg = np.minimum(bg_above, bg_below)

    # Dark pixel relative to bright paper on BOTH sides (rejects dark video and top/bottom strip borders).
    # At 360p, 1px staff lines antialias to light gray (delta ~12-25 on white paper), so use ~4.5% of bg.
    delta = bg.astype(np.int16) - gray.astype(np.int16)
    min_delta = np.maximum(10.0, 0.045 * bg.astype(np.float32))
    is_dark = (bg >= 170) & (delta >= min_delta)

    # Row-wise dark pixel projection and continuous contrast profile for subpixel centroids
    proj = np.mean(is_dark, axis=1)
    row_contrast = np.mean(np.maximum(delta, 0).astype(np.float32) * is_dark, axis=1)

    peaks = _find_1d_peaks_subpixel(proj, min_val=0.25, min_dist=min_dist, weight_arr=row_contrast)
    if len(peaks) < 5:
        return None

    best: dict[str, Any] | None = None
    best_score = -1.0

    # Search candidate 5-line arithmetic progressions among detected peaks.
    # Anchor on first-and-last pair (y0, y4) so s_est = (y4 - y0) / 4 averages out
    # per-line rounding jitter instead of amplifying first-gap quantization error 4x.
    # Any 5-line group with max_spacing_rel_err <= 0.15 has intermediate peaks within
    # <= 0.30 * s_est of y0 + k * s_est, so 0.35 * s_est is both complete and relative.
    n_peaks = len(peaks)
    for i in range(n_peaks - 4):
        y0, p0 = peaks[i]
        for e in range(i + 4, n_peaks):
            y4, p4 = peaks[e]
            s_est = (y4 - y0) / 4.0
            if s_est < s_min * 0.90:
                continue
            if s_est > s_max * 1.10:
                break

            chosen_ys = [y0]
            chosen_ps = [p0]
            prev_idx = i
            ok = True
            for k in (1, 2, 3):
                target = y0 + k * s_est
                best_idx = -1
                best_err = s_est * 0.35
                # Reserve enough peaks after m for the remaining intermediate lines before e
                max_m = e - (3 - k)
                for m in range(prev_idx + 1, max_m):
                    err = abs(peaks[m][0] - target)
                    if err < best_err:
                        best_err = err
                        best_idx = m
                    elif peaks[m][0] > target + best_err:
                        break
                if best_idx < 0:
                    ok = False
                    break
                chosen_ys.append(peaks[best_idx][0])
                chosen_ps.append(peaks[best_idx][1])
                prev_idx = best_idx

            if not ok:
                continue
            chosen_ys.append(y4)
            chosen_ps.append(p4)

            diffs = [chosen_ys[k + 1] - chosen_ys[k] for k in range(4)]
            s_mean = float(np.mean(diffs))
            if s_mean < s_min or s_mean > s_max:
                continue
            max_rel_err = max(abs(d - s_mean) / s_mean for d in diffs)
            if max_rel_err > spacing_tol:
                continue

            # Determine horizontal span across the 5 staff lines.
            # Inside a notehead/rest sitting on a staff line, local vertical bg is dark too,
            # so a staff line continues across a column if it is either a thin ridge (is_dark)
            # or solid ink (gray < 185).
            line_ink = is_dark | (gray < 210)
            line_band_mask = np.zeros(W, dtype=np.float32)
            for y_c in chosen_ys:
                yi = int(round(y_c))
                r0, r1 = max(0, yi - 1), min(H, yi + 2)
                line_band_mask += np.any(line_ink[r0:r1, :], axis=0).astype(np.float32)
            col_hits = line_band_mask >= 4.0  # present on at least 4 of 5 lines
            hit_xs = np.where(col_hits)[0]
            if len(hit_xs) < int(W * min_span_frac):
                continue

            # Find longest nearly-contiguous horizontal run (bridge gaps up to 4% of W for clefs/rests/cursor)
            max_gap = max(8, int(W * 0.04))
            runs: list[tuple[int, int]] = []
            run_s = int(hit_xs[0])
            prev_x = run_s
            for x in hit_xs[1:]:
                xi = int(x)
                if xi - prev_x > max_gap:
                    runs.append((run_s, prev_x))
                    run_s = xi
                prev_x = xi
            runs.append((run_s, prev_x))
            x_left, x_right = max(runs, key=lambda r: r[1] - r[0])
            span_w = x_right - x_left + 1
            if span_w < W * min_span_frac:
                continue

            span_fill = float(np.mean(col_hits[x_left : x_right + 1]))
            if span_fill < 0.72:
                continue

            # Verify interline spaces are predominantly bright paper (not solid dark stripes)
            space_bright_ok = True
            for k in range(4):
                ym = int(round(0.5 * (chosen_ys[k] + chosen_ys[k + 1])))
                med_val = float(np.median(gray[ym, x_left : x_right + 1]))
                if med_val < 185.0:
                    space_bright_ok = False
                    break
            if not space_bright_ok:
                continue

            # Compare interline vs line by continuous row contrast, not binary projection:
            # video-codec ringing puts weak dark pixels in the spaces and would flip a binary count.
            line_c = [float(np.max(row_contrast[max(0, int(round(y)) - 1) : int(round(y)) + 2])) for y in chosen_ys]
            space_c = [float(row_contrast[int(round(0.5 * (chosen_ys[k] + chosen_ys[k + 1])))]) for k in range(4)]
            space_line_ratio = max(space_c) / max(min(line_c), 1e-6)
            if space_line_ratio > max_space_line_ratio:
                continue
            mean_line_p = float(np.mean(chosen_ps))

            score = mean_line_p * span_fill * (span_w / W) * (1.0 - max_rel_err)
            if score > best_score:
                best_score = score
                best = {
                    "staff_ys": [round(y, 2) for y in chosen_ys],
                    "spacing_px": round(s_mean, 3),
                    "max_spacing_rel_err": round(max_rel_err, 4),
                    "x_left_px": int(x_left),
                    "x_right_px": int(x_right),
                    "x_left_frac": round(x_left / W, 4),
                    "x_right_frac": round(x_right / W, 4),
                    "span_fill": round(span_fill, 4),
                    "line_proj_mean": round(mean_line_p, 4),
                    "space_line_ratio": round(space_line_ratio, 4),
                    "score": round(score, 4),
                }

    if best is None:
        return None

    # Expand vertically to find the enclosing white score strip around the staff lines
    y_top_staff = best["staff_ys"][0]
    y_bot_staff = best["staff_ys"][-1]
    s = best["spacing_px"]
    xl, xr = best["x_left_px"], best["x_right_px"]

    # Row is part of white score box if a solid fraction of columns in [xl, xr] is bright paper (>= 195)
    # and the row's 85th percentile is bright (>= 210).
    sub = gray[:, xl : xr + 1]
    row_bright_frac = np.mean(sub >= 190, axis=1)
    row_p85 = np.percentile(sub, 85, axis=1)
    is_paper = (row_bright_frac >= 0.50) & (row_p85 >= 210)

    max_up = max(0, int(round(y_top_staff - 7.0 * s)))
    max_dn = min(H - 1, int(round(y_bot_staff + 5.0 * s)))

    # Walk upward from y_top_staff
    band_top = int(round(y_top_staff))
    hit_border_top = False
    for y in range(int(round(y_top_staff)) - 1, max_up - 1, -1):
        if is_paper[y]:
            band_top = y
        else:
            # Allow 1-2px tolerance for a horizontal box border/beam if paper resumes immediately above
            if y - 2 >= max_up and is_paper[y - 1] and is_paper[y - 2]:
                continue
            hit_border_top = True
            break

    # Walk downward from y_bot_staff
    band_bot = int(round(y_bot_staff))
    hit_border_bot = False
    for y in range(int(round(y_bot_staff)) + 1, max_dn + 1):
        if is_paper[y]:
            band_bot = y
        else:
            if y + 2 <= max_dn and is_paper[y + 1] and is_paper[y + 2]:
                continue
            hit_border_bot = True
            break

    # Inset slightly from dark video borders so moving video pixels never leak into the crop
    inset = max(1, int(round(0.15 * s)))
    if hit_border_top:
        band_top = min(int(round(y_top_staff)) - 1, band_top + inset)
    if hit_border_bot:
        band_bot = max(int(round(y_bot_staff)) + 1, band_bot - inset)

    # Ensure sensible minimum padding if paper existed
    band_top = max(0, band_top)
    band_bot = min(H - 1, band_bot)

    best["band_top_px"] = int(band_top)
    best["band_bot_px"] = int(band_bot)
    best["band_top_frac"] = round(band_top / H, 4)
    best["band_bot_frac"] = round(band_bot / H, 4)
    best["staff_center_frac"] = round((0.5 * (y_top_staff + y_bot_staff)) / H, 4)
    best["frame_width"] = int(W)
    best["frame_height"] = int(H)
    return best
