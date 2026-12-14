"""Stage 5: Track playback cursor and map barlines to bar start times.

Finds a thin, high-saturation vertical line spanning the staff height inside the band,
tracks its x position at 8 fps, detects barlines on each page's masked image, maps
cursor crossings to bar start times, and flags cursor leftward wrap-arounds as page
turns to cross-check pages.py. If no cursor is found, writes {"cursor": false}.

Usage:
    python cursor.py <video_id> [<video_id> ...] [--force]
    python cursor.py <video_id> --video /path/to/local.mp4 [--force]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from common import (
    atomic_write_json,
    detect_staff_in_frame,
    load_config,
    load_manifest,
    stage_is_completed,
    update_stage,
    video_work_dir,
)


def _detect_page_staff_y(masked_gray: np.ndarray, expected_spacing_px: float) -> tuple[int, int, float, int, int]:
    """Detect exact staff top/bottom y, spacing, and x_left/x_right on a single cropped page."""
    H, W = masked_gray.shape
    det = detect_staff_in_frame(masked_gray, expected_spacing_px=expected_spacing_px)
    if det is not None:
        return (
            int(round(det["staff_ys"][0])),
            int(round(det["staff_ys"][4])),
            float(det["spacing_px"]),
            int(det["x_left_px"]),
            int(det["x_right_px"]),
        )
    # Fallback (e.g., dense multi-rest covering middle line): find darkest rows spanning >40% width
    row_dark = np.mean(masked_gray < 180, axis=1)
    rows = np.where(row_dark > 0.45)[0]
    if len(rows) >= 2:
        sy0, sy1 = int(rows[0]), int(rows[-1])
        # Clamp to ~4*s if outlier
        if sy1 - sy0 > 5.5 * expected_spacing_px:
            sy1 = min(H - 1, int(round(sy0 + 4.0 * expected_spacing_px)))
        col_dark = np.mean(masked_gray[sy0 : sy1 + 1, :] < 180, axis=0)
        xs = np.where(col_dark > 0.25)[0]
        xl = int(xs[0]) if len(xs) else 0
        xr = int(xs[-1]) if len(xs) else W - 1
        return sy0, sy1, expected_spacing_px, xl, xr
    # Last resort: centered estimate
    cy = H // 2
    half = int(round(2.0 * expected_spacing_px))
    return max(0, cy - half), min(H - 1, cy + half), expected_spacing_px, 0, W - 1


def detect_barlines_on_page(
    masked_gray: np.ndarray,
    expected_spacing_px: float,
) -> dict[str, Any]:
    """Detect vertical barlines spanning all 5 staff lines and build bar boxes [x0, x1]."""
    H, W = masked_gray.shape
    sy0, sy1, s, x_left, x_right = _detect_page_staff_y(masked_gray, expected_spacing_px)
    staff_h = max(1, sy1 - sy0 + 1)

    # Vertical dark coverage spanning [sy0..sy1]
    band = masked_gray[sy0 : sy1 + 1, :]
    col_dark = np.mean(band < 165, axis=0)

    # Candidate vertical columns with >= 85% dark pixels across full staff height
    cand_cols = np.where(col_dark >= 0.85)[0]
    # Group contiguous columns into thin vertical strokes
    runs: list[tuple[int, int]] = []
    for x in cand_cols:
        xi = int(x)
        if not runs or xi > runs[-1][1] + 2:
            runs.append((xi, xi))
        else:
            runs[-1] = (runs[-1][0], xi)

    # Filter strokes:
    # 1) Thin width (<= 0.60 * s): rejects thick blocks/boxes
    # 2) Terminates at sy0 and sy1 (does NOT continue strongly above sy0 or below sy1 like a note stem)
    max_stroke_w = max(4, int(round(0.60 * s)))
    ext_len = max(4, int(round(0.55 * s)))
    a0, a1 = max(0, sy0 - ext_len - 2), max(0, sy0 - 2)
    b0, b1 = min(H, sy1 + 3), min(H, sy1 + ext_len + 3)

    valid_lines: list[float] = []
    for rx0, rx1 in runs:
        if rx1 < x_left - 4 or rx0 > x_right + 4:
            continue
        rw = rx1 - rx0 + 1
        if rw > max_stroke_w:
            continue
        above_cov = float(np.mean(masked_gray[a0:a1, rx0 : rx1 + 1] < 165)) if a1 > a0 else 0.0
        below_cov = float(np.mean(masked_gray[b0:b1, rx0 : rx1 + 1] < 165)) if b1 > b0 else 0.0
        # A note stem spanning the staff continues above sy0 to a beam or below sy1 to a bass beam.
        if above_cov >= 0.55 or below_cov >= 0.55:
            continue
        # Sub-pixel x-center
        sub = col_dark[rx0 : rx1 + 1]
        xs = np.arange(rx0, rx1 + 1, dtype=np.float64)
        cx = float((xs * sub).sum() / max(float(sub.sum()), 1e-6))
        valid_lines.append(cx)

    # Merge adjacent double/repeat barlines closer than 1.5 * s
    merge_dist = max(8.0, 1.5 * s)
    merged_lines: list[float] = []
    for cx in sorted(valid_lines):
        if not merged_lines or cx - merged_lines[-1] > merge_dist:
            merged_lines.append(cx)
        else:
            # Keep average of double barline pair
            merged_lines[-1] = 0.5 * (merged_lines[-1] + cx)

    # Build bar boxes [x0, x1] across [x_left, x_right]
    staff_w = max(1.0, float(x_right - x_left))
    min_bar_w = max(4.5 * s, 0.08 * staff_w)

    # Determine outer boundaries:
    # Any barline within 10% of x_left acts as the left boundary of bar 1 (e.g., system left barline
    # or post-clef/time-sig divider); otherwise x_left is the left boundary.
    left_edge = float(x_left)
    right_edge = float(x_right)
    internal: list[float] = []
    for lx in merged_lines:
        if lx - x_left < 0.10 * staff_w:
            left_edge = max(left_edge, lx)
        elif x_right - lx < 0.05 * staff_w:
            right_edge = min(right_edge, lx)
        else:
            internal.append(lx)

    # Filter out any internal line that creates an impossibly narrow bar
    boundaries = [left_edge]
    for lx in internal:
        if lx - boundaries[-1] >= min_bar_w and right_edge - lx >= min_bar_w:
            boundaries.append(lx)
    boundaries.append(right_edge)

    # Locate the first notation symbol (Beat 1 ink left edge) inside each bar after removing staff lines.
    # In standard music engraving, Beat 1 sits after a left barline padding; cursor reaches Beat 1 at bar start.
    ink = (255.0 - masked_gray.astype(np.float32)) / 255.0
    row_med = np.median(ink[:, x_left : x_right + 1], axis=1, keepdims=True)
    ink_nostaff = np.clip(ink - row_med, 0.0, 1.0)
    # Restrict vertical search to [sy0 - 2.5*s .. sy1 + 2.5*s] (noteheads, stems, rests, cymbals)
    ny0 = max(0, int(round(sy0 - 2.5 * s)))
    ny1 = min(H, int(round(sy1 + 2.5 * s)))

    bars = []
    for i in range(len(boundaries) - 1):
        bx0 = boundaries[i]
        bx1 = boundaries[i + 1]
        a = min(W - 1, int(round(bx0 + max(3.0, 0.35 * s))))
        c = min(W, int(round(min(bx1 - 2.0, bx0 + 4.0 * s))))
        x_beat1 = bx0
        if i > 0 and c > a:
            col_ink = ink_nostaff[ny0:ny1, a:c].sum(axis=0)
            hits = np.where(col_ink > 0.35 * s)[0]
            if len(hits) > 0:
                x_beat1 = float(a + int(hits[0]))
        bars.append({
            "bar_on_page": i,
            "x0": round(bx0, 1),
            "x1": round(bx1, 1),
            "x_beat1": round(x_beat1, 1),
        })
    return {
        "staff_y0": sy0,
        "staff_y1": sy1,
        "spacing_px": round(s, 2),
        "x_left": x_left,
        "x_right": x_right,
        "barlines_x": [round(x, 1) for x in boundaries],
        "bars": bars,
    }


def _track_cursor_8fps(
    video_path: Path,
    fps: int,
    width: int,
    crop_y0: int,
    crop_h: int,
    staff_sy0: int,
    staff_sy1: int,
    spacing_px: float,
    sat_thr: float,
    val_thr: float,
) -> list[dict[str, Any]]:
    """Stream band frames at `fps` and find thin high-saturation vertical cursor lines."""
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps}:round=up,crop={width}:{crop_h}:0:{crop_y0}",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    frame_bytes = width * crop_h * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None

    # Check vertical slice spanning staff height (slightly inset to tolerate ±5px page jitter)
    pad = max(2, int(round(0.3 * spacing_px)))
    y_lo = max(0, staff_sy0 - pad)
    y_hi = min(crop_h, staff_sy1 + pad + 1)
    max_cursor_w = max(14, int(round(1.4 * spacing_px)))

    track: list[dict[str, Any]] = []
    idx = 0
    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        rgb = np.frombuffer(buf, dtype=np.uint8).reshape(crop_h, width, 3)
        sub = rgb[y_lo:y_hi, :, :]
        mx = sub.max(axis=2)
        mn = sub.min(axis=2)
        sat = (mx.astype(np.float32) - mn.astype(np.float32)) / np.maximum(mx.astype(np.float32), 1.0)
        val = mx.astype(np.float32) / 255.0
        m = (sat > sat_thr) & (val > val_thr)

        col_cov = np.mean(m, axis=0)
        cx: float | None = None
        w_px = 0
        peak_cov = float(col_cov.max()) if col_cov.size else 0.0
        if peak_cov >= 0.50:
            xs = np.where(col_cov >= 0.45)[0]
            # Group contiguous columns into thin vertical line candidates
            runs: list[tuple[int, int]] = []
            for x in xs:
                xi = int(x)
                if not runs or xi > runs[-1][1] + 2:
                    runs.append((xi, xi))
                else:
                    runs[-1] = (runs[-1][0], xi)
            thin_runs = [(a, b) for a, b in runs if 1 <= (b - a + 1) <= max_cursor_w]
            if thin_runs:
                # Choose thin run with highest peak vertical coverage
                best_a, best_b = max(thin_runs, key=lambda r: float(col_cov[r[0] : r[1] + 1].max()))
                w_px = best_b - best_a + 1
                wts = col_cov[best_a : best_b + 1]
                cx = float((np.arange(best_a, best_b + 1, dtype=np.float64) * wts).sum() / max(float(wts.sum()), 1e-6))

        track.append({
            "frame": idx,
            "t_s": round(idx / fps, 4),
            "x": round(cx, 2) if cx is not None else None,
            "width_px": w_px,
        })
        idx += 1

    proc.wait()
    return track


def _segment_sweeps(
    track: list[dict[str, Any]],
    staff_width: float,
    max_gap_s: float = 1.5,
) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    """Segment detected cursor samples into left-to-right sweeps and wrap-around turn events."""
    jump_thr = 0.30 * staff_width
    sweeps: list[list[dict[str, Any]]] = []
    wrap_events: list[dict[str, Any]] = []

    curr: list[dict[str, Any]] = []
    prev: dict[str, Any] | None = None

    for pt in track:
        if pt["x"] is None:
            continue
        if prev is None:
            curr = [pt]
            prev = pt
            continue

        dt = pt["t_s"] - prev["t_s"]
        dx = pt["x"] - prev["x"]

        if dx < -jump_thr:
            # Cursor jumped back to the left -> page turn!
            if curr:
                sweeps.append(curr)
            wrap_events.append({
                "t_prev_s": prev["t_s"],
                "x_prev": prev["x"],
                "t_curr_s": pt["t_s"],
                "x_curr": pt["x"],
                "t_mid_s": round(0.5 * (prev["t_s"] + pt["t_s"]), 3),
                "jump_dx": round(dx, 1),
            })
            curr = [pt]
        elif dt > max_gap_s:
            if curr:
                sweeps.append(curr)
            curr = [pt]
        else:
            curr.append(pt)
        prev = pt

    if curr:
        sweeps.append(curr)
    return sweeps, wrap_events


def _extrapolate_sweep_end(sweep: list[dict[str, Any]], target_x: float, t_clamp_hi: float) -> float:
    """Extrapolate when a sweep reaches `target_x` (right barline) using its trailing velocity."""
    if not sweep:
        return t_clamp_hi
    last = sweep[-1]
    t_last, x_last = float(last["t_s"]), float(last["x"])
    if x_last >= target_x:
        # Interpolate backward across the last crossing of target_x if cursor already passed it
        for i in range(len(sweep) - 1, 0, -1):
            xa, xb = float(sweep[i - 1]["x"]), float(sweep[i]["x"])
            ta, tb = float(sweep[i - 1]["t_s"]), float(sweep[i]["t_s"])
            if xa <= target_x <= xb and xb > xa:
                return ta + (tb - ta) * (target_x - xa) / (xb - xa)
        return min(t_last, t_clamp_hi)

    # Fit velocity (px/s) on trailing monotonic points (last 3..6 samples within 0.75s)
    tail = [p for p in sweep[-6:] if t_last - float(p["t_s"]) <= 0.75]
    if len(tail) >= 2:
        ts = np.array([float(p["t_s"]) for p in tail], dtype=np.float64)
        xs = np.array([float(p["x"]) for p in tail], dtype=np.float64)
        dt_span = ts[-1] - ts[0]
        dx_span = xs[-1] - xs[0]
        if dt_span > 0.05 and dx_span > 10.0:
            # Linear least squares slope
            t_c = ts - ts.mean()
            denom = float(np.dot(t_c, t_c))
            vel = float(np.dot(t_c, xs - xs.mean()) / denom) if denom > 1e-9 else (dx_span / dt_span)
            if vel > 20.0:
                t_ext = t_last + (target_x - x_last) / vel
                return float(max(t_last, min(t_clamp_hi, t_ext)))

    return 0.5 * (t_last + t_clamp_hi)


def _interpolate_crossing(sweep: list[dict[str, Any]], x_bar: float) -> float | None:
    """Linearly interpolate the time when a monotonic sweep crosses x_bar."""
    if not sweep:
        return None
    # Find last point <= x_bar and first point >= x_bar around the transition
    for i in range(len(sweep) - 1):
        xa, xb = float(sweep[i]["x"]), float(sweep[i + 1]["x"])
        ta, tb = float(sweep[i]["t_s"]), float(sweep[i + 1]["t_s"])
        if xa <= x_bar <= xb:
            if xb > xa:
                return ta + (tb - ta) * (x_bar - xa) / (xb - xa)
            return 0.5 * (ta + tb)
    return None


def _estimate_first_bar_start(
    sweep: list[dict[str, Any]],
    prev_sweep: list[dict[str, Any]] | None,
    prev_right_x: float | None,
    page_bars: list[dict[str, Any]],
) -> float | None:
    """Estimate start time of bar 0 on a page."""
    if not sweep:
        return None
    t_first = float(sweep[0]["t_s"])
    if prev_sweep and prev_right_x is not None:
        t_prev_last = float(prev_sweep[-1]["t_s"])
        if 0.0 <= t_first - t_prev_last <= 0.6:
            return _extrapolate_sweep_end(prev_sweep, prev_right_x, t_clamp_hi=t_first)

    # First page (or after a long gap with no cursor): cursor appears at/just after beat 1 start.
    # If there is a second bar on this page with clean crossing, check whether first appearance is close.
    return t_first


def track_cursor(
    video_id: str,
    cfg: dict[str, Any],
    video_path: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run Stage 5 cursor tracking & barline timing on one video_id."""
    m = load_manifest(video_id)
    if stage_is_completed(m, "cursor", force=force):
        return m["stages"]["cursor"]

    ccfg = cfg["cursor"]
    fps = int(ccfg.get("fps", 8))
    sat_thr = float(ccfg.get("sat_threshold", 0.35))
    val_thr = float(ccfg.get("val_threshold", 0.30))

    wdir = video_work_dir(video_id)
    pages_json_path = wdir / "pages" / "pages.json"
    if not pages_json_path.exists():
        update_stage(video_id, "cursor", "failed", error="pages.json not found; run pages.py first")
        return load_manifest(video_id)["stages"]["cursor"]

    if video_path is None:
        vp = m.get("stages", {}).get("fetch", {}).get("outputs", {}).get("video_path")
        video_path = Path(vp) if vp else (wdir / "video.mp4")
    if not video_path.exists():
        update_stage(video_id, "cursor", "failed", error=f"Video not found: {video_path}")
        return load_manifest(video_id)["stages"]["cursor"]

    try:
        pages_data = json.loads(pages_json_path.read_text(encoding="utf-8"))
        band = pages_data["band"]
        crop_y0 = int(band["crop_y0"])
        crop_h = int(band["crop_h"])
        width = int(band["width"])
        spacing_px = float(band["spacing_px"])
        x_left = int(band.get("x_left_px", 0))
        x_right = int(band.get("x_right_px", width - 1))
        staff_width = max(100.0, float(x_right - x_left))
        pages = pages_data.get("pages", [])
        pages_dir = pages_json_path.parent

        # Detect barlines and staff vertical bounds on every page's masked image
        page_bar_info: list[dict[str, Any]] = []
        sy0s: list[int] = []
        sy1s: list[int] = []
        for p in pages:
            mp = pages_dir / p["masked_png"]
            mg = np.asarray(Image.open(mp).convert("L"), dtype=np.uint8)
            bi = detect_barlines_on_page(mg, spacing_px)
            page_bar_info.append(bi)
            sy0s.append(bi["staff_y0"])
            sy1s.append(bi["staff_y1"])

        med_sy0 = int(round(float(np.median(sy0s)))) if sy0s else int(round(crop_h * 0.3))
        med_sy1 = int(round(float(np.median(sy1s)))) if sy1s else int(round(crop_h * 0.7))

        track = _track_cursor_8fps(
            video_path,
            fps,
            width,
            crop_y0,
            crop_h,
            med_sy0,
            med_sy1,
            spacing_px,
            sat_thr,
            val_thr,
        )

        # Restrict cursor presence check to frames inside content pages' time range
        if pages:
            t_min = float(pages[0]["start_s"])
            t_max = float(pages[-1]["end_s"])
            in_range = [pt for pt in track if t_min <= pt["t_s"] <= t_max]
        else:
            in_range = track

        detected_pts = [pt for pt in in_range if pt["x"] is not None]
        det_frac = len(detected_pts) / max(1, len(in_range))
        xs_det = np.array([pt["x"] for pt in detected_pts], dtype=np.float64) if detected_pts else np.array([])
        x_span = float(np.percentile(xs_det, 90) - np.percentile(xs_det, 10)) if len(xs_det) >= 10 else 0.0

        # Count monotonic rightward steps to confirm it's a moving playback cursor, not a static colored bar
        right_steps = 0
        for a, b in zip(detected_pts, detected_pts[1:]):
            if 0.0 < b["t_s"] - a["t_s"] <= 0.3 and b["x"] - a["x"] > 2.0:
                right_steps += 1
        right_frac = right_steps / max(1, len(detected_pts))

        has_cursor = (det_frac >= 0.20) and (x_span >= 0.30 * staff_width) and (right_frac >= 0.25)

        cursor_json_path = wdir / "cursor.json"
        if not has_cursor:
            payload = {"cursor": False}
            atomic_write_json(cursor_json_path, payload)
            m = update_stage(
                video_id,
                "cursor",
                "done",
                outputs={"cursor_json": str(cursor_json_path)},
                metrics={
                    "cursor": False,
                    "detected_frame_frac": round(det_frac, 4),
                    "x_span_px": round(x_span, 1),
                    "rightward_step_frac": round(right_frac, 4),
                },
            )
            return m["stages"]["cursor"]

        sweeps, wrap_events = _segment_sweeps(track, staff_width=staff_width)

        # Match each page to the sweep with greatest time overlap
        # (Allowing multiple pages or 1-to-1 greedy matching by overlap)
        page_to_sweep: list[int | None] = []
        for p in pages:
            ps, pe = float(p["start_s"]), float(p["end_s"])
            best_si: int | None = None
            best_ov = 0.0
            for si, sw in enumerate(sweeps):
                ss, se = float(sw[0]["t_s"]), float(sw[-1]["t_s"])
                ov = max(0.0, min(pe, se) - max(ps, ss))
                if ov > best_ov:
                    best_ov = ov
                    best_si = si
            page_to_sweep.append(best_si if best_ov >= 0.3 else None)

        # Map each bar on each page to a start_s
        pages_out: list[dict[str, Any]] = []
        all_bar_starts: list[dict[str, Any]] = []
        global_bar_idx = 0

        for pi, (p, bi, si) in enumerate(zip(pages, page_bar_info, page_to_sweep)):
            sw = sweeps[si] if si is not None else []
            prev_sw = None
            prev_rx = None
            if pi > 0 and page_to_sweep[pi - 1] is not None and page_to_sweep[pi - 1] != si:
                prev_sw = sweeps[page_to_sweep[pi - 1]]  # type: ignore[index]
                prev_bars = page_bar_info[pi - 1]["bars"]
                if prev_bars:
                    prev_rx = float(prev_bars[-1]["x1"])

            bars_out: list[dict[str, Any]] = []
            for bi_idx, bar in enumerate(bi["bars"]):
                x0 = float(bar["x0"])
                x1 = float(bar["x1"])
                x_beat1 = float(bar.get("x_beat1", x0))
                if bi_idx == 0:
                    t_start = _estimate_first_bar_start(sw, prev_sw, prev_rx, bi["bars"])
                    method = "prev_sweep_extrap" if (prev_sw is not None and prev_rx is not None) else "first_cursor_sample"
                else:
                    t_start = _interpolate_crossing(sw, x_beat1)
                    if t_start is None:
                        t_start = _interpolate_crossing(sw, x0)
                    method = "beat1_interp" if x_beat1 > x0 else "barline_interp"

                global_bar_idx += 1
                entry = {
                    "bar_index": global_bar_idx,  # 1-based sequential bar index
                    "bar_on_page": bi_idx,
                    "x0": bar["x0"],
                    "x1": bar["x1"],
                    "x_beat1": bar.get("x_beat1", bar["x0"]),
                    "start_s": round(t_start, 4) if t_start is not None else None,
                    "method": method,
                }
                bars_out.append(entry)
                all_bar_starts.append({"page": p["page"], **entry})

            pages_out.append({
                "page": p["page"],
                "start_s": p["start_s"],
                "end_s": p["end_s"],
                "sweep_index": si,
                "barlines_x": bi["barlines_x"],
                "bars": bars_out,
            })

        # Cross-check cursor leftward wraps against pages.py page starts (excluding page 0)
        page_starts = [float(p["start_s"]) for p in pages[1:]]
        matched_wraps = 0
        unmatched_wraps: list[dict[str, Any]] = []
        matched_page_idxs: set[int] = set()
        for w in wrap_events:
            wt = float(w["t_mid_s"])
            best_j = None
            best_dt = 1.0  # ±1.0s match window
            for j, ps in enumerate(page_starts):
                if j in matched_page_idxs:
                    continue
                d = abs(wt - ps)
                if d < best_dt:
                    best_dt = d
                    best_j = j
            if best_j is not None:
                matched_wraps += 1
                matched_page_idxs.add(best_j)
                w["matched_page"] = pages[best_j + 1]["page"]
                w["delta_s"] = round(wt - page_starts[best_j], 3)
            else:
                w["matched_page"] = None
                unmatched_wraps.append(w)

        unmatched_page_turns = [
            {"page": pages[j + 1]["page"], "start_s": page_starts[j]}
            for j in range(len(page_starts))
            if j not in matched_page_idxs
        ]

        payload = {
            "cursor": True,
            "video_id": video_id,
            "fps": fps,
            "summary": {
                "detected_frame_frac": round(det_frac, 4),
                "sweeps_count": len(sweeps),
                "wrap_turns_count": len(wrap_events),
                "pages_count": len(pages),
                "total_bars": len(all_bar_starts),
                "bars_with_timing": sum(1 for b in all_bar_starts if b["start_s"] is not None),
                "wraps_matched_to_pages": matched_wraps,
                "unmatched_cursor_wraps": len(unmatched_wraps),
                "unmatched_page_turns": len(unmatched_page_turns),
            },
            "cursor_page_turns": wrap_events,
            "crosscheck": {
                "unmatched_cursor_wraps": unmatched_wraps,
                "unmatched_page_turns": unmatched_page_turns,
            },
            "pages": pages_out,
        }
        atomic_write_json(cursor_json_path, payload)

        m = update_stage(
            video_id,
            "cursor",
            "done",
            outputs={"cursor_json": str(cursor_json_path)},
            metrics={"cursor": True, **payload["summary"]},
        )
        return m["stages"]["cursor"]
    except Exception as exc:
        update_stage(video_id, "cursor", "failed", error=str(exc))
        return load_manifest(video_id)["stages"]["cursor"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Track playback cursor and map barlines to bar start times.")
    ap.add_argument("video_ids", nargs="+", help="YouTube video ID(s)")
    ap.add_argument("--video", type=Path, default=None, help="Override video path (single video_id)")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.video and len(args.video_ids) != 1:
        ap.error("--video requires exactly one video_id")

    cfg = load_config(args.config)
    results = {}
    for vid in args.video_ids:
        res = track_cursor(vid, cfg, video_path=args.video, force=args.force)
        results[vid] = res
        met = res.get("metrics", {})
        print(
            f"[cursor] {vid}: {res['status']} cursor={met.get('cursor')} "
            f"bars={met.get('bars_with_timing')}/{met.get('total_bars')} "
            f"wraps={met.get('wrap_turns_count')} matched={met.get('wraps_matched_to_pages')} "
            f"err={res.get('error')}",
            file=sys.stderr,
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
