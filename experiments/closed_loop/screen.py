"""Stage 2: Screen candidate videos for a consistent drum staff band.

Downloads a <=360p video-only stream to a temporary file (or reads --video locally,
scaled to <=360p), samples 12 frames between 10% and 90%, detects 5-line staves,
classifies page-flip vs scrolling, runs percussion heuristics, writes
work/<id>/contact_sheet.png, and updates reports/screened.json.

Usage:
    python screen.py <video_id> [<video_id> ...] [--force]
    python screen.py --candidates reports/candidates.json --limit 20 [--force]
    python screen.py <video_id> --video /path/to/local.mp4 [--force]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import correlate2d

from common import (
    REPORTS_DIR,
    WORK_DIR,
    YT_DLP_BIN,
    atomic_write_json,
    detect_staff_in_frame,
    extract_frame_rgb,
    load_config,
    load_manifest,
    mask_colored_overlays,
    probe_media,
    rgb_to_gray,
    stage_is_completed,
    throttle_sleep,
    update_stage,
    video_work_dir,
)


def _download_360p_temp(video_id: str, tmp_dir: Path) -> Path:
    url = f"https://www.youtube.com/watch?v={video_id}"
    out_tpl = str(tmp_dir / f"{video_id}.%(ext)s")
    fmt = "bv[height<=360][ext=mp4]/bv[height<=360]/b[height<=360][ext=mp4]/b[height<=360]"
    cmd = [
        str(YT_DLP_BIN),
        "-f",
        fmt,
        "--no-playlist",
        "--no-part",
        "-o",
        out_tpl,
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"360p download failed: {proc.stderr.strip()[:250]}")
    files = [p for p in tmp_dir.iterdir() if p.is_file() and not p.name.endswith(".part")]
    if not files:
        raise RuntimeError("360p download produced no output file")
    return files[0]


def _zncc_2d(patch_img: np.ndarray, template: np.ndarray, min_std: float = 0.08) -> np.ndarray:
    """Zero-mean normalized cross-correlation of a small template over patch_img (float32 in [0,1])."""
    th, tw = template.shape
    H, W = patch_img.shape
    if H < th or W < tw:
        return np.zeros((0, 0), dtype=np.float32)
    t = template.astype(np.float32)
    t = t - t.mean()
    t_norm = float(np.linalg.norm(t))
    if t_norm < 1e-6:
        return np.zeros((H - th + 1, W - tw + 1), dtype=np.float32)
    t = t / t_norm

    img = patch_img.astype(np.float32)
    ones = np.ones((th, tw), dtype=np.float32)
    n = float(th * tw)

    num = correlate2d(img, t, mode="valid")
    s1 = correlate2d(img, ones, mode="valid")
    s2 = correlate2d(img * img, ones, mode="valid")
    var = np.maximum(s2 - (s1 * s1) / n, 0.0)
    std = np.sqrt(var / n)
    denom = np.sqrt(var)
    out = np.zeros_like(num)
    valid = std >= min_std
    out[valid] = num[valid] / np.maximum(denom[valid], 1e-6)
    return out


def _make_x_and_rival_templates(spacing_px: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create scale-adaptive X-notehead, plus (+), and filled oval templates."""
    k = max(5, int(round(spacing_px * 1.05)))
    if k % 2 == 0:
        k += 1
    yy, xx = np.mgrid[0:k, 0:k].astype(np.float32)
    c = (k - 1) / 2.0

    # X template: strokes along both diagonals
    d1 = np.abs((yy - c) - (xx - c))
    d2 = np.abs((yy - c) + (xx - c))
    tmpl_x = ((d1 <= 0.75) | (d2 <= 0.75)).astype(np.float32)

    # Plus (+) template: vertical + horizontal intersection (stem crossing staff/ledger line)
    tmpl_plus = ((np.abs(xx - c) <= 0.65) | (np.abs(yy - c) <= 0.65)).astype(np.float32)

    # Filled oval notehead template
    rx = c * 0.95
    ry = c * 0.75
    tmpl_oval = ((((xx - c) / max(rx, 1.0)) ** 2 + ((yy - c) / max(ry, 1.0)) ** 2) <= 1.0).astype(np.float32)
    return tmpl_x, tmpl_plus, tmpl_oval


def _make_perc_clef_template(spacing_px: float) -> np.ndarray:
    """Synthetic double-thick-vertical-bar percussion clef scaled by interline spacing."""
    h = max(7, int(round(spacing_px * 2.4)))
    w = max(7, int(round(spacing_px * 1.6)))
    if h % 2 == 0:
        h += 1
    if w % 2 == 0:
        w += 1
    tmpl = np.zeros((h, w), dtype=np.float32)
    # Two vertical bars occupying middle ~75% of height, separated by a central gap
    y0 = max(1, int(round(h * 0.12)))
    y1 = min(h - 1, int(round(h * 0.88)))
    bar_w = max(1, int(round(spacing_px * 0.28)))
    gap = max(1, int(round(spacing_px * 0.30)))
    cx = w // 2
    l1 = max(1, cx - gap // 2 - bar_w)
    l2 = max(l1 + 1, cx - gap // 2)
    r1 = min(w - 2, cx + (gap + 1) // 2)
    r2 = min(w - 1, r1 + bar_w)
    tmpl[y0:y1, l1:l2] = 1.0
    tmpl[y0:y1, r1:r2] = 1.0
    return tmpl


def check_percussion_evidence(
    frames_rgb: list[np.ndarray],
    detections: list[dict[str, Any] | None],
) -> dict[str, Any]:
    """Heuristic percussion check: X-noteheads + double-bar percussion clef vs treble clef."""
    x_hits_per_frame: list[int] = []
    x_peak_nccs: list[float] = []
    perc_clef_scores: list[float] = []
    treble_below_ratios: list[float] = []
    double_bar_found_frames = 0

    for rgb, det in zip(frames_rgb, detections):
        if det is None:
            continue
        gray, _ = mask_colored_overlays(rgb, dilate_px=1)
        H, W = gray.shape
        s = float(det["spacing_px"])
        y0 = float(det["staff_ys"][0])
        y1 = float(det["staff_ys"][1])
        y3 = float(det["staff_ys"][3])
        y4 = float(det["staff_ys"][4])
        xl, xr = int(det["x_left_px"]), int(det["x_right_px"])
        ink = (255.0 - gray.astype(np.float32)) / 255.0

        # --- 1. X-shaped noteheads above the top staff line (cymbals/hi-hats) ---
        tmpl_x, tmpl_plus, tmpl_oval = _make_x_and_rival_templates(s)
        k = tmpl_x.shape[0]
        ry0 = max(0, int(round(y0 - 2.3 * s)))
        ry1 = min(H, int(round(y0 + 0.5 * s)))
        rx0 = min(W - 1, xl + int(round(2.5 * s)))  # skip clef/time-sig area
        rx1 = max(rx0 + k, xr - int(round(1.0 * s)))
        roi = ink[ry0:ry1, rx0:rx1]
        hits_f = 0
        max_ncc_f = 0.0
        if roi.shape[0] >= k and roi.shape[1] >= k:
            ncc_x = _zncc_2d(roi, tmpl_x, min_std=0.07)
            ncc_p = _zncc_2d(roi, tmpl_plus, min_std=0.07)
            ncc_o = _zncc_2d(roi, tmpl_oval, min_std=0.07)
            # X candidate must beat both '+' and filled oval clearly
            cand = (ncc_x >= 0.48) & (ncc_x > ncc_p + 0.08) & (ncc_x > ncc_o + 0.04)
            if np.any(cand):
                max_ncc_f = float(np.max(ncc_x[cand]))
                # Non-maximum count with spacing >= k
                ys_c, xs_c = np.where(cand)
                vals_c = ncc_x[ys_c, xs_c]
                order = np.argsort(vals_c)[::-1]
                taken: list[tuple[int, int]] = []
                for idx in order:
                    cy, cx = int(ys_c[idx]), int(xs_c[idx])
                    if all(abs(cy - ty) >= k or abs(cx - tx) >= k for ty, tx in taken):
                        taken.append((cy, cx))
                hits_f = len(taken)
        x_hits_per_frame.append(hits_f)
        x_peak_nccs.append(max_ncc_f)

        # --- 2. Percussion clef vs treble clef at system start ---
        # Remove horizontal staff lines by subtracting per-row median over the staff width
        staff_row_med = np.median(ink[:, xl : xr + 1], axis=1, keepdims=True)
        ink_nostaff = np.clip(ink - staff_row_med, 0.0, 1.0)

        cx0 = max(0, xl)
        cx1 = min(W, xl + int(round(4.5 * s)))
        cy0 = max(0, int(round(y0 - 0.3 * s)))
        cy1 = min(H, int(round(y4 + 0.3 * s)))
        clef_roi = ink_nostaff[cy0:cy1, cx0:cx1]
        tmpl_clef = _make_perc_clef_template(s)
        c_score = 0.0
        if clef_roi.shape[0] >= tmpl_clef.shape[0] and clef_roi.shape[1] >= tmpl_clef.shape[1]:
            ncc_c = _zncc_2d(clef_roi, tmpl_clef, min_std=0.08)
            if ncc_c.size > 0:
                c_score = float(np.max(ncc_c))
        perc_clef_scores.append(c_score)
        if c_score >= 0.55:
            double_bar_found_frames += 1

        # Check treble-clef-like protrusion below bottom staff line at the clef's x columns
        # Locate clef ink columns in [y1..y3]
        mid_y0 = max(0, int(round(y1)))
        mid_y1 = min(H, int(round(y3)))
        col_mid = np.mean(ink_nostaff[mid_y0:mid_y1, cx0:cx1], axis=0) if mid_y1 > mid_y0 else np.zeros(1)
        active_cols = np.where(col_mid > 0.18)[0]
        if len(active_cols) >= 2:
            # First contiguous cluster after left edge (skip leftmost 1-2px barline)
            left_cols = active_cols[active_cols >= max(1, int(round(0.2 * s)))]
            if len(left_cols) > 0:
                c_left = cx0 + int(left_cols[0])
                c_right = min(W, c_left + max(3, int(round(1.6 * s))))
                core = float(np.mean(ink_nostaff[mid_y0:mid_y1, c_left:c_right]))
                by0 = min(H - 1, int(round(y4 + 0.35 * s)))
                by1 = min(H, int(round(y4 + 1.5 * s)))
                below = float(np.mean(ink_nostaff[by0:by1, c_left:c_right])) if by1 > by0 else 0.0
                if core > 0.05:
                    treble_below_ratios.append(below / core)

    n_det = len(x_hits_per_frame)
    frames_with_x = sum(1 for h in x_hits_per_frame if h >= 2)
    total_x_hits = int(sum(x_hits_per_frame))
    med_x_ncc = float(np.median(x_peak_nccs)) if x_peak_nccs else 0.0
    max_clef_ncc = float(np.max(perc_clef_scores)) if perc_clef_scores else 0.0
    med_clef_ncc = float(np.median(perc_clef_scores)) if perc_clef_scores else 0.0
    med_treble_below = float(np.median(treble_below_ratios)) if treble_below_ratios else 0.0

    has_x = frames_with_x >= max(2, int(round(0.35 * n_det))) or total_x_hits >= 12
    has_perc_clef = (med_clef_ncc >= 0.55 or double_bar_found_frames >= max(2, n_det // 3)) and med_treble_below < 0.25
    looks_treble = med_treble_below >= 0.35 and not has_perc_clef

    if has_x and has_perc_clef:
        verdict = "confirmed_percussion"
        flagged = False
    elif has_x or has_perc_clef:
        verdict = "likely_percussion"
        flagged = False
    elif looks_treble:
        verdict = "likely_non_percussion"
        flagged = True
    else:
        verdict = "uncertain"
        flagged = True

    return {
        "verdict": verdict,
        "flagged": flagged,
        "frames_evaluated": n_det,
        "x_notehead_frames": frames_with_x,
        "x_notehead_total_hits": total_x_hits,
        "x_notehead_median_peak_ncc": round(med_x_ncc, 3),
        "perc_clef_median_ncc": round(med_clef_ncc, 3),
        "perc_clef_max_ncc": round(max_clef_ncc, 3),
        "perc_clef_frames": double_bar_found_frames,
        "treble_below_protrusion_ratio": round(med_treble_below, 3),
    }


def _estimate_horizontal_shift(band_a: np.ndarray, band_b: np.ndarray) -> tuple[int, float, float]:
    """Estimate horizontal shift dx (px, positive = content moved left, i.e., B(x) ~ A(x+dx)).

    Uses horizontal gradient d/dx so horizontal staff lines contribute zero energy.
    Returns (best_dx, corr_at_best, corr_at_zero).
    """
    gA, mA = mask_colored_overlays(band_a, dilate_px=2)
    gB, mB = mask_colored_overlays(band_b, dilate_px=2)
    # Horizontal gradient suppresses horizontal staff lines completely
    dA = np.diff(gA.astype(np.float32), axis=1)
    dB = np.diff(gB.astype(np.float32), axis=1)
    # Zero out gradients touching masked cursor pixels
    mA_g = mA[:, :-1] | mA[:, 1:]
    mB_g = mB[:, :-1] | mB[:, 1:]
    dA[mA_g] = 0.0
    dB[mB_g] = 0.0

    # Zero-mean
    dA -= dA.mean()
    dB -= dB.mean()
    norm_a = float(np.linalg.norm(dA))
    norm_b = float(np.linalg.norm(dB))
    if norm_a < 1e-3 or norm_b < 1e-3:
        return 0, 0.0, 0.0

    H, W = dA.shape
    max_shift = max(10, int(W * 0.35))
    n_fft = 1 << int(np.ceil(np.log2(W + max_shift + 1)))

    # Sum row-wise cross-correlation via FFT: corr[shift] = sum_{y,x} dA[y, x+shift] * dB[y, x]
    fA = np.fft.rfft(dA, n=n_fft, axis=1)
    fB = np.fft.rfft(dB, n=n_fft, axis=1)
    cc_full = np.fft.irfft(fA * np.conj(fB), n=n_fft, axis=1).sum(axis=0)
    cc_full = cc_full / (norm_a * norm_b)

    # Extract shifts in [-max_shift, +max_shift]
    # Note: index k > 0 corresponds to dA shifted left relative to dB -> content moved left by k px
    pos_part = cc_full[: max_shift + 1]
    neg_part = cc_full[n_fft - max_shift :]
    shifts = np.concatenate([np.arange(-max_shift, 0), np.arange(0, max_shift + 1)])
    corrs = np.concatenate([neg_part, pos_part])

    c0 = float(cc_full[0])
    best_i = int(np.argmax(corrs))
    return int(shifts[best_i]), float(corrs[best_i]), c0


def classify_scroll_mode(
    video_path: Path,
    sample_times: list[float],
    detections: list[dict[str, Any] | None],
    band_top_px: int,
    band_bot_px: int,
    x_left_px: int,
    x_right_px: int,
    target_height: int | None,
    n_pairs: int = 6,
    dt_s: float = 0.45,
) -> dict[str, Any]:
    """Compare closely spaced frames (t, t+dt) inside the band to distinguish page-flip vs scrolling."""
    valid_ts = [t for t, d in zip(sample_times, detections) if d is not None]
    if not valid_ts:
        return {"mode": "unknown", "pairs_tested": 0}

    idxs = np.linspace(0, len(valid_ts) - 1, min(n_pairs, len(valid_ts))).round().astype(int)
    chosen_ts = sorted({valid_ts[i] for i in idxs})

    pair_results = []
    for t in chosen_ts:
        fr_a = extract_frame_rgb(video_path, t, target_height=target_height)
        fr_b = extract_frame_rgb(video_path, t + dt_s, target_height=target_height)
        if fr_a is None or fr_b is None:
            continue
        band_a = fr_a[band_top_px : band_bot_px + 1, x_left_px : x_right_px + 1]
        band_b = fr_b[band_top_px : band_bot_px + 1, x_left_px : x_right_px + 1]
        dx, c_best, c0 = _estimate_horizontal_shift(band_a, band_b)
        is_shifted = abs(dx) >= 3 and c_best >= 0.35 and (c_best - c0) >= 0.12
        pair_results.append({
            "t": round(t, 2),
            "dx_px": dx,
            "corr_best": round(c_best, 3),
            "corr_zero": round(c0, 3),
            "shifted": is_shifted,
        })

    if not pair_results:
        return {"mode": "unknown", "pairs_tested": 0}

    shifted_pairs = [p for p in pair_results if p["shifted"]]
    static_pairs = [p for p in pair_results if abs(p["dx_px"]) <= 1 and p["corr_zero"] >= 0.55]

    # Scrolling if >= half of tested pairs show consistent horizontal translation in same direction
    pos_shifts = [p["dx_px"] for p in shifted_pairs if p["dx_px"] > 0]
    neg_shifts = [p["dx_px"] for p in shifted_pairs if p["dx_px"] < 0]
    dominant_dir_count = max(len(pos_shifts), len(neg_shifts))

    if dominant_dir_count >= max(2, int(np.ceil(len(pair_results) * 0.5))):
        mode = "scrolling"
        dom_shifts = pos_shifts if len(pos_shifts) >= len(neg_shifts) else neg_shifts
        med_dx = float(np.median(dom_shifts))
        speed_px_s = round(med_dx / dt_s, 1)
    else:
        mode = "page_flip"
        speed_px_s = 0.0

    return {
        "mode": mode,
        "dt_s": dt_s,
        "pairs_tested": len(pair_results),
        "shifted_pairs": len(shifted_pairs),
        "static_pairs": len(static_pairs),
        "scroll_px_per_s": speed_px_s,
        "pairs": pair_results,
    }


def render_contact_sheet(
    out_path: Path,
    video_id: str,
    frames_rgb: list[np.ndarray],
    sample_times: list[float],
    detections: list[dict[str, Any] | None],
    consistent_mask: list[bool],
    summary_line: str,
) -> None:
    """Save a 4x3 contact sheet with detected staff bands outlined for human review."""
    cols, rows = 4, 3
    tw, th = 320, 180
    header_h = 44
    pad = 6
    canvas_w = cols * tw + (cols + 1) * pad
    canvas_h = header_h + rows * th + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 12), f"{video_id} | {summary_line}", fill=(240, 240, 240))

    for idx, (rgb, t, det, is_cons) in enumerate(zip(frames_rgb, sample_times, detections, consistent_mask)):
        if idx >= cols * rows:
            break
        r = idx // cols
        c = idx % cols
        ox = pad + c * (tw + pad)
        oy = header_h + pad + r * (th + pad)

        H, W = rgb.shape[:2]
        im = Image.fromarray(rgb).resize((tw, th), Image.Resampling.BILINEAR)
        canvas.paste(im, (ox, oy))

        if det is not None:
            sx = tw / W
            sy = th / H
            bx0 = ox + int(round(det["x_left_px"] * sx))
            bx1 = ox + int(round(det["x_right_px"] * sx))
            by0 = oy + int(round(det["band_top_px"] * sy))
            by1 = oy + int(round(det["band_bot_px"] * sy))
            color = (0, 230, 80) if is_cons else (255, 190, 0)
            draw.rectangle([bx0, by0, bx1, by1], outline=color, width=2)
            # Draw thin staff line indicators
            for yl in det["staff_ys"]:
                ly = oy + int(round(yl * sy))
                draw.line([(bx0, ly), (bx1, ly)], fill=(0, 200, 255), width=1)
            tag = f"{t:.0f}s s={det['spacing_px']:.1f}px"
            draw.rectangle([ox, oy, ox + 112, oy + 15], fill=(0, 0, 0))
            draw.text((ox + 3, oy + 2), tag, fill=color)
        else:
            draw.rectangle([ox, oy, ox + tw - 1, oy + th - 1], outline=(220, 50, 50), width=2)
            draw.rectangle([ox, oy, ox + 96, oy + 15], fill=(0, 0, 0))
            draw.text((ox + 3, oy + 2), f"{t:.0f}s NO STAFF", fill=(255, 90, 90))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def screen_video(
    video_id: str,
    cfg: dict[str, Any],
    local_video: Path | None = None,
    force: bool = False,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Stage 2 screening on one video_id."""
    m = load_manifest(video_id)
    if stage_is_completed(m, "screen", force=force):
        return m["stages"]["screen"]

    scfg = cfg["screen"]
    n_samples = int(scfg.get("sample_count", 12))
    f_start = float(scfg.get("sample_start_frac", 0.10))
    f_end = float(scfg.get("sample_end_frac", 0.90))
    min_det = int(scfg.get("min_detected_frames", 9))
    pos_tol = float(scfg.get("position_tol_frac", 0.02))
    min_sp_360 = float(scfg.get("min_spacing_360p_px", 4.0))
    sp_tol = float(scfg.get("spacing_tol_frac", 0.15))
    n_scroll_pairs = int(scfg.get("scroll_check_pairs", 6))
    scroll_dt = float(scfg.get("scroll_dt_s", 0.45))

    wdir = video_work_dir(video_id)
    cs_path = wdir / "contact_sheet.png"

    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"screen_{video_id}_") if local_video is None else None
    try:
        if local_video is not None:
            vpath = local_video
            source = "local"
        else:
            throttle_sleep(
                float(scfg.get("throttle_min_s", 2.0)),
                float(scfg.get("throttle_max_s", 5.0)),
                state_path=WORK_DIR / ".last_screen_ts",
            )
            vpath = _download_360p_temp(video_id, Path(tmp_ctx.name))  # type: ignore[union-attr]
            source = "youtube_360p"

        probe = probe_media(vpath)
        dur = float(probe.get("duration_s") or 0.0)
        src_h = int(probe.get("height") or 360)
        if dur <= 5.0:
            raise RuntimeError(f"Video duration too short or unreadable: {dur:.2f}s")

        # Always evaluate at <=360p so spacing threshold is normalized to 360p
        target_h = 360 if src_h > 360 else None

        sample_times = [float(t) for t in np.linspace(dur * f_start, dur * f_end, n_samples)]
        frames_rgb: list[np.ndarray] = []
        detections: list[dict[str, Any] | None] = []
        eval_h = 360

        for t in sample_times:
            rgb = extract_frame_rgb(vpath, t, target_height=target_h)
            if rgb is None:
                continue
            eval_h = rgb.shape[0]
            frames_rgb.append(rgb)
            # Mask colored overlays before staff detection too (helps if heavy colored bars exist)
            gray, _ = mask_colored_overlays(rgb, dilate_px=0)
            det = detect_staff_in_frame(gray, spacing_tol=sp_tol)
            detections.append(det)

        det_items = [d for d in detections if d is not None]
        n_detected_raw = len(det_items)

        # Consistency check: staff center within ±pos_tol of median
        consistent_mask = [False] * len(detections)
        consistent_dets: list[dict[str, Any]] = []
        med_center = None
        if det_items:
            med_center = float(np.median([d["staff_center_frac"] for d in det_items]))
            for idx, d in enumerate(detections):
                if d is not None and abs(d["staff_center_frac"] - med_center) <= pos_tol:
                    consistent_mask[idx] = True
                    consistent_dets.append(d)

        n_consistent = len(consistent_dets)
        # Scale measured spacing to 360p equivalent if stream was <360p (e.g. 240p)
        scale_to_360 = 360.0 / float(eval_h)
        med_spacing_px = float(np.median([d["spacing_px"] for d in consistent_dets])) if consistent_dets else 0.0
        med_spacing_360 = med_spacing_px * scale_to_360

        band_top_frac = float(np.median([d["band_top_frac"] for d in consistent_dets])) if consistent_dets else None
        band_bot_frac = float(np.median([d["band_bot_frac"] for d in consistent_dets])) if consistent_dets else None
        x_left_frac = float(np.median([d["x_left_frac"] for d in consistent_dets])) if consistent_dets else None
        x_right_frac = float(np.median([d["x_right_frac"] for d in consistent_dets])) if consistent_dets else None

        staff_pass = (n_consistent >= min_det) and (med_spacing_360 >= min_sp_360)

        scroll_info: dict[str, Any] = {"mode": "unknown"}
        perc_info: dict[str, Any] = {}

        if staff_pass and frames_rgb:
            H_eval, W_eval = frames_rgb[0].shape[:2]
            bt_px = int(round(band_top_frac * H_eval))  # type: ignore[operator]
            bb_px = int(round(band_bot_frac * H_eval))  # type: ignore[operator]
            xl_px = int(round(x_left_frac * W_eval))  # type: ignore[operator]
            xr_px = int(round(x_right_frac * W_eval))  # type: ignore[operator]
            scroll_info = classify_scroll_mode(
                vpath,
                sample_times[: len(frames_rgb)],
                [d if c else None for d, c in zip(detections, consistent_mask)],
                bt_px,
                bb_px,
                xl_px,
                xr_px,
                target_height=target_h,
                n_pairs=n_scroll_pairs,
                dt_s=scroll_dt,
            )
            perc_info = check_percussion_evidence(
                frames_rgb,
                [d if c else None for d, c in zip(detections, consistent_mask)],
            )

        # Determine final stage status
        if not staff_pass:
            status = "failed"
            reason = (
                f"consistent_frames={n_consistent}/{len(frames_rgb)} (<{min_det})"
                if n_consistent < min_det
                else f"spacing_360p={med_spacing_360:.2f}px (<{min_sp_360}px)"
            )
        elif scroll_info.get("mode") == "scrolling":
            status = "skipped"
            reason = f"scrolling_unsupported ({scroll_info.get('scroll_px_per_s')} px/s)"
        else:
            status = "done"
            reason = None

        summary_line = (
            f"{status.upper()} | det={n_consistent}/{len(frames_rgb)} | "
            f"sp={med_spacing_360:.1f}px | mode={scroll_info.get('mode')} | "
            f"perc={perc_info.get('verdict', 'n/a')}"
        )
        if frames_rgb:
            render_contact_sheet(
                cs_path,
                video_id,
                frames_rgb,
                sample_times[: len(frames_rgb)],
                detections,
                consistent_mask,
                summary_line,
            )

        outputs = {
            "contact_sheet": str(cs_path) if cs_path.exists() else None,
            "source": source,
        }
        metrics = {
            "duration_s": round(dur, 2),
            "eval_height_px": eval_h,
            "frames_sampled": len(frames_rgb),
            "frames_detected_raw": n_detected_raw,
            "frames_consistent": n_consistent,
            "passed": status == "done",
            "staff_pass": staff_pass,
            "staff_center_frac": round(med_center, 4) if med_center is not None else None,
            "band_top_frac": round(band_top_frac, 4) if band_top_frac is not None else None,
            "band_bot_frac": round(band_bot_frac, 4) if band_bot_frac is not None else None,
            "x_left_frac": round(x_left_frac, 4) if x_left_frac is not None else None,
            "x_right_frac": round(x_right_frac, 4) if x_right_frac is not None else None,
            "interline_spacing_px": round(med_spacing_px, 2),
            "interline_spacing_360p_px": round(med_spacing_360, 2),
            "mode": scroll_info.get("mode"),
            "scroll_evidence": scroll_info,
            "percussion": perc_info,
        }
        m = update_stage(video_id, "screen", status, outputs=outputs, metrics=metrics, error=reason, meta=meta)
        return m["stages"]["screen"]
    except Exception as exc:
        update_stage(video_id, "screen", "failed", error=str(exc), meta=meta)
        return load_manifest(video_id)["stages"]["screen"]
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def update_screened_report(report_path: Path, entries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    existing: dict[str, Any] = {}
    if report_path.exists():
        try:
            data = json.loads(report_path.read_text(encoding="utf-8"))
            for item in data.get("videos", []):
                existing[item["id"]] = item
        except (json.JSONDecodeError, KeyError):
            pass

    for vid, info in entries.items():
        existing[vid] = info

    videos = list(existing.values())
    passed = [v for v in videos if v["status"] == "done"]
    skipped = [v for v in videos if v["status"] == "skipped"]
    failed = [v for v in videos if v["status"] == "failed"]
    payload = {
        "summary": {
            "total": len(videos),
            "passed": len(passed),
            "skipped_scrolling": len(skipped),
            "failed": len(failed),
        },
        "videos": videos,
    }
    atomic_write_json(report_path, payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Screen videos for consistent drum staff band.")
    ap.add_argument("video_ids", nargs="*", help="YouTube video ID(s)")
    ap.add_argument("--candidates", type=Path, default=None, help="Read candidate IDs from candidates.json")
    ap.add_argument("--limit", type=int, default=15, help="Max candidates to screen from --candidates")
    ap.add_argument("--video", type=Path, default=None, help="Local video file (single video_id)")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "screened.json")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    targets: list[tuple[str, dict[str, Any]]] = []

    if args.candidates:
        cand_data = json.loads(args.candidates.read_text(encoding="utf-8"))
        for c in cand_data.get("candidates", [])[: args.limit]:
            targets.append((c["id"], {"title": c.get("title"), "channel": c.get("channel"), "query": c.get("query")}))
    for vid in args.video_ids:
        targets.append((vid, {}))

    if not targets:
        ap.error("Provide video_ids or --candidates")
    if args.video and len(targets) != 1:
        ap.error("--video requires exactly one video_id")

    entries: dict[str, dict[str, Any]] = {}
    for idx, (vid, meta) in enumerate(targets, 1):
        res = screen_video(vid, cfg, local_video=args.video, force=args.force, meta=meta or None)
        m = load_manifest(vid)
        entry = {
            "id": vid,
            "title": m.get("meta", {}).get("title"),
            "channel": m.get("meta", {}).get("channel"),
            "status": res["status"],
            "error": res.get("error"),
            "contact_sheet": res.get("outputs", {}).get("contact_sheet"),
            "metrics": res.get("metrics", {}),
        }
        entries[vid] = entry
        met = res.get("metrics", {})
        print(
            f"[screen] ({idx}/{len(targets)}) {vid}: {res['status']} "
            f"det={met.get('frames_consistent')}/{met.get('frames_sampled')} "
            f"sp360={met.get('interline_spacing_360p_px')} mode={met.get('mode')} "
            f"perc={met.get('percussion', {}).get('verdict')} err={res.get('error')}",
            file=sys.stderr,
        )

    report = update_screened_report(args.out, entries)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
