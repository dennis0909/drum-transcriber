"""Stage 4: Extract timed score pages from a full-resolution drum-cover video.

Re-detects the staff band on the full-resolution video (no hardcoded crop fractions),
masks high-saturation moving overlays before differencing, detects page changes at 4 fps
with both per-video adaptive consecutive diffs AND sustained in-page diffs (catching
near-identical consecutive pages that differ in a single bar), drops blank/non-score
pages, marks repeated pages (repeat_of), and saves raw + masked PNGs and pages.json.

Usage:
    python pages.py <video_id> [<video_id> ...] [--force]
    python pages.py <video_id> --video /path/to/local.mp4 [--force]
"""
from __future__ import annotations

import argparse
import hashlib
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
    extract_frame_rgb,
    load_config,
    load_manifest,
    mask_colored_overlays,
    probe_media,
    stage_is_completed,
    update_stage,
    video_work_dir,
)


def _detect_fullres_band(video_path: Path, duration_s: float, width: int, height: int) -> dict[str, Any]:
    """Sample 12 frames across the full-res video and find the consistent staff band crop box."""
    times = [float(t) for t in np.linspace(duration_s * 0.10, duration_s * 0.90, 12)]
    dets: list[dict[str, Any]] = []
    for t in times:
        rgb = extract_frame_rgb(video_path, t, target_height=None)
        if rgb is None:
            continue
        gray, _ = mask_colored_overlays(rgb, dilate_px=0)
        det = detect_staff_in_frame(gray)
        if det is not None:
            dets.append(det)
    if not dets:
        raise RuntimeError("Could not detect 5-line staff band on full-resolution video")

    med_center = float(np.median([d["staff_center_frac"] for d in dets]))
    cons = [d for d in dets if abs(d["staff_center_frac"] - med_center) <= 0.02]
    if not cons:
        cons = dets

    # Use median band top/bottom so the crop stays strictly inside the white paper box
    # across all pages without leaking moving video pixels at the top/bottom border.
    band_top = int(round(float(np.median([d["band_top_px"] for d in cons]))))
    band_bot = int(round(float(np.median([d["band_bot_px"] for d in cons]))))
    spacing_px = float(np.median([d["spacing_px"] for d in cons]))
    x_left = int(round(float(np.median([d["x_left_px"] for d in cons]))))
    x_right = int(round(float(np.median([d["x_right_px"] for d in cons]))))

    # Even coordinates & height for ffmpeg crop precision
    y0 = max(0, (band_top // 2) * 2)
    y1 = min(height, ((band_bot + 1) // 2) * 2)
    crop_h = max(16, ((y1 - y0) // 2) * 2)
    if y0 + crop_h > height:
        crop_h = ((height - y0) // 2) * 2

    return {
        "crop_y0": y0,
        "crop_h": crop_h,
        "crop_y1": y0 + crop_h,
        "width": width,
        "height": height,
        "band_top_frac": round(y0 / height, 4),
        "band_bot_frac": round((y0 + crop_h) / height, 4),
        "spacing_px": round(spacing_px, 2),
        "x_left_px": x_left,
        "x_right_px": x_right,
        "frames_consistent": len(cons),
        "frames_sampled": len(times),
    }


def _stream_masked_frames(
    video_path: Path,
    fps: int,
    width: int,
    crop_y0: int,
    crop_h: int,
    sat_thr: float,
    val_thr: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream cropped RGB frames at `fps` and return (grays_u8, packed_masks_u8).

    Masks are bit-packed along the flattened frame axis to keep memory compact.
    """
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

    grays: list[np.ndarray] = []
    packed_masks: list[np.ndarray] = []
    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        rgb = np.frombuffer(buf, dtype=np.uint8).reshape(crop_h, width, 3)
        gray, mask = mask_colored_overlays(rgb, sat_thr=sat_thr, val_thr=val_thr, dilate_px=2)
        grays.append(gray)
        packed_masks.append(np.packbits(mask.ravel()))

    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0 and not grays:
        raise RuntimeError(f"ffmpeg frame stream failed: {stderr.strip()[:250]}")

    return np.stack(grays, axis=0), np.stack(packed_masks, axis=0)


def _unpack_mask(packed_row: np.ndarray, crop_h: int, width: int) -> np.ndarray:
    n = crop_h * width
    return np.unpackbits(packed_row)[:n].reshape(crop_h, width).astype(bool)


def _unmasked_diff_count(
    g_a: np.ndarray,
    pm_a: np.ndarray,
    g_b: np.ndarray,
    pm_b: np.ndarray,
    pix_thr: int,
) -> int:
    """Count pixels with |g_a - g_b| > pix_thr excluding pixels masked in EITHER frame."""
    h, w = g_a.shape
    either_packed = pm_a | pm_b
    either_mask = _unpack_mask(either_packed, h, w)
    changed = np.abs(g_a.astype(np.int16) - g_b.astype(np.int16)) > pix_thr
    changed &= ~either_mask
    return int(np.count_nonzero(changed))


def _find_primary_cuts(
    diffs: np.ndarray,
    fps: int,
    crop_area: int,
) -> tuple[list[int], float, float]:
    """Detect primary page-change cut indices using a per-video adaptive threshold."""
    # Estimate within-page background noise from lower 85% of consecutive diffs
    # (page turns occupy <15% of frames at 4 fps; avoids clean videos inflating median(nz))
    p85 = float(np.percentile(diffs[1:], 85)) if len(diffs) > 2 else 0.0
    within = diffs[1:][diffs[1:] <= p85]
    nz_within = within[within > 0]
    med_noise = float(np.median(nz_within)) if len(nz_within) > 0 else 0.0

    # Relative floor scaled to crop area (at 1920x280=537,600 px, floor=1500 px)
    area_scale = crop_area / (1920.0 * 280.0)
    floor_px = max(400.0, 1500.0 * area_scale)
    thr = max(floor_px, 5.0 * med_noise)

    # Local maxima above thr with minimum spacing of 0.75s (avoids double-triggers on slow cross-fades)
    min_sep = max(2, int(round(0.75 * fps)))
    n = len(diffs)
    raw_peaks = [
        i
        for i in range(1, n)
        if diffs[i] > thr and diffs[i] >= diffs[i - 1] and diffs[i] >= diffs[min(n - 1, i + 1)]
    ]
    cuts = [0]
    for i in raw_peaks:
        if i - cuts[-1] < min_sep:
            if len(cuts) > 1 and diffs[i] > diffs[cuts[-1]]:
                cuts[-1] = i
        else:
            cuts.append(i)
    return cuts, thr, med_noise


def _split_inpage_changes(
    grays: np.ndarray,
    packed_masks: np.ndarray,
    diffs: np.ndarray,
    start_i: int,
    end_i: int,
    fps: int,
    pix_thr: int,
    inpage_thr: float,
    min_sustained_frames: int,
    primary_thr: float,
) -> list[tuple[int, int, str]]:
    """Recursively split [start_i, end_i) if a sustained change (>= min_sustained_frames) vs
    the page's first stable frame occurs."""
    seg_len = end_i - start_i
    if seg_len < 2 * min_sustained_frames:
        return [(start_i, end_i, "primary")]

    # Pick the page's first stable frame inside the first 1.0s (skipping any fade-in frame)
    search_end = min(start_i + max(2, fps), end_i - 1)
    ref_i = start_i
    for k in range(start_i, search_end):
        if diffs[k + 1] <= max(200.0, 0.25 * primary_thr):
            ref_i = k
            break

    # Compare every subsequent frame to ref_i
    consec = 0
    split_i: int | None = None
    for t in range(ref_i + 1, end_i):
        d_ref = _unmasked_diff_count(grays[t], packed_masks[t], grays[ref_i], packed_masks[ref_i], pix_thr)
        if d_ref >= inpage_thr:
            consec += 1
            if consec >= min_sustained_frames:
                cand = t - min_sustained_frames + 1
                if cand - start_i >= min_sustained_frames and end_i - cand >= min_sustained_frames:
                    split_i = cand
                    break
        else:
            consec = 0

    if split_i is None:
        return [(start_i, end_i, "primary")]

    # Refine split_i within ±1 frame to the local max of consecutive diff
    lo = max(start_i + min_sustained_frames, split_i - 1)
    hi = min(end_i - min_sustained_frames, split_i + 1)
    best_split = max(range(lo, hi + 1), key=lambda idx: int(diffs[idx]))

    right_parts = _split_inpage_changes(
        grays,
        packed_masks,
        diffs,
        best_split,
        end_i,
        fps,
        pix_thr,
        inpage_thr,
        min_sustained_frames,
        primary_thr,
    )
    # Mark the first sub-segment of the split as originating from in-page detection
    first_r = (right_parts[0][0], right_parts[0][1], "inpage_split")
    return [(start_i, best_split, "primary"), first_r] + right_parts[1:]


def _choose_stable_mid_frame(diffs: np.ndarray, start_i: int, end_i: int) -> int:
    """Pick a stable frame near the middle of [start_i, end_i), avoiding edge fades."""
    seg_len = end_i - start_i
    if seg_len <= 2:
        return start_i
    margin = min(2, seg_len // 4)
    lo = start_i + margin
    hi = end_i - margin
    if hi <= lo:
        return (start_i + end_i) // 2
    target = 0.5 * (start_i + end_i - 1)
    # Score combines local stability (low adjacent diff) and closeness to middle
    best_idx = (lo + hi) // 2
    best_cost = float("inf")
    for k in range(lo, hi):
        local_motion = float(diffs[k]) + (float(diffs[k + 1]) if k + 1 < len(diffs) else 0.0)
        dist_pen = abs(k - target) * 20.0
        cost = local_motion + dist_pen
        if cost < best_cost:
            best_cost = cost
            best_idx = k
    return best_idx


def _extract_crop_rgb_at(video_path: Path, t_s: float, width: int, crop_y0: int, crop_h: int) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-ss",
        f"{t_s:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-vf",
        f"crop={width}:{crop_h}:0:{crop_y0}",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    frame_bytes = width * crop_h * 3
    if len(proc.stdout) < frame_bytes:
        raise RuntimeError(f"Failed to extract crop frame at t={t_s:.3f}s")
    return np.frombuffer(proc.stdout[:frame_bytes], dtype=np.uint8).reshape(crop_h, width, 3)


def _build_clean_masked_gray(
    raw_rgb: np.ndarray,
    grays: np.ndarray,
    packed_masks: np.ndarray,
    start_i: int,
    end_i: int,
    mid_i: int,
    sat_thr: float,
    val_thr: float,
) -> np.ndarray:
    """Mask colored overlays on raw_rgb; restore moving-cursor holes from another unmasked frame on the same page."""
    masked_gray, mask = mask_colored_overlays(raw_rgb, sat_thr=sat_thr, val_thr=val_thr, dilate_px=2)
    if not np.any(mask):
        return masked_gray

    h, w = masked_gray.shape
    out = masked_gray.copy()
    remaining = mask.copy()

    # Try up to 4 other well-spaced frames inside the same page to fill moving-cursor occlusions
    seg_len = end_i - start_i
    if seg_len >= 4:
        margin = min(2, seg_len // 5)
        cand_fracs = [0.20, 0.80, 0.35, 0.65]
        for f in cand_fracs:
            idx = start_i + margin + int(round(f * max(1, seg_len - 2 * margin - 1)))
            idx = max(start_i, min(end_i - 1, idx))
            if idx == mid_i:
                continue
            alt_mask = _unpack_mask(packed_masks[idx], h, w)
            fill = remaining & ~alt_mask
            if np.any(fill):
                out[fill] = grays[idx][fill]
                remaining &= ~fill
            if not np.any(remaining):
                break

    # Any pixels masked across all sampled frames (static colored icons/arrows) stay white (255)
    out[remaining] = 255
    return out


def _content_hash(masked_gray: np.ndarray) -> str:
    """Compute a deterministic perceptual hash of the binarized masked score page."""
    im = Image.fromarray(masked_gray).resize((320, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.uint8)
    bits = (arr < 180).astype(np.uint8)
    return hashlib.sha1(np.packbits(bits.ravel()).tobytes()).hexdigest()[:16]


def _page_has_staff(masked_gray: np.ndarray, expected_spacing_px: float) -> bool:
    """Verify the cropped page actually contains a 5-line staff (drops black/blank/video intro/outro)."""
    det = detect_staff_in_frame(masked_gray, expected_spacing_px=expected_spacing_px)
    if det is not None:
        return True
    # Fallback for dense multi-rest pages (like 15-bar multi-rest covering middle line):
    # verify bright paper background (>70% bright) AND at least 4 long dark horizontal staff lines
    H, W = masked_gray.shape
    if float(np.mean(masked_gray >= 200)) < 0.65:
        return False
    # Check 4-line presence at expected_spacing_px
    from common import _local_above_below_bg, _find_1d_peaks_subpixel

    radius = max(2, int(round(0.42 * expected_spacing_px)))
    bg_a, bg_b = _local_above_below_bg(masked_gray, radius)
    bg = np.minimum(bg_a, bg_b)
    delta = bg.astype(np.int16) - masked_gray.astype(np.int16)
    is_dark = (bg >= 170) & (delta >= np.maximum(20.0, 0.11 * bg.astype(np.float32)))
    proj = np.mean(is_dark, axis=1)
    peaks = _find_1d_peaks_subpixel(proj, min_val=0.35, min_dist=max(3, int(round(0.5 * expected_spacing_px))))
    if len(peaks) < 4:
        return False
    # Look for top/bottom pair separated by ~4 * expected_spacing_px with at least 4 lines on that grid
    for y0, _ in peaks:
        hits = 0
        for k in range(5):
            target = y0 + k * expected_spacing_px
            if any(abs(py - target) <= 0.20 * expected_spacing_px for py, _ in peaks):
                hits += 1
        if hits >= 4:
            return True
    return False


def extract_pages(
    video_id: str,
    cfg: dict[str, Any],
    video_path: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run Stage 4 page extraction on one video_id."""
    m = load_manifest(video_id)
    if stage_is_completed(m, "pages", force=force):
        return m["stages"]["pages"]

    pcfg = cfg["pages"]
    fps = int(pcfg.get("fps", 4))
    sat_thr = float(pcfg.get("sat_threshold", 0.35))
    val_thr = float(pcfg.get("val_threshold", 0.30))
    pix_thr = int(pcfg.get("pixel_diff_threshold", 80))
    min_sustained_s = float(pcfg.get("min_sustained_change_s", 1.0))
    min_ink = float(pcfg.get("min_ink_ratio", 0.01))
    max_ink = float(pcfg.get("max_ink_ratio", 0.50))

    wdir = video_work_dir(video_id)
    if video_path is None:
        fetch_out = m.get("stages", {}).get("fetch", {}).get("outputs", {})
        vp = fetch_out.get("video_path")
        video_path = Path(vp) if vp else (wdir / "video.mp4")

    if not video_path.exists():
        update_stage(video_id, "pages", "failed", error=f"Video not found: {video_path}")
        return load_manifest(video_id)["stages"]["pages"]

    try:
        probe = probe_media(video_path)
        width = int(probe["width"])
        height = int(probe["height"])
        dur = float(probe.get("video_duration_s") or probe.get("duration_s") or 0.0)

        band = _detect_fullres_band(video_path, dur, width, height)
        crop_y0 = band["crop_y0"]
        crop_h = band["crop_h"]
        spacing_px = band["spacing_px"]
        crop_area = width * crop_h

        grays, packed_masks = _stream_masked_frames(video_path, fps, width, crop_y0, crop_h, sat_thr, val_thr)
        n_frames = len(grays)
        if n_frames < 2:
            raise RuntimeError(f"Too few frames extracted: {n_frames}")

        # Consecutive unmasked diffs
        diffs = np.zeros(n_frames, dtype=np.int32)
        for i in range(1, n_frames):
            diffs[i] = _unmasked_diff_count(grays[i], packed_masks[i], grays[i - 1], packed_masks[i - 1], pix_thr)

        primary_cuts, primary_thr, med_noise = _find_primary_cuts(diffs, fps, crop_area)

        # In-page sustained-change threshold: relative to crop area and within-page noise
        # Lower than primary_thr because sustained >= 1s persistence suppresses transient noise.
        area_scale = crop_area / (1920.0 * 280.0)
        inpage_thr = max(550.0 * area_scale, 4.5 * med_noise)
        min_sustained_frames = max(2, int(round(min_sustained_s * fps)))

        segments: list[tuple[int, int, str]] = []
        for k, ci in enumerate(primary_cuts):
            cj = primary_cuts[k + 1] if k + 1 < len(primary_cuts) else n_frames
            sub_segs = _split_inpage_changes(
                grays,
                packed_masks,
                diffs,
                ci,
                cj,
                fps,
                pix_thr,
                inpage_thr,
                min_sustained_frames,
                primary_thr,
            )
            segments.extend(sub_segs)

        pages_dir = wdir / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        # Clean old page PNGs on force re-run
        for old_png in pages_dir.glob("page_*.png"):
            old_png.unlink()

        kept_pages: list[dict[str, Any]] = []
        kept_masked_grays: list[np.ndarray] = []
        hash_to_first_page: dict[str, int] = {}
        dropped_pages: list[dict[str, Any]] = []
        inpage_splits_count = 0

        # Repeat diff tolerance: scaled to crop area (handles minor H.264 jitter across repeated pages)
        repeat_diff_thr = max(250.0 * area_scale, 2.5 * med_noise)

        for seg_idx, (si, sj, origin) in enumerate(segments):
            mid = _choose_stable_mid_frame(diffs, si, sj)
            t_mid = mid / fps
            raw_rgb = _extract_crop_rgb_at(video_path, t_mid, width, crop_y0, crop_h)
            clean_masked = _build_clean_masked_gray(raw_rgb, grays, packed_masks, si, sj, mid, sat_thr, val_thr)

            ink = float(np.mean(clean_masked < 128))
            drop_reason = None
            if ink < min_ink:
                drop_reason = f"blank_ink:{ink:.4f}"
            elif ink > max_ink:
                drop_reason = f"dark_nonscore_ink:{ink:.4f}"
            elif not _page_has_staff(clean_masked, spacing_px):
                drop_reason = "no_staff_detected"

            if drop_reason is not None:
                dropped_pages.append({
                    "start_s": round(si / fps, 2),
                    "end_s": round(sj / fps, 2),
                    "ink": round(ink, 4),
                    "reason": drop_reason,
                })
                continue

            if origin == "inpage_split":
                inpage_splits_count += 1

            page_num = len(kept_pages)
            raw_name = f"page_{page_num:03d}.png"
            masked_name = f"page_{page_num:03d}_masked.png"
            Image.fromarray(raw_rgb).save(pages_dir / raw_name)
            Image.fromarray(clean_masked).save(pages_dir / masked_name)

            chash = _content_hash(clean_masked)
            repeat_of: int | None = None
            if chash in hash_to_first_page:
                repeat_of = hash_to_first_page[chash]
            else:
                # Also check pixel-level near-equality against prior pages for codec jitter robustness
                for prev_idx, prev_g in enumerate(kept_masked_grays):
                    d_prev = int(np.count_nonzero(np.abs(clean_masked.astype(np.int16) - prev_g.astype(np.int16)) > pix_thr))
                    if d_prev < repeat_diff_thr:
                        repeat_of = prev_idx
                        break
                if repeat_of is None:
                    hash_to_first_page[chash] = page_num

            kept_masked_grays.append(clean_masked)
            kept_pages.append({
                "page": page_num,
                "start_s": round(si / fps, 2),
                "end_s": round(sj / fps, 2),
                "duration_s": round((sj - si) / fps, 2),
                "mid_s": round(t_mid, 2),
                "png": raw_name,
                "masked_png": masked_name,
                "content_hash": chash,
                "ink": round(ink, 4),
                "repeat_of": repeat_of,
                "split_origin": origin,
            })

        pages_json_path = pages_dir / "pages.json"
        payload = {
            "video_id": video_id,
            "band": band,
            "fps": fps,
            "thresholds": {
                "pixel_diff_threshold": pix_thr,
                "primary_cut_threshold_px": round(primary_thr, 1),
                "inpage_split_threshold_px": round(inpage_thr, 1),
                "within_page_median_noise_px": round(med_noise, 1),
                "min_sustained_change_s": min_sustained_s,
            },
            "page_count": len(kept_pages),
            "inpage_splits_added": inpage_splits_count,
            "dropped_count": len(dropped_pages),
            "dropped": dropped_pages,
            "pages": kept_pages,
        }
        atomic_write_json(pages_json_path, payload)

        outputs = {
            "pages_dir": str(pages_dir),
            "pages_json": str(pages_json_path),
        }
        metrics = {
            "page_count": len(kept_pages),
            "repeat_count": sum(1 for p in kept_pages if p["repeat_of"] is not None),
            "inpage_splits_added": inpage_splits_count,
            "dropped_count": len(dropped_pages),
            "first_start_s": kept_pages[0]["start_s"] if kept_pages else None,
            "last_end_s": kept_pages[-1]["end_s"] if kept_pages else None,
            "band_crop_y0": crop_y0,
            "band_crop_h": crop_h,
            "spacing_px": spacing_px,
            "primary_cut_threshold_px": round(primary_thr, 1),
            "inpage_split_threshold_px": round(inpage_thr, 1),
            "within_page_median_noise_px": round(med_noise, 1),
        }
        m = update_stage(video_id, "pages", "done", outputs=outputs, metrics=metrics)
        return m["stages"]["pages"]
    except Exception as exc:
        update_stage(video_id, "pages", "failed", error=str(exc))
        return load_manifest(video_id)["stages"]["pages"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract timed score pages from full-res video.")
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
        res = extract_pages(vid, cfg, video_path=args.video, force=args.force)
        results[vid] = res
        met = res.get("metrics", {})
        print(
            f"[pages] {vid}: {res['status']} pages={met.get('page_count')} "
            f"inpage_splits={met.get('inpage_splits_added')} dropped={met.get('dropped_count')} "
            f"range=[{met.get('first_start_s')}..{met.get('last_end_s')}] "
            f"thr=({met.get('primary_cut_threshold_px')},{met.get('inpage_split_threshold_px')}) "
            f"err={res.get('error')}",
            file=sys.stderr,
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
