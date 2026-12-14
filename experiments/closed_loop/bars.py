"""Per-page staff and barline detection on masked score-page images (no cursor required)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from common import detect_staff_in_frame, video_work_dir


def _tighten_staff_x_span(gray: np.ndarray, staff_ys: list[float], s: float, fallback_xl: int, fallback_xr: int) -> tuple[int, int]:
    """Tighten [x_left, x_right] to the longest continuous 5-line staff span.

    Bridges only tiny gaps (<= 0.35 * s) so a white gutter separating a left-adjacent
    section-label box (e.g. [B1], [Intro]) from the staff is never bridged into the staff.
    """
    H, W = gray.shape
    hits = np.zeros(W, dtype=np.int32)
    for y_c in staff_ys:
        yi = int(round(y_c))
        r0, r1 = max(0, yi - 1), min(H, yi + 2)
        hits += np.any(gray[r0:r1, :] < 200, axis=0).astype(np.int32)
    xs = np.flatnonzero(hits >= 4)
    if len(xs) == 0:
        return fallback_xl, fallback_xr
    max_gap = max(3, int(round(0.35 * s)))
    runs: list[tuple[int, int]] = []
    rs = int(xs[0])
    prev = rs
    for x in xs[1:]:
        xi = int(x)
        if xi - prev > max_gap:
            runs.append((rs, prev))
            rs = xi
        prev = xi
    runs.append((rs, prev))
    best = max(runs, key=lambda r: r[1] - r[0])
    return int(best[0]), int(best[1])


def _detect_page_staff_y(masked_gray: np.ndarray, expected_spacing_px: float) -> tuple[int, int, float, int, int, list[float]]:
    """Detect exact staff top/bottom y, spacing, x_left/x_right, and 5 staff_ys on a cropped page."""
    H, W = masked_gray.shape
    det = detect_staff_in_frame(masked_gray, expected_spacing_px=expected_spacing_px)
    if det is not None:
        staff_ys = [float(y) for y in det["staff_ys"]]
        s = float(det["spacing_px"])
        xl, xr = _tighten_staff_x_span(masked_gray, staff_ys, s, int(det["x_left_px"]), int(det["x_right_px"]))
        return (
            int(round(staff_ys[0])),
            int(round(staff_ys[4])),
            s,
            xl,
            xr,
            staff_ys,
        )
    # Fallback (e.g., dense multi-rest covering middle line): find darkest rows spanning >40% width
    row_dark = np.mean(masked_gray < 180, axis=1)
    rows = np.where(row_dark > 0.45)[0]
    if len(rows) >= 2:
        sy0, sy1 = int(rows[0]), int(rows[-1])
        # Clamp to ~4*s if outlier
        if sy1 - sy0 > 5.5 * expected_spacing_px:
            sy1 = min(H - 1, int(round(sy0 + 4.0 * expected_spacing_px)))
        staff_ys = [sy0 + k * (sy1 - sy0) / 4.0 for k in range(5)]
        col_dark = np.mean(masked_gray[sy0 : sy1 + 1, :] < 180, axis=0)
        xs = np.where(col_dark > 0.25)[0]
        xl = int(xs[0]) if len(xs) else 0
        xr = int(xs[-1]) if len(xs) else W - 1
        xl, xr = _tighten_staff_x_span(masked_gray, staff_ys, expected_spacing_px, xl, xr)
        return sy0, sy1, expected_spacing_px, xl, xr, staff_ys
    # Last resort: centered estimate
    cy = H // 2
    half = int(round(2.0 * expected_spacing_px))
    sy0, sy1 = max(0, cy - half), min(H - 1, cy + half)
    staff_ys = [sy0 + k * (sy1 - sy0) / 4.0 for k in range(5)]
    return sy0, sy1, expected_spacing_px, 0, W - 1, staff_ys


def _has_staff_evidence_on_both_sides(
    masked_gray: np.ndarray,
    staff_ys: list[float],
    bx0: float,
    bx1: float,
    s: float,
) -> bool:
    """Verify 5-line staff presence on both the left and right sides inside [bx0, bx1]."""
    H, W = masked_gray.shape
    bw = bx1 - bx0
    pad_in = max(2, int(round(0.20 * s)))
    side_w = min(max(6, int(round(2.5 * s))), max(4, int(round(0.35 * bw))))
    l0 = max(0, int(round(bx0)) + pad_in)
    l1 = min(W, l0 + side_w)
    r1 = min(W, int(round(bx1)) - pad_in)
    r0 = max(0, r1 - side_w)
    if l1 <= l0 + 1 or r1 <= r0 + 1:
        return False

    for a, b in ((l0, l1), (r0, r1)):
        lines_ok = 0
        for y_c in staff_ys:
            yi = int(round(y_c))
            y_lo, y_hi = max(0, yi - 1), min(H, yi + 2)
            # Staff line is dark (< 200) on >= 50% of columns in this side slice
            if float(np.mean(np.any(masked_gray[y_lo:y_hi, a:b] < 200, axis=0))) >= 0.50:
                lines_ok += 1
        if lines_ok < 4:
            return False
    return True


def _has_notation_glyph(
    ink_nostaff: np.ndarray,
    ny0: int,
    ny1: int,
    bx0: float,
    bx1: float,
    s: float,
    is_first_bar: bool,
) -> bool:
    """Verify [bx0, bx1] contains at least one notehead, rest, or repeat-like glyph."""
    W = ink_nostaff.shape[1]
    pad_l = max(3, int(round((2.0 if is_first_bar else 0.35) * s)))
    pad_r = max(3, int(round(0.35 * s)))
    a = min(W - 1, int(round(bx0)) + pad_l)
    b = min(W, int(round(bx1)) - pad_r)
    if b <= a + 2:
        # Narrow bar fallback: only skip barline thickness
        a = min(W - 1, int(round(bx0)) + max(2, int(round(0.35 * s))))
        b = min(W, int(round(bx1)) - max(2, int(round(0.35 * s))))
    if b <= a:
        return False
    roi = ink_nostaff[ny0:ny1, a:b]
    # A single notehead / whole rest / repeat slash covers >= ~0.20 * s^2 dark pixels after staff removal
    ink_area = float(np.count_nonzero(roi > 0.25))
    return ink_area >= max(16.0, 0.20 * s * s)


def detect_barlines_on_page(
    masked_gray: np.ndarray,
    expected_spacing_px: float,
) -> dict[str, Any]:
    """Detect vertical barlines spanning all 5 staff lines and build bar boxes [x0, x1]."""
    H, W = masked_gray.shape
    sy0, sy1, s, x_left, x_right, staff_ys = _detect_page_staff_y(masked_gray, expected_spacing_px)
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
    valid_boundaries: list[float] = []
    for i in range(len(boundaries) - 1):
        bx0 = boundaries[i]
        bx1 = boundaries[i + 1]
        is_first = len(bars) == 0
        if not _has_staff_evidence_on_both_sides(masked_gray, staff_ys, bx0, bx1, s):
            continue
        if not _has_notation_glyph(ink_nostaff, ny0, ny1, bx0, bx1, s, is_first_bar=is_first):
            continue
        a = min(W - 1, int(round(bx0 + max(3.0, 0.35 * s))))
        c = min(W, int(round(min(bx1 - 2.0, bx0 + 4.0 * s))))
        x_beat1 = bx0
        if len(bars) > 0 and c > a:
            col_ink = ink_nostaff[ny0:ny1, a:c].sum(axis=0)
            hits = np.where(col_ink > 0.35 * s)[0]
            if len(hits) > 0:
                x_beat1 = float(a + int(hits[0]))
        if not valid_boundaries:
            valid_boundaries.append(bx0)
        valid_boundaries.append(bx1)
        bars.append({
            "bar_on_page": len(bars),
            "x0": round(bx0, 1),
            "x1": round(bx1, 1),
            "x_beat1": round(x_beat1, 1),
        })
    if not valid_boundaries:
        valid_boundaries = boundaries
    return {
        "staff_y0": sy0,
        "staff_y1": sy1,
        "spacing_px": round(s, 2),
        "x_left": x_left,
        "x_right": x_right,
        "barlines_x": [round(x, 1) for x in valid_boundaries],
        "bars": bars,
    }


def load_page_bars(video_id: str) -> list[dict[str, Any]]:
    """Detect bar boxes on every content page of work/<id>/pages; one dict per page in page order."""
    wdir = video_work_dir(video_id)
    meta = json.loads((wdir / "pages" / "pages.json").read_text(encoding="utf-8"))
    spacing = float(meta["band"]["spacing_px"])
    out = []
    for pg in meta["pages"]:
        path = wdir / "pages" / pg["masked_png"]
        gray = np.asarray(Image.open(path).convert("L"))
        bi = detect_barlines_on_page(gray, spacing)
        bi.update({"page": pg["page"], "png": str(path), "start_s": pg["start_s"], "end_s": pg["end_s"]})
        out.append(bi)
    return out
