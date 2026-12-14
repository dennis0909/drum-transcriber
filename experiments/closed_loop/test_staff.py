"""Unit tests for resolution-invariant 5-line staff detection (common.detect_staff_in_frame).

Tests synthetic 5-line staves across spacings 4.0, 4.5, 5.0, 6.0, 14.0 px with +-0.5 px
rounding jitter (both integer-rounded and antialiased fractional rendering), negative
controls, and real 360p frames from the three known reference videos.

Usage:
    python test_staff.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from common import REPO_ROOT, detect_staff_in_frame, extract_frame_rgb, mask_colored_overlays

REF_VIDEO_DIR = REPO_ROOT / "experiments" / "adt_benchmark" / "reference_video"


def _render_synthetic_staff(
    width: int,
    height: int,
    line_ys: list[float],
    x_left: int,
    x_right: int,
    line_darkness: float = 90.0,
    antialiased: bool = True,
) -> np.ndarray:
    """Render a synthetic white-strip score over a dark video upper region."""
    img = np.full((height, width), 40, dtype=np.float32)  # dark video background above strip
    y_strip_top = max(0, int(round(min(line_ys) - 30)))
    img[y_strip_top:, :] = 250.0  # bright white paper band

    for y in line_ys:
        if antialiased:
            y_lo = int(np.floor(y))
            frac = y - y_lo
            w_lo = 1.0 - frac
            w_hi = frac
            if 0 <= y_lo < height:
                img[y_lo, x_left : x_right + 1] = np.maximum(
                    0.0, img[y_lo, x_left : x_right + 1] - line_darkness * w_lo
                )
            if w_hi > 1e-6 and 0 <= y_lo + 1 < height:
                img[y_lo + 1, x_left : x_right + 1] = np.maximum(
                    0.0, img[y_lo + 1, x_left : x_right + 1] - line_darkness * w_hi
                )
        else:
            # Standard half-up pixel rounding (avoid Python banker's rounding turning .5 into +-1px alternating)
            yi = int(np.floor(y + 0.5))
            if 0 <= yi < height:
                img[yi, x_left : x_right + 1] = np.maximum(0.0, 250.0 - line_darkness)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def run_synthetic_tests() -> list[dict[str, Any]]:
    """Test synthetic 5-line staves with spacings 4.0, 4.5, 5.0, 6.0, 14.0 px and +-0.5 px jitter."""
    cases = [
        # (label, W, H, spacing, y_base, jitter_pattern, darkness, antialiased)
        ("s=4.0_int_rounded", 640, 360, 4.0, 310.0, [0.0, 0.0, 0.0, 0.0, 0.0], 95.0, False),
        ("s=4.0_jitter_0.5", 640, 360, 4.0, 310.0, [0.0, 0.5, 0.0, 0.5, 0.0], 95.0, True),
        ("s=4.0_jitter_neg0.5", 640, 360, 4.0, 310.0, [0.5, 0.0, 0.5, 0.0, 0.5], 80.0, True),
        ("s=4.5_int_rounded_p0", 640, 360, 4.5, 327.0, [0.0, 0.0, 0.0, 0.0, 0.0], 95.0, False),
        ("s=4.5_int_rounded_p4", 640, 360, 4.5, 327.4, [0.0, 0.0, 0.0, 0.0, 0.0], 95.0, False),
        ("s=4.5_ofU_quant_pattern", 640, 360, 4.5, 327.4, [0.0, -0.4, 0.1, -0.4, 0.1], 95.0, True),
        ("s=4.5_light_gray", 640, 360, 4.5, 320.2, [0.0, -0.5, 0.0, -0.5, 0.0], 35.0, True),
        ("s=5.0_jitter_0.5", 640, 360, 5.0, 312.0, [0.0, 0.5, 0.0, 0.5, 0.0], 90.0, True),
        ("s=5.0_int_rounded", 640, 360, 5.0, 312.5, [0.0, 0.0, 0.0, 0.0, 0.0], 90.0, False),
        ("s=6.0_jitter_0.5", 640, 360, 6.0, 300.0, [-0.5, 0.0, -0.5, 0.0, -0.5], 90.0, True),
        ("s=6.0_int_rounded", 640, 360, 6.0, 300.3, [0.0, 0.0, 0.0, 0.0, 0.0], 90.0, False),
        ("s=14.0_1080p_jitter_0.5", 1920, 1080, 14.0, 960.0, [0.5, -0.5, 0.5, -0.5, 0.5], 140.0, True),
        ("s=14.0_1080p_int", 1920, 1080, 14.0, 960.4, [0.0, 0.0, 0.0, 0.0, 0.0], 140.0, False),
    ]

    results: list[dict[str, Any]] = []
    for label, w, h, s, y0, jitters, dark, aa in cases:
        line_ys = [y0 + k * s + jitters[k] for k in range(5)]
        gray = _render_synthetic_staff(w, h, line_ys, int(w * 0.05), int(w * 0.95), line_darkness=dark, antialiased=aa)
        det = detect_staff_in_frame(gray)
        ok = det is not None and abs(det["spacing_px"] - s) <= 0.12 * s
        results.append({
            "case": label,
            "expected_s": s,
            "detected_s": det["spacing_px"] if det else None,
            "max_rel_err": det["max_spacing_rel_err"] if det else None,
            "pass": ok,
        })

    # Codec ringing: weak dark pixels scattered through the interline spaces
    rng = np.random.default_rng(7)
    for label, s_px, y0, density, depth in [
        ("s=4.5_ringing_mild", 4.5, 320.0, 0.97, 15.0),
        ("s=5.0_ringing_dense", 5.0, 312.0, 0.97, 17.0),
    ]:
        line_ys = [y0 + k * s_px for k in range(5)]
        gray = _render_synthetic_staff(640, 360, line_ys, 32, 608, line_darkness=95.0, antialiased=True).astype(np.float32)
        for k in range(4):
            ym = int(round(0.5 * (line_ys[k] + line_ys[k + 1])))
            hit = rng.random(609 - 32) < density
            gray[ym, 32:609][hit] -= depth
        det = detect_staff_in_frame(np.clip(gray, 0, 255).astype(np.uint8))
        results.append({
            "case": label,
            "expected_s": s_px,
            "detected_s": det["spacing_px"] if det else None,
            "max_rel_err": det["max_spacing_rel_err"] if det else None,
            "pass": det is not None and abs(det["spacing_px"] - s_px) <= 0.12 * s_px,
        })

    # Negative controls: 4 lines only, and wildly irregular spacing (>15% error)
    neg_4 = _render_synthetic_staff(640, 360, [310.0, 315.0, 320.0, 325.0], 30, 610)
    results.append({
        "case": "neg_only_4_lines",
        "expected_s": None,
        "detected_s": (detect_staff_in_frame(neg_4) or {}).get("spacing_px"),
        "pass": detect_staff_in_frame(neg_4) is None,
    })
    neg_irreg = _render_synthetic_staff(640, 360, [300.0, 304.0, 312.0, 316.0, 324.0], 30, 610)
    results.append({
        "case": "neg_irregular_spacing",
        "expected_s": None,
        "detected_s": (detect_staff_in_frame(neg_irreg) or {}).get("spacing_px"),
        "pass": detect_staff_in_frame(neg_irreg) is None,
    })
    # Negative control: interline spaces as dark as the lines (solid stripes) must be rejected
    stripe = _render_synthetic_staff(640, 360, [310.0 + 5.0 * k for k in range(5)], 32, 608).copy()
    stripe[311:315, 32:609] = 90
    stripe[316:320, 32:609] = 90
    stripe[321:325, 32:609] = 90
    results.append({
        "case": "neg_dark_stripes",
        "expected_s": None,
        "detected_s": (detect_staff_in_frame(stripe) or {}).get("spacing_px"),
        "pass": detect_staff_in_frame(stripe) is None,
    })
    return results


def run_real_frame_tests() -> list[dict[str, Any]]:
    """Verify real 360p frames from the 3 known reference videos (including prior failure timestamps)."""
    real_cases = [
        ("ofUPpBLmfPA", 30.0),
        ("ofUPpBLmfPA", 112.0),  # exact timestamp where first-gap extrapolation failed
        ("ofUPpBLmfPA", 238.0),
        ("CTgcCjyceuM", 30.0),
        ("CTgcCjyceuM", 115.0),
        ("QrN9X6SF-Uk", 30.0),
        ("QrN9X6SF-Uk", 135.7),  # timestamp where QrN9X6SF-Uk dropped to 10/12
    ]
    results: list[dict[str, Any]] = []
    for vid, t_s in real_cases:
        vp = REF_VIDEO_DIR / f"{vid}.mp4"
        if not vp.exists():
            results.append({"case": f"{vid}@{t_s}s", "pass": False, "error": "video_missing"})
            continue
        rgb = extract_frame_rgb(vp, t_s, target_height=360)
        if rgb is None:
            results.append({"case": f"{vid}@{t_s}s", "pass": False, "error": "frame_extract_failed"})
            continue
        gray, _ = mask_colored_overlays(rgb, dilate_px=0)
        det = detect_staff_in_frame(gray)
        ok = det is not None and det["spacing_px"] >= 4.0
        results.append({
            "case": f"{vid}@{t_s}s",
            "detected_s": det["spacing_px"] if det else None,
            "max_rel_err": det["max_spacing_rel_err"] if det else None,
            "pass": ok,
        })
    return results


def run_all_staff_tests() -> dict[str, Any]:
    syn = run_synthetic_tests()
    real = run_real_frame_tests()
    all_items = syn + real
    return {
        "pass": all(r["pass"] for r in all_items),
        "synthetic_passed": sum(1 for r in syn if r["pass"]),
        "synthetic_total": len(syn),
        "real_passed": sum(1 for r in real if r["pass"]),
        "real_total": len(real),
        "synthetic": syn,
        "real": real,
    }


def main() -> None:
    res = run_all_staff_tests()
    for section in ("synthetic", "real"):
        print(f"=== {section} ===")
        for r in res[section]:
            mark = "PASS" if r["pass"] else "FAIL"
            print(f"  [{mark}] {r['case']:<28} det_s={r.get('detected_s')} rel_err={r.get('max_rel_err')}")
    print(
        f"Summary: synthetic={res['synthetic_passed']}/{res['synthetic_total']}, "
        f"real={res['real_passed']}/{res['real_total']} -> {'PASS' if res['pass'] else 'FAIL'}"
    )
    if not res["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
