"""Stage 5: Data-driven vector SVG drum score engraving and Chrome Headless A4 PDF export."""

from __future__ import annotations

import html
import subprocess
from pathlib import Path
from typing import Callable, Optional

from app.pipeline.tempo import display_bpm, label
from app.models.score import LOWER_VOICES, UPPER_VOICES, BarData, ScoreDocument

CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

LS = 8.5
VOICE_Y: dict[str, float] = {
    "CR2": -17.0,
    "CR": -8.5,
    "RC": -8.5,
    "HH": -4.25,
    "HS": -4.25,
    "HO": -4.25,
    "RD": 0.0,
    "RB": 0.0,
    "T1": 4.25,
    "T2": 8.5,
    "SD": 12.75,
    "SG": 12.75,
    "SR": 12.75,
    "FT": 21.25,
    "BD": 29.75,
    "HF": 38.25,
}


def _fmt_time(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m}:{s:04.1f}"


def _section_pill_color(code: str) -> str:
    """Semantic badge color for musical song-form roles."""
    if code.startswith("Chorus"):
        return "#b45309"
    if code.startswith("Pre-Chorus"):
        return "#047857"
    if code.startswith("Verse"):
        return "#0369a1"
    if code.startswith("Bridge") or code.startswith("Interlude"):
        return "#6d28d9"
    return "#1e293b"


def draw_notehead(x: float, y: float, code: str) -> str:
    els: list[str] = []
    if code in ("CR", "CR2"):
        els.append(f'<line x1="{x-7:.1f}" y1="{y:.1f}" x2="{x+7:.1f}" y2="{y:.1f}" stroke="#111" stroke-width="1.1"/>')
        els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.6" fill="none" stroke="#111" stroke-width="1.0"/>')
        els.append(f'<line x1="{x-3.3:.1f}" y1="{y-3.3:.1f}" x2="{x+3.3:.1f}" y2="{y+3.3:.1f}" stroke="#111" stroke-width="1.35"/>')
        els.append(f'<line x1="{x-3.3:.1f}" y1="{y+3.3:.1f}" x2="{x+3.3:.1f}" y2="{y-3.3:.1f}" stroke="#111" stroke-width="1.35"/>')
    elif code == "RC":
        els.append(f'<line x1="{x-7:.1f}" y1="{y:.1f}" x2="{x+7:.1f}" y2="{y:.1f}" stroke="#6d28d9" stroke-width="1.15"/>')
        els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.6" fill="none" stroke="#6d28d9" stroke-width="1.15"/>')
        els.append(f'<line x1="{x-3.3:.1f}" y1="{y-3.3:.1f}" x2="{x+3.3:.1f}" y2="{y+3.3:.1f}" stroke="#6d28d9" stroke-width="1.45"/>')
        els.append(f'<line x1="{x-3.3:.1f}" y1="{y+3.3:.1f}" x2="{x+3.3:.1f}" y2="{y-3.3:.1f}" stroke="#6d28d9" stroke-width="1.45"/>')
        els.append(f'<path d="M {x-12:.1f} {y+8.5:.1f} L {x-5.5:.1f} {y+6.5:.1f} M {x-12:.1f} {y+8.5:.1f} L {x-5.5:.1f} {y+10.5:.1f}" fill="none" stroke="#6d28d9" stroke-width="1.05"/>')
    elif code in ("HH", "HO", "HS", "RD", "HF"):
        els.append(f'<line x1="{x-3.6:.1f}" y1="{y-3.4:.1f}" x2="{x+3.6:.1f}" y2="{y+3.4:.1f}" stroke="#111" stroke-width="1.45"/>')
        els.append(f'<line x1="{x-3.6:.1f}" y1="{y+3.4:.1f}" x2="{x+3.6:.1f}" y2="{y-3.4:.1f}" stroke="#111" stroke-width="1.45"/>')
        if code == "HS":
            els.append(f'<path d="M {x-3:.1f} {y-9:.1f} a3 3 0 0 1 6 0" fill="none" stroke="#1d4ed8" stroke-width="1.4"/>')
        if code == "HO":
            els.append(f'<circle cx="{x:.1f}" cy="{y-10.2:.1f}" r="2.4" fill="#fff" stroke="#1d4ed8" stroke-width="1.25"/>')
    elif code == "RB":
        pts = f"{x:.1f},{y-4.0:.1f} {x+4.4:.1f},{y:.1f} {x:.1f},{y+4.0:.1f} {x-4.4:.1f},{y:.1f}"
        els.append(f'<polygon points="{pts}" fill="#b45309" stroke="#78350f" stroke-width="1.0"/>')
    elif code == "SG":
        els.append(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="3.2" ry="2.3" transform="rotate(-18 {x:.1f} {y:.1f})" fill="#444"/>')
        els.append(f'<text x="{x-6.2:.1f}" y="{y+3.2:.1f}" font-size="9" fill="#555" font-family="serif">(</text>')
        els.append(f'<text x="{x+3.6:.1f}" y="{y+3.2:.1f}" font-size="9" fill="#555" font-family="serif">)</text>')
    else:
        color = "#0f766e" if code in ("T1", "T2", "FT") else "#111"
        els.append(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="4.3" ry="3.1" transform="rotate(-18 {x:.1f} {y:.1f})" fill="{color}"/>')
        if code == "SR":
            els.append(f'<path d="M {x-3.5:.1f} {y-7.8:.1f} L {x+3.5:.1f} {y-5.8:.1f} L {x-3.5:.1f} {y-3.8:.1f}" fill="none" stroke="#b91c1c" stroke-width="1.25"/>')
    return "\n".join(els)


def draw_rest_quarter(x: float, y: float) -> str:
    return (
        f'<path d="M {x-1.5:.1f} {y-7:.1f} L {x+2.5:.1f} {y-2:.1f} '
        f'L {x-2:.1f} {y+2.5:.1f} Q {x+2.5:.1f} {y+5.5:.1f} {x-0.5:.1f} {y+9:.1f}" '
        f'fill="none" stroke="#333" stroke-width="1.5" stroke-linecap="round"/>'
    )


def render_beat_voice(beat_hits: list[list[str]], x_positions: list[float], y0: float, stem_up: bool = True) -> str:
    els: list[str] = []
    active = [i for i in range(4) if beat_hits[i]]
    if not active:
        return ""

    if stem_up:
        min_y = min(y0 + VOICE_Y[c] for i in active for c in beat_hits[i])
        has_rc = any("RC" in beat_hits[i] for i in active)
        beam_y = min(y0 - (26.5 if has_rc else 22.5), min_y - (17.5 if has_rc else 13.5))
    else:
        max_y = max(y0 + VOICE_Y[c] for i in active for c in beat_hits[i])
        beam_y = max(y0 + 49.0, max_y + 15.0)

    stem_xs: dict[int, float] = {}
    for i in active:
        x = x_positions[i]
        ys = [y0 + VOICE_Y[c] for c in beat_hits[i]]
        for c in beat_hits[i]:
            els.append(draw_notehead(x, y0 + VOICE_Y[c], c))
        sx = x + 3.8 if stem_up else x - 3.8
        stem_xs[i] = sx
        if stem_up:
            els.append(f'<line x1="{sx:.1f}" y1="{max(ys):.1f}" x2="{sx:.1f}" y2="{beam_y:.1f}" stroke="#111" stroke-width="1.15"/>')
            if "RC" in beat_hits[i]:
                y_rc = y0 + VOICE_Y["RC"]
                mid_stem_y = (y_rc + beam_y) * 0.5
                for off_y in (-3.2, 0.0, 3.2):
                    cy = mid_stem_y + off_y
                    els.append(f'<line x1="{sx-4.2:.1f}" y1="{cy+2.1:.1f}" x2="{sx+4.2:.1f}" y2="{cy-2.1:.1f}" stroke="#6d28d9" stroke-width="1.6"/>')
        else:
            els.append(f'<line x1="{sx:.1f}" y1="{min(ys):.1f}" x2="{sx:.1f}" y2="{beam_y:.1f}" stroke="#111" stroke-width="1.15"/>')

    if active == [0]:
        return "\n".join(els)

    if len(active) == 1:
        i = active[0]
        sx = stem_xs[i]
        d = 1 if stem_up else -1
        els.append(f'<path d="M {sx:.1f} {beam_y:.1f} Q {sx+7:.1f} {beam_y+d*4:.1f} {sx+5:.1f} {beam_y+d*10:.1f}" fill="none" stroke="#111" stroke-width="1.5"/>')
        if i in (1, 3):
            els.append(f'<path d="M {sx:.1f} {beam_y+d*4.5:.1f} Q {sx+7:.1f} {beam_y+d*8.5:.1f} {sx+5:.1f} {beam_y+d*14:.1f}" fill="none" stroke="#111" stroke-width="1.5"/>')
        return "\n".join(els)

    x_first, x_last = stem_xs[active[0]], stem_xs[active[-1]]
    els.append(f'<line x1="{x_first:.1f}" y1="{beam_y:.1f}" x2="{x_last:.1f}" y2="{beam_y:.1f}" stroke="#111" stroke-width="3.0"/>')

    d = 1 if stem_up else -1
    y2 = beam_y + d * 4.8
    durs: dict[int, int] = {}
    for idx_pos, slot_i in enumerate(active):
        nxt = active[idx_pos + 1] if idx_pos + 1 < len(active) else 4
        durs[slot_i] = nxt - slot_i
    is16 = {i: (durs[i] == 1 or i in (1, 3)) for i in active}
    idx_pos = 0
    while idx_pos < len(active):
        i = active[idx_pos]
        if is16[i]:
            j = idx_pos
            while j + 1 < len(active) and active[j + 1] == active[j] + 1 and is16[active[j + 1]]:
                j += 1
            if j > idx_pos:
                els.append(f'<line x1="{stem_xs[active[idx_pos]]:.1f}" y1="{y2:.1f}" x2="{stem_xs[active[j]]:.1f}" y2="{y2:.1f}" stroke="#111" stroke-width="2.6"/>')
                idx_pos = j + 1
            else:
                sx = stem_xs[i]
                stub = 7.5 if idx_pos == 0 else -7.5
                els.append(f'<line x1="{sx:.1f}" y1="{y2:.1f}" x2="{sx+stub:.1f}" y2="{y2:.1f}" stroke="#111" stroke-width="2.6"/>')
                idx_pos += 1
        else:
            idx_pos += 1

    return "\n".join(els)


def _render_32nd_voice(
    beat_hits: list[list[str]],
    x_positions: list[float],
    y0: float,
    stem_up: bool = True,
) -> str:
    els: list[str] = []
    active = [i for i in range(8) if beat_hits[i]]
    if not active:
        return ""

    if stem_up:
        min_y = min(y0 + VOICE_Y[c] for i in active for c in beat_hits[i])
        has_rc = any("RC" in beat_hits[i] for i in active)
        beam_y = min(y0 - (26.5 if has_rc else 22.5), min_y - (17.5 if has_rc else 13.5))
    else:
        max_y = max(y0 + VOICE_Y[c] for i in active for c in beat_hits[i])
        beam_y = max(y0 + 52.0, max_y + 18.0)

    stem_xs: dict[int, float] = {}
    for i in active:
        x = x_positions[i]
        ys = [y0 + VOICE_Y[c] for c in beat_hits[i]]
        for c in beat_hits[i]:
            els.append(draw_notehead(x, y0 + VOICE_Y[c], c))
        sx = x + 3.8 if stem_up else x - 3.8
        stem_xs[i] = sx
        if stem_up:
            els.append(f'<line x1="{sx:.1f}" y1="{max(ys):.1f}" x2="{sx:.1f}" y2="{beam_y:.1f}" stroke="#111" stroke-width="1.15"/>')
            if "RC" in beat_hits[i]:
                y_rc = y0 + VOICE_Y["RC"]
                mid_stem_y = (y_rc + beam_y) * 0.5
                for off_y in (-3.2, 0.0, 3.2):
                    cy = mid_stem_y + off_y
                    els.append(f'<line x1="{sx-4.2:.1f}" y1="{cy+2.1:.1f}" x2="{sx+4.2:.1f}" y2="{cy-2.1:.1f}" stroke="#6d28d9" stroke-width="1.6"/>')
        else:
            els.append(f'<line x1="{sx:.1f}" y1="{min(ys):.1f}" x2="{sx:.1f}" y2="{beam_y:.1f}" stroke="#111" stroke-width="1.15"/>')

    if active == [0]:
        return "\n".join(els)

    d = 1 if stem_up else -1
    if len(active) == 1:
        i = active[0]
        sx = stem_xs[i]
        n_flags = 3 if (i % 2 == 1) else (2 if i in (2, 6) else 1)
        for f_idx in range(n_flags):
            fy = beam_y + d * f_idx * 4.2
            els.append(f'<path d="M {sx:.1f} {fy:.1f} Q {sx+7:.1f} {fy+d*4:.1f} {sx+5:.1f} {fy+d*9:.1f}" fill="none" stroke="#111" stroke-width="1.5"/>')
        return "\n".join(els)

    x_first, x_last = stem_xs[active[0]], stem_xs[active[-1]]
    els.append(f'<line x1="{x_first:.1f}" y1="{beam_y:.1f}" x2="{x_last:.1f}" y2="{beam_y:.1f}" stroke="#111" stroke-width="3.0"/>')

    durs = {
        slot_i: (active[idx_pos + 1] if idx_pos + 1 < len(active) else 8) - slot_i
        for idx_pos, slot_i in enumerate(active)
    }
    is16 = {i: (durs[i] <= 2 or (i % 4 != 0)) for i in active}
    is32 = {i: (durs[i] == 1 or (i % 2 == 1)) for i in active}

    for y_lvl, flag_map, max_step, stroke_w, stub_len in (
        (beam_y + d * 4.2, is16, 2, 2.4, 6.0),
        (beam_y + d * 8.4, is32, 1, 2.0, 5.5),
    ):
        idx_pos = 0
        while idx_pos < len(active):
            i = active[idx_pos]
            if flag_map[i]:
                j = idx_pos
                while j + 1 < len(active) and (active[j + 1] - active[j]) <= max_step and flag_map[active[j + 1]]:
                    j += 1
                if j > idx_pos:
                    els.append(
                        f'<line x1="{stem_xs[active[idx_pos]]:.1f}" y1="{y_lvl:.1f}" '
                        f'x2="{stem_xs[active[j]]:.1f}" y2="{y_lvl:.1f}" stroke="#111" stroke-width="{stroke_w:.1f}"/>'
                    )
                    idx_pos = j + 1
                else:
                    sx = stem_xs[i]
                    stub = stub_len if idx_pos == 0 else -stub_len
                    els.append(
                        f'<line x1="{sx:.1f}" y1="{y_lvl:.1f}" '
                        f'x2="{sx+stub:.1f}" y2="{y_lvl:.1f}" stroke="#111" stroke-width="{stroke_w:.1f}"/>'
                    )
                    idx_pos += 1
            else:
                idx_pos += 1

    return "\n".join(els)


def render_32nd_beat(tup_hits: list[list[str]], x_start: float, beat_w: float, y0: float) -> str:
    """Render an 8-subdivision (32nd-note) beat with standard 8th/16th/32nd triple beaming."""
    padded = (tup_hits + [[] for _ in range(8)])[:8]
    xs = [x_start + beat_w * (k + 0.35) / 8.0 for k in range(8)]
    up_hits = [[c for c in padded[k] if c in UPPER_VOICES] for k in range(8)]
    lo_hits = [[c for c in padded[k] if c in LOWER_VOICES] for k in range(8)]
    els: list[str] = []
    if any(up_hits):
        els.append(_render_32nd_voice(up_hits, xs, y0, stem_up=True))
    elif not any(lo_hits):
        els.append(draw_rest_quarter(x_start + beat_w * 0.35, y0 + 17.0))
    if any(lo_hits):
        els.append(_render_32nd_voice(lo_hits, xs, y0, stem_up=False))
    return "\n".join(e for e in els if e)


def render_tuplet_beat(tup_hits: list[list[str]], division: int, x_start: float, beat_w: float, y0: float) -> str:
    """Render triplet (3), sextuplet (6), or 32nd-note (8) subdivision inside one beat."""
    if division == 8:
        return render_32nd_beat(tup_hits, x_start, beat_w, y0)
    els: list[str] = []
    n = len(tup_hits)
    xs = [x_start + beat_w * (k + 0.5) / max(n, 1) for k in range(n)]
    up_xs: list[tuple[float, float]] = []
    min_y = y0 - 12.0

    for k in range(n):
        up = [c for c in tup_hits[k] if c in UPPER_VOICES]
        lo = [c for c in tup_hits[k] if c in LOWER_VOICES]
        for c in up:
            y = y0 + VOICE_Y[c]
            min_y = min(min_y, y)
            els.append(draw_notehead(xs[k], y, c))
        for c in lo:
            y = y0 + VOICE_Y[c]
            els.append(draw_notehead(xs[k], y, c))
            sx = xs[k] - 3.8
            els.append(f'<line x1="{sx:.1f}" y1="{y:.1f}" x2="{sx:.1f}" y2="{y0+48:.1f}" stroke="#111" stroke-width="1.15"/>')
        if up:
            up_xs.append((xs[k] + 3.8, max(y0 + VOICE_Y[c] for c in up)))

    beam_y = min(y0 - 22.5, min_y - 13.0)
    for sx, bot_y in up_xs:
        els.append(f'<line x1="{sx:.1f}" y1="{bot_y:.1f}" x2="{sx:.1f}" y2="{beam_y:.1f}" stroke="#111" stroke-width="1.15"/>')

    if len(up_xs) >= 2:
        x1, x2 = up_xs[0][0], up_xs[-1][0]
        els.append(f'<line x1="{x1:.1f}" y1="{beam_y:.1f}" x2="{x2:.1f}" y2="{beam_y:.1f}" stroke="#111" stroke-width="3.0"/>')
        if division == 6:
            els.append(f'<line x1="{x1:.1f}" y1="{beam_y+4.6:.1f}" x2="{x2:.1f}" y2="{beam_y+4.6:.1f}" stroke="#111" stroke-width="2.4"/>')
        by = beam_y - 6.0
        mx = (x1 + x2) / 2.0
        els.append(f'<path d="M {x1:.1f} {by+3:.1f} L {x1:.1f} {by:.1f} L {mx-6:.1f} {by:.1f} M {mx+6:.1f} {by:.1f} L {x2:.1f} {by:.1f} L {x2:.1f} {by+3:.1f}" fill="none" stroke="#b91c1c" stroke-width="1.0"/>')
        els.append(f'<text x="{mx:.1f}" y="{by+3.2:.1f}" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#b91c1c" font-family="sans-serif">{division}</text>')

    return "\n".join(els)


def render_legend_svg() -> str:
    W = 940
    Y0 = 40.0
    H = 112.0
    items = [
        ("CR", "Crash 鈸", "上加一線"),
        ("RC", "Crash Roll", "鈸滾奏 ///"),
        ("HO", "Open HH 開鈸", "上加一間+○"),
        ("HS", "半開鈸", "半圈"),
        ("HF", "腳踩鈸", "下方 ×"),
        ("HH", "Hi-Hat 閉鈸", "上加一間"),
        ("RD", "Ride 鈸面", "第五線 ×"),
        ("RB", "Ride Bell", "第五線 ◆"),
        ("T1", "Tone 1 高桶", "第四間"),
        ("T2", "Tone 2 中桶", "第四線"),
        ("SD", "Snare 小鼓", "第三間"),
        ("SR", "小鼓重音", "第三間 >"),
        ("SG", "小鼓鬼音", "(●) 輕擊"),
        ("FT", "Floor Tone", "第二間"),
        ("BD", "Kick 大鼓", "第一間"),
    ]
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg">']
    for i in range(5):
        y = Y0 + i * LS
        parts.append(f'<line x1="12" y1="{y:.1f}" x2="{W-12}" y2="{y:.1f}" stroke="#334155" stroke-width="0.9"/>')
    parts.append(f'<rect x="20" y="{Y0+LS:.1f}" width="3" height="{2*LS:.1f}" fill="#111"/>')
    parts.append(f'<rect x="25" y="{Y0+LS:.1f}" width="3" height="{2*LS:.1f}" fill="#111"/>')

    step = (W - 76) / len(items)
    for idx, (code, label, sub) in enumerate(items):
        x = 64 + idx * step + step * 0.35
        y = Y0 + VOICE_Y[code]
        parts.append(draw_notehead(x, y, code))
        if code in LOWER_VOICES:
            parts.append(f'<line x1="{x-3.8:.1f}" y1="{y:.1f}" x2="{x-3.8:.1f}" y2="{y+16:.1f}" stroke="#111" stroke-width="1.1"/>')
        elif code == "RC":
            sx = x + 3.8
            top_y = min(Y0 - 24, y - 18)
            parts.append(f'<line x1="{sx:.1f}" y1="{y:.1f}" x2="{sx:.1f}" y2="{top_y:.1f}" stroke="#111" stroke-width="1.1"/>')
            mid_y = (y + top_y) * 0.5
            for off_y in (-3.0, 0.0, 3.0):
                cy = mid_y + off_y
                parts.append(f'<line x1="{sx-4.0:.1f}" y1="{cy+2.0:.1f}" x2="{sx+4.0:.1f}" y2="{cy-2.0:.1f}" stroke="#6d28d9" stroke-width="1.5"/>')
        else:
            parts.append(f'<line x1="{x+3.8:.1f}" y1="{y:.1f}" x2="{x+3.8:.1f}" y2="{min(Y0-16, y-12):.1f}" stroke="#111" stroke-width="1.1"/>')
        parts.append(f'<text x="{x:.1f}" y="{Y0+54:.1f}" text-anchor="middle" font-size="8.8" font-weight="700" fill="#0f172a" font-family="PingFang TC, sans-serif">{label}</text>')
        parts.append(f'<text x="{x:.1f}" y="{Y0+66:.1f}" text-anchor="middle" font-size="7.8" fill="#64748b" font-family="PingFang TC, sans-serif">{sub}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


BAR_INNER_PAD = 12.0
SLOT_X_OFFSET = 0.35  # fraction of a 16th slot between the slot start and its notehead


def render_system(
    sys_items: list[dict],
    time_sig: str,
    beats_per_bar: int,
    is_first_system: bool = False,
    width: float = 940.0,
) -> str:
    W = width
    Y0 = 58.0
    band = 18 if any(b.get("tempo") for b in sys_items) else 0
    H = 138.0 + band
    left_pad = 58.0 if is_first_system else 36.0
    right_pad = 12.0
    usable_w = W - left_pad - right_pad
    n_items = max(1, len(sys_items))
    bar_w = usable_w / n_items
    num, den = time_sig.split("/")

    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" class="staff-svg">']
    for idx, item in enumerate(sys_items):
        mark = item.get("tempo")
        if not mark:
            continue
        bx = left_pad + idx * bar_w
        pos = mark.beat-1-item.get("beat_offset",0)
        x = bx + BAR_INNER_PAD + (pos + SLOT_X_OFFSET/4) * (bar_w-2*BAR_INNER_PAD)/item.get("n_beats",beats_per_bar)
        color = "#92400e" if mark.source=="review" else "#075985"
        text = (f"B{mark.beat}  " if mark.beat>1 else "") + label(mark)
        tx = max(bx+3,min(x-5,bx+bar_w-len(text)*8-5))
        parts.append(f'<text data-tempo="{item["bar"]}" x="{tx:.1f}" y="12.5" fill="{color}" font-family="sans-serif" font-size="13" font-weight="800">{html.escape(text)}</text>')
        parts.append(f'<path d="M{x-3:.1f} 14 h6 l-3 4 z" fill="{color}"/>')
    parts.append(f'<g transform="translate(0 {band})">')
    for i in range(5):
        y = Y0 + i * LS
        parts.append(f'<line x1="8" y1="{y:.1f}" x2="{W-right_pad:.1f}" y2="{y:.1f}" stroke="#222" stroke-width="1.0"/>')
    parts.append(f'<line x1="8" y1="{Y0:.1f}" x2="8" y2="{Y0+4*LS:.1f}" stroke="#111" stroke-width="2.0"/>')

    cx = 20.0
    parts.append(f'<rect x="{cx-4:.1f}" y="{Y0+LS:.1f}" width="3.2" height="{2*LS:.1f}" fill="#111"/>')
    parts.append(f'<rect x="{cx+1.5:.1f}" y="{Y0+LS:.1f}" width="3.2" height="{2*LS:.1f}" fill="#111"/>')

    if is_first_system:
        parts.append(f'<text x="39" y="{Y0+16:.1f}" text-anchor="middle" font-size="19" font-weight="800" font-family="Georgia, serif" fill="#111">{html.escape(num)}</text>')
        parts.append(f'<text x="39" y="{Y0+33:.1f}" text-anchor="middle" font-size="19" font-weight="800" font-family="Georgia, serif" fill="#111">{html.escape(den)}</text>')

    for idx, b in enumerate(sys_items):
        bx = left_pad + idx * bar_w
        bx_end = bx + bar_w

        if "bar_end" in b:
            b_label = f"{b['bar']}–{b['bar_end']}"
        elif b.get("beat_offset"):
            b_label = f"{b['bar']}·{b['beat_offset'] + 1}"
        else:
            b_label = str(b["bar"])
        parts.append(f'<text x="{bx+4:.1f}" y="{Y0-28:.1f}" font-size="9.5" font-weight="600" fill="#475569" font-family="sans-serif">{b_label}</text>')

        if b.get("needs_review"):
            rx = bx + 20.0 if len(b_label) <= 2 else bx + 28.0
            parts.append(f'<circle cx="{rx:.1f}" cy="{Y0-31.5:.1f}" r="3.2" fill="#f59e0b"/>')

        if b.get("sec"):
            sec = b["sec"]
            sec_code = html.escape(sec["code"])
            sec_label = html.escape(f"{sec['name']}  ({sec['time']})")
            pill_w = max(44.0, len(sec["code"]) * 6.4 + 14.0)
            pill_bg = _section_pill_color(sec["code"])
            parts.append(f'<rect x="{bx+28:.1f}" y="4" width="{pill_w:.1f}" height="17" rx="3" fill="{pill_bg}"/>')
            parts.append(f'<text x="{bx+28+pill_w/2:.1f}" y="16" text-anchor="middle" font-size="9.5" font-weight="700" fill="#fff" font-family="sans-serif">{sec_code}</text>')
            parts.append(f'<text x="{bx+28+pill_w+6:.1f}" y="16" font-size="10.2" font-weight="700" fill="#0f172a" font-family="PingFang TC, sans-serif">{sec_label}</text>')

        if b.get("dyn"):
            parts.append(f'<text x="{bx+8:.1f}" y="{Y0+65:.1f}" font-size="12" font-style="italic" font-weight="800" fill="#1e3a8a" font-family="Georgia, serif">{html.escape(b["dyn"])}</text>')

        if b.get("cue"):
            cx_cue = bx + (34 if b.get("dyn") else 6)
            parts.append(f'<text x="{cx_cue:.1f}" y="{Y0+65:.1f}" font-size="8.6" fill="#334155" font-family="PingFang TC, sans-serif">{html.escape(b["cue"])}</text>')

        if b.get("rest_bars"):
            rmid = (bx + bx_end) / 2.0
            rx1, rx2 = bx + 24, bx_end - 24
            if rx2 > rx1 + 12:
                parts.append(f'<rect x="{rx1:.1f}" y="{Y0+13.5:.1f}" width="{rx2-rx1:.1f}" height="7.0" fill="#1e293b"/>')
                parts.append(f'<line x1="{rx1:.1f}" y1="{Y0+8:.1f}" x2="{rx1:.1f}" y2="{Y0+26:.1f}" stroke="#1e293b" stroke-width="2.0"/>')
                parts.append(f'<line x1="{rx2:.1f}" y1="{Y0+8:.1f}" x2="{rx2:.1f}" y2="{Y0+26:.1f}" stroke="#1e293b" stroke-width="2.0"/>')
            parts.append(f'<text x="{rmid:.1f}" y="{Y0-4:.1f}" text-anchor="middle" font-size="14" font-weight="800" fill="#0f172a" font-family="Georgia, serif">{b["rest_bars"]}</text>')
            parts.append(f'<text x="{rmid:.1f}" y="{Y0+46:.1f}" text-anchor="middle" font-size="9.5" font-style="italic" fill="#64748b" font-family="sans-serif">Tacet (無鼓)</text>')
        else:
            inner_pad = BAR_INNER_PAD
            item_beats = b.get("n_beats", beats_per_bar)
            beat_w = (bar_w - 2 * inner_pad) / max(1, item_beats)
            trip_by_beat = {t["beat"]: t for t in b.get("tuplets", [])}
            slots = b["slots"]

            for beat in range(item_beats):
                beat_x0 = bx + inner_pad + beat * beat_w
                if beat in trip_by_beat:
                    t_obj = trip_by_beat[beat]
                    parts.append(render_tuplet_beat(t_obj["hits"], t_obj["division"], beat_x0, beat_w, Y0))
                else:
                    xs = [beat_x0 + beat_w * (s + SLOT_X_OFFSET) / 4.0 for s in range(4)]
                    up_hits = [[c for c in slots[beat * 4 + s] if c in UPPER_VOICES] for s in range(4)]
                    lo_hits = [[c for c in slots[beat * 4 + s] if c in LOWER_VOICES] for s in range(4)]
                    if any(up_hits):
                        parts.append(render_beat_voice(up_hits, xs, Y0, stem_up=True))
                    elif not any(lo_hits):
                        parts.append(draw_rest_quarter(beat_x0 + beat_w * 0.35, Y0 + 17.0))
                    if any(lo_hits):
                        parts.append(render_beat_voice(lo_hits, xs, Y0, stem_up=False))

        if b.get("mid_split"):
            parts.append(f'<line x1="{bx_end:.1f}" y1="{Y0:.1f}" x2="{bx_end:.1f}" y2="{Y0+4*LS:.1f}" stroke="#94a3b8" stroke-width="1.0" stroke-dasharray="3 3"/>')
        elif b.get("end_bar"):
            parts.append(f'<line x1="{bx_end-5:.1f}" y1="{Y0:.1f}" x2="{bx_end-5:.1f}" y2="{Y0+4*LS:.1f}" stroke="#111" stroke-width="1.2"/>')
            parts.append(f'<line x1="{bx_end:.1f}" y1="{Y0:.1f}" x2="{bx_end:.1f}" y2="{Y0+4*LS:.1f}" stroke="#111" stroke-width="4.0"/>')
        elif b.get("double_bar"):
            parts.append(f'<line x1="{bx_end-4:.1f}" y1="{Y0:.1f}" x2="{bx_end-4:.1f}" y2="{Y0+4*LS:.1f}" stroke="#111" stroke-width="1.2"/>')
            parts.append(f'<line x1="{bx_end:.1f}" y1="{Y0:.1f}" x2="{bx_end:.1f}" y2="{Y0+4*LS:.1f}" stroke="#111" stroke-width="1.8"/>')
        else:
            parts.append(f'<line x1="{bx_end:.1f}" y1="{Y0:.1f}" x2="{bx_end:.1f}" y2="{Y0+4*LS:.1f}" stroke="#222" stroke-width="1.2"/>')

    parts.append("</g></svg>")
    return "\n".join(parts)


def _build_display_items(score: ScoreDocument) -> list[dict]:
    """Convert ScoreDocument bars into renderable bar items with collapsed tacet multi-measure rests."""
    sec_by_start = {s.start_bar: s for s in score.sections}
    sec_end_bars = {s.end_bar for s in score.sections}
    total_bars = len(score.bars)

    items: list[dict] = []
    i = 0
    while i < total_bars:
        b: BarData = score.bars[i]
        if b.is_tacet:
            j = i
            while (
                j + 1 < total_bars
                and not score.bars[j + 1].tempo_mark
                and score.bars[j + 1].is_tacet
                and score.bars[j + 1].section_code == b.section_code
            ):
                j += 1
            b_end = score.bars[j]
            count = j - i + 1
            sec = sec_by_start.get(b.bar)
            sec_dict = (
                {
                    "code": sec.code,
                    "name": sec.name,
                    "time": f"{_fmt_time(sec.start_sec)} – {_fmt_time(sec.end_sec)}",
                }
                if sec
                else None
            )
            item: dict = {
                "bar": b.bar,
                "rest_bars": count,
                "sec": sec_dict,
                "dyn": b.dynamics if count <= 2 else "",
                "cue": f"無鼓休止 ({_fmt_time(b.start_sec)}–{_fmt_time(b_end.end_sec)})",
                "end_bar": (j == total_bars - 1),
                "double_bar": (b_end.bar in sec_end_bars and j != total_bars - 1),
            }
            if count > 1:
                item["bar_end"] = b_end.bar
            items.append(item)
            i = j + 1
        else:
            sec = sec_by_start.get(b.bar)
            sec_dict = (
                {
                    "code": sec.code,
                    "name": sec.name,
                    "time": f"{_fmt_time(sec.start_sec)} – {_fmt_time(sec.end_sec)}",
                }
                if sec
                else None
            )
            prev_dyn = score.bars[i - 1].dynamics if i > 0 and not score.bars[i - 1].is_tacet else None
            dyn = b.dynamics if (sec is not None or b.dynamics != prev_dyn) else ""
            items.append(
                {
                    "bar": b.bar,
                    "slots": [[e.v for e in slot] for slot in b.grid_16],
                    "tuplets": [
                        {"beat": tg.beat, "division": tg.division, "hits": [[e.v for e in s] for s in tg.hits]}
                        for tg in b.tuplets
                    ],
                    "sec": sec_dict,
                    "dyn": dyn,
                    "cue": b.cue,
                    "needs_review": b.needs_review,
                    "double_bar": (b.bar in sec_end_bars and i != total_bars - 1),
                    "end_bar": (i == total_bars - 1),
                }
            )
            i += 1
    for item in items:
        item["tempo"] = score.bars[item["bar"]-1].tempo_mark
    return items


def _pack_systems_and_pages(items: list[dict]) -> tuple[list[list[dict]], list[list[list[dict]]]]:
    systems: list[list[dict]] = []
    cur: list[dict] = []
    for item in items:
        if cur and (len(cur) >= 4 or (item.get("sec") is not None and len(cur) >= 2)):
            systems.append(cur)
            cur = []
        cur.append(item)
    if cur:
        systems.append(cur)

    pages: list[list[list[dict]]] = []
    idx = 0
    while idx < len(systems):
        rem = len(systems) - idx
        take = 5 if rem <= 6 and rem == 6 else min(6, rem)
        # Keep <= 5 systems on last page so callout summary always fits comfortably
        if idx + take == len(systems) and take == 6:
            take = 5
        pages.append(systems[idx : idx + take])
        idx += take
    return systems, pages


# Web score layouts: (beats per row, viewBox width). Narrower viewBoxes scale up, so fewer beats per row read larger.
SCORE_LAYOUTS: dict[str, tuple[Optional[int], float]] = {
    "bars": (None, 940.0),
    "two": (None, 760.0),
    "bar": (0, 574.0),
    "half": (2, 394.0),
}


def _pack_two_bar_rows(items: list[dict]) -> list[list[dict]]:
    """Two bars per row; a section always starts a new row."""
    rows: list[list[dict]] = []
    for item in items:
        if not rows or len(rows[-1]) >= 2 or item.get("sec") is not None:
            rows.append([])
        rows[-1].append(item)
    return rows


def _split_into_beat_rows(items: list[dict], beats_per_bar: int, chunk: int) -> list[list[dict]]:
    """One row per bar (chunk 0) or per `chunk` beats; tacet runs stay one row. Section/cue labels stay on the
    first part of a bar, closing barlines on the last; inner splits get a dashed line."""
    rows: list[list[dict]] = []
    for item in items:
        if item.get("rest_bars") or chunk <= 0:
            rows.append([item])
            continue
        n_beats = max(1, len(item["slots"]) // 4) if item.get("slots") else beats_per_bar
        for c0 in range(0, n_beats, chunk):
            c1 = min(n_beats, c0 + chunk)
            part = {
                "bar": item["bar"],
                "slots": item["slots"][c0 * 4 : c1 * 4],
                "tuplets": [{**t, "beat": t["beat"] - c0} for t in item.get("tuplets", []) if c0 <= t["beat"] < c1],
                "n_beats": c1 - c0,
                "beat_offset": c0,
            }
            mark = item.get("tempo")
            if mark and c0 <= mark.beat-1 < c1:
                part["tempo"] = mark
            if c0 == 0:
                part.update({k: item.get(k) for k in ("sec", "dyn", "cue", "needs_review")})
            if c1 == n_beats:
                part.update({k: item.get(k) for k in ("double_bar", "end_bar")})
            else:
                part["mid_split"] = True
            rows.append([part])
    return rows


def render_score_systems_payload(score: ScoreDocument, layout: str = "bars") -> dict:
    """Return vector SVG systems and exact bar geometry coordinates for interactive Web UI.

    ``layout``: "bars" (up to 4 bars per row, as in the PDF), "two" (2 bars), "bar" (one bar), "half" (2 beats).
    """
    items = _build_display_items(score)
    chunk, W = SCORE_LAYOUTS[layout]
    if layout == "two":
        systems = _pack_two_bar_rows(items)
    elif chunk is None:
        systems, _ = _pack_systems_and_pages(items)
    else:
        systems = _split_into_beat_rows(items, score.meta.beats_per_bar, chunk)
    bar_lookup = {b.bar: b for b in score.bars}

    right_pad = 12.0
    systems_payload: list[dict] = []

    for sys_idx, sys_items in enumerate(systems):
        is_first = sys_idx == 0
        left_pad = 58.0 if is_first else 36.0
        usable_w = W - left_pad - right_pad
        n_items = max(1, len(sys_items))
        bar_w = usable_w / n_items

        bars_meta: list[dict] = []
        for idx, item in enumerate(sys_items):
            bx = left_pad + idx * bar_w
            b_start_num = item["bar"]
            b_end_num = item.get("bar_end", b_start_num)
            b_start = bar_lookup[b_start_num]
            b_end = bar_lookup[b_end_num]
            c0 = item.get("beat_offset", 0)
            beats_here = item.get("n_beats")
            bt_all = list(b_start.beat_times)
            seg_start = bt_all[c0] if c0 and c0 < len(bt_all) else b_start.start_sec
            c1 = c0 + beats_here if beats_here else len(bt_all)
            seg_end = bt_all[c1] if beats_here and c1 < len(bt_all) else b_end.end_sec
            box = {
                "bar": b_start_num,
                "bar_end": b_end_num,
                "x": round(bx, 2),
                "w": round(bar_w, 2),
                "start_sec": seg_start,
                "end_sec": seg_end,
                "is_tacet": bool(item.get("rest_bars")),
                "needs_review": bool(item.get("needs_review")),
                "review_reason": b_start.review_reason,
                "confidence": b_start.confidence,
                "section_code": b_start.section_code,
            }
            if not item.get("rest_bars") and b_start.beat_times:
                # Notehead x of every beat (plus the end anchor) so the playhead can follow the engraving.
                seg_beats = bt_all[c0:c1]
                bpb = max(1, len(seg_beats))
                beat_w = (bar_w - 2 * BAR_INNER_PAD) / bpb
                box["beat_times"] = [round(t, 4) for t in seg_beats] + [round(seg_end, 4)]
                box["beat_x"] = [
                    round(bx + BAR_INNER_PAD + (k + SLOT_X_OFFSET / 4.0) * beat_w, 2) for k in range(bpb + 1)
                ]
            bars_meta.append(box)

        systems_payload.append(
            {
                "index": sys_idx,
                "viewbox_w": W,
                "viewbox_h": 156 if any(b.get("tempo") for b in sys_items) else 138,
                "svg": render_system(
                    sys_items,
                    time_sig=score.meta.time_signature,
                    beats_per_bar=score.meta.beats_per_bar,
                    is_first_system=is_first,
                    width=W,
                ),
                "bars": bars_meta,
            }
        )

    return {
        "total_bars": score.meta.total_bars,
        "legend_svg": render_legend_svg(),
        "systems": systems_payload,
    }


def _section_note_cell(s) -> str:
    if s.note and s.name and s.name not in s.note:
        return f"{s.name} · {s.note}"
    return s.note or s.name


def _render_section_rows_html(sections: list) -> str:
    return "\n".join(
        f"<tr>"
        f"<td><span class='sec-pill' style='background:{_section_pill_color(s.code)}'>{html.escape(s.code)}</span></td>"
        f"<td class='mono'>{_fmt_time(s.start_sec)} – {_fmt_time(s.end_sec)}</td>"
        f"<td class='mono'>{s.start_bar} – {s.end_bar}</td>"
        f"<td class='center bold'>{s.end_bar - s.start_bar + 1}</td>"
        f"<td class='mono center'>{display_bpm(s.avg_bpm)}</td>"
        f"<td class='center italic'>{html.escape(s.dynamics)}</td>"
        f"<td>{html.escape(s.primary_cymbal)}</td>"
        f"<td>{html.escape(_section_note_cell(s))}</td>"
        f"</tr>"
        for s in sections
    )


def _render_section_table_html(sections: list) -> str:
    rows = _render_section_rows_html(sections)
    return f"""
  <table class="sec-table">
    <thead>
      <tr>
        <th style="width:12%">段落</th>
        <th style="width:13%">時間區間</th>
        <th style="width:11%">小節編號</th>
        <th style="width:6%" class="center">小節數</th>
        <th style="width:6%" class="center">BPM</th>
        <th style="width:8%" class="center">力度</th>
        <th style="width:16%">主要鈸面 / 節奏</th>
        <th style="width:28%">編曲特色與關鍵鼓點</th>
      </tr>
    </thead>
    <tbody>
      {rows}
    </tbody>
  </table>
"""


def render_score_html(score: ScoreDocument) -> str:
    """Render complete HTML document with vector SVG drum notation pages."""
    items = _build_display_items(score)
    _, sys_pages = _pack_systems_and_pages(items)
    has_sec_p2 = len(score.sections) > 20
    front_pages = 2 if has_sec_p2 else 1
    total_pages = front_pages + len(sys_pages)

    meta = score.meta
    title_esc = html.escape(meta.title)
    dur_str = _fmt_time(meta.duration_sec)
    bpm_lo, bpm_hi = meta.bpm_range
    engine_label = (
        "Demucs + DrumSep + BeatThis + ADTOF AI 採譜"
        if "ADTOF" in meta.models_used.get("drum_transcriber", "")
        else "Demucs + DrumSep + BeatThis AI 採譜"
    )

    review_bars = [b for b in score.bars if b.needs_review]
    review_summary = (
        ", ".join(f"Bar {b.bar} ({b.review_reason})" for b in review_bars[:8])
        + (" 等" if len(review_bars) > 8 else "")
        if review_bars
        else "無高風險過門標記"
    )
    half_time_secs = [s for s in score.sections if s.feel == "half_time"]
    ht_summary = (
        "、".join(f"[{s.code}] Bar {s.start_bar}–{s.end_bar}" for s in half_time_secs)
        if half_time_secs
        else "全曲以標準 2/4 拍主律動為主"
    )
    rc_bars = [
        b.bar
        for b in score.bars
        if any(e.v == "RC" for sl in b.grid_16 for e in sl)
        or any(e.v == "RC" for tg in b.tuplets for sl in tg.hits for e in sl)
    ]
    rc_summary = (
        "、".join(f"Bar {bn}" for bn in rc_bars)
        if rc_bars
        else "無顯著鈸滾奏漸強"
    )
    crash_bars = [
        b.bar
        for b in score.bars
        if sum(1 for sl in b.grid_16 for e in sl if e.v in ("CR", "CR2")) >= 3
        or any(e.v == "CR2" for sl in b.grid_16 for e in sl)
    ]
    crash_summary = (
        "、".join(f"Bar {bn}" for bn in crash_bars[:8]) + (" 等" if len(crash_bars) > 8 else "")
        if crash_bars
        else "段落起始重音 Crash"
    )

    sec_p1 = score.sections[:18] if has_sec_p2 else score.sections
    sec_p2 = score.sections[18:] if has_sec_p2 else []
    table_p1_html = _render_section_table_html(sec_p1)
    table_p2_html = _render_section_table_html(sec_p2) if has_sec_p2 else ""

    score_pages_html: list[str] = []
    for p_offset, page_systems in enumerate(sys_pages):
        p_num = p_offset + 1 + front_pages
        first_bar = page_systems[0][0]["bar"]
        last_item = page_systems[-1][-1]
        last_bar = last_item.get("bar_end", last_item["bar"])
        svgs = "\n".join(
            render_system(
                sys_items,
                time_sig=meta.time_signature,
                beats_per_bar=meta.beats_per_bar,
                is_first_system=(p_offset == 0 and sys_idx == 0),
            )
            for sys_idx, sys_items in enumerate(page_systems)
        )

        extra_box = ""
        if p_num == total_pages:
            extra_box = f"""
            <div class="callout-grid">
              <div class="callout-card">
                <h3>🎯 節奏感受與鈸組／過門速查</h3>
                <ul>
                  <li><strong>Half-Time 半拍感段落：</strong>{html.escape(ht_summary)}</li>
                  <li><strong>Crash Roll (Roll Cym 鈸滾奏)：</strong>{html.escape(rc_summary)}；<strong>Crash Wash / 強音收尾：</strong>{html.escape(crash_summary)}</li>
                  <li><strong>建議優先覆核小節（橘點標記）：</strong>{html.escape(review_summary)}</li>
                </ul>
              </div>
              <div class="callout-card">
                <h3>🥁 速度與記譜摘要</h3>
                <ul>
                  <li><strong>中位速度：</strong>{display_bpm(meta.primary_bpm)} BPM（{html.escape(meta.time_signature)}），雙倍參考 {display_bpm(meta.double_time_bpm)} BPM。</li>
                  <li><strong>速度曲線（? 待覆核）：</strong>{display_bpm(bpm_lo)} – {display_bpm(bpm_hi)} BPM，全曲 {meta.total_bars} 小節（實際演奏 {meta.active_drum_bars} 小節）。</li>
                </ul>
              </div>
            </div>
            """

        score_pages_html.append(
            f"""
            <section class="page">
              <div class="page-header">
                <div class="ph-left"><strong>{title_esc}</strong> — 爵士鼓完整採譜</div>
                <div class="ph-right">中位 {display_bpm(meta.primary_bpm)} BPM ({html.escape(meta.time_signature)}) &nbsp;|&nbsp; 第 {first_bar}–{last_bar} 小節</div>
              </div>
              <div class="systems-wrap{' compact-wrap' if p_num == total_pages else ''}">
                {svgs}
              </div>
              {extra_box}
              <div class="page-footer">
                <span>AI 分軌採譜引擎自動產生 • 全曲 {meta.total_bars} 小節 (鼓組 {meta.active_drum_bars} 小節)</span>
                <span>Page {p_num} / {total_pages}</span>
              </div>
            </section>
            """
        )

    n_secs = len(score.sections)
    if n_secs > 14 and not has_sec_p2:
        table_pad = "2.5px 5px"
        table_font = "8.3px"
    elif n_secs > 10:
        table_pad = "3.5px 6px"
        table_font = "9px"
    else:
        table_pad = "5px 6px"
        table_font = "9px"
    anacrusis_note = f"含前奏 {meta.anacrusis_beats} 拍弱起" if meta.anacrusis_beats > 0 else "正拍起奏"

    legend_and_summary_html = f"""
  <h2 class="sec-title">二、標準五線爵士鼓譜記譜圖例 (Standard Drum Kit Notation Legend)</h2>
  <div class="legend-box">
    {render_legend_svg()}
    <div class="legend-note">
      <span>● <strong>分聲部記譜規則：</strong>上符幹 ＝ 鈸組、小鼓與桶鼓 (青綠色音符頭為 Tone 1 / Tone 2 / Floor Tone)；下符幹 ＝ 大鼓 (Kick) 與踩鈸 (HF)。</span>
      <span>● <strong>特殊記號：</strong><code>○</code> 開鈸 Open HH &nbsp;|&nbsp; <code>◆</code> Ride Bell &nbsp;|&nbsp; <code>///</code> Crash Roll (Roll Cym 鈸滾奏) &nbsp;|&nbsp; <code>&gt;</code> 重音/邊擊 &nbsp;|&nbsp; <code>(●)</code> 鬼音 &nbsp;|&nbsp; <code>── 3 / 6 ──</code> 連音 &nbsp;|&nbsp; 橘點 ● 表示覆核過門</span>
    </div>
  </div>

  <h2 class="sec-title">三、全曲節奏架構與校準摘要 (Groove &amp; Review Summary)</h2>
  <div class="tempo-bar">
    <strong>1. 半拍空間感 (Half-Time) 段落：</strong>{html.escape(ht_summary)} &nbsp;|&nbsp; <strong>Crash Roll (鈸滾奏)：</strong>{html.escape(rc_summary)} &nbsp;|&nbsp; <strong>Crash Wash / 收尾：</strong>{html.escape(crash_summary)}。<br/>
    <strong>2. 建議優先覆核過門小節：</strong>{html.escape(review_summary)}。
  </div>
"""

    sec_p2_page_html = ""
    if has_sec_p2:
        sec_p2_page_html = f"""
<section class="page">
  <div class="page-header">
    <div class="ph-left"><strong>{title_esc}</strong> — 段落結構表（續）與記譜說明</div>
    <div class="ph-right">第 19–{n_secs} 段 &nbsp;|&nbsp; 共 {meta.total_bars} 小節</div>
  </div>
  <h2 class="sec-title">一（續）、全曲段落與小節結構分析 (Song Structure &amp; Bar Map)</h2>
  {table_p2_html}
  {legend_and_summary_html}
  <div class="page-footer">
    <span>{title_esc} — 爵士鼓分析與完整五線鼓譜</span>
    <span>Page 2 / {total_pages}</span>
  </div>
</section>
"""

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8"/>
<title>{title_esc} — 爵士鼓譜與全曲結構分析</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 10mm 11mm 10mm 11mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 0;
    font-family: "PingFang TC", "Noto Sans TC", "Heiti TC", -apple-system, sans-serif;
    color: #0f172a;
    background: #fff;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .page {{
    page-break-after: always;
    position: relative;
    min-height: 274mm;
    display: flex;
    flex-direction: column;
  }}
  .page:last-child {{ page-break-after: auto; }}

  .hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0f4c5c 100%);
    color: #fff;
    padding: 15px 22px;
    border-radius: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 11px;
  }}
  .hero h1 {{ margin: 0 0 4px 0; font-size: 22px; letter-spacing: 0.5px; }}
  .hero .sub {{ font-size: 11px; color: #cbd5e1; }}
  .hero-badge {{
    text-align: right;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.22);
    padding: 8px 14px;
    border-radius: 8px;
  }}
  .hero-badge .bpm {{
    font-size: 20px; font-weight: 800; color: #38bdf8;
    line-height: 1.15; white-space: nowrap;
  }}
  .hero-badge .bpm-sub {{ font-size: 10px; color: #e2e8f0; }}

  .kpi-grid {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 9px; margin-bottom: 10px;
  }}
  .kpi {{
    border: 1px solid #e2e8f0; background: #f8fafc; border-radius: 8px; padding: 8px 11px;
  }}
  .kpi .k-label {{ font-size: 9.5px; color: #64748b; font-weight: 600; margin-bottom: 2px; }}
  .kpi .k-val {{ font-size: 14.5px; font-weight: 800; color: #0f172a; }}
  .kpi .k-note {{ font-size: 8.5px; color: #475569; margin-top: 2px; }}

  h2.sec-title {{
    font-size: 12.5px; font-weight: 800; color: #0f172a;
    border-left: 4px solid #0284c7; padding-left: 8px; margin: 8px 0 6px 0;
  }}

  table.sec-table {{ width: 100%; border-collapse: collapse; font-size: {table_font}; margin-bottom: 8px; }}
  table.sec-table th {{ background: #1e293b; color: #fff; padding: 5px 6px; text-align: left; font-weight: 700; font-size: 8.8px; }}
  table.sec-table td {{ border-bottom: 1px solid #e2e8f0; padding: {table_pad}; vertical-align: middle; line-height: 1.3; }}
  table.sec-table tr:nth-child(even) td {{ background: #f8fafc; }}
  .sec-pill {{
    display: inline-block; background: #0f172a; color: #fff; font-weight: 700;
    font-size: 8.5px; padding: 1.5px 6px; border-radius: 4px; min-width: 34px; text-align: center;
    white-space: nowrap;
  }}
  .mono {{ font-family: "SF Mono", Menlo, monospace; font-size: 8.5px; }}
  .center {{ text-align: center; }}
  .bold {{ font-weight: 700; }}
  .italic {{ font-style: italic; font-family: Georgia, serif; color: #1e3a8a; font-weight: 700; }}

  .legend-box {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 6px 8px 5px 8px; background: #ffffff; margin-bottom: 8px; }}
  .legend-note {{
    font-size: 8.4px; color: #475569; margin-top: 4px; line-height: 1.45;
    display: flex; flex-direction: column; gap: 2px;
  }}
  .tempo-bar {{
    border: 1px solid #e2e8f0; border-radius: 8px; padding: 7px 12px; background: #f8fafc;
    font-size: 9px; line-height: 1.45;
  }}

  .page-header {{
    display: flex; justify-content: space-between; align-items: baseline;
    border-bottom: 2px solid #0f172a; padding-bottom: 5px; margin-bottom: 8px;
    font-size: 10px; color: #334155;
  }}
  .ph-left {{ font-size: 11px; color: #0f172a; }}
  .systems-wrap {{
    flex: 1; display: flex; flex-direction: column; justify-content: space-between; padding: 4px 0 8px 0;
  }}
  .systems-wrap.compact-wrap {{
    flex: 0 0 auto; gap: 6px; padding: 2px 0 4px 0;
  }}
  .staff-svg {{ display: block; width: 100%; height: auto; overflow: visible; }}

  .callout-grid {{ display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 10px; margin-top: 8px; }}
  .callout-card {{
    border: 1px solid #cbd5e1; border-radius: 8px; padding: 8px 11px; background: #f8fafc;
    font-size: 8.6px; line-height: 1.4;
  }}
  .callout-card h3 {{ margin: 0 0 4px 0; font-size: 10.2px; color: #0f172a; }}
  .callout-card ul {{ margin: 0; padding-left: 15px; }}
  .callout-card li {{ margin-bottom: 3px; }}

  .page-footer {{
    margin-top: auto; padding-top: 6px; border-top: 1px solid #e2e8f0;
    display: flex; justify-content: space-between; font-size: 8.5px; color: #64748b;
  }}
</style>
</head>
<body>

<section class="page">
  <div class="hero">
    <div>
      <h1>{title_esc} — 爵士鼓譜與全曲結構分析</h1>
      <div class="sub">來源檔案：{html.escape(meta.source_file)} &nbsp;•&nbsp; 曲長：{dur_str} ({meta.duration_sec:.1f} 秒) &nbsp;•&nbsp; {engine_label}</div>
    </div>
    <div class="hero-badge">
      <div class="bpm">中位 {display_bpm(meta.primary_bpm)} BPM</div>
      <div class="bpm-sub">{html.escape(meta.time_signature)} 拍（雙倍參考 {display_bpm(meta.double_time_bpm)} BPM）</div>
    </div>
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="k-label">速度區間 (BPM Curve)</div>
      <div class="k-val">{display_bpm(bpm_lo)} → {display_bpm(bpm_hi)}</div>
      <div class="k-note">中位速度 {display_bpm(meta.primary_bpm)} BPM</div>
    </div>
    <div class="kpi">
      <div class="k-label">全曲總小節數</div>
      <div class="k-val">{meta.total_bars} 小節</div>
      <div class="k-note">{html.escape(anacrusis_note)}</div>
    </div>
    <div class="kpi">
      <div class="k-label">鼓組演奏小節</div>
      <div class="k-val">{meta.active_drum_bars} 小節</div>
      <div class="k-note">含休止與自動段落對齊</div>
    </div>
    <div class="kpi">
      <div class="k-label">涵蓋鼓組聲部</div>
      <div class="k-val">全套 9+ 聲部</div>
      <div class="k-note">HH, 大小鼓, T1/T2/FT, Ride/Bell, Crash/Roll</div>
    </div>
  </div>

  <h2 class="sec-title">一、全曲段落與小節結構分析 (Song Structure &amp; Bar Map)</h2>
  {table_p1_html}

  {"" if has_sec_p2 else legend_and_summary_html}

  <div class="page-footer">
    <span>{title_esc} — 爵士鼓分析與完整五線鼓譜</span>
    <span>Page 1 / {total_pages}</span>
  </div>
</section>

{sec_p2_page_html}{"".join(score_pages_html)}

</body>
</html>
"""


def export_pdf(
    score: ScoreDocument,
    exports_dir: Path,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> Path:
    """Write drum_score.html and render vector A4 drum_score.pdf via Chrome Headless."""
    exports_dir = Path(exports_dir)
    exports_dir.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb("Stage 5: 正在排版向量五線鼓譜 HTML/SVG...", 0.35)

    html_content = render_score_html(score)
    html_path = exports_dir / "drum_score.html"
    html_path.write_text(html_content, encoding="utf-8")

    pdf_path = exports_dir / "drum_score.pdf"
    if progress_cb:
        progress_cb("Stage 5: 正在透過 Google Chrome Headless 輸出高解析 A4 PDF...", 0.7)

    cmd = [
        CHROME_PATH,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        f"file://{html_path}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not pdf_path.exists() or pdf_path.stat().st_size < 4096:
        raise RuntimeError(f"Chrome headless PDF failed: {proc.stderr}")

    if progress_cb:
        progress_cb("Stage 5 完成：已產出向量五線鼓譜 PDF", 1.0)
    return pdf_path
