"""Expand per-page OMR bars (schema.py) into a linear bar list with absolute events.

Handles %, two-bar repeats, multirest, rests and profile text directions. Repeat barlines with endings and
D.S./D.C./Coda are flagged only (manual handling). Writes work/<id>/reference.json via `write_reference`.
"""
from __future__ import annotations

import copy
import statistics
from fractions import Fraction
from typing import Any

from schema import SLOTS_PER_BAR, check_bar, engine_capabilities, parse_slot

MANUAL_FLAGS = {"repeat_start", "repeat_end", "ending_1", "ending_2", "ds", "dc", "coda", "segno", "fine"}
SANITY_LO, SANITY_HI = 0.8, 1.25


def resolve_voice(ev: dict[str, Any], profile: dict[str, Any], hat_articulation: bool = True) -> str:
    """Engine event (voice + marks) -> gold voice name (SG, HH/HHh/HO/HX)."""
    v, marks = ev["voice"], ev.get("marks") or []
    if v == "SD" and "ghost" in marks:
        return "SG"
    if v == "HX":
        return "HX"
    if v in profile["hat_voices"]:
        if not hat_articulation:
            return "HX"
        for m in marks:
            mapped = {"o": "o", "+": "+", "half": "⊕"}.get(m, m)
            if mapped in profile["hat_marks"]:
                return profile["hat_marks"][mapped]
        return v
    return v


def _norm_text(t: str) -> str:
    return " ".join(t.upper().replace(".", "").split())


def _directions_in(bar: dict[str, Any], profile: dict[str, Any]) -> list[str]:
    texts = {_norm_text(t) for t in bar.get("text") or []}
    return [k for k in (profile.get("text_directions") or {}) if _norm_text(k) in texts]


def expand(pages: list[dict[str, Any]], profile: dict[str, Any], source: str = "omr") -> dict[str, Any]:
    """pages: [{page, bars:[schema bars], duration_s?}]. Returns {bars, pages, flags}."""
    caps = engine_capabilities(source)
    hat_art = caps.get("hat_articulation", True)
    linear: list[dict[str, Any]] = []
    flags: list[str] = []
    active: dict[str, Any] | None = None  # active text direction {from,to,until_mark}
    page_stats = []

    for pg in pages:
        first_linear = len(linear)
        pg_dropped_oor = 0
        pg_dropped_dup = 0
        for bar in pg["bars"]:
            kind = bar["kind"]
            bflags = list(bar.get("flags") or [])
            manual = [f for f in bflags if f in MANUAL_FLAGS]
            if manual:
                flags.append(f"page {pg['page']} bar {bar['index']}: needs manual handling {manual}")
            if caps.get("text_directions", True):
                for d in _directions_in(bar, profile):
                    active = None if profile["text_directions"][d]["from"] == profile["text_directions"][d]["to"] else dict(profile["text_directions"][d])
            n_rep = max(1, int(bar.get("multirest_count") or 1)) if kind == "multirest" else 1
            for k in range(n_rep):
                if kind in ("rest", "multirest"):
                    events: list[dict[str, Any]] = []
                    conf_flags: list[str] = []
                elif kind in ("repeat1", "repeat2"):
                    back = 1 if kind == "repeat1" else 2
                    if len(linear) < back:
                        events, conf_flags = [], ["repeat_without_source"]
                    else:
                        events = copy.deepcopy(linear[-back]["events"])
                        conf_flags = [f"copied_from_bar_{linear[-back]['bar']}"]
                else:
                    events, conf_flags = [], check_bar(bar)
                    seen_ev: set[tuple[str, Fraction]] = set()
                    for e in bar["events"]:
                        sl = parse_slot(e["slot"])
                        if sl is None or not (0 <= sl < SLOTS_PER_BAR):
                            pg_dropped_oor += 1
                            continue
                        voice = resolve_voice(e, profile, hat_articulation=hat_art)
                        # Never apply hat text directions to HX (unknown articulation)
                        if active and voice != "HX" and voice == active["from"] and active["from"] != active["to"]:
                            if active.get("until_mark") and active["until_mark"] in _marks_as_symbols(e):
                                active = None
                            else:
                                voice = active["to"]
                        ev_key = (voice, sl)
                        if ev_key in seen_ev:
                            pg_dropped_dup += 1
                            continue
                        seen_ev.add(ev_key)
                        events.append({"slot": float(sl), "voice": voice})
                linear.append({
                    "bar": len(linear) + 1, "page": pg["page"], "kind": kind, "events": events,
                    "flags": conf_flags + manual, "bar_on_page": bar["index"],
                    "confidence": "low" if (conf_flags and not conf_flags[0].startswith("copied")) or bar.get("uncertain") or bar.get("low_confidence") else "high",
                    "source": source,
                })
        n_bars = len(linear) - first_linear
        dur = pg.get("duration_s")
        # Include upstream per-page dropped_events if provided (e.g. from omr_d.py)
        up_drop = pg.get("dropped_events") or {}
        page_stats.append({
            "page": pg["page"],
            "n_bars": n_bars,
            "first_bar": first_linear + 1,
            "duration_s": dur,
            "dropped_events": {
                "out_of_range": int(up_drop.get("out_of_range", 0)) + pg_dropped_oor,
                "duplicate": int(up_drop.get("duplicate", 0)) + pg_dropped_dup,
                "total": int(up_drop.get("total", 0)) + pg_dropped_oor + pg_dropped_dup,
            },
        })

    durs = [p["duration_s"] / p["n_bars"] for p in page_stats if p["duration_s"] and p["n_bars"]]
    bar_s = statistics.median(durs) if durs else None
    for p in page_stats:
        if bar_s and p["duration_s"] and p["n_bars"]:
            p["sanity_ratio"] = round(p["duration_s"] / (p["n_bars"] * bar_s), 3)
            p["sanity_flag"] = not (SANITY_LO <= p["sanity_ratio"] <= SANITY_HI)
            if p["sanity_flag"]:
                flags.append(f"page {p['page']}: duration ratio {p['sanity_ratio']} outside {SANITY_LO}-{SANITY_HI} (missed split or wrong bar count)")
    return {"bars": linear, "pages": page_stats, "bar_seconds_median": bar_s, "flags": flags, "source": source}


def _marks_as_symbols(e: dict[str, Any]) -> list[str]:
    return [{"o": "o", "+": "+", "half": "⊕"}.get(m, m) for m in e.get("marks") or []]


def gold_to_pages(video_id: str, durations: dict[int, float] | None = None) -> list[dict[str, Any]]:
    """Gold page structure in engine schema (bars already resolved: =N repeats and directions baked in)."""
    from gold import gold_pages

    out = []
    for i, g in enumerate(gold_pages(video_id)):
        bars = []
        for j, b in enumerate(g["bars"], 1):
            events = []
            for v, slots in b.items():
                for s in slots:
                    ev = {"voice": v, "slot": str(Fraction(s).limit_denominator(12)), "marks": [], "tuplet": None}
                    if v == "SG":
                        ev.update(voice="SD", marks=["ghost"])
                    elif v in ("HHh", "HO"):
                        ev.update(voice="HH", marks=["half" if v == "HHh" else "o"])
                    elif v == "HX":
                        ev["voice"] = "HX"
                    events.append(ev)
            bars.append({"index": j, "kind": "notes" if events else "rest", "multirest_count": None, "repeat2_counter": None,
                         "text": [], "section_label": None, "bar_number": None, "flags": [], "events": events, "uncertain": []})
        out.append({"page": i, "label": g["label"], "bars": bars, "duration_s": durations.get(i) if durations else None})
    return out
