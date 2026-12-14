"""Shared per-bar OMR schema (engines A and D), JSON-schema for structured output, consistency checks."""
from __future__ import annotations

from fractions import Fraction
from typing import Any

SCHEMA_VERSION = "1"
KINDS = ["notes", "rest", "repeat1", "repeat2", "multirest"]
FLAGS = ["repeat_start", "repeat_end", "ending_1", "ending_2", "ds", "dc", "coda", "segno", "fine"]
SLOTS_PER_BAR = 16

_EVENT = {
    "type": "object",
    "properties": {
        "voice": {"type": "string", "enum": ["BD", "SD", "HH", "HF", "HX", "CR", "RD", "T1", "T2", "FT"]},
        "slot": {"type": "string"},
        "marks": {"type": "array", "items": {"type": "string", "enum": ["ghost", "o", "+", "half"]}},
        "tuplet": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
    },
    "required": ["voice", "slot", "marks", "tuplet"],
    "additionalProperties": False,
}
_BAR = {
    "type": "object",
    "properties": {
        "index": {"type": "integer"},
        "kind": {"type": "string", "enum": KINDS},
        "multirest_count": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "repeat2_counter": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "text": {"type": "array", "items": {"type": "string"}},
        "section_label": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "bar_number": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "flags": {"type": "array", "items": {"type": "string", "enum": FLAGS}},
        "events": {"type": "array", "items": _EVENT},
        "uncertain": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["index", "kind", "multirest_count", "repeat2_counter", "text", "section_label", "bar_number", "flags", "events", "uncertain"],
    "additionalProperties": False,
}
JSON_SCHEMA = {
    "type": "object",
    "properties": {"bars": {"type": "array", "items": _BAR}},
    "required": ["bars"],
    "additionalProperties": False,
}


# Per-engine capability declaration (never per song).
# Engines with hat_articulation=False emit upper hats as HX (unknown articulation).
ENGINE_CAPABILITIES: dict[str, dict[str, bool]] = {
    "D": {"hat_articulation": False, "ghost_notes": False, "text_directions": False},
    "D_noclean": {"hat_articulation": False, "ghost_notes": False, "text_directions": False},
    "audiveris": {"hat_articulation": False, "ghost_notes": False, "text_directions": False},
    "A": {"hat_articulation": True, "ghost_notes": True, "text_directions": True},
    "gold": {"hat_articulation": True, "ghost_notes": True, "text_directions": True},
}


def engine_capabilities(engine: str) -> dict[str, bool]:
    """Return declared capability flags for an OMR engine name (exact match or prefix)."""
    if engine in ENGINE_CAPABILITIES:
        return dict(ENGINE_CAPABILITIES[engine])
    prefix = engine.split("_", 1)[0]
    if prefix in ENGINE_CAPABILITIES:
        return dict(ENGINE_CAPABILITIES[prefix])
    # Conservative default for unknown engines
    return {"hat_articulation": True, "ghost_notes": True, "text_directions": True}


def parse_slot(s: Any) -> Fraction | None:
    try:
        return Fraction(str(s))
    except (ValueError, ZeroDivisionError):
        return None


def check_bar(bar: dict[str, Any], bar_slots: int = SLOTS_PER_BAR, durations: dict[str, Fraction] | None = None) -> list[str]:
    """Consistency flags for one bar. `durations` = per-voice summed duration in slots (Audiveris only)."""
    flags: list[str] = []
    seen: set[tuple[str, Fraction]] = set()
    for e in bar.get("events", []):
        sl = parse_slot(e.get("slot"))
        if sl is None or not (0 <= sl < bar_slots):
            flags.append(f"slot_out_of_range:{e.get('voice')}@{e.get('slot')}")
            continue
        key = (e["voice"], sl)
        if key in seen:
            flags.append(f"duplicate:{e['voice']}@{sl}")
        seen.add(key)
    if durations:
        for v, d in durations.items():
            if d != bar_slots:
                flags.append(f"duration_sum:{v}={d}")
    if bar.get("uncertain"):
        flags.append("engine_uncertain")
    return flags


def sanitize_bar_events(bar: dict[str, Any], bar_slots: int = SLOTS_PER_BAR) -> dict[str, int]:
    """Drop events with slot outside [0, bar_slots) and dedupe (voice, slot) in-place.

    Returns counts: {"out_of_range": int, "duplicate": int, "total": int}.
    Call check_bar() BEFORE calling this if you want consistency flags recorded.
    """
    cleaned: list[dict[str, Any]] = []
    seen: set[tuple[str, Fraction]] = set()
    dropped_oor = 0
    dropped_dup = 0
    for e in bar.get("events", []):
        sl = parse_slot(e.get("slot"))
        if sl is None or not (0 <= sl < bar_slots):
            dropped_oor += 1
            continue
        key = (e["voice"], sl)
        if key in seen:
            dropped_dup += 1
            continue
        seen.add(key)
        cleaned.append(e)
    bar["events"] = cleaned
    return {"out_of_range": dropped_oor, "duplicate": dropped_dup, "total": dropped_oor + dropped_dup}
