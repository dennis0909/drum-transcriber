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
        "voice": {"type": "string", "enum": ["BD", "SD", "HH", "HF", "CR", "RD", "T1", "T2", "FT"]},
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
