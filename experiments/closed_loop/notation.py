"""Channel notation profiles (profiles/<name>.yaml): data only, shared by both OMR engines and expand."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from common import CLOSED_LOOP_DIR, WORK_DIR

PROFILES_DIR = CLOSED_LOOP_DIR / "profiles"
_STEP_IDX = {n: i for i, n in enumerate("CDEFGAB")}


def _diatonic(step: str) -> int:
    return int(step[-1]) * 7 + _STEP_IDX[step[0]]


def pitch_position(step: str) -> int:
    """Audiveris pitch-position: 0 = middle line, positive downwards. Bottom line E4 = +4."""
    return 4 - (_diatonic(step) - _diatonic("E4"))


def load_profile(name: str) -> dict[str, Any]:
    return yaml.safe_load((PROFILES_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def all_profiles() -> dict[str, dict[str, Any]]:
    return {p.stem: load_profile(p.stem) for p in sorted(PROFILES_DIR.glob("*.yaml"))}


def video_channel(video_id: str) -> str | None:
    meta = (json.loads((WORK_DIR / video_id / "manifest.json").read_text(encoding="utf-8")).get("meta") or {})
    if meta.get("channel"):
        return meta["channel"]
    cand = CLOSED_LOOP_DIR / "reports" / "candidates.json"
    if cand.exists():
        for c in json.loads(cand.read_text(encoding="utf-8")).get("candidates", []):
            if c["id"] == video_id:
                return c.get("channel")
    return None


def profile_for_video(video_id: str, override: str | None = None) -> dict[str, Any]:
    if override:
        return load_profile(override)
    ch = video_channel(video_id)
    for prof in all_profiles().values():
        if ch in prof.get("channels", []):
            return prof
    raise KeyError(f"no profile for channel {ch!r} (video {video_id}); add profiles/<name>.yaml or pass --profile")


def drum_set_xml(profile: dict[str, Any]) -> str:
    """Audiveris user drum-set.xml generated from the profile (5-line staff entries only)."""
    rows = []
    for v, a in profile["audiveris"].items():
        if v == "SG":
            continue
        pos = pitch_position(profile["voices"][v]["step"])
        rows.append(f'    <entry pitch-position="{pos}" motif="{a["motif"]}" sound="{a["sound"]}"/>')
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<drum-set>\n  <staff line-count="5">\n'
            + "\n".join(rows) + "\n  </staff>\n</drum-set>\n")


def prompt_text(profile: dict[str, Any]) -> str:
    """Notation key sent to engine A, rendered from the profile."""
    lines = ["Staff: five lines, bottom line E4, top line F5; spaces F4, A4, C5, E5. Voice names and their notation:"]
    for v, d in profile["voices"].items():
        extra = ", notehead in parentheses (ghost)" if d.get("parenthesized") else ""
        lines.append(f"- {v}: {d['head']} head at {d['step']}{extra}")
    lines.append("- Hat articulation marks above a hat head: " + ", ".join(f'"{m}" = {v}' for m, v in profile["hat_marks"].items())
                 + ". Use voice HH with marks [\"o\"], [\"+\"] or [\"half\"] (for the circled plus); never guess a mark that is not printed.")
    for text, d in (profile.get("text_directions") or {}).items():
        lines.append(f'- Text "{text}" is a direction: report it verbatim in the bar\'s "text" list; do not apply it yourself.')
    for k, v in profile["repeats"].items():
        lines.append(f"- Repeat/rest kind {k}: {v}")
    if profile.get("bar_numbers"):
        lines.append("- Bar numbers are printed at each system start; report them in bar_number where visible.")
    if profile.get("section_labels"):
        lines.append(f"- Section labels: {profile['section_labels']}; report in section_label.")
    lines.extend(f"- Ignore: {x}" for x in profile.get("ignore", []))
    return "\n".join(lines)
