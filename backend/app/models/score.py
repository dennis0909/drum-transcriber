"""Unified Pydantic v2 schema for drum transcription scores."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

VOICE_CODES: tuple[str, ...] = (
    "CR2",
    "CR",
    "RC",
    "HH",
    "HO",
    "HS",
    "HF",
    "RD",
    "RB",
    "T1",
    "T2",
    "SD",
    "SR",
    "SG",
    "FT",
    "BD",
)

VoiceCode = Literal[
    "CR2",
    "CR",
    "RC",
    "HH",
    "HO",
    "HS",
    "HF",
    "RD",
    "RB",
    "T1",
    "T2",
    "SD",
    "SR",
    "SG",
    "FT",
    "BD",
]

UPPER_VOICES: frozenset[str] = frozenset(
    {"CR2", "CR", "RC", "HH", "HO", "HS", "RD", "RB", "T1", "T2", "SD", "SG", "SR", "FT"}
)
LOWER_VOICES: frozenset[str] = frozenset({"BD", "HF"})


class HitEvent(BaseModel):
    """Single drum or cymbal strike event."""

    v: VoiceCode
    vel: int = Field(ge=1, le=127)
    time_sec: Optional[float] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class TupletGroup(BaseModel):
    """Triplet (3), sextuplet (6), or 32nd-note (8) subdivision within a single beat."""

    beat: int = Field(ge=0)
    division: Literal[3, 6, 8]
    hits: list[list[HitEvent]]


class TempoEdit(BaseModel):
    kind: Literal["step", "accel", "rit", "return", "hide"]
    beat: int = Field(default=1, ge=1)
    bpm: Optional[float] = Field(default=None, ge=20, le=400, allow_inf_nan=False)


class TempoMark(BaseModel):
    kind: Literal["start", "step", "accel", "rit", "return"]
    beat: int = Field(default=1, ge=1)
    bpm: float = Field(gt=0, allow_inf_nan=False)
    source: Literal["auto", "review", "manual"] = "auto"


class BarData(BaseModel):
    """Single musical bar containing quantized hits, tuplets, and metadata."""

    bar: int = Field(ge=1)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    beat_times: list[float]
    local_bpm: float = Field(gt=0.0)
    is_tacet: bool = False
    feel: Literal["standard", "half_time", "tacet"] = "standard"
    dynamics: str = "mf"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    needs_review: bool = False
    review_reason: str = ""
    grid_16: list[list[HitEvent]] = Field(default_factory=lambda: [[] for _ in range(16)])
    tuplets: list[TupletGroup] = Field(default_factory=list)
    cue: str = ""
    section_code: Optional[str] = None
    tempo_mark: Optional[TempoMark] = None
    tempo_edit: Optional[TempoEdit] = None
    original_beats: Optional[list[float]] = None


class SectionInfo(BaseModel):
    """Structural section metadata aligned to bar boundaries."""

    id: str
    code: str
    name: str
    start_bar: int = Field(ge=1)
    end_bar: int = Field(ge=1)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    avg_bpm: float = Field(gt=0.0)
    feel: str = "standard"
    dynamics: str = "mf"
    primary_cymbal: str = "Closed HH"
    note: str = ""


class BeatPoint(BaseModel):
    """Individual tracked beat or downbeat timestamp."""

    bar: int = Field(ge=1)
    beat: int = Field(ge=1)
    time_sec: float = Field(ge=0.0)
    is_downbeat: bool = False
    local_bpm: float = Field(gt=0.0)


class ScoreMeta(BaseModel):
    """Top-level metadata describing the transcribed song."""

    title: str
    source_file: str
    duration_sec: float = Field(gt=0.0)
    time_signature: str = "4/4"
    beats_per_bar: int = Field(default=4, ge=1)
    primary_bpm: float = Field(gt=0.0)
    double_time_bpm: float = Field(gt=0.0)
    bpm_range: tuple[float, float]
    total_bars: int = Field(ge=1)
    active_drum_bars: int = Field(ge=0)
    anacrusis_beats: int = Field(default=0, ge=0)
    drum_kit: str = "black_pearl"
    models_used: dict[str, str] = Field(default_factory=dict)


class ScoreDocument(BaseModel):
    """Complete drum transcription document serving as single source of truth."""

    schema_version: str = "1.0"
    meta: ScoreMeta
    beats: list[BeatPoint]
    sections: list[SectionInfo]
    bars: list[BarData]
    exports: dict[str, str] = Field(default_factory=dict)
