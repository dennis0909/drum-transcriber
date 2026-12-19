"""End-to-end benchmark tests against 《向陽 x 森》 ground-truth characteristics."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

from app.models.score import ScoreDocument
from app.pipeline.diagnostics import (
    act_at,
    iter_events,
    load_activations,
    load_mix_activations,
    strong_disagreements,
    unevidenced_events,
    unison_offset_ms,
)
from app.pipeline.orchestrator import pipeline_revision
from app.pipeline.stage1_separate import CANONICAL_STEMS

PROJECT_DIR = Path(__file__).resolve().parents[2] / "data" / "benchmarks" / "xiangyang-sen"
PROJECT_LINK_DIR = Path(__file__).resolve().parents[2] / "data" / "benchmarks" / "link-song"
PROJECT_CRAZY_LOVER_DIR = Path(__file__).resolve().parents[2] / "data" / "benchmarks" / "link-song-fe01a4"
PROJECT_SICK_LOVE_DIR = Path(__file__).resolve().parents[2] / "data" / "benchmarks" / "link-song-b6bbf3"
BENCHMARK_DIRS = (PROJECT_DIR, PROJECT_LINK_DIR, PROJECT_CRAZY_LOVER_DIR, PROJECT_SICK_LOVE_DIR)


def _bar_tom_count(bar) -> int:
    c = sum(1 for slot in bar.grid_16 for ev in slot if ev.v in ("T1", "T2", "FT"))
    c += sum(1 for tg in bar.tuplets for slot in tg.hits for ev in slot if ev.v in ("T1", "T2", "FT"))
    return c


def _bars_overlapping(score: ScoreDocument, t0: float, t1: float):
    return [b for b in score.bars if b.end_sec > t0 and b.start_sec < t1]


@pytest.fixture(scope="module")
def score() -> ScoreDocument:
    score_path = PROJECT_DIR / "score.json"
    if not score_path.exists():
        pytest.skip("Benchmark output data/benchmarks/xiangyang-sen/score.json not generated yet.")
    return ScoreDocument.model_validate_json(score_path.read_text(encoding="utf-8"))


def test_stems_exist_and_non_silent() -> None:
    stems_dir = PROJECT_DIR / "stems"
    if not stems_dir.exists():
        pytest.skip("Benchmark stems not generated yet.")
    for name in CANONICAL_STEMS:
        p = stems_dir / f"{name}.wav"
        assert p.exists(), f"Missing stem {p}"
        data, sr = sf.read(str(p), dtype="float32")
        assert sr >= 44100
        rms = float(np.sqrt(np.mean(data ** 2)))
        assert rms > 1e-4, f"Stem {name} appears silent (rms={rms})"


def test_bpm_and_tempo_curve(score: ScoreDocument) -> None:
    assert abs(score.meta.primary_bpm - 86.5) <= 2.0, f"primary_bpm={score.meta.primary_bpm}"
    lo, hi = score.meta.bpm_range
    assert 82.0 <= lo <= 88.5
    assert 85.0 <= hi <= 92.0
    assert hi >= lo


def test_intro_outro_tacet_boundaries(score: ScoreDocument) -> None:
    active_bars = [b for b in score.bars if not b.is_tacet]
    assert len(active_bars) >= 45
    first_active = active_bars[0]
    last_active = active_bars[-1]
    assert 20.0 <= first_active.start_sec <= 25.5, f"first_active={first_active.start_sec}s"
    assert abs(last_active.start_sec - 179.4) <= 3.5, f"last_active={last_active.start_sec}s"


def test_half_time_vs_standard_groove(score: ScoreDocument) -> None:
    half_time_windows = [(24.0, 32.0), (140.0, 152.0), (162.0, 171.0)]
    ht_hits = 0
    for t0, t1 in half_time_windows:
        bars = [b for b in _bars_overlapping(score, t0, t1) if not b.is_tacet]
        if any(b.feel == "half_time" for b in bars):
            ht_hits += 1
    assert ht_hits >= 2, f"Expected >=2 half-time windows detected, got {ht_hits}"

    std_windows = [(46.0, 68.0), (74.0, 96.0), (118.0, 140.0)]
    for t0, t1 in std_windows:
        bars = [b for b in _bars_overlapping(score, t0, t1) if not b.is_tacet]
        std_count = sum(1 for b in bars if b.feel == "standard")
        assert std_count >= max(1, len(bars) // 2), f"Window {t0}-{t1}s not standard groove: {[b.feel for b in bars]}"


def test_zero_false_tom_pollution_and_real_fills(score: ScoreDocument) -> None:
    # Steady groove windows (approx Bars 17-19, 21-23, 27-29, 31-33)
    groove_windows = [(46.0, 54.0), (58.0, 64.5), (74.0, 82.0), (86.0, 93.0)]
    groove_tom_counts = []
    for t0, t1 in groove_windows:
        for b in _bars_overlapping(score, t0, t1):
            if not b.is_tacet:
                groove_tom_counts.append(_bar_tom_count(b))
    assert groove_tom_counts
    assert statistics.median(groove_tom_counts) == 0, f"False tom counts in groove: {groove_tom_counts}"

    # Real fill windows (~36s, ~66s, ~156s, ~177s)
    fill_windows = [(34.5, 38.5), (64.5, 68.5), (154.0, 159.0), (175.5, 179.5)]
    detected_fills = 0
    for t0, t1 in fill_windows:
        tot = sum(_bar_tom_count(b) for b in _bars_overlapping(score, t0, t1))
        if tot >= 1:
            detected_fills += 1
    assert detected_fills >= 3, f"Expected >=3 real fill windows with toms, got {detected_fills}"


def test_crash_and_crash_roll_detected(score: ScoreDocument) -> None:
    def _count_voice(bars, code):
        c = sum(1 for b in bars for s in b.grid_16 for ev in s if ev.v == code)
        c += sum(1 for b in bars for tg in b.tuplets for s in tg.hits for ev in s if ev.v == code)
        return c

    # Crash Roll (Roll Cym) detected in Bar 8 swell window (~20.5-24.0s)
    lead_bars = _bars_overlapping(score, 20.5, 24.0)
    assert _count_voice(lead_bars, "RC") >= 1, "Expected >=1 RC (Crash Roll) around Bar 8 swell"

    # Full-song Crash count restored
    total_cr = _count_voice(score.bars, "CR")
    assert total_cr >= 15, f"Expected >=15 CR hits across song, got {total_cr}"

    # Bar 9 entry crash, climax Crash Wash (170.5-179.0s), B62 Beat-1 cymbal, and Bar 65 finale
    assert _count_voice(_bars_overlapping(score, 23.5, 25.0), "CR") >= 1, "Missing Bar 9 entry Crash"
    # The climax (B62-B64) is a loud open hi-hat wash, not a crash wash: ADTOF hears HH (CY < 0.1) and the
    # crash stem sits ~16 dB below this song's real crashes there. Only the section-entry crash is real.
    climax = _bars_overlapping(score, 170.5, 179.0)
    assert _count_voice(climax, "CR") >= 1, "Missing climax entry Crash"
    assert _count_voice(climax, "HO") >= 20, "Missing climax open hi-hat wash"
    assert _count_voice(_bars_overlapping(score, 179.0, 182.5), "CR") >= 1, "Missing Bar 65 finale Crash"
    b62 = score.bars[61]
    assert any(
        e.v in ("CR", "HO", "HH") for e in b62.grid_16[0]
    ), f"Missing Bar 62 Beat-1 upper cymbal: {b62.grid_16[0]}"

    # Closed HH steady groove bars (Bar 28-29, 76.8-82.0s) should not be flooded with CR
    hh_bars = _bars_overlapping(score, 76.8, 82.0)
    for b in hh_bars:
        assert _count_voice([b], "CR") <= 1, f"Bar {b.bar} flooded with false CR"


def test_exports_exist_and_midi_duration(score: ScoreDocument) -> None:
    exports_dir = PROJECT_DIR / "exports"
    mid_path = exports_dir / "drums.mid"
    compare_mp3 = exports_dir / "compare_mix.mp3"
    backing_mp3 = exports_dir / "backing_plus_drums.mp3"
    pdf_path = exports_dir / "drum_score.pdf"

    for p in (mid_path, compare_mp3, backing_mp3, pdf_path):
        assert p.exists(), f"Missing export {p}"
        assert p.stat().st_size > 1024, f"Export {p} unexpectedly tiny"

    mid = mido.MidiFile(str(mid_path))
    assert abs(mid.length - score.meta.duration_sec) <= 1.5, (
        f"MIDI duration {mid.length:.2f}s != song {score.meta.duration_sec:.2f}s"
    )


def test_bar33_bar34_32nd_note_fill_and_ft_pitch(score: ScoreDocument) -> None:
    b33 = score.bars[32]
    b34 = score.bars[33]

    # Bar 33 Beat 4 keeps its 32nd-note double kick pickup rather than leaking into Bar 34 Beat 1
    b33_beat4 = next((t for t in b33.tuplets if t.beat == 3 and t.division == 8), None)
    assert b33_beat4 is not None, f"Bar 33 Beat 4 missing division=8 tuplets: {b33.tuplets}"
    assert any(e.v == "BD" for e in b33_beat4.hits[6]) and any(e.v == "BD" for e in b33_beat4.hits[7])

    # Bar 34 Beat 1 has no stolen Bar 33 kick at slot 0 and captures both rapid 32nd-note tom hits
    b34_beat1 = next((t for t in b34.tuplets if t.beat == 0 and t.division == 8), None)
    assert b34_beat1 is not None, f"Bar 34 Beat 1 missing division=8 rapid tom roll: {b34.tuplets}"
    assert not any(e.v == "BD" for e in b34_beat1.hits[0]), f"Bar 34 Beat 1 stole Bar 33 kick: {b34_beat1.hits[0]}"
    assert any(e.v in ("T1", "T2", "FT") for e in b34_beat1.hits[2])
    assert any(e.v in ("T1", "T2", "FT") for e in b34_beat1.hits[3])

    # Bar 34 Beat 2 captures the 32nd-note double kick (slots 6 and 7)
    b34_beat2 = next((t for t in b34.tuplets if t.beat == 1 and t.division == 8), None)
    assert b34_beat2 is not None, f"Bar 34 Beat 2 missing division=8 double kick: {b34.tuplets}"
    assert any(e.v == "BD" for e in b34_beat2.hits[6]) and any(e.v == "BD" for e in b34_beat2.hits[7])

    # Bar 34 Beat 3 'and' (slot 10) classifies Floor Tom as FT via subharmonic check
    assert any(e.v == "FT" for e in b34.grid_16[10]), f"Bar 34 s10 expected FT: {b34.grid_16[10]}"


@pytest.fixture(scope="module")
def score_link() -> ScoreDocument:
    score_path = PROJECT_LINK_DIR / "score.json"
    if not score_path.exists():
        pytest.skip("Benchmark output data/benchmarks/link-song/score.json not generated yet.")
    return ScoreDocument.model_validate_json(score_path.read_text(encoding="utf-8"))


def _count_voice(bars, code: str) -> int:
    c = sum(1 for b in bars for s in b.grid_16 for ev in s if ev.v == code)
    c += sum(1 for b in bars for tg in b.tuplets for s in tg.hits for ev in s if ev.v == code)
    return c


def test_link_bpm_sections_and_tuplets(score_link: ScoreDocument) -> None:
    assert 168.0 <= score_link.meta.primary_bpm <= 172.5
    assert "ADTOF" in score_link.meta.models_used.get("drum_transcriber", "")
    assert 8 <= len(score_link.sections) <= 20, f"sections={len(score_link.sections)}"
    letter_codes = [s.code for s in score_link.sections if s.code not in ("Intro", "Break", "Outro")]
    assert len(letter_codes) == len(set(letter_codes)), f"Duplicate section codes: {letter_codes}"
    six_tuplets = sum(1 for b in score_link.bars for t in b.tuplets if t.division == 6)
    assert six_tuplets <= 4, f"Too many false 6-tuplets: {six_tuplets}"


def test_link_clean_four_on_the_floor_kicks(score_link: ScoreDocument) -> None:
    # Bars 40-42 should have clean 4-on-the-floor quarter kicks without 0+1 decay stutters
    for b in score_link.bars[39:42]:
        bd_slots = [i for i, sl in enumerate(b.grid_16) if any(e.v == "BD" for e in sl)]
        for beat_slot in (0, 4, 8, 12):
            assert beat_slot in bd_slots, f"Bar {b.bar} missing beat kick at slot {beat_slot}: {bd_slots}"
        adj = sum(1 for i in bd_slots if (i + 1) in bd_slots)
        assert adj == 0, f"Bar {b.bar} has adjacent BD decay stutter: {bd_slots}"

    # Overall steady groove B3-B73 should have near-zero adjacent BD pairs
    adj_pairs = 0
    total_bd = 0
    for b in score_link.bars[2:73]:
        if b.is_tacet:
            continue
        bd_slots = [i for i, sl in enumerate(b.grid_16) if any(e.v == "BD" for e in sl)]
        total_bd += len(bd_slots)
        adj_pairs += sum(1 for i in bd_slots if (i + 1) in bd_slots)
    assert total_bd > 100
    assert (adj_pairs / total_bd) < 0.05, f"Too many adjacent BD stutters in B3-B73: {adj_pairs}/{total_bd}"


def test_link_verse_snare_hh_and_zero_false_crash(score_link: ScoreDocument) -> None:
    # Verse B28-B34: Beat 2 & 4 snare, consistent upper HH/HO, zero false CR on snare backbeats
    verse_bars = score_link.bars[27:34]
    hh_total = _count_voice(verse_bars, "HH") + _count_voice(verse_bars, "HO")
    assert hh_total >= 24, f"Too few HH/HO hits in Verse B28-B34: {hh_total}"
    for b in verse_bars:
        has_b2 = any(e.v in ("SD", "SR") for e in b.grid_16[4])
        has_b4 = any(e.v in ("SD", "SR") for e in b.grid_16[12])
        assert has_b2 and has_b4, f"Verse Bar {b.bar} missing 2/4 snare"
        for slot in (4, 12):
            assert not any(e.v == "CR" for e in b.grid_16[slot]), f"Verse Bar {b.bar} slot {slot} false CR"


def test_link_ride_isolation_and_zero_false_rc(score_link: ScoreDocument) -> None:
    # Zero false RD bleed in Verse B40-B42
    assert _count_voice(score_link.bars[39:42], "RD") == 0
    assert _count_voice(score_link.bars[39:42], "RB") == 0

    # Ride section B162-B168 must recover genuine RD/RB
    ride_total = _count_voice(score_link.bars[161:168], "RD") + _count_voice(score_link.bars[161:168], "RB")
    assert ride_total >= 8, f"Expected >=8 RD/RB in B162-B168, got {ride_total}"

    # Zero false RC (Crash Roll) in Intro B3-B17
    assert _count_voice(score_link.bars[2:17], "RC") == 0


def test_link_exports_and_midi_duration(score_link: ScoreDocument) -> None:
    exports_dir = PROJECT_LINK_DIR / "exports"
    mid_path = exports_dir / "drums.mid"
    for name in ("drums.mid", "compare_mix.mp3", "backing_plus_drums.mp3", "drum_score.pdf"):
        p = exports_dir / name
        assert p.exists(), f"Missing export {p}"
        assert p.stat().st_size > 1024, f"Export {p} unexpectedly tiny"
    mid = mido.MidiFile(str(mid_path))
    assert abs(mid.length - score_link.meta.duration_sec) <= 1.5


def test_link_beat1_and_chorus_wash_recovery(score_link: ScoreDocument) -> None:
    cym_voices = ("HH", "HO", "HF", "RD", "RB", "CR", "CR2", "RC")
    # B68-B71 Beat 1 upper cymbals & B178 Beat 1 kick should not fall into barline dead zone
    for bn in (68, 69, 70, 71):
        b = score_link.bars[bn - 1]
        assert any(e.v in cym_voices for e in b.grid_16[0]), f"Missing Beat-1 cymbal at Bar {bn}: {b.grid_16[0]}"

    b178 = score_link.bars[177]
    assert any(e.v == "BD" for e in b178.grid_16[0]), f"Missing Beat-1 Kick at Bar 178: {b178.grid_16[0]}"

    # Chorus B66-B73 & Verse B40-B43: quarter cymbals follow the strikes ADTOF hears. In the chorus beat 3
    # is usually silent (HH/CY < 0.07 under the ringing beat-1 crash), so pattern recovery must not fill it.
    act = load_activations(PROJECT_LINK_DIR)
    if act is None:
        pytest.skip("ADTOF activation cache missing for link-song")
    missed, invented = [], []
    for b in list(score_link.bars[65:73]) + list(score_link.bars[39:43]):
        for s in (0, 4, 8, 12):
            heard = max(act_at(act, b.beat_times[s // 4], 3), act_at(act, b.beat_times[s // 4], 4))
            has_cym = any(e.v in cym_voices for e in b.grid_16[s])
            if heard >= 0.3 and not has_cym:
                missed.append((b.bar, s, round(heard, 2)))
            if heard < 0.06 and has_cym:
                invented.append((b.bar, s, round(heard, 2)))
    assert not missed, f"Quarter cymbals ADTOF hears but the score dropped: {missed}"
    assert len(invented) <= 1, f"Quarter cymbals with no strike evidence: {invented}"

    chorus_odd_cym = sum(
        1
        for b in score_link.bars[65:80]
        for s in (1, 3, 5, 7, 9, 11, 13, 15)
        for e in b.grid_16[s]
        if e.v in cym_voices
    )
    assert chorus_odd_cym <= 4, f"Too many odd-16th wash ripples in B66-B80: {chorus_odd_cym}"


@pytest.fixture(scope="module")
def score_crazy_lover() -> ScoreDocument:
    score_path = PROJECT_CRAZY_LOVER_DIR / "score.json"
    if not score_path.exists():
        pytest.skip("Benchmark output data/benchmarks/link-song-fe01a4/score.json not generated yet.")
    return ScoreDocument.model_validate_json(score_path.read_text(encoding="utf-8"))


def test_crazy_lover_bpm_zero_ride_and_zero_false_rc(score_crazy_lover: ScoreDocument) -> None:
    assert 146.5 <= score_crazy_lover.meta.primary_bpm <= 149.5
    assert _count_voice(score_crazy_lover.bars, "RD") + _count_voice(score_crazy_lover.bars, "RB") == 0
    assert _count_voice(score_crazy_lover.bars, "RC") == 0


def test_crazy_lover_tom_fills_under_four_on_floor(score_crazy_lover: ScoreDocument) -> None:
    b34_35_toms = sum(_bar_tom_count(score_crazy_lover.bars[bn - 1]) for bn in (34, 35))
    b35_toms = _bar_tom_count(score_crazy_lover.bars[34])
    b52_57_toms = sum(_bar_tom_count(score_crazy_lover.bars[bn - 1]) for bn in range(52, 58))
    assert b34_35_toms >= 14, f"Expected >=14 toms in B34-35, got {b34_35_toms}"
    assert b35_toms >= 4, f"Expected >=4 toms in B35, got {b35_toms}"
    assert b52_57_toms >= 42, f"Expected >=42 toms in B52-57, got {b52_57_toms}"


def test_crazy_lover_disco_offbeat_cymbals_and_no_false_wash(score_crazy_lover: ScoreDocument) -> None:
    disco_bar_nums = (
        list(range(24, 30))
        + list(range(60, 67))
        + list(range(68, 75))
        + list(range(76, 81))
        + list(range(96, 103))
        + list(range(104, 110))
    )
    cym_voices = ("HH", "HO", "HF", "CR", "CR2", "RD", "RB", "RC")
    bd_hits = 0
    sd_hits = 0
    off_cr = 0
    off_ho = 0
    odd_cym = 0
    for bn in disco_bar_nums:
        b = score_crazy_lover.bars[bn - 1]
        for s_idx, slot in enumerate(b.grid_16):
            voices = {e.v for e in slot}
            if s_idx in (0, 4, 8, 12) and "BD" in voices:
                bd_hits += 1
            if s_idx in (4, 12) and voices & {"SD", "SR", "SG"}:
                sd_hits += 1
            for e in slot:
                if e.v in cym_voices:
                    if s_idx in (2, 6, 10, 14):
                        if e.v == "CR":
                            off_cr += 1
                        elif e.v == "HO":
                            off_ho += 1
                    elif s_idx not in (0, 4, 8, 12):
                        odd_cym += 1

    assert bd_hits >= 148, f"Disco BD recall too low: {bd_hits}/152"
    assert sd_hits >= 74, f"Disco SD/SR recall too low: {sd_hits}/76"
    assert off_cr <= 3, f"Too many false offbeat CR in Disco Chorus: {off_cr}"
    assert off_ho >= 100, f"Expected >=100 offbeat HO in Disco Chorus, got {off_ho}"
    assert odd_cym <= 6, f"Too many odd-16th cymbal echoes in Disco Chorus: {odd_cym}"
    assert "Crash Wash" not in score_crazy_lover.bars[27].cue
    assert "Crash Wash" not in score_crazy_lover.bars[106].cue


def test_crazy_lover_outro_clean_offbeat_hh_and_exports(score_crazy_lover: ScoreDocument) -> None:
    outro_bar_nums = list(range(112, 128)) + list(range(136, 144))
    cym_voices = ("HH", "HO", "HF", "CR", "CR2", "RD", "RB", "RC")
    off_hh = 0
    on_cym = 0
    odd_cym = 0
    for bn in outro_bar_nums:
        b = score_crazy_lover.bars[bn - 1]
        for s_idx, slot in enumerate(b.grid_16):
            for e in slot:
                if e.v not in cym_voices:
                    continue
                if s_idx in (2, 6, 10, 14):
                    if e.v == "HH":
                        off_hh += 1
                elif s_idx in (0, 4, 8, 12):
                    on_cym += 1
                else:
                    odd_cym += 1

    assert off_hh >= 92, f"Expected >=92 offbeat HH in Outro, got {off_hh}/96"
    assert on_cym <= 12, f"Too many false on-beat cymbals in Outro: {on_cym}"
    assert odd_cym <= 15, f"Too many odd-16th cymbal hits in Outro: {odd_cym}"

    exports_dir = PROJECT_CRAZY_LOVER_DIR / "exports"
    mid_path = exports_dir / "drums.mid"
    for name in ("drums.mid", "compare_mix.mp3", "backing_plus_drums.mp3", "drum_score.pdf"):
        p = exports_dir / name
        assert p.exists(), f"Missing export {p}"
        assert p.stat().st_size > 1024, f"Export {p} unexpectedly tiny"
    mid = mido.MidiFile(str(mid_path))
    assert abs(mid.length - score_crazy_lover.meta.duration_sec) <= 1.5


def test_cymbal_ostinato_consistency_and_no_impossible_collisions(
    score: ScoreDocument,
    score_link: ScoreDocument,
    score_crazy_lover: ScoreDocument,
) -> None:
    upper_cym_voices = ("CR2", "CR", "RC", "HH", "HO", "RD", "RB")
    cym_voices = ("HH", "HO", "HF", "RD", "RB", "CR", "CR2", "RC")

    for label, sc in (
        ("xiangyang-sen", score),
        ("link-song", score_link),
        ("link-song-fe01a4", score_crazy_lover),
    ):
        for b in sc.bars:
            for s_idx, slot in enumerate(b.grid_16):
                cyms = [e.v for e in slot if e.v in upper_cym_voices]
                assert len(cyms) <= 1 or set(cyms) == {"CR", "CR2"}, (
                    f"{label} Bar {b.bar} slot {s_idx} has impossible multi-cymbal stack: {cyms}"
                )
            for tg in b.tuplets:
                for t_idx, slot in enumerate(tg.hits):
                    cyms = [e.v for e in slot if e.v in upper_cym_voices]
                    assert len(cyms) <= 1 or set(cyms) == {"CR", "CR2"}, (
                        f"{label} Bar {b.bar} tuplet b{tg.beat}[{t_idx}] multi-cymbal stack: {cyms}"
                    )

    steady_link_bars = [
        b
        for b in (
            list(score_link.bars[39:45])
            + list(score_link.bars[65:76])
            + list(score_link.bars[86:99])
        )
        if _bar_tom_count(b) < 2
    ]
    link_act = load_activations(PROJECT_LINK_DIR)
    if link_act is not None:
        heard_q = [
            (b.bar, s)
            for b in steady_link_bars
            for s in (0, 4, 8, 12)
            if max(act_at(link_act, b.beat_times[s // 4], 3), act_at(link_act, b.beat_times[s // 4], 4)) >= 0.3
        ]
        kept_q = [
            (bn, s)
            for bn, s in heard_q
            if any(e.v in cym_voices for e in score_link.bars[bn - 1].grid_16[s])
        ]
        assert len(kept_q) >= 0.95 * len(heard_q), (
            f"Link-song steady groove keeps too few heard quarter cymbals: {len(kept_q)}/{len(heard_q)}"
        )

    total_link_odd_cym = sum(
        1
        for b in score_link.bars
        for s in (1, 3, 5, 7, 9, 11, 13, 15)
        for e in b.grid_16[s]
        if e.v in cym_voices
    )
    assert total_link_odd_cym <= 28, f"Link-song total odd-16th cymbals too high: {total_link_odd_cym}"

    disco_bar_nums = (
        list(range(24, 30))
        + list(range(60, 67))
        + list(range(68, 75))
        + list(range(76, 81))
        + list(range(96, 103))
        + list(range(104, 110))
    )
    disco_off_ho = 0
    disco_on_noncr_hh = 0
    for bn in disco_bar_nums:
        b = score_crazy_lover.bars[bn - 1]
        for s in (2, 6, 10, 14):
            disco_off_ho += sum(1 for e in b.grid_16[s] if e.v == "HO")
        for s in (0, 4, 8, 12):
            disco_on_noncr_hh += sum(1 for e in b.grid_16[s] if e.v in ("HH", "HO"))

    assert disco_off_ho >= 120, f"Disco offbeat HO too low: {disco_off_ho}"
    assert disco_on_noncr_hh <= 6, f"Too many false on-beat non-Crash HH/HO in Disco: {disco_on_noncr_hh}"


@pytest.fixture(scope="module")
def score_sick_love() -> ScoreDocument:
    score_path = PROJECT_SICK_LOVE_DIR / "score.json"
    if not score_path.exists():
        pytest.skip("Benchmark output data/benchmarks/link-song-b6bbf3/score.json not generated yet.")
    return ScoreDocument.model_validate_json(score_path.read_text(encoding="utf-8"))


def test_sick_love_song_constant_bpm_and_outro_alignment(score_sick_love: ScoreDocument) -> None:
    assert 101.5 <= score_sick_love.meta.primary_bpm <= 104.5

    active_span = score_sick_love.bars[4:148]  # B5-B148
    durs = [b.end_sec - b.start_sec for b in active_span]
    med_dur = statistics.median(durs)
    outliers = [
        (b.bar, round(b.end_sec - b.start_sec, 3))
        for b, d in zip(active_span, durs)
        if d < 0.88 * med_dur or d > 1.12 * med_dur
    ]
    assert not outliers, f"Bar duration outliers in B5-B148 (med={med_dur:.3f}): {outliers}"

    outro_bars = score_sick_love.bars[140:147]  # B141-B147
    for b in outro_bars:
        assert not b.is_tacet, f"Outro Bar {b.bar} unexpectedly tacet"
        assert 101.0 <= b.local_bpm <= 105.0, f"Outro Bar {b.bar} drifted BPM={b.local_bpm}"
    assert _count_voice(outro_bars, "CR") >= 14

    b148 = score_sick_love.bars[147]
    b149 = score_sick_love.bars[148]
    assert not b148.is_tacet, "B148 finale fill unexpectedly tacet"
    assert any(e.v == "CR" for e in b148.grid_16[0]), f"B148 Beat 1 missing Crash: {b148.grid_16[0]}"
    assert _bar_tom_count(b148) >= 3, f"B148 finale fill missing toms: {_bar_tom_count(b148)}"
    assert b149.is_tacet is True, f"B149 expected tacet after finale fill, got is_tacet={b149.is_tacet}"

    # Counting subdivisions alone penalizes correctly split double strokes.
    # Require a separate attack on the corresponding stem for BOTH notes.
    d8 = [(b.bar, t) for b in score_sick_love.bars for t in b.tuplets if t.division == 8]
    assert [(n, t.beat) for n, t in d8] == [
        (69, 3), (71, 3), (73, 3), (75, 3), (108, 1), (117, 3), (119, 3), (121, 3)
    ]
    for number, group in d8:
        stem, voices = ("toms", {"T1", "T2", "FT"}) if number == 108 else ("snare", {"SG", "SD"})
        pair = [next(e for e in slot if e.v in voices) for slot in group.hits[-2:]]
        assert 0.055 < pair[1].time_sec - pair[0].time_sec < 0.095
        with sf.SoundFile(PROJECT_SICK_LOVE_DIR / "stems" / f"{stem}.wav") as audio:
            sr = audio.samplerate
            for e in pair:
                audio.seek(round((e.time_sec - 0.024) * sr))
                before = audio.read(round(0.020 * sr), always_2d=True).mean(axis=1)
                audio.seek(round(e.time_sec * sr))
                attack = audio.read(round(0.020 * sr), always_2d=True).mean(axis=1)
                assert np.mean(attack ** 2) > 2 * np.mean(before ** 2), (number, e.time_sec)

    b53_59_rd = _count_voice(score_sick_love.bars[52:59], "RD") + _count_voice(score_sick_love.bars[52:59], "RB")
    assert 25 <= b53_59_rd <= 52, f"B53-B59 Ride count out of clean range [25, 52]: {b53_59_rd}"

    ch1 = score_sick_love.bars[60:68]
    assert _count_voice(ch1, "HO") >= 40, f"B61-B68 Chorus Open-HH too low: {_count_voice(ch1, 'HO')}"
    assert _count_voice(ch1, "HH") <= 4, f"B61-B68 Chorus Closed-HH flicker too high: {_count_voice(ch1, 'HH')}"

    exports_dir = PROJECT_SICK_LOVE_DIR / "exports"
    mid_path = exports_dir / "drums.mid"
    for name in ("drums.mid", "compare_mix.mp3", "backing_plus_drums.mp3", "drum_score.pdf"):
        p = exports_dir / name
        assert p.exists(), f"Missing export {p}"
        assert p.stat().st_size > 1024, f"Export {p} unexpectedly tiny"
    mid = mido.MidiFile(str(mid_path))
    assert abs(mid.length - score_sick_love.meta.duration_sec) <= 1.5


def _load_benchmark(project_dir: Path) -> ScoreDocument:
    score_path = project_dir / "score.json"
    if not score_path.exists():
        pytest.skip(f"Benchmark output {score_path} not generated yet.")
    return ScoreDocument.model_validate_json(score_path.read_text(encoding="utf-8"))


def test_benchmarks_match_current_pipeline_revision() -> None:
    rev = pipeline_revision()
    stale = [
        p.name
        for p in BENCHMARK_DIRS
        if _load_benchmark(p).meta.models_used.get("pipeline_rev") != rev
    ]
    assert not stale, f"Stale benchmark transcriptions {stale}: run `python -m tools.regen_benchmarks` (rev {rev})"


def test_drum_families_agree_with_adtof() -> None:
    for project_dir in BENCHMARK_DIRS:
        sc = _load_benchmark(project_dir)
        act = load_activations(project_dir)
        if act is None:
            continue
        mix_act = load_mix_activations(project_dir)
        dis = strong_disagreements(sc, act, mix_act=mix_act)
        # Toms that separation routed into the snare stem must not stay written as snare.
        snare_as_tom = sum(n for k, n in dis.items() if k.split("->")[0] in ("SD", "SR", "SG") and k.endswith("TT"))
        assert snare_as_tom <= 3, f"{project_dir.name}: snare hits ADTOF hears as toms: {dict(dis)}"
        # A crash needs CY >= 0.12 or CY clearly above the hi-hat's (validated on the isolated drum track),
        # or the mix model's crash evidence Stage 3 promotes on (Slash tab: the stem model misses those crashes).
        crash_without_evidence = [
            (bar.bar, slot)
            for bar, slot, _, e in iter_events(sc)
            if e.v in ("CR", "CR2")
            and e.time_sec is not None
            and act_at(act, e.time_sec, 4) < 0.12
            and act_at(act, e.time_sec, 4) < 0.25 * max(act_at(act, e.time_sec, 3), 0.02)
            and not (mix_act is not None and act_at(mix_act, e.time_sec, 4) >= 0.5 and act_at(mix_act, e.time_sec, 3) < 0.1)
        ]
        assert len(crash_without_evidence) <= 3, f"{project_dir.name}: crashes without CY evidence {crash_without_evidence}"
        ghosts = unevidenced_events(sc, act, frozenset({"SG"}), (1,), 0.08)
        assert not ghosts, f"{project_dir.name}: ghost notes without snare evidence (bleed): {ghosts[:8]}"


def test_kick_onsets_align_with_unison_hits() -> None:
    # Hits struck together (kick + hi-hat/crash/snare in one 16th slot) must share a timestamp; the kick used
    # to be aligned on its 35-180 Hz body and landed 12-22 ms late.
    for project_dir in BENCHMARK_DIRS:
        offset = unison_offset_ms(_load_benchmark(project_dir))
        assert offset is not None and abs(offset) <= 5.0, f"{project_dir.name}: unison offset {offset} ms"


def test_crazy_lover_disco_hihat_pedal_closes(score_crazy_lover: ScoreDocument) -> None:
    # Disco chorus: open hi-hat on the '&', closed by the foot on the beat. ADTOF hears the chick as HH, so
    # on-beat positions where it does should carry HF instead of being dropped as "tail bleed".
    act = load_activations(PROJECT_CRAZY_LOVER_DIR)
    if act is None:
        pytest.skip("ADTOF activation cache missing for link-song-fe01a4")
    disco_bar_nums = (
        list(range(24, 30))
        + list(range(60, 67))
        + list(range(68, 75))
        + list(range(76, 81))
        + list(range(96, 103))
        + list(range(104, 110))
    )
    heard = covered = 0
    for bn in disco_bar_nums:
        b = score_crazy_lover.bars[bn - 1]
        for s in (0, 4, 8, 12):
            if act_at(act, b.beat_times[s // 4], 3) >= 0.25:
                heard += 1
                covered += int(any(e.v in ("HF", "HH", "HO") for e in b.grid_16[s]))
    assert heard >= 20 and covered >= 0.8 * heard, f"Disco on-beat hi-hat closes: {covered}/{heard} covered"


def test_ringing_crash_needs_its_own_strike_on_clean_drums() -> None:
    from app.pipeline.stage3_transcribe import RawHit, _demote_ringing_crashes, _Evidence

    fps, sr = 100, 22050
    act = np.zeros((600, 5), dtype=np.float32)
    for t, hh, cy in (
        (1.0, 0.05, 0.80),  # crash
        (1.5, 0.20, 0.38),  # open hi-hat under the ring
        (1.9, 0.01, 0.36),  # the ring itself, bumped by a kick
        (2.2, 0.05, 0.60),  # a real re-strike
        (4.0, 0.02, 0.30),  # first cymbal after the ring: the normal gates already passed it
    ):
        act[int(round(t * fps)), 3:5] = (hh, cy)
    audio = {"hh": np.zeros(sr * 6, np.float32), "crash": np.zeros(sr * 6, np.float32)}
    hits = [RawHit("crash", "CR", t, 0.3, 0.1, 110, 0.9) for t in (1.0, 1.5, 1.9, 2.2, 4.0)]
    out = _demote_ringing_crashes(hits, _Evidence(act, fps), audio, sr, hh_med=0.1, hh_p90=0.3)
    assert [h.time_sec for h in out if h.voice == "CR"] == [1.0, 2.2, 4.0]
    assert [h.time_sec for h in out if h.stem == "hh"] == [1.5]


def test_hat_like_crash_needs_crash_stem_energy() -> None:
    from app.pipeline.stage3_transcribe import RawHit, _demote_hat_like_crashes, _Evidence

    fps, sr = 100, 44100
    rng = np.random.default_rng(5)
    act = np.zeros((1300, 5), dtype=np.float32)
    crash = np.zeros(sr * 13, dtype=np.float32)

    def strike(t: float) -> None:
        i = int(t * sr)
        crash[i : i + int(0.4 * sr)] += (0.3 * rng.normal(0, 1, int(0.4 * sr)) * np.exp(-np.arange(int(0.4 * sr)) / (0.2 * sr))).astype(np.float32)

    confirmed = [1.0 + k for k in range(8)]
    for t in confirmed:
        act[int(t * fps), 4] = 0.8
        strike(t)
    for t in (9.5, 10.5):  # ADTOF hears a hi-hat at both; only 10.5 has a crash in the crash stem
        act[int(t * fps), 3], act[int(t * fps), 4] = 0.6, 0.1
    strike(10.5)
    audio = {"crash": crash, "hh": np.zeros_like(crash)}
    hits = [RawHit("crash", "CR", t, 0.3, 0.1, 110, 0.9) for t in [*confirmed, 9.5, 10.5]]
    out = _demote_hat_like_crashes(hits, _Evidence(act, fps), audio, sr, hh_med=0.1, hh_p90=0.3)
    assert [h.time_sec for h in out if h.voice == "CR"] == [*confirmed, 10.5]
    assert [h.time_sec for h in out if h.stem == "hh"] == [9.5]
    # Too few confirmed crashes for a baseline (a masked mix): nothing changes.
    few = hits[:5] + hits[8:]
    assert _demote_hat_like_crashes(few, _Evidence(act, fps), audio, sr, hh_med=0.1, hh_p90=0.3) == few


def test_xiangyang_matches_isolated_drum_track(score: ScoreDocument) -> None:
    # Ground truth from the isolated studio drum track of the same take (tests/fixtures): confident ADTOF peaks
    # on clean drums, mapped to mix time. Bounds sit just under the 2026-12-10 results (old pipeline in brackets).
    ref = json.loads((Path(__file__).parent / "fixtures" / "xiangyang_drum_track_reference.json").read_text(encoding="utf-8"))
    lo, hi = ref["span_sec"]
    families = {"kick": {"BD"}, "snare": {"SD", "SR", "SG"}, "toms": {"T1", "T2", "FT"}, "hihat": {"HH", "HO", "HF"}, "crash": {"CR", "CR2"}}

    def precision_recall(fam: str) -> tuple[float, float]:
        pred = sorted(e.time_sec for _, _, _, e in iter_events(score) if e.v in families[fam] and e.time_sec is not None and lo <= e.time_sec <= hi)
        refs = np.array(ref[fam])
        used = np.zeros(len(refs), dtype=bool)
        tp = 0
        for t in pred:
            j = int(np.argmin(np.abs(refs - t)))
            if abs(refs[j] - t) <= 0.05 and not used[j]:
                used[j] = True
                tp += 1
        return tp / max(1, len(pred)), tp / max(1, len(refs))

    bounds = {  # (min precision, min recall)
        "kick": (0.82, 0.92),  # [0.89, 0.97]
        "snare": (0.85, 0.93),  # [0.90, 0.98]
        "toms": (0.50, 0.65),  # [0.55, 0.73]
        "hihat": (0.40, 0.85),  # [0.42, 0.76]; the reference only holds closed/confident hats, so precision is a floor
        "crash": (0.35, 0.45),  # [0.15, 0.43]
    }
    for fam, (min_p, min_r) in bounds.items():
        p, r = precision_recall(fam)
        assert p >= min_p and r >= min_r, f"{fam}: precision {p:.2f} recall {r:.2f} vs isolated drum track"
