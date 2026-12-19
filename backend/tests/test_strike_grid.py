"""Known onset positions and negative controls for the transcription engine."""

from pathlib import Path
import numpy as np
import pytest
from app.models.score import BarData, HitEvent, ScoreDocument
from app.pipeline.stage3_transcribe import RawHit, _quantize_bars
from app.pipeline.stage4_audio import _collect_timed_events, GM_DRUM_MAP
from app.pipeline.stage5_pdf import draw_notehead
from app.pipeline.articulation import hat_details, paired_toms
from app.pipeline.strike_grid import repair_phase
from app.pipeline.adtof_adapter import _dedup_peaks_by_wait
from app.pipeline.nuance import _double_kicks
from tools.score_recall import details


def bar(n=1, beat=0.5):
    t = n * beat * 4
    return BarData(
        bar=n,
        start_sec=t,
        end_sec=t + beat * 4,
        beat_times=[t + j * beat for j in range(4)],
        local_bpm=60 / beat,
    )


def raw(t, v="BD"):
    return RawHit("kick", v, t, 0.75, 0.2, 98, 0.92)


@pytest.mark.parametrize("bpm", [90, 120, 125, 126, 135, 150, 175, 190])
def test_real_32nds_survive_tempo_boundary(bpm):
    b = bar(1, 60 / bpm)
    t = b.beat_times[1]
    result = _quantize_bars([raw(t), raw(t + 60 / bpm / 8)], [b.model_dump()], 4)[0]
    assert len(result.tuplets) == 1
    g = result.tuplets[0]
    assert (g.division, g.beat) == (8, 1)
    assert [[e.v for e in s] for s in g.hits[:2]] == [["BD"], ["BD"]]
    assert not any(result.grid_16)


def test_crossing_beat_goes_into_tuplet_and_collision_warns():
    b = bar(1, 0.33)
    t = b.beat_times[1]
    result = _quantize_bars(
        [raw(t - 0.025, "CR"), raw(t), raw(t + 0.04125)], [b.model_dump()], 4
    )[0]
    assert not any(result.grid_16[4:8])
    assert {e.v for e in result.tuplets[0].hits[0]} == {"BD", "CR"}
    result = _quantize_bars([raw(t), raw(t + 0.009)], [b.model_dump()], 4)[0]
    assert result.needs_review and "同格" in result.review_reason


def test_valley_required_to_split_two_model_peaks():
    y = np.ones(100)
    assert len(_dedup_peaks_by_wait([0.2, 0.25], y, 100, 0.065, True)) == 1
    y[21:25] = 0
    assert len(_dedup_peaks_by_wait([0.2, 0.25], y, 100, 0.065, True)) == 2


def test_recover_first_stroke_without_losing_second_or_other_voice():
    b = bar(1, 0.4)
    t = b.start_sec
    b.grid_16[1] = [
        HitEvent(v="BD", time_sec=t + 0.051, vel=98),
        HitEvent(v="HH", vel=80),
    ]
    y = np.zeros(36000)
    for u in (t, t + 0.05):
        y[round(u * 8000) : round(u * 8000) + 60] = 0.5
    _double_kicks([b], y, y, 8000)
    assert [[e.v for e in slot] for slot in b.tuplets[0].hits[:3]] == [
        ["BD"],
        ["BD"],
        ["HH"],
    ]


def test_only_repair_supported_local_exceptions_and_keep_bar_join():
    frames = [bar(i).model_dump() for i in range(1, 8)]
    f = frames[3]
    t = f["start_sec"]
    frames[2]["end_sec"] = f["start_sec"] = f["beat_times"][0] = t - 0.055
    repair_phase(frames, [raw(t - 0.055)])
    assert f["start_sec"] == t - 0.055
    repair_phase(frames, [raw(t)])
    assert f["start_sec"] == t == frames[2]["end_sec"] == f["beat_times"][0]
    for i in range(3, 7):
        frames[i]["beat_times"] = [t + (4 * (i - 3) + j) * 0.4 for j in range(4)]
    before = [x["beat_times"][:] for x in frames]
    repair_phase(frames, [raw(t + 0.5)])
    assert before == [x["beat_times"] for x in frames]


@pytest.mark.parametrize("frequency,expected", [(160, False), (193, True)])
def test_independent_tom_modes_not_a_lone_harmonic(frequency, expected):
    sr = 8000
    y = np.zeros(sr * 9)
    bars = [bar(1), bar(2)]
    t = np.arange(1200) / sr
    for i, b in enumerate(bars):
        for j, at in enumerate(b.beat_times):
            b.grid_16[4 * j] = [HitEvent(v="FT" if i else "T1", vel=96)]
            x = 0.22 * np.sin(2 * np.pi * t * frequency)
            if i:
                x += 0.35 * np.sin(2 * np.pi * t * 80)
            y[round(at * sr) : round(at * sr) + len(t)] = x
    paired_toms(bars, y, sr)
    assert all((len(s) == 2) == expected for s in bars[1].grid_16[::4])


def test_pedal_needs_a_real_cutoff():
    bars = [bar(1), bar(2)]
    y = np.zeros(7 * 8000)
    for b in bars:
        for i, t in enumerate(b.beat_times):
            b.grid_16[4 * i + 2] = [HitEvent(v="HO", vel=88)]
            y[round((t + 0.25) * 8000) : round((t + 0.5) * 8000)] = 0.2
    hat_details(bars, np.ones_like(y), 8000)
    assert not any(bars[1].grid_16[::4])
    hat_details(bars, y, 8000)
    assert all(s[0].v == "HF" for s in bars[1].grid_16[::4])


def test_half_open_output_and_pedal_scoring():
    path = (
        Path(__file__).resolve().parents[2]
        / "frontend/public/demo/demo-rock-anthem/score.json"
    )
    doc = ScoreDocument.model_validate_json(path.read_bytes())
    b = bar()
    doc.bars = [b]
    b.grid_16[0] = [HitEvent(v="HS", vel=90)]
    r = details(
        [
            dict(time_sec=b.start_sec, class5="hat", articulation13=v)
            for v in ["HHh", "HF"]
        ],
        doc,
    )
    assert r["exact"]["matched"] == 1 and r["voices"]["HF"]["missed"] == 1
    assert r["strict20"]["hat"]["matched"] == 1
    assert _collect_timed_events(doc)[0][1].v == "HS"
    assert GM_DRUM_MAP["HS"] == 46
    assert draw_notehead(20, 40, "HS") != draw_notehead(20, 40, "HO")


def test_mixed_snare_only_splits_colliding_strokes():
    b = bar(1, 0.56)
    t = b.beat_times[-1]
    for steps, split in [((0.73, 0.86), True), ((0.51, 0.66), False)]:
        result = _quantize_bars(
            [raw(t + step * 0.56, v) for step, v in zip(steps, ("SD", "SG"))],
            [b.model_dump()], 4,
        )[0]
        if split:
            assert len(result.tuplets) == 1
            g = result.tuplets[0]
            assert g.division == 8
            assert [[e.v for e in s] for s in g.hits[-2:]] == [["SD"], ["SG"]]
        else:
            assert not result.tuplets
            assert [[e.v for e in s] for s in result.grid_16[-2:]] == [["SD"], ["SG"]]


def test_same_family_pair_and_bar_counts_are_independent():
    path = Path(__file__).resolve().parents[2] / "frontend/public/demo/demo-rock-anthem/score.json"
    doc = ScoreDocument.model_validate_json(path.read_bytes())
    b = bar()
    doc.bars = [b]
    b.grid_16[0] = [HitEvent(v="FT", vel=80)]
    b.grid_16[1] = [HitEvent(v="BD", vel=90)]
    rows = [dict(time_sec=b.start_sec, class5="tom", articulation13=v) for v in ("FT", "T1")]
    result = details(rows, doc)
    assert result["simultaneous"]["tom"]["missed"] == 1
    assert result["measures"]["differences"] == [
        dict(bar=b.bar, missed=1, extra=1, flagged=b.needs_review)
    ]
    b.grid_16[0].append(HitEvent(v="T1", vel=90))
    assert details(rows, doc)["simultaneous"]["tom"]["matched"] == 1
