"""Straight hat bursts must have separate support before pedal inference."""

import numpy as np
import pytest

from app.models.score import BarData, HitEvent, TupletGroup
from app.pipeline.articulation import recover_hat_runs
from app.pipeline.recovery import recover_masked_hits
from app.pipeline.stage3_transcribe import _Evidence, _add_hihat_foot_closes


def fixture():
    bars = [
        BarData(
            bar=k + 1, start_sec=1 + 2*k, end_sec=3 + 2*k, local_bpm=120,
            beat_times=[1 + 2*k + j/2 for j in range(4)]
        ) for k in range(2)
    ]
    y = np.zeros(6 * 8000)
    a = np.zeros((600, 5))
    for b, beat in [(bars[0], 2), (bars[0], 3), (bars[1], 0)]:
        b.grid_16[4 * beat + 2].append(HitEvent(v="HO", vel=88))
        for step in range(3):
            t = b.beat_times[beat] + step/8
            a[round(t * 100), 3] = .68
            y[round(t*8000):round(t*8000)+100] = .3
    return bars, y, _Evidence(a.copy()), _Evidence(a.copy())


def test_stick_strokes_cross_bar_boundary_and_precede_foot_inference():
    bars, y, drum, mix = fixture()
    for _ in range(2):
        recover_hat_runs(bars, y, 8000, drum, mix)
    _add_hihat_foot_closes(bars, {0: True, 1: True}, drum)
    for b, i in [(bars[0], 8), (bars[0], 12), (bars[1], 0)]:
        assert [[e.v for e in s] for s in b.grid_16[i:i+4]] == [["HH"], ["HH"], ["HO"], []]
        assert b.needs_review and b.review_reason.count("連續踩鈸手擊候選") == 1


@pytest.mark.parametrize("case", [
    "weak_mix", "no_mix", "no_drum", "silent", "sustain", "gap", "tuplet", "rest", "short"
])
def test_no_inference_without_continuous_evidence(case):
    bars, y, drum, mix = fixture()
    if case == "weak_mix":
        mix.act[300:320] = 0
    elif case == "no_mix":
        mix = None
    elif case == "no_drum":
        drum = _Evidence(None)
    elif case == "silent":
        y *= 0
    elif case == "sustain":
        drum.act[:, 3] = .8
    elif case == "gap":
        bars[0].end_sec -= .01
    elif case == "tuplet":
        bars[1].tuplets = [TupletGroup(beat=0, division=3, hits=[[], [], []])]
        bars[1].grid_16[2] = []
    elif case == "rest":
        bars[1].is_tacet = True
    elif case == "short":
        bars.pop()
    before = [b.model_dump() for b in bars]
    recover_hat_runs(bars, y, 8000, drum, mix)
    assert before == [b.model_dump() for b in bars]


def test_respect_existing_pedal_cymbal_and_both_hands():
    bars, y, drum, mix = fixture()
    for slot, voices in [(8, ["SD", "FT"]), (9, ["CR"]), (12, ["HF", "BD"])]:
        bars[0].grid_16[slot] = [HitEvent(v=v, vel=80) for v in voices]
    before = bars[0].model_copy(deep=True)
    recover_hat_runs(bars, y, 8000, drum, mix)
    for slot in (8, 9, 12):
        assert bars[0].grid_16[slot] == before.grid_16[slot]
    assert bars[1].grid_16[0][0].v == "HH"


@pytest.mark.parametrize("gain,expected", [(1.3, []), (2.0, ["HH"])])
def test_next_sixteenth_after_open_hat_needs_new_attack(gain, expected):
    bars, y, drum, mix = fixture()
    b = bars[0]
    b.grid_16 = [[] for _ in range(16)]  # isolate a single open hat, not an offbeat groove
    b.grid_16[2] = [HitEvent(v="HO", vel=90)]
    drum.act[:] = mix.act[:] = 0
    drum.act[138, 3] = mix.act[138, 3] = .65
    y[:] = .02
    y[11000:11240] *= gain
    silent = np.zeros_like(y)
    audio = dict(kick=silent, snare=silent, toms=silent, hh=y)
    recover_masked_hits([b], audio, silent, silent, drum, mix, 8000)
    assert [e.v for e in b.grid_16[3]] == expected
