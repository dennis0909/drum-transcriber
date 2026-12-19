"""Regression tests for local rhythm evidence and post-articulation timing."""

from collections import Counter

import numpy as np
import pytest

from app.models.score import BarData, HitEvent, TupletGroup
from app.pipeline.articulation import open_hat_eighths
from app.pipeline.recovery import _slots
from app.pipeline.stage3_transcribe import _Evidence
from app.pipeline.strike_grid import adapt_triplet_grid


def groove(number=1, start=0, step=0.5):
    bar = BarData(bar=number, start_sec=start, end_sec=start + 4 * step,
                  beat_times=[start + j * step for j in range(4)], local_bpm=60 / step)
    for j, t in enumerate(bar.beat_times):
        bar.grid_16[j * 4] = [HitEvent(v="BD", vel=88, time_sec=t)]
        bar.grid_16[j * 4 + 3] = [HitEvent(v="SG", vel=36, time_sec=t + step * 2 / 3)]
    return bar


def signature(bar):
    return Counter((e.v, e.vel, e.time_sec, e.confidence) for _, _, slot in _slots([bar]) for e in slot)


@pytest.mark.parametrize("step", [0.32, 0.5, 0.74])
def test_redistribution_keeps_strokes_and_articulations(step):
    bar = groove(step=step)
    bar.grid_16[1] = [HitEvent(v="RD", vel=61, time_sec=step / 3)]
    bar.grid_16[3].append(HitEvent(v="HH", vel=82, time_sec=step * 2 / 3))
    bar.review_reason = "小鼓弱音"
    before = signature(bar)
    for _ in range(2):
        adapt_triplet_grid([bar], [{}])
    assert signature(bar) == before
    assert [g.beat for g in bar.tuplets] == list(range(4))
    assert all(g.division == 3 for g in bar.tuplets)
    assert not any(bar.grid_16)
    assert bar.needs_review and bar.review_reason == "小鼓弱音 / 三連音律動"
    assert all(abs(t - e.time_sec) < 1e-5 for _, t, slot in _slots([bar]) for e in slot)


@pytest.mark.parametrize("case", ["few", "straight", "weak", "missing", "pedal", "tacet", "manual", "midpoint"])
def test_ambiguous_beats_do_not_move(case):
    b = groove()
    frame = {}
    if case == "few":
        b.grid_16[3] = []
    if case == "straight":
        b.grid_16[3].append(HitEvent(v="HH", vel=64, time_sec=.375))
    if case == "weak":
        b.grid_16[3][0].confidence = .2
    if case == "missing":
        b.grid_16[3][0].time_sec = None
    if case == "pedal":
        b.grid_16[3][0].v = "HF"
    if case == "tacet":
        b.is_tacet = True
    if case == "manual":
        frame["original_beats"] = b.beat_times
    if case == "midpoint":
        b.grid_16[2] = [HitEvent(v="HH", vel=70, time_sec=.25)]
    before = b.model_dump()
    adapt_triplet_grid([b], [frame])
    assert b.model_dump() == before


@pytest.mark.parametrize("gap", [0, .25])
def test_local_support_crosses_only_contiguous_measures(gap):
    a, b = groove(), groove(2, 2 + gap)
    a.grid_16[3] = []
    b.grid_16[15] = []
    b.tuplets = [TupletGroup(beat=3, division=8, hits=[b.grid_16[12]] + [[] for _ in range(7)])]
    b.grid_16[12] = []
    prior = b.tuplets[0].model_copy(deep=True)
    adapt_triplet_grid([a, b], [{}, {}])
    assert b.tuplets[-1] == prior
    assert len(a.tuplets) == (0 if gap else 3)
    assert len(b.tuplets) == (1 if gap else 4)


@pytest.mark.parametrize("case", ["supported", "no_mix", "weak_mix", "late", "low_confidence", "straight_gap"])
def test_open_hat_eighths_need_three_dually_supported_attacks(case):
    b = groove()
    b.grid_16 = [[] for _ in range(16)]
    act = np.zeros((200, 5))
    for j in (0, 2, 4):
        b.grid_16[j] = [HitEvent(v="HO", vel=77, time_sec=j/8, confidence=.9)]
        act[round(100*j/8), 3] = .7
    drum, mix = _Evidence(act), _Evidence(act.copy())
    if case == "no_mix":
        mix = None
    if case == "weak_mix":
        mix.act[25, 3] = .05
    if case == "late":
        b.grid_16[2][0].time_sec += .04
    if case == "low_confidence":
        b.grid_16[2][0].confidence = .1
    if case == "straight_gap":
        b.grid_16[2] = []
    assert open_hat_eighths(b, drum, mix) == ({0} if case == "supported" else set())
