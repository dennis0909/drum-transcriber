"""Final-grid voicing must not move hits or let corrections support each other."""
import numpy as np
import pytest

from app.models.score import BarData, HitEvent, TempoEdit, TupletGroup
from app.pipeline.nuance import refine_dynamics
from app.pipeline.stage3_transcribe import _Evidence


def bar(number):
    t = 2 * (number - 1)
    return BarData(bar=number, start_sec=t, end_sec=t + 2,
                   beat_times=[t + j * .5 for j in range(4)], local_bpm=120)


def evidence(seconds):
    return _Evidence(np.tile([.1, .65, .01, .01, .8], (seconds * 100, 1)))


@pytest.mark.parametrize("case", ["tail", "attack", "kick", "no_mix", "no_stem", "edited"])
def test_ride_vs_crash(case):
    bars = [bar(i) for i in (1, 2)]
    ev = evidence(4)
    audio = {k: np.zeros(4000) for k in ("snare", "ride", "hh", "crash")}
    audio["ride"][:] = .02
    for b in bars:
        for i in range(0, 16, 2):
            b.grid_16[i] = [HitEvent(v="RD", vel=90)]
    hit = HitEvent(v="CR", vel=106, time_sec=1.01)
    bars[0].grid_16[8] = [hit]
    if case == "attack":
        audio["crash"][1000:1050] = .1
    if case == "kick":
        bars[0].grid_16[8].append(HitEvent(v="BD", vel=110))
    if case == "edited":
        bars[0].tempo_edit = TempoEdit(kind="hide")
    refine_dynamics(bars, audio, _Evidence(None) if case == "no_stem" else ev,
                    None if case == "no_mix" else ev, 1000)
    assert hit.v == ("RD" if case == "tail" else "CR")
    assert hit.time_sec == 1.01
    assert bool(bars[0].needs_review) == (case == "tail")


@pytest.mark.parametrize("contrast", [False, True])
def test_soft_triplet_keeps_timestamp_and_accent(contrast):
    bars = [bar(i) for i in range(1, 11)]
    audio = {k: np.zeros(20000) for k in ("snare", "ride", "hh", "crash")}
    for b in bars:
        for j, t in enumerate(b.beat_times):
            b.grid_16[4*j] = [HitEvent(v="SD", vel=96)]
            audio["snare"][int(t*1000):int(t*1000)+40] = .1 if j == 1 or not contrast else .01
    stroke = HitEvent(v="SD", vel=94, time_sec=.168)
    bars[0].grid_16[:4] = [[], [], [], []]
    bars[0].tuplets.append(TupletGroup(beat=0, division=3, hits=[[], [stroke], []]))
    audio["snare"][167:207] = .01
    ev = evidence(20)
    refine_dynamics(bars, audio, ev, ev, 1000)
    assert stroke.v == ("SG" if contrast else "SD")
    assert stroke.time_sec == .168
    assert bars[0].grid_16[4][0].v == "SD"


def test_dominant_wash_needs_repetition_and_does_not_propagate():
    bars = [bar(i) for i in range(1, 7)]
    audio = {k: np.zeros(12000) for k in ("snare", "ride", "hh", "crash")}
    audio["ride"][:] = .01
    for b in bars:
        for i in range(0, 16, 2):
            b.grid_16[i] = [HitEvent(v="RD", vel=90)]
    for index in (0, 2, 5):
        t = 2000 * index + 500
        bars[index].grid_16[4][0].v = "CR"
        audio["crash"][t-80:t-20] = .08
        audio["crash"][t-20:t+50] = .04
    ev = evidence(12)
    refine_dynamics(bars, audio, ev, ev, 1000)
    assert [bars[i].grid_16[4][0].v for i in (0, 2, 5)] == ["RD", "RD", "CR"]


def test_only_reinforced_backbeat_changes_to_regular_snare():
    bars = [bar(i) for i in range(1, 11)]
    audio = {k: np.zeros(20000) for k in ("snare", "ride", "hh", "crash")}
    for b in bars:
        for j, t in enumerate(b.beat_times):
            b.grid_16[j*4] = [HitEvent(v="SD", vel=96)]
            audio["snare"][int(t*1000):int(t*1000)+40] = .1
    for j in range(4):
        voices = ["SG", "HO"] if j == 3 else ["SG", "HO", "BD"]
        bars[0].grid_16[j*4] = [HitEvent(v=v, vel=52) for v in voices]
    ev = evidence(20)
    refine_dynamics(bars, audio, ev, ev, 1000)
    assert [slot[0].v for slot in bars[0].grid_16[::4]] == ["SG", "SD", "SG", "SG"]


@pytest.mark.parametrize("offset,peak,expected", [
    (.004, 0, "RD"), (-.028, -3, "CR"), (None, 0, "CR"), (.005, 3, "CR"), (.025, 0, "CR"),
])
def test_faint_crash_rise_requires_measured_timing(offset, peak, expected):
    bars = [bar(1), bar(2)]
    for b in bars:
        for i in range(0, 16, 2):
            b.grid_16[i] = [HitEvent(v="RD", vel=90)]
    stroke = HitEvent(v="CR", vel=105, time_sec=None if offset is None else 1 + offset)
    bars[0].grid_16[8] = [stroke]
    audio = {k: np.zeros(4000) for k in ("snare", "ride", "hh", "crash")}
    audio["ride"][:] = .02
    audio["crash"][1000:1030] = .0002
    act = np.zeros((400, 5))
    act[100 + peak, 4] = .8
    refine_dynamics(bars, audio, _Evidence(act), _Evidence(act), 1000)
    assert stroke.v == expected
    assert bars[0].needs_review == (expected == "RD")


@pytest.mark.parametrize("case", ["clear", "tom", "weak_mix", "late", "layered"])
def test_isolated_ghost_and_accent_without_cymbal(case):
    bars = [bar(i) for i in range(1, 11)]
    audio = {k: np.zeros(20000) for k in ("snare", "ride", "hh", "crash")}
    for b in bars:
        for j, t in enumerate(b.beat_times):
            b.grid_16[4*j] = [HitEvent(v="SD", vel=90)]
            audio["snare"][int(t*1000):int(t*1000)+40] = .1 if j == 1 else .02
    offset = .028 if case == "late" else 0.
    ghost = HitEvent(v="SD", vel=88, time_sec=.25 + offset)
    accent = HitEvent(v="SG", vel=72, time_sec=.5 + offset)
    bars[0].grid_16[2] = [ghost]
    bars[0].grid_16[4] = [accent, HitEvent(v="BD", vel=106)]
    if case == "layered":
        bars[0].grid_16[2].append(HitEvent(v="HH", vel=84))
    audio["snare"][250:290] = .022
    act = np.zeros((2000, 5))
    act[::25, 1] = .75
    mix = act.copy()
    if case == "tom":
        mix[:, 2] = .5
    if case == "weak_mix":
        mix[:, 1] = .2
    refine_dynamics(bars, audio, _Evidence(act), _Evidence(mix), 1000)
    assert ghost.v == ("SG" if case == "clear" else "SD")
    assert accent.v == ("SD" if case in {"clear", "layered"} else "SG")
    assert ghost.time_sec == .25 + offset and accent.time_sec == .5 + offset
