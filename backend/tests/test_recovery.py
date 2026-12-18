"""Synthetic drum/mix evidence with known timestamps. No private recordings."""
import numpy as np
import pytest

from app.models.score import BarData, HitEvent, TupletGroup
from app.pipeline.recovery import recover_masked_hits
from app.pipeline.stage3_transcribe import _Evidence


@pytest.fixture
def scene():
    bar = BarData(bar=1, start_sec=0, end_sec=2, beat_times=[0, .5, 1, 1.5], local_bpm=120)
    stems = {k: np.zeros(2000) for k in ("kick", "snare", "toms", "hh", "crash")}
    act = np.zeros((200, 5))
    mix = np.zeros_like(act)

    def run():
        recover_masked_hits([bar], stems, stems["kick"], np.zeros(2000),
                            _Evidence(act), _Evidence(mix), 1000)
    return bar, stems, act, mix, run


@pytest.mark.parametrize("voice,name,col", [("BD", "kick", 0), ("SD", "snare", 1), ("HH", "hh", 3)])
def test_attack_required_and_idempotent(scene, voice, name, col):
    bar, stems, a, m, run = scene
    a[50, col] = m[50, col] = .45
    run()
    assert not bar.grid_16[4]
    stems[name][500:540] = .2
    run()
    run()
    assert [e.v for e in bar.grid_16[4]] == [voice]
    assert bar.needs_review and bar.confidence <= .72


def test_masked_snare_unison_needs_both_sources_and_repetition(scene):
    bar, stems, a, m, run = scene
    for j in [50, 75]:
        bar.grid_16[j // 25 * 2] = [HitEvent(v="SD", vel=100)]
        stems["toms"][j * 10:j * 10 + 25] = .01
        a[j, 1] = .72
    a[50, 2] = .4
    m[50, 2] = .2
    run()
    assert len(bar.grid_16[4]) == 1
    a[75, 2] = .4
    run()
    assert [e.v for e in bar.grid_16[4]] == ["SD", "FT"]
    assert len(bar.grid_16[6]) == 1


def test_no_third_hand_or_duplicate_from_measured_time(scene):
    bar, stems, a, m, run = scene
    bar.grid_16[4] = [HitEvent(v=v, vel=90) for v in ("SD", "FT")]
    bar.grid_16[3] = [HitEvent(v="BD", vel=100, time_sec=.449)]
    a[50] = m[50] = .8
    for y in stems.values():
        y[500:535] = .25
    run()
    assert len(bar.grid_16[4]) == 2


def test_nearby_measured_kick_not_doubled(scene):
    bar, stems, a, m, run = scene
    bar.grid_16[3] = [HitEvent(v="BD", vel=100, time_sec=.449)]
    a[50, 0] = m[50, 0] = .8
    stems["kick"][500:535] = .25
    run()
    assert not bar.grid_16[4]


def test_tacet_and_tuplet_shadow(scene):
    bar, stems, a, m, run = scene
    bar.tuplets = [TupletGroup(beat=1, division=3, hits=[[], [], []])]
    a[50, 0] = m[50, 0] = .65
    stems["kick"][500:535] = .2
    bar.is_tacet = True
    run()
    assert not bar.tuplets[0].hits[0]
    bar.is_tacet = False
    run()
    assert not bar.grid_16[4] and bar.tuplets[0].hits[0][0].v == "BD"


def test_wash_is_review_only(scene):
    bar, stems, a, m, run = scene
    for n in range(0, 16, 4):
        bar.grid_16[n] = [HitEvent(v="CR", vel=95)]
    stems["crash"][:] = .04
    run()
    assert bar.needs_review and sum(map(len, bar.grid_16)) == 4


def test_offbeat_wash_is_not_a_second_hand_pattern(scene):
    bar, stems, a, m, run = scene
    for n in (2, 6, 10, 14):
        bar.grid_16[n] = [HitEvent(v="HO", vel=92)]
    a[50, 3] = m[50, 3] = .65
    stems["hh"][500:535] = .1
    run()
    assert not bar.grid_16[4]


def test_ordered_matching_prevents_double_credit():
    from tools.score_recall import count_matches, metrics
    assert count_matches([.995, 1.002], [1.], .05) == 1
    assert count_matches([1.1, 1.0], [1.05, .96], .05) == 2
    assert metrics(0, 1, 0)["recall"] is None
    assert metrics(2, 1, 1)["f1"] == pytest.approx(2/3)
