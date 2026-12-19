"""An isolated phase jump may be corrected without inventing a kick."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from app.pipeline.stage3_transcribe import _Evidence
from app.pipeline.strike_grid import repair_phase


def fixture(direction):
    frames = [
        dict(bar=i + 1, start_sec=2 * i, end_sec=2 * i + 2,
             beat_times=[2 * i + k / 2 for k in range(4)], is_tacet=False)
        for i in range(7)
    ]
    frames[2]["end_sec"] = frames[3]["start_sec"] = frames[3]["beat_times"][0] = (
        6 + direction * 0.060
    )
    hit = SimpleNamespace(time_sec=6 + direction * 0.024, voice="BD")
    act = np.zeros((1400, 5))
    act[round(hit.time_sec * 100), 0] = 0.80
    return frames, [hit], _Evidence(act.copy()), _Evidence(act.copy())


@pytest.mark.parametrize("direction", [-1, 1])
def test_independent_kick_support_corrects_boundary_once(direction):
    frames, hits, drum, mix = fixture(direction)
    repair_phase(frames, hits, drum, mix)
    assert frames[2]["end_sec"] == frames[3]["start_sec"] == frames[3]["beat_times"][0] == 6
    assert frames[2]["local_bpm"] == frames[3]["local_bpm"] == 120
    saved = deepcopy(frames)
    repair_phase(frames, hits, drum, mix)
    assert frames == saved


@pytest.mark.parametrize("case", [
    "weak_mix", "weak_drum", "fallback", "clean", "rest", "manual",
    "tempo_step", "double", "snare", "original_closer",
])
def test_ambiguous_or_protected_timing_is_preserved(case):
    frames, hits, drum, mix = fixture(1)
    if case == "weak_mix":
        mix.act[:] = 0.2
    elif case == "weak_drum":
        drum.act[:] = 0.1
    elif case == "fallback":
        drum = _Evidence(None)
    elif case == "clean":
        mix = None
    elif case == "rest":
        frames[2]["is_tacet"] = True
    elif case == "manual":
        frames[3]["tempo_edit"] = 118
    elif case == "tempo_step":
        frames[3]["beat_times"][1] += 0.040
    elif case == "double":
        hits.append(SimpleNamespace(time_sec=6.08, voice="BD"))
    elif case == "snare":
        hits[0].voice = "SD"
    elif case == "original_closer":
        hits[0].time_sec = 6.051
    saved = deepcopy(frames)
    repair_phase(frames, hits, drum, mix)
    assert frames == saved
