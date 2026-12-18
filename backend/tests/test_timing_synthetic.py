from pathlib import Path

import pytest

from app.models.score import ScoreDocument
from app.pipeline.stage4_audio import _collect_timed_events


@pytest.mark.parametrize("name", ["demo-funk-pocket", "demo-rock-anthem"])
def test_first_hit_after_pickup(name):
    demo = Path(__file__).resolve().parents[2] / "frontend/public/demo"
    doc = ScoreDocument.model_validate_json((demo / name / "score.json").read_text())
    first = _collect_timed_events(doc)[0][0]
    for bar in doc.bars:
        bar.start_sec += 0.57
        bar.end_sec += 0.57
        bar.beat_times = [t + 0.57 for t in bar.beat_times]
    assert _collect_timed_events(doc)[0][0] == pytest.approx(first + 0.57)


def test_pickup_rest_tempo_change_and_triplets_on_last_beat():
    from app.models.score import HitEvent, TupletGroup

    demo = Path(__file__).resolve().parents[2] / "frontend/public/demo"
    doc = ScoreDocument.model_validate_json((demo / "demo-rock-anthem/score.json").read_text())
    doc.meta.anacrusis_beats = 1
    doc.meta.title = "Synthetic pickup"
    doc.meta.bpm_range = (100, 124)
    pos = 0.57
    for i, bar in enumerate(doc.bars):
        bar.local_bpm = 124 if i < 12 else 100
        bar.start_sec = pos
        bar.beat_times = [pos + j * 60 / bar.local_bpm for j in range(4)]
        for beat, time in zip(doc.beats[i * 4:i * 4 + 4], bar.beat_times):
            beat.time_sec = time
            beat.local_bpm = bar.local_bpm
        for slot in bar.grid_16:
            for hit in slot:
                hit.time_sec = None
        pos += 240 / bar.local_bpm
        bar.end_sec = pos
    for section in doc.sections:
        section.start_sec = doc.bars[section.start_bar - 1].start_sec
        section.end_sec = doc.bars[section.end_bar - 1].end_sec
    doc.meta.duration_sec = pos
    last = doc.bars[-1]
    last.is_tacet = False
    last.grid_16 = [[] for _ in range(16)]
    last.tuplets = [TupletGroup(beat=3, division=3, hits=[[HitEvent(v="BD", vel=85)] for _ in range(3)])]
    times = [t for t, _ in _collect_timed_events(doc)]
    assert times[0] >= doc.bars[2].start_sec
    assert times[-3:] == pytest.approx([pos - .6, pos - .4, pos - .2])
    assert all(last.start_sec <= t < last.end_sec for t in times[-3:])
