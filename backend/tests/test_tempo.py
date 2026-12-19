import io
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree

import mido
import numpy as np
import pytest

from app.models.score import BarData, ScoreDocument, TempoEdit
from app.pipeline.tempo import apply_edits, refresh
from app.pipeline.stage2_structure import _reconstruct_bars, _has_sustained_tempo_change
from app.pipeline.stage4_audio import midi_bytes
from app.pipeline.stage5_pdf import render_score_systems_payload, render_score_html


def song(speeds):
    path = Path(__file__).resolve().parents[2]/"frontend/public/demo/demo-rock-anthem/score.json"
    doc = ScoreDocument.model_validate_json(path.read_bytes())
    doc.bars = []
    doc.sections = []
    doc.meta.total_bars = len(speeds)
    t = .35
    for i,speed in enumerate(speeds,1):
        beats = []
        for bpm in (speed if isinstance(speed,list) else [speed]*4):
            beats.append(t)
            t += 60/bpm
        doc.bars.append(BarData(bar=i,start_sec=beats[0],beat_times=beats,end_sec=t,local_bpm=120))
    doc.meta.duration_sec = t
    refresh(doc)
    return doc


def test_plateau_return_and_microtiming():
    d = song([120,121,119,122,120,150,150,150,120,120,120,300])
    assert [(b.bar,b.tempo_mark.kind) for b in d.bars if b.tempo_mark]==[(1,"start"),(6,"step"),(9,"return")]
    assert d.bars[5].local_bpm==150
    assert song([120,120,156,120,120]).bars[2].tempo_mark.source=="review"


@pytest.mark.parametrize("ramp,kind", [([120,124,128,132],"accel"),([140,136,132,128],"rit")])
def test_ramp(ramp,kind):
    d = song([ramp[0],*ramp,ramp[-1],ramp[-1]])
    assert d.bars[2].tempo_mark.kind==kind
    assert d.bars[2].tempo_mark.bpm==ramp[-1]


@pytest.mark.parametrize("bpm",[70,180])
def test_large_differences_keep_downbeats(bpm):
    d = song([120]*12+[bpm]*5+[120]*6)
    t = np.array([b.time_sec for b in d.beats])
    bars,_ = _reconstruct_bars(t,t[::4],d.meta.duration_sec,4)
    assert np.allclose([b["start_sec"] for b in bars],t[::4])
    assert abs(bars[13]["local_bpm"]-bpm)<.01


@pytest.mark.parametrize("origin",["bar","song"])
def test_interior_beat_half_rows_midi_and_rest(origin):
    doc = song([120,120,120,[120,120,155,155],155,155,155])
    assert doc.bars[3].tempo_mark.beat==3
    for layout in ["bars","two","bar","half"]:
        rows = render_score_systems_payload(doc,layout)["systems"]
        marked = [r for r in rows if 'data-tempo="4"' in r["svg"]]
        assert len(marked)==1
        assert 'B3  BPM 155' in marked[0]['svg']
        if layout=="half":
            assert marked[0]["bars"][0]["start_sec"]==pytest.approx(doc.bars[3].beat_times[2],abs=.001)
        for r in rows:
            ElementTree.fromstring(r["svg"])
    t=0
    anchors=[]
    for m in mido.MidiFile(file=io.BytesIO(midi_bytes(doc,origin))):
        t+=m.time
        if m.type=="marker":
            anchors.append(t)
    offset=doc.bars[0].start_sec if origin=="bar" else 0
    assert anchors==pytest.approx([doc.bars[0].start_sec-offset,doc.bars[3].beat_times[2]-offset],abs=.00001)
    for b in doc.bars:
        b.is_tacet=True
    assert 'data-tempo="4"' in render_score_html(doc)


@pytest.mark.parametrize("kind,beat,bpm",[("step",3,140),("accel",1,150),("rit",2,100)])
def test_manual_edit_and_restore(kind,beat,bpm):
    d = song([120]*8)
    edited = deepcopy(d)
    b = edited.bars[4]
    b.tempo_edit = TempoEdit(kind=kind,beat=beat,bpm=bpm)
    apply_edits(d,edited)
    assert (b.start_sec,b.end_sec)==(d.bars[4].start_sec,d.bars[4].end_sec)
    assert edited.bars[5].beat_times==d.bars[5].beat_times
    assert edited.beats[16+(beat-1 if kind=="step" else 3)].local_bpm==bpm
    assert b.tempo_mark.source=="manual"
    restored = deepcopy(edited)
    restored.bars[4].tempo_edit = None
    apply_edits(edited,restored)
    assert restored==d


def test_half_pulse_tracker_switch_keeps_the_bar_numbers():
    doc = song([120]*10+[60]*4+[120]*8)
    times = np.array([p.time_sec for p in doc.beats])
    bars,_ = _reconstruct_bars(times,times[::4],doc.meta.duration_sec,4)
    assert len(bars)==26
    assert bars[18]["start_sec"]==pytest.approx(doc.bars[14].start_sec)

def test_short_eighth_note_tracking_burst_does_not_disable_repair():
    t = np.cumsum([.58]*80+[.29]*9+[.58]*8)
    assert not _has_sustained_tempo_change(t,.58)


def test_review_does_not_swallow_change_or_invent_a_return():
    d = song([120]*4 + [145]*6 + [120]*3)
    d.bars[4].is_tacet = True
    refresh(d)
    assert d.bars[4].tempo_mark.source == "review"
    assert d.bars[5].tempo_mark.source == "auto"
    assert d.bars[10].tempo_mark.kind == "return"
    d = song([120]*4 + [160] + [120]*4)
    assert d.bars[4].tempo_mark.source == "review"
    assert all(b.tempo_mark is None for b in d.bars[5:])


def test_short_break_vs_tracker_switch_and_return():
    for bpm in (108, 135):
        d = song([120]*4 + [bpm]*2 + [120]*4)
        assert d.bars[4].tempo_mark.source == "auto"
        assert d.bars[6].tempo_mark.kind == "return"
    d = song([120]*4 + [80]*2 + [120]*4)
    assert d.bars[4].tempo_mark.source == "review"
    d = song([120]*4 + [80]*5 + [120]*4)
    assert d.bars[4].tempo_mark.source == "auto"
    assert d.bars[9].tempo_mark.kind == "return"


def test_integer_labels_preserve_fractional_clock():
    from app.pipeline.tempo import label
    d = song([117, 120.5, 120.5, 120.5, 120.5])
    assert label(d.bars[0].tempo_mark) == "BPM 121"
    assert d.beats[5].time_sec - d.beats[4].time_sec == pytest.approx(60/120.5)
    assert "120.5 BPM" not in render_score_html(d)


@pytest.mark.parametrize("mode", ["agree", "silence", "disagree", "manual", "tacet", "no_drum"])
def test_compensated_jitter_needs_two_attacks(tmp_path, mode):
    import soundfile as sf
    from app.pipeline.stage3_transcribe import _Evidence
    from app.pipeline.strike_grid import stabilize_beats

    frames = [b.model_dump() for b in song([120]*5).bars]
    original = frames[2]["beat_times"][1]
    frames[2]["beat_times"][1] += .03
    if mode == "manual":
        frames[2]["tempo_edit"] = {"kind": "step"}
    if mode == "tacet":
        frames[2]["is_tacet"] = True
    mix = tmp_path / "mix.wav"
    y = np.zeros(120000)
    pos = round((original + (.03 if mode == "disagree" else 0))*12000)
    if mode != "silence":
        y[pos:pos+120] = .7
    sf.write(mix, y, 12000)
    act = np.zeros((1000,5))
    if mode != "no_drum":
        act[round(original*100),0] = .9
    expected = deepcopy(frames)
    if mode == "agree":
        expected[2]["beat_times"][1] = original
    stabilize_beats(frames, _Evidence(act), mix)
    assert frames == expected
