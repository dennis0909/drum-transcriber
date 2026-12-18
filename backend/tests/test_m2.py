"""No jobs, models, sample libraries or real recordings."""
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

from app.models.score import HitEvent, ScoreDocument, TupletGroup
from app.pipeline.stage3_transcribe import RawHit, _quantize_bars
from app.pipeline.stage4_audio import _collect_timed_events, _export_midi


def frame(bpm=120, n=1):
    t = (n - 1) * 240 / bpm
    return dict(bar=n, start_sec=t, end_sec=t + 240/bpm, beat_times=[t+i*60/bpm for i in range(4)],
                local_bpm=bpm, dynamics="mf", is_tacet=False, feel="standard", section_code="V")


def hit(t, v="BD", vel=90):
    return RawHit("kick" if v=="BD" else "snare", v, t, .6, .3, vel, .92)


def synthetic(lead):
    path = Path(__file__).resolve().parents[2]/"frontend/public/demo/demo-rock-anthem/score.json"
    doc = ScoreDocument.model_validate_json(path.read_text())
    pos = lead
    for k, bar in enumerate(doc.bars):
        bar.start_sec = pos
        bar.beat_times = []
        for j, beat in enumerate(doc.beats[k*4:k*4+4]):
            beat.time_sec = pos
            bar.beat_times.append(pos)
            pos += [.4, .58234, .43, .551][j]
        bar.end_sec = pos
        bar.grid_16 = [[] for _ in range(16)]
        bar.tuplets = []
        if not bar.is_tacet:
            bar.grid_16[0] = [HitEvent(v="BD", vel=94)]
            bar.grid_16[7] = [HitEvent(v="SG", vel=45)]
            bar.tuplets = [TupletGroup(beat=3, division=3, hits=[[HitEvent(v="SD",vel=80)] for _ in range(3)])]
    doc.meta.duration_sec = pos
    doc.meta.anacrusis_beats = int(lead>0)
    return doc


def note_times(path):
    pos = 0
    for msg in mido.MidiFile(path):
        pos += msg.time
        if msg.type == "note_on" and msg.velocity:
            yield pos


@pytest.mark.parametrize("lead", [0, .57, 2.34])
def test_song_midi(tmp_path, lead):
    doc = synthetic(lead)
    _export_midi(doc, tmp_path/"song.mid")
    predicted = list(note_times(tmp_path/"song.mid"))
    expected = [t for t, _ in _collect_timed_events(doc)]
    assert len(expected) == len(predicted)
    errors = 1000*np.abs(np.subtract(expected, predicted))
    print("song lead", lead, "ms median,p95,max", np.percentile(errors,[50,95,100]))
    assert np.median(errors) <= 5 and np.percentile(errors,95) <= 20


def test_empty_non_tacet():
    bar = _quantize_bars([], [frame()], 4)[0]
    assert bar.needs_review and bar.confidence <= .5
    assert not _quantize_bars([], [dict(frame(),is_tacet=True)], 4)[0].needs_review


@pytest.mark.parametrize("bpm,voice",[(140,"BD"),(120,"HH"),(100,"SG")])
def test_double(bpm, voice, monkeypatch):
    monkeypatch.setenv("DRUM_EXPERIMENTS","D05")
    b = _quantize_bars([hit(t, voice) for t in (0,60/bpm/8)], [frame(bpm)], 4)[0]
    assert b.tuplets and b.tuplets[0].division == 8
    assert all(b.tuplets[0].hits[:2])


@pytest.mark.parametrize("lead", [0,.57,2.34])
def test_bar_origin_and_click_alignment(tmp_path, lead):
    from app.pipeline.stems_pack import render_metronome_wav
    doc = synthetic(lead)
    (tmp_path/"exports").mkdir()
    (tmp_path/"stems").mkdir()
    (tmp_path/"score.json").write_text(doc.model_dump_json())
    sr = 8000
    sf.write(tmp_path/"stems/drums.wav", np.zeros(round(sr*doc.meta.duration_sec)),sr)
    for origin in ("bar","song"):
        zero = lead if origin=="bar" else 0
        midi = tmp_path/(origin+".mid")
        _export_midi(doc,midi,origin=origin)
        expected = [t-zero for t,_ in _collect_timed_events(doc)]
        assert list(note_times(midi)) == pytest.approx(expected,abs=.001)
        audio,rate = sf.read(render_metronome_wav(tmp_path,origin))
        samples = np.flatnonzero(np.abs(audio[:,0])>.01)
        onsets = samples[np.r_[True,np.diff(samples)>sr*.1]]/rate
        assert onsets == pytest.approx([b.time_sec-zero for b in doc.beats],abs=.001)


def test_roll(tmp_path):
    doc = synthetic(.57)
    doc.bars[2].grid_16[0] = [HitEvent(v="RC",vel=95)]
    _export_midi(doc,tmp_path/"roll.mid")
    times=list(note_times(tmp_path/"roll.mid"))
    assert len(times) == len(_collect_timed_events(doc))+7
    assert times[:8] == pytest.approx([doc.bars[2].start_sec+i*.4/8 for i in range(8)], abs=.001)


def test_bounded_trace_and_conflict(tmp_path,monkeypatch):
    import json
    from app.pipeline import event_trace as trace
    from app.pipeline.diagnostics import explain_candidate
    hits=[hit(.001),hit(.003),hit(0,"SD"),hit(0,"FT"),hit(0,"HH")]
    with trace.local_trace(tmp_path):
        base=_quantize_bars(hits,[frame()],4)
    assert not list(tmp_path.iterdir())
    monkeypatch.setenv("DRUM_TRACE","1")
    with trace.local_trace(tmp_path):
        assert _quantize_bars(hits,[frame()],4)==base
        trace.grid_snapshot(base,"final")
    path=tmp_path/".drum-trace.jsonl"
    rows=[json.loads(r) for r in path.read_text().splitlines()]
    assert explain_candidate(rows,0,["BD"])=="merged"
    assert explain_candidate(rows,1,["SD"])=="no_candidate"
    assert any(r["rule"]=="limb_limit" and r["outcome"]=="rejected" for r in rows)
    assert any(r.get("slot")==0 for r in rows)
    monkeypatch.setattr(trace,"MAX_BYTES",512)
    with trace.local_trace(tmp_path):
        _quantize_bars(hits,[frame()],4)
    assert path.stat().st_size<=512 and "truncated" in path.read_text()


@pytest.mark.parametrize("bpm", [80,100,120,125,140,180])
@pytest.mark.parametrize("div", [3,4,6,8])
def test_feet_and_carry(bpm,div,monkeypatch):
    monkeypatch.setenv("DRUM_EXPERIMENTS","D05")
    hits=[hit(i*60/bpm/div) for i in range(div)]+[hit(240/bpm-.009)]
    b,c=_quantize_bars(hits,[frame(bpm),frame(bpm,2)],4)
    if div==4:
        assert all(b.grid_16[:4])
    else:
        assert b.tuplets[0].division==div and all(b.tuplets[0].hits)
    assert c.grid_16[0][0].v=="BD"


def test_decay_valley(monkeypatch):
    from app.pipeline.stage3_transcribe import _suppress_decay_echoes
    from app.pipeline.adtof_adapter import _dedup_peaks_by_wait
    p=np.zeros(25)
    p[[10,15]]=[.9,.75]
    assert len(_dedup_peaks_by_wait([.1,.15],p,100,.065))==1
    monkeypatch.setenv("DRUM_EXPERIMENTS","D05")
    assert len(_dedup_peaks_by_wait([.1,.15],p,100,.065))==2
    y=np.zeros(310)
    y[100:115]=.5
    c=[(.1,.5,.45,.9),(.15,.4,.3,.8)]
    assert len(_suppress_decay_echoes(c,y,1000,"kick"))==1
    y[150:170]=.4
    assert len(_suppress_decay_echoes(c,y,1000,"kick"))==2
    y[115:150]=.45
    assert len(_suppress_decay_echoes(c,y,1000,"kick"))==1


@pytest.mark.parametrize("flag",["D03","D04"])
def test_review_only(flag,monkeypatch):
    from app.pipeline.stage3_transcribe import _flag_contested_hits, _Evidence
    monkeypatch.setenv("DRUM_EXPERIMENTS",flag)
    ev=_Evidence(np.full((210,5),.2))
    audio={k:np.zeros(2000) for k in ["crash","snare","ride","hh"]}
    audio["snare"][500:530]=.4
    low=np.zeros(2000)
    for real in (False,True):
        low[500:545]=.25 if real else .001
        audio["crash"][:]=.1 if not real else 0
        audio["crash"][750:780]=.1
        bars=_quantize_bars([hit(.5,"SD")],[frame()],4)
        _flag_contested_hits(bars,audio,[(.5,.5,.25)],low,ev,1000)
        assert bars[0].needs_review == real
        assert sum(map(len,bars[0].grid_16))==1

@pytest.mark.parametrize("lead", [0, .57, 2.34])
def test_impulse_wav_vs_midi(lead, tmp_path, monkeypatch):
    from app.pipeline import stage4_audio as render
    doc = synthetic(lead)
    impulses = {v: [np.full((6, 2), .5, np.float32)] for v in ("BD", "SD", "SG")}
    monkeypatch.setattr(render, "_load_kit_layers", lambda *_: (impulses, False))
    render._render_drums_wav(doc, tmp_path/"kit.wav")
    _export_midi(doc, tmp_path/"kit.mid", origin="song")
    y, sr = sf.read(tmp_path/"kit.wav")
    active = np.flatnonzero(np.abs(y[:, 0]) > .01)
    t = active[np.r_[True, np.diff(active) > 1]] / sr
    expected = np.array(list(note_times(tmp_path/"kit.mid")))
    assert len(t) == len(expected) > 0
    err = np.abs(t - expected) * 1000
    print("kit vs MIDI", lead, len(t), "median,p95,max ms", np.percentile(err, [50, 95, 100]))
    assert np.max(err) < .1


def test_detector_reason_from_kit_voice(tmp_path, monkeypatch):
    import json
    from app.pipeline import event_trace as trace
    from app.pipeline.diagnostics import explain_candidate
    from app.pipeline.stage3_transcribe import _Evidence, _fuse_kick_hits, _reroute_mix_snares
    monkeypatch.setenv("DRUM_TRACE", "1")
    y = np.zeros(2000)
    y[300:324] = .5
    acts = np.zeros((200, 5))
    acts[:, 1] = .98
    ev = _Evidence(acts)
    with trace.local_trace(tmp_path):
        kicks, _ = _fuse_kick_hits({"kick": y}, y, y, y, y, [(.3, .5, .4)],
                                   [], [], [(0, 2)], ev, 1000)
        assert not kicks
        toms, snares = _reroute_mix_snares([hit(.6, "FT"), hit(.9, "FT")], [.9], ev)
        assert not toms and [h.time_sec for h in snares] == [.6]
        trace.grid_snapshot(_quantize_bars(snares, [frame()], 4), "final")
    rows = [json.loads(line) for line in (tmp_path/".drum-trace.jsonl").read_text().splitlines()]
    assert explain_candidate(rows, .3, ["BD"]) == "rejected"
    assert explain_candidate(rows, .6, ["FT"]) == "rerouted"
    assert explain_candidate(rows, .6, ["SD"]) == "kept"
    assert explain_candidate(rows, .9, ["FT"]) == "rejected"
    assert explain_candidate(rows, 1.5, ["FT"]) == "no_candidate"


@pytest.mark.parametrize("origin", ["song", "bar"])
def test_pack_origin_and_originals(tmp_path, monkeypatch, origin):
    """Exercise the zip writer only. No worker, separation, model, or source audio."""
    import io
    import zipfile
    from app.pipeline import stems_pack as pack
    doc = synthetic(.57)
    (tmp_path/"score.json").write_text(doc.model_dump_json())
    (tmp_path/"stems").mkdir()
    (tmp_path/"exports").mkdir()
    source = tmp_path/"stems/drums.wav"
    rate = 8000
    samples = np.zeros((2*rate, 2))
    samples[4560] = [.25, -.25]
    sf.write(source, samples, rate)
    original = source.read_bytes()
    monkeypatch.setattr(pack, "_find_source_audio", lambda *_: None)
    monkeypatch.setattr(pack, "split_instruments", lambda *_: None)
    options = {} if origin == "song" else {"origin": origin}
    archive = pack.build_stems_pack(tmp_path, tmp_path, "mock", **options)
    assert archive.name == ("stems_pack.zip" if origin == "song" else "stems_pack_bar.zip")
    shift = 4560 if origin == "bar" else 0
    with zipfile.ZipFile(archive) as z:
        drums, sr = sf.read(io.BytesIO(z.read("mock/01_drums.wav")))
        click, cr = sf.read(io.BytesIO(z.read("mock/09_metronome.wav")))
    assert sr == cr == rate
    assert len(drums) == len(click) == len(samples)-shift
    assert np.argmax(drums[:, 0]) == 4560-shift
    assert np.flatnonzero(click[:, 0])[0] == 4560-shift+1
    assert source.read_bytes() == original
