"""Known events and negative controls for the articulation pass."""
import numpy as np
import pytest

from app.models.score import BarData,HitEvent,TupletGroup
from app.pipeline.nuance import _double_kicks,_ghosts,_rides,_wash
from app.pipeline.stage3_transcribe import _Evidence


def make_bar(n=1,beat=.5):
    t=n*beat*4
    return BarData(bar=n,start_sec=t,end_sec=t+beat*4,beat_times=[t+k*beat for k in range(4)],
                   local_bpm=60/beat)


def hit(v,t=None):
    return HitEvent(v=v,vel=100,time_sec=t)


@pytest.mark.parametrize("bpm",[100,120,150,180])
def test_double_roll_and_decay_control(bpm):
    b=make_bar(beat=60/bpm)
    sr=8000
    hi=np.zeros(sr*6)
    lo=np.zeros(sr*6)
    for k,t in enumerate(b.beat_times):
        b.grid_16[4*k]=[hit("BD",t),hit("HH",t)]
        for n in (0,1):
            start=round((t+n*60/bpm/8)*sr)
            if n==0 or k in (0,1):
                hi[start:start+50]=.5
            if n==0 or k in (0,2):
                lo[start:start+110]=.5
    _double_kicks([b],hi,lo,sr)
    assert len(b.tuplets)==1
    g=b.tuplets[0]
    assert g.beat==0 and g.division==8
    assert [e.v for e in g.hits[0]]==["BD","HH"]
    assert [e.v for e in g.hits[1]]==["BD"]
    assert not any(b.grid_16[:4]) and b.needs_review


def test_preserve_tuplets_and_rests():
    b=make_bar()
    b.tuplets=[TupletGroup(beat=0,division=3,hits=[[hit("BD")],[],[]])]
    rest=make_bar(2)
    rest.is_tacet=True
    before=[b.model_dump(),rest.model_dump()]
    _double_kicks([b,rest],np.ones(8000),np.ones(8000),1000)
    assert [b.model_dump(),rest.model_dump()]==before


def test_ghost_relative_to_song_and_model():
    bars=[make_bar(i) for i in range(1,5)]
    y=np.zeros(12000)
    a=np.zeros((1200,5))
    for bar in bars:
        for k,t in enumerate(bar.beat_times):
            bar.grid_16[k*4]=[hit("SD")]
            j=round(t*1000)
            y[j:j+40]=.5
            bar.grid_16[k*4+1]=[hit("SD")]
            y[j+125:j+165]=.13 if k!=2 else .45
            if k!=1:
                a[round((t+.125)*100),1]=.32
    _ghosts(bars,{"snare":y},_Evidence(a),None,1000)
    assert [bars[0].grid_16[j][0].v for j in (1,5,9)]==["SG","SD","SD"]
    assert bars[0].grid_16[1][0].vel<=55


@pytest.mark.parametrize("support",[True,False])
def test_ride_needs_dominant_stem_and_context(support):
    b=make_bar()
    for k in [0,4,8,12]:
        b.grid_16[k]=[hit("RD")]
    a=np.zeros((500,5))
    a[225,4]=.81
    y=np.zeros(5000)
    y[2250:2270]=.12
    _rides([b],{"ride":y,"hh":y*0,"crash":y*(0 if support else 1)},_Evidence(a),_Evidence(a),1000)
    assert bool(b.grid_16[2])==support
    assert not b.grid_16[6]


@pytest.mark.parametrize("attacks",[True,False])
def test_crash_requires_both_periodic_contrast_and_individual_strikes(attacks):
    sr=44100
    rng=np.random.default_rng(567)
    bs=[make_bar(i) for i in range(1,6)]
    y=rng.normal(0,.004,14*sr)
    hat=rng.normal(0,.05,14*sr)
    for b in bs:
        for k,t in enumerate(b.beat_times):
            b.grid_16[k*4]=[hit("CR")]
            j=round(t*sr)
            decay=.045*np.exp(-np.arange(sr//2)/(sr*.16))
            y[j:j+sr//2]+=rng.normal(size=sr//2)*decay
            if attacks:
                n=j+sr//4
                y[n:n+1200]+=rng.normal(0,.055,1200)
    _wash(bs,{"crash":y,"hh":hat},sr)
    assert sum(len(s) for b in bs for s in b.grid_16[2::4])==(20 if attacks else 0)
