"""Opt-in metadata only. One bounded, private local trace per project."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import logging
import os
from pathlib import Path
import tempfile

_active = ContextVar("drum_trace", default=None)
MAX_BYTES = 4 * 1024 * 1024


def enabled():
    return _active.get() is not None


def experimental(rule: str) -> bool:
    return rule in os.getenv("DRUM_EXPERIMENTS", "").upper().split(",")


def key(source, t, voice):
    return f"{source}/{round(float(t)*1000000)}/{voice}"


def record(source, t, voice, rule, outcome, **fields):
    state = _active.get()
    if not state or state["full"]:
        return
    try:
        row = dict(candidateId=key(source,t,voice), source=source, time=round(float(t),6),
                   voice=voice, rule=rule, outcome=outcome, **fields)
        data = (json.dumps(row, ensure_ascii=False, default=float, allow_nan=False)+"\n").encode()
        if state["stream"].tell()+len(data) > MAX_BYTES-128:
            state["stream"].write(b'{"outcome":"truncated"}\n')
            state["full"] = True
        else:
            state["stream"].write(data)
    except (OSError, TypeError, ValueError):
        state["full"] = True
        logging.warning("Diagnostic trace stopped", exc_info=True)


@contextmanager
def local_trace(folder: Path):
    if os.getenv("DRUM_TRACE") != "1":
        yield
        return
    try:
        stream = tempfile.NamedTemporaryFile(dir=folder, prefix=".trace-", delete=False)
    except OSError:
        logging.warning("Cannot start local trace")
        yield
        return
    token = _active.set({"stream":stream, "full":False})
    try:
        yield
    finally:
        _active.reset(token)
        try:
            stream.close()
            Path(stream.name).replace(folder / ".drum-trace.jsonl")
        except OSError:
            logging.warning("Could not finalize trace", exc_info=True)
            Path(stream.name).unlink(missing_ok=True)


def grid_snapshot(bars, stage):
    if not enabled():
        return
    for bar in bars:
        slots = [(i//4,4,i%4,sl) for i,sl in enumerate(bar.grid_16)]
        slots.extend((g.beat,g.division,i,sl) for g in bar.tuplets for i,sl in enumerate(g.hits))
        replaced = {g.beat for g in bar.tuplets}
        for beat,division,pos,sl in slots:
            if not sl:
                continue
            times = [*bar.beat_times, bar.end_sec]
            if beat < 0 or beat + 1 >= len(times) or division <= 0:
                record("grid", bar.start_sec, "unknown", stage, "invalid_grid", bar=bar.bar)
                continue
            start, end = times[beat:beat+2]
            snap = start + (end-start)*pos/division
            for ev in sl:
                hidden = bar.is_tacet or (division == 4 and beat in replaced)
                record("hit", ev.time_sec if ev.time_sec is not None else snap, ev.v, stage,
                       "render_shadowed" if hidden else "kept",
                       bar=bar.bar, beat=beat+1, division=division, slot=pos, snap=snap)
