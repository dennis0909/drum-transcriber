"""Synthetic scores only. No lifespan, queue recovery, or real exporter."""
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture
def library(tmp_path, monkeypatch):
    root = tmp_path / "projects"
    monkeypatch.setenv("DRUM_PROJECTS_DIR", str(root))
    monkeypatch.setenv("DRUM_DATA_DIR", str(tmp_path / "jobs"))
    from app.api import songs
    app = FastAPI()
    app.include_router(songs.router)
    assert songs.get_projects_root().resolve() == root
    demo = Path(__file__).resolve().parents[2] / "frontend/public/demo"
    for name in ("alpha", "beta"):
        folder = root / name
        folder.mkdir(parents=True)
        doc = json.loads((demo / "demo-rock-anthem/score.json").read_text())
        doc["meta"]["title"] = name
        (folder / "score.json").write_text(json.dumps(doc))
    def fail(*args):
        raise RuntimeError("simulated export failure")
    monkeypatch.setattr(songs, "re_export_project", fail)
    return TestClient(app, raise_server_exceptions=False), root


def test_missing_or_foreign_revision_never_writes(library):
    api, root = library
    path = root / "beta/score.json"
    before = hashlib.sha256(path.read_bytes()).digest()
    a = api.get("/songs/alpha")
    b = api.get("/songs/beta")
    url = "/songs/beta/score?reexport=false"
    assert api.put(url, json=a.json()).status_code == 428
    assert a.headers["etag"] != b.headers["etag"]
    assert api.put(url, json=a.json(), headers={"If-Match": a.headers["etag"]}).status_code == 412
    assert api.put(url, json=a.json(), headers={"If-Match": b.headers["etag"]}).status_code == 409
    assert hashlib.sha256(path.read_bytes()).digest() == before
    assert not (root / "beta/corrections.jsonl").exists()


def test_single_winner_and_new_version(library):
    api, _ = library
    r = api.get("/songs/alpha")
    def save(i):
        payload = r.json()
        payload["bars"][4]["cue"] = str(i)
        return api.put("/songs/alpha/score?reexport=false", json=payload, headers={"If-Match": r.headers["etag"]})
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(save, (1, 2)))
    assert sorted(r.status_code for r in results) == [200, 412]
    saved = next(x for x in results if x.status_code == 200)
    current = api.get("/songs/alpha")
    assert saved.headers["etag"] == current.headers["etag"] != r.headers["etag"]
    assert saved.json() == current.json()


def test_persisted_even_if_reexport_fails(library):
    api, _ = library
    r = api.get("/songs/alpha")
    payload = r.json()
    payload["bars"][1]["cue"] = "edited"
    saved = api.put("/songs/alpha/score", json=payload, headers={"If-Match": r.headers["etag"]})
    assert saved.status_code == 200
    assert saved.headers["x-export-status"] == "failed"
    current = api.get("/songs/alpha")
    assert current.json()["bars"][1]["cue"] == "edited"
    assert saved.headers["etag"] == current.headers["etag"]


def test_failed_export_blocks_stale_files_and_retry_checks_revision(library, monkeypatch):
    from app.api import songs
    api, root = library
    url = "/songs/alpha"
    before = api.get(url)
    doc = before.json()
    doc["bars"][0]["cue"] = "changed"
    old = {"If-Match": before.headers["etag"]}
    result = api.put(url + "/score", json=doc, headers=old)
    assert api.get(url).headers["x-export-status"] == "failed"
    assert api.get(url + "/media/synth").status_code == 409
    assert api.get(url + "/exports/pdf").status_code == 409
    assert api.post(url + "/reexport", headers=old).status_code == 412
    monkeypatch.setattr(songs, "re_export_project", songs._load_score)
    retry = api.post(url + "/reexport", headers={"If-Match": result.headers["etag"]})
    assert retry.status_code == 200
    assert retry.json() == doc
    assert not (root / "alpha/.exports-pending").exists()
    assert "x-export-status" not in api.get(url).headers


def test_first_known_score_separate_from_edits(library):
    api, root = library
    current = api.get("/songs/alpha")
    first = current.json()
    for i in range(2):
        edit = current.json()
        edit["bars"][1]["cue"] = f"manual-{i}"
        current = api.put("/songs/alpha/score?reexport=false",json=edit,
                          headers={"If-Match":current.headers["etag"]})
        assert current.status_code == 200
    history = root/"alpha"/".score-history"
    assert json.loads((history/"first-known.json").read_text()) == first
    assert len(list(history.glob("before-*.json"))) == 2

def test_midi_origin_not_written_to_project(library):
    from io import BytesIO
    import mido
    api, root = library
    folder = root/"alpha"
    path = folder/"score.json"
    doc = json.loads(path.read_text())
    lead = .57
    for b in doc["bars"]:
        b["start_sec"] += lead
        b["end_sec"] += lead
        b["beat_times"] = [t + lead for t in b["beat_times"]]
    for beat in doc["beats"]:
        beat["time_sec"] += lead
    doc["meta"]["duration_sec"] += lead
    before = json.dumps(doc)
    path.write_text(before)
    start = {}
    for origin in ["bar", "song"]:
        resp = api.get("/songs/alpha/exports/midi?download=1&origin="+origin)
        assert resp.status_code == 200
        assert origin+".mid" in resp.headers["content-disposition"]
        seconds = 0
        for msg in mido.MidiFile(file=BytesIO(resp.content)):
            seconds += msg.time
            if msg.type == "note_on" and msg.velocity:
                start[origin] = seconds
                break
    assert start["song"]-start["bar"] == pytest.approx(doc["bars"][0]["start_sec"], abs=.001)
    assert list(folder.iterdir()) == [path] and path.read_text() == before

def test_pack_download_chooses_origin_and_blocks_stale_files(library):
    import os
    api, root = library
    folder = root/"alpha"
    exports = folder/"exports"
    exports.mkdir()
    url = "/songs/alpha/exports/stems_pack"
    (exports/"stems_pack.zip").write_bytes(b"song")
    assert api.get(url).content == b"song"
    assert api.get(url+"?origin=bar").status_code == 404
    trimmed = exports/"stems_pack_bar.zip"
    trimmed.write_bytes(b"bar")
    assert api.get(url+"?origin=bar").content == b"bar"
    assert api.get(url+"?origin=other").status_code == 422
    os.utime(trimmed, (1, 1))
    assert api.get(url+"?origin=bar").status_code == 409


def _paired_editions(root):
    folder = root / "alpha"
    docs = folder / ".score-editions"
    doc = json.loads((folder / "score.json").read_bytes())
    for edition in ("enhanced", "legacy"):
        (docs / edition).mkdir(parents=True)
        output = folder if edition == "enhanced" else docs / edition
        doc["meta"]["models_used"]["score_edition"] = edition
        doc["bars"][0]["cue"] = edition
        (output / "score.json").write_text(json.dumps(doc))
        (output / "exports").mkdir()
        for filename in ("drums.mid", "drums_synth.wav", "drum_score.pdf", "drum_score.html",
                         "compare_mix.mp3", "backing_plus_drums.mp3"):
            (output / "exports" / filename).write_text(edition)
    return folder


def test_edition_round_trip_and_preconditions(library):
    client, root = library
    folder = _paired_editions(root)
    api = "/songs/alpha"
    switch = api + "/editions/"
    token = {"If-Match": client.get(api).headers["etag"]}
    assert client.post(switch+"legacy").status_code == 428
    assert client.post(switch+"legacy", headers=token).json()["bars"][0]["cue"] == "legacy"
    assert client.post(switch+"enhanced", headers=token).status_code == 412
    assert (folder / "exports/drums.mid").read_text() == "legacy"
    old = client.get(api)
    new = client.post(switch+"enhanced", headers={"If-Match":old.headers["etag"]})
    assert new.json()["bars"][0]["cue"] == "enhanced"
    assert (folder / "exports/drums.mid").read_text() == "enhanced"


def test_missing_export_does_not_switch(library):
    client, root = library
    folder = _paired_editions(root)
    (folder / ".score-editions/legacy/exports/drums.mid").unlink()
    token = {"If-Match": client.get("/songs/alpha").headers["etag"]}
    assert client.post("/songs/alpha/editions/legacy", headers=token).status_code == 409
    assert (folder / "exports/drums.mid").read_text() == "enhanced"


def test_edition_rollback_on_failed_score_commit(library, monkeypatch):
    from app.api import songs
    client, root = library
    folder = _paired_editions(root)
    write = songs.write_score_atomic

    def fail(path, score):
        if path == folder / "score.json":
            raise OSError("simulated disk full")
        write(path, score)
    monkeypatch.setattr(songs, "write_score_atomic", fail)
    token = {"If-Match": client.get("/songs/alpha").headers["etag"]}
    assert client.post("/songs/alpha/editions/legacy", headers=token).status_code == 500
    assert (folder / "exports/drums.mid").read_text() == "enhanced"
    assert (folder / ".score-editions/legacy/exports/drums.mid").read_text() == "legacy"
    assert not (folder / ".exports-pending").exists()


def _learning_song(root):
    path = root / "alpha/score.json"
    doc = json.loads(path.read_bytes())
    doc["meta"]["models_used"]["score_edition"] = "nuance"
    for bar in doc["bars"][:5]:
        bar.update(is_tacet=False,feel="standard",local_bpm=120,tuplets=[],
                   grid_16=[[{"v":"SD" if n==4 else "HH","vel":90}] if n%2==0 else []
                            for n in range(16)])
    path.write_text(json.dumps(doc))


def test_learning_repeated_saves_conflict_revert_and_scope(library):
    api, root = library
    _learning_song(root)
    url="/songs/alpha"
    def correct(number,voice):
        current=api.get(url)
        doc=current.json()
        doc["bars"][number-1]["grid_16"][4]=[{"v":voice,"vel":44}]
        saved=api.put(url+"/score?reexport=false",json=doc,headers={"If-Match":current.headers["etag"]})
        assert saved.status_code==200
        return saved.headers["etag"]
    def ask(token,bar=5):
        return api.get(url+f"/corrections/{bar}",headers={"If-Match":token})
    token=correct(1,"SG")
    assert ask(token).json()==[]
    current=correct(2,"SG")
    assert ask(token).status_code==412
    assert ask(current).json()==[dict(beat=1,division=4,slot=0,add=["SG"],remove=["SD"],examples=[1,2])]
    assert ask(current,1).json()==[]
    assert api.get(url+"/corrections/5").status_code==428
    current=correct(3,"SR")
    assert ask(current).json()==[]
    current=correct(3,"SD")
    assert ask(current).json()[0]["examples"]==[1,2]
    with (root/"alpha/corrections.jsonl").open("a") as stream:
        stream.write("truncated")
    assert ask(current).json()[0]["add"]==["SG"]
    path=root/"alpha/score.json"
    doc=json.loads(path.read_bytes())
    doc["meta"]["models_used"]["score_edition"]="legacy"
    path.write_text(json.dumps(doc))
    assert ask(api.get(url).headers["etag"]).json()==[]


def test_learning_32nd_kick_no_transfer_across_subdivision(library):
    api,root=library
    _learning_song(root)
    path=root/"alpha/score.json"
    doc=json.loads(path.read_bytes())
    for b in doc["bars"][:3]:
        b["grid_16"][:4]=[[],[],[],[]]
        b["tuplets"]=[dict(beat=0,division=8,hits=[[{"v":"BD","vel":95}]]+[[] for _ in range(7)])]
    path.write_text(json.dumps(doc))
    res=api.get("/songs/alpha")
    doc=res.json()
    for b in doc["bars"][:2]:
        b["tuplets"][0]["hits"][1]=[{"v":"BD","vel":90}]
    update=api.put("/songs/alpha/score?reexport=false",json=doc,headers={"If-Match":res.headers["etag"]})
    head={"If-Match":update.headers["etag"]}
    assert api.get("/songs/alpha/corrections/3",headers=head).json()[0]["division"]==8
    assert api.get("/songs/alpha/corrections/4",headers=head).json()==[]


def test_manual_tempo_api_owns_grid_and_undo(library):
    api,root=library
    path="/songs/alpha"
    response=api.get(path)
    before=response.json()
    doc=response.json()
    def put():
        return api.put(path+"/score?reexport=false",json=doc,headers={"If-Match":response.headers["etag"]})
    edit=doc["bars"][4]
    edit["tempo_edit"]={"kind":"rit","beat":4,"bpm":75}
    assert put().status_code==422
    assert api.get(path).json()==before
    edit["tempo_edit"]={"kind":"step","beat":2,"bpm":111}
    edit["original_beats"]=[0]
    saved=put()
    assert saved.status_code==200
    assert put().status_code==412
    response=saved
    doc=response.json()
    assert doc["bars"][4]["tempo_mark"]["bpm"]==111
    assert doc["bars"][4]["original_beats"]==before["bars"][4]["beat_times"]
    assert doc["beats"][17]["local_bpm"]==111
    doc["bars"][4]["tempo_edit"]=None
    assert put().json()["bars"][4]["beat_times"]==before["bars"][4]["beat_times"]


@pytest.mark.parametrize("old,new", [("SD", "SG"), ("CR", "RD"), ("RD", "CR")])
def test_net_edits_survive_upgrade_but_not_retiming_or_undo(library, old, new):
    api, root = library
    _learning_song(root)
    path = root / "alpha/score.json"
    doc = json.loads(path.read_bytes())
    for i, bar in enumerate(doc["bars"][:5]):
        slots = bar["grid_16"]
        slots[4] = [{"v": old, "vel": 90}, {"v": "BD", "vel": 90}]
        if i >= 2:  # different ending, same second beat
            for j in range(8, 16):
                slots[j] = []
    path.write_text(json.dumps(doc))

    def edit(n, j, voice):
        response = api.get("/songs/alpha")
        score = response.json()
        score["bars"][n-1]["grid_16"][j][0]["v"] = voice
        saved = api.put("/songs/alpha/score?reexport=false", json=score,
                        headers={"If-Match": response.headers["etag"]})
        assert saved.status_code == 200

    def hints():
        token = api.get("/songs/alpha").headers["etag"]
        return api.get("/songs/alpha/corrections/5", headers={"If-Match": token}).json()

    edit(1, 4, new)
    edit(1, 12, "HO")
    assert hints() == []
    edit(2, 4, new)
    expected = [dict(beat=1, division=4, slot=0, add=[new], remove=[old], examples=[1, 2])]
    assert hints() == expected
    current = json.loads(path.read_bytes())
    current["meta"]["models_used"]["pipeline_rev"] = "upgraded"
    path.write_text(json.dumps(current))
    assert hints() == expected
    current["bars"][4]["grid_16"][4][0]["vel"] = 35
    path.write_text(json.dumps(current))
    assert hints() == []
    current["bars"][4]["grid_16"][4][0]["vel"] = 90
    current["bars"][0]["beat_times"][1] += .01
    path.write_text(json.dumps(current))
    assert hints() == []
    current["bars"][0]["beat_times"] = doc["bars"][0]["beat_times"]
    path.write_text(json.dumps(current))
    edit(1, 4, old)
    assert hints() == []


@pytest.mark.parametrize("old,new", [("CR","RD"), ("SD","SG")])
def test_learning_ignores_other_voicing_differences_and_remembers_veto(library, old, new):
    api, root = library
    _learning_song(root)
    path = root / "alpha/score.json"
    doc = json.loads(path.read_bytes())
    for i, bar in enumerate(doc["bars"][:5]):
        for n in [0, 4, 8]:
            bar["grid_16"][n] = [{"v": old if i < 2 or n == 4 else new, "vel": 90}]
    path.write_text(json.dumps(doc))
    url = "/songs/alpha"
    current = api.get(url)
    doc = current.json()
    for b in doc["bars"][:2]:
        b["grid_16"][4][0]["v"] = new
    saved = api.put(url+"/score?reexport=false", json=doc, headers={"If-Match":current.headers["etag"]})
    assert saved.status_code == 200
    headers = {"If-Match":saved.headers["etag"]}
    hints = url + "/corrections/5"
    endpoint = hints + "/preference"
    proposal = dict(beat=1, division=4, slot=0, add=[new], remove=[old])
    choice = dict(proposal, keep=True)
    item = dict(proposal, examples=[1,2])
    assert api.get(hints, headers=headers).json() == [item]
    before = (path.read_bytes(), (path.parent/"corrections.jsonl").read_bytes())
    assert api.put(endpoint, json=choice).status_code == 428
    assert api.put(endpoint, json=choice, headers={"If-Match":current.headers["etag"]}).status_code == 412
    assert api.put(endpoint, json=dict(choice, slot=1), headers=headers).status_code == 409
    kept = [dict(item, kept=True)]
    assert api.put(endpoint, json=choice, headers=headers).json() == kept
    assert api.get(hints, headers=headers).json() == []
    assert api.get(hints+"?include_kept=true", headers=headers).json() == kept
    assert api.get(url+"/corrections/4", headers=headers).json() == [item]
    assert api.put(endpoint, json=dict(choice, keep=False), headers=headers).json() == [item]
    assert before == (path.read_bytes(), (path.parent/"corrections.jsonl").read_bytes())
