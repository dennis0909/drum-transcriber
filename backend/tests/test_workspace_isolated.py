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
