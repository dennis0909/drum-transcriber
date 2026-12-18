"""FastAPI integration tests for Drum Transcriber Studio API."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

import pytest
from fastapi.testclient import TestClient

from app.api.heavy_lock import HeavyWorkLock
from app.api.ingest_guard import canonical_url
from app.api.job_manager import JobManager
from app.main import app
from app.models.score import HitEvent, ScoreDocument
from app.pipeline.drum_track import detach_drum_track, estimate_alignment, source_is_drums_only
from app.pipeline.orchestrator import _stored_bpm_hint

client = TestClient(app)

BENCHMARKS_ROOT = Path(__file__).resolve().parents[2] / "data" / "benchmarks"
REAL_PROJECT = BENCHMARKS_ROOT / "xiangyang-sen"


@pytest.fixture(autouse=True)
def _serve_benchmark_projects(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Read the frozen benchmark copies, never the user's live library (tests needing a writable root override this).
    monkeypatch.setenv("DRUM_PROJECTS_DIR", str(BENCHMARKS_ROOT))
    # The job queue file and heavy-work lock live under the data dir: never touch the real one from tests.
    monkeypatch.setenv("DRUM_DATA_DIR", str(tmp_path / "_data"))


def test_health() -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert isinstance(body["mps"], bool)


def test_list_and_get_song() -> None:
    res = client.get("/api/songs")
    assert res.status_code == 200
    songs = res.json()
    assert any(s["id"] == "xiangyang-sen" for s in songs)

    res_one = client.get("/api/songs/xiangyang-sen")
    assert res_one.status_code == 200
    doc = ScoreDocument.model_validate(res_one.json())
    assert doc.meta.total_bars == 76


def test_render_systems_and_waveform() -> None:
    res_sys = client.get("/api/songs/xiangyang-sen/render-systems")
    assert res_sys.status_code == 200
    payload = res_sys.json()
    assert payload["total_bars"] == 76
    assert "Crash Roll" in payload["legend_svg"]
    assert len(payload["systems"]) >= 10
    first_bar = payload["systems"][0]["bars"][0]
    assert first_bar["w"] > 0

    res_wf = client.get("/api/songs/xiangyang-sen/waveform")
    assert res_wf.status_code == 200
    wf = res_wf.json()
    assert len(wf["peaks"]) == 800
    assert min(wf["peaks"]) >= 0.0 and max(wf["peaks"]) <= 1.0


def test_media_and_export_downloads() -> None:
    for track in ("compare_mix", "drums_ab", "backing_plus_drums", "drums", "synth"):
        res_media = client.get(f"/api/songs/xiangyang-sen/media/{track}")
        assert res_media.status_code == 200, f"media/{track} failed: {res_media.status_code}"
        assert res_media.headers["content-type"].startswith("audio/mpeg")
        assert len(res_media.content) > 100_000, f"media/{track} unexpectedly tiny"

    res_pdf = client.get("/api/songs/xiangyang-sen/exports/pdf?download=1")
    assert res_pdf.status_code == 200
    assert res_pdf.headers["content-type"].startswith("application/pdf")
    assert "filename*=UTF-8''" in res_pdf.headers.get("content-disposition", "")
    assert res_pdf.content[:4] == b"%PDF"


def test_invalid_url_rejected() -> None:
    res = client.post("/api/jobs/url", json={"url": "file:///etc/passwd"})
    assert res.status_code == 400


def test_isolated_edit_reexport_and_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not REAL_PROJECT.exists():
        pytest.skip("xiangyang-sen benchmark project missing")

    monkeypatch.setenv("DRUM_PROJECTS_DIR", str(tmp_path))
    tmp_song = tmp_path / "tmp-edit-test"
    tmp_song.mkdir(parents=True)
    shutil.copy2(REAL_PROJECT / "source.mp3", tmp_song / "source.mp3")
    shutil.copy2(REAL_PROJECT / "score.json", tmp_song / "score.json")
    (tmp_song / "stems").symlink_to(REAL_PROJECT / "stems")

    doc = ScoreDocument.model_validate_json((tmp_song / "score.json").read_text(encoding="utf-8"))
    target_bar = doc.bars[16]  # Bar 17
    target_bar.cue = "API編輯測試過門"
    target_bar.grid_16[0].append(HitEvent(v="T1", vel=105))

    version = client.get("/api/songs/tmp-edit-test").headers["etag"]
    res_put = client.put("/api/songs/tmp-edit-test/score?reexport=true", json=doc.model_dump(),
                         headers={"If-Match": version})
    assert res_put.status_code == 200
    updated = ScoreDocument.model_validate(res_put.json())
    assert updated.bars[16].cue == "API編輯測試過門"
    assert (tmp_song / "exports" / "drum_score.pdf").exists()
    assert (tmp_song / "exports" / "drums.mid").exists()
    assert (tmp_song / "exports" / "drums_synth.wav").exists()

    corrections = (tmp_song / "corrections.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(corrections) == 1
    row = json.loads(corrections[0])
    assert row["bar"] == 17 and "T1" in row["after"]["grid_16"][0] and "T1" not in row["before"]["grid_16"][0]

    res_del = client.delete("/api/songs/tmp-edit-test")
    assert res_del.status_code == 200
    assert not tmp_song.exists()


def test_drum_kits_list_and_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    res_kits = client.get("/api/songs/drum-kits")
    assert res_kits.status_code == 200
    kits = res_kits.json()
    kit_ids = {k["id"] for k in kits}
    assert {"black_pearl", "red_zeppelin", "pop_bright"} <= kit_ids

    if not REAL_PROJECT.exists():
        pytest.skip("xiangyang-sen benchmark project missing")

    monkeypatch.setenv("DRUM_PROJECTS_DIR", str(tmp_path))
    tmp_song = tmp_path / "tmp-kit-test"
    tmp_song.mkdir(parents=True)
    shutil.copy2(REAL_PROJECT / "source.mp3", tmp_song / "source.mp3")
    shutil.copy2(REAL_PROJECT / "score.json", tmp_song / "score.json")
    (tmp_song / "stems").symlink_to(REAL_PROJECT / "stems")

    res_switch = client.post("/api/songs/tmp-kit-test/kit", json={"drum_kit": "red_zeppelin"})
    assert res_switch.status_code == 200
    updated = ScoreDocument.model_validate(res_switch.json())
    assert updated.meta.drum_kit == "red_zeppelin"
    for fname in ("drums_synth.wav", "compare_mix.mp3", "backing_plus_drums.mp3", "drums.mid"):
        p = tmp_song / "exports" / fname
        assert p.exists(), f"Missing kit export {p}"
        assert p.stat().st_size > 1024, f"Kit export {p} unexpectedly tiny"

    res_bad = client.post("/api/songs/tmp-kit-test/kit", json={"drum_kit": "invalid_kit"})
    assert res_bad.status_code == 400


def test_library_playlists_and_reordering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not REAL_PROJECT.exists():
        pytest.skip("xiangyang-sen benchmark project missing")

    monkeypatch.setenv("DRUM_PROJECTS_DIR", str(tmp_path))
    base_score = ScoreDocument.model_validate_json((REAL_PROJECT / "score.json").read_text(encoding="utf-8"))
    for sid, title in (("song-a", "曲目 A"), ("song-b", "曲目 B"), ("song-c", "曲目 C")):
        sdir = tmp_path / sid
        sdir.mkdir(parents=True)
        sc = base_score.model_copy(deep=True)
        sc.meta.title = title
        (sdir / "score.json").write_text(sc.model_dump_json(), encoding="utf-8")

    res_init = client.get("/api/library")
    assert res_init.status_code == 200
    assert res_init.json()["playlists"] == []

    res_ord = client.put("/api/library/order", json={"song_ids": ["song-c", "song-a", "song-b"]})
    assert res_ord.status_code == 200
    assert res_ord.json()["song_order"] == ["song-c", "song-a", "song-b"]

    res_songs = client.get("/api/songs")
    assert res_songs.status_code == 200
    assert [s["id"] for s in res_songs.json()] == ["song-c", "song-a", "song-b"]

    res_pl = client.post("/api/library/playlists", json={"name": "練團歌單", "song_ids": ["song-b", "song-a"]})
    assert res_pl.status_code == 200
    pl = res_pl.json()
    pl_id = pl["id"]
    assert pl["name"] == "練團歌單"
    assert pl["song_ids"] == ["song-b", "song-a"]

    res_lib = client.get("/api/library")
    assert res_lib.status_code == 200
    assert any(p["id"] == pl_id for p in res_lib.json()["playlists"])

    res_upd = client.put(
        f"/api/library/playlists/{pl_id}",
        json={"name": "演出 Setlist", "song_ids": ["song-a", "song-b", "song-c"]},
    )
    assert res_upd.status_code == 200
    assert res_upd.json()["name"] == "演出 Setlist"
    assert res_upd.json()["song_ids"] == ["song-a", "song-b", "song-c"]

    res_del_song = client.delete("/api/songs/song-b")
    assert res_del_song.status_code == 200
    lib_after_song_del = client.get("/api/library").json()
    assert lib_after_song_del["song_order"] == ["song-c", "song-a"]
    pl_after_song_del = next(p for p in lib_after_song_del["playlists"] if p["id"] == pl_id)
    assert pl_after_song_del["song_ids"] == ["song-a", "song-c"]

    res_del_pl = client.delete(f"/api/library/playlists/{pl_id}")
    assert res_del_pl.status_code == 200
    assert client.get("/api/library").json()["playlists"] == []
    remaining_ids = {s["id"] for s in client.get("/api/songs").json()}
    assert remaining_ids == {"song-a", "song-c"}

    assert client.post("/api/library/playlists", json={"name": "   "}).status_code == 400
    assert client.put("/api/library/playlists/pl_missing", json={"name": "X"}).status_code == 404
    assert client.delete("/api/library/playlists/pl_missing").status_code == 404


def test_unicode_project_id_listed_and_served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Titles are slugified with Unicode word characters, so a CJK title yields a CJK project id.
    if not REAL_PROJECT.exists():
        pytest.skip("xiangyang-sen benchmark project missing")
    monkeypatch.setenv("DRUM_PROJECTS_DIR", str(tmp_path))
    song_id = "向陽-x-森-drum"
    (tmp_path / song_id).mkdir()
    shutil.copy2(REAL_PROJECT / "score.json", tmp_path / song_id / "score.json")

    listed = [s["id"] for s in client.get("/api/songs").json()]
    assert song_id in listed
    assert client.get(f"/api/songs/{song_id}").status_code == 200
    assert client.get("/api/songs/..%2Fescape").status_code in (400, 404)


def test_drum_track_alignment_recovers_offset(tmp_path: Path) -> None:
    sr = 22050
    rng = np.random.default_rng(7)
    mix_drums = np.zeros(sr * 40, dtype=np.float32)
    for t in np.sort(rng.uniform(1.0, 39.0, 160)):
        i = int(t * sr)
        hit = rng.normal(0, 1, 600).astype(np.float32) * np.exp(-np.arange(600) / 120.0).astype(np.float32)
        mix_drums[i : i + 600] += 0.4 * hit
    delay = int(0.137 * sr)  # the drum file starts 137 ms later than the song
    drum_file = np.concatenate([np.zeros(delay, dtype=np.float32), mix_drums])
    drum_file += rng.normal(0, 0.003, len(drum_file)).astype(np.float32)
    sf.write(tmp_path / "ref.wav", mix_drums, sr)
    sf.write(tmp_path / "trk.wav", drum_file, sr)

    shift, corr = estimate_alignment(tmp_path / "ref.wav", tmp_path / "trk.wav")
    assert abs(shift + 0.137) <= 0.003, shift
    assert corr > 0.5


def test_drums_only_source_detected(tmp_path: Path) -> None:
    sr = 22050
    rng = np.random.default_rng(3)
    sf.write(tmp_path / "drums.wav", rng.normal(0, 0.2, sr * 5).astype(np.float32), sr)
    sf.write(tmp_path / "no_drums.wav", rng.normal(0, 0.0004, sr * 5).astype(np.float32), sr)  # -54 dB
    assert source_is_drums_only(tmp_path)
    sf.write(tmp_path / "no_drums.wav", rng.normal(0, 0.3, sr * 5).astype(np.float32), sr)  # a full mix
    assert not source_is_drums_only(tmp_path)
    (tmp_path / "no_drums.wav").unlink()
    assert not source_is_drums_only(tmp_path)


def test_detach_restores_stems_newer_than_playback_caches(tmp_path: Path) -> None:
    song = tmp_path / "song"
    for d in ("stems", "stems_separated", "exports"):
        (song / d).mkdir(parents=True)
    (song / "stems" / "drums.wav").write_bytes(b"drum track")
    (song / "stems_separated" / "drums.wav").write_bytes(b"ai stems")
    os.utime(song / "stems_separated" / "drums.wav", (1_000_000_000, 1_000_000_000))
    (song / "exports" / "stream_drums.mp3").write_bytes(b"cached drum track stream")
    (song / "drum_track.json").write_text("{}", encoding="utf-8")

    detach_drum_track(song)
    restored = song / "stems" / "drums.wav"
    assert restored.read_bytes() == b"ai stems"
    assert restored.stat().st_mtime >= (song / "exports" / "stream_drums.mp3").stat().st_mtime
    assert not (song / "drum_track.json").exists()


def test_bpm_hint_is_kept_for_reruns(tmp_path: Path) -> None:
    assert _stored_bpm_hint(tmp_path) is None
    doc = json.loads((REAL_PROJECT / "score.json").read_text(encoding="utf-8"))
    doc["meta"]["models_used"]["bpm_hint"] = "2x"
    (tmp_path / "score.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    assert _stored_bpm_hint(tmp_path) == "2x"


def test_drum_track_endpoints_validate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRUM_PROJECTS_DIR", str(tmp_path))
    song = tmp_path / "tmp-drum-track"
    (song / "stems").mkdir(parents=True)
    shutil.copy2(REAL_PROJECT / "score.json", song / "score.json")

    bad = client.post("/api/songs/tmp-drum-track/drum-track", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert bad.status_code == 400
    assert client.delete("/api/songs/tmp-drum-track/drum-track").status_code == 400
    assert client.post("/api/songs/missing-song/drum-track", files={"file": ("d.wav", b"x", "audio/wav")}).status_code == 404


# ---------------------------------------------------------------- batch ingestion


def _wav_bytes(seed: int, seconds: float = 0.5) -> bytes:
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    sf.write(buf, rng.uniform(-0.3, 0.3, int(8000 * seconds)).astype("float32"), 8000, format="WAV")
    return buf.getvalue()


def _wait(predicate, timeout: float = 10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("condition not reached in time")


@pytest.fixture
def batch_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Fresh JobManager with a fake pipeline (no Demucs). The first pipeline run blocks on `gate`."""
    projects, data = tmp_path / "projects", tmp_path / "data"
    monkeypatch.setenv("DRUM_PROJECTS_DIR", str(projects))
    monkeypatch.setenv("DRUM_DATA_DIR", str(data))
    mgr = JobManager()
    monkeypatch.setattr("app.api.jobs.job_manager", mgr)
    gate = threading.Event()
    runs: list[str] = []
    mode = {"fail": False}

    def fake_pipeline(audio_path, title=None, project_id=None, bpm_hint=None, projects_root=None, **kw):
        runs.append(project_id)
        gate.wait(15)
        if mode["fail"]:
            raise RuntimeError("boom")
        (Path(projects_root) / project_id / "score.json").write_text("{}", encoding="utf-8")

    def fake_ingest(url, target_dir, title_override=None, progress_cb=None):
        path = Path(target_dir) / "source.mp3"
        path.write_bytes(b"x" * 2048)
        return path, title_override or "fetched title"

    monkeypatch.setattr("app.api.job_manager.run_full_pipeline", fake_pipeline)
    monkeypatch.setattr("app.api.job_manager.ingest_audio_url", fake_ingest)
    env = SimpleNamespace(mgr=mgr, gate=gate, runs=runs, mode=mode, projects=projects, data=data)
    yield env
    gate.set()
    mgr.shutdown()


def _post_batch(files=(), urls="", **data):
    parts = [("files", (name, content, "audio/wav")) for name, content in files]
    return client.post("/api/jobs/batch", files=parts or None, data={"urls": urls, **data})


def test_batch_accepts_valid_and_rejects_bad_items(batch_env) -> None:
    res = _post_batch(
        files=[("a.wav", _wav_bytes(1)), ("b.wav", _wav_bytes(2)), ("notes.txt", b"hello" * 400)],
        urls="\n\nftp://example.com/x\n",
        bpm_hint="2x",
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["accepted"]) == 2
    assert len(body["rejected"]) == 2
    assert {r["name"] for r in body["rejected"]} == {"notes.txt", "ftp://example.com/x"}
    assert all(j["batch_id"] == body["batch_id"] for j in body["accepted"])
    assert {j["title"] for j in body["accepted"]} == {"a", "b"}

    listed = client.get(f"/api/jobs?batch_id={body['batch_id']}").json()
    assert len(listed) == 2
    assert client.get("/api/jobs?batch_id=nope").json() == []
    # first job is taken by the worker and blocks in the fake pipeline; the other one waits with position 1
    _wait(lambda: batch_env.mgr.get_job(body["accepted"][0]["job_id"]).status == "running")
    second = batch_env.mgr.get_job(body["accepted"][1]["job_id"])
    assert second.status == "queued" and second.queue_position == 1
    # nothing valid at all is a client error; an empty batch with only bad items is still a normal response
    assert client.post("/api/jobs/batch", data={"urls": "  \n"}).status_code == 400


def test_batch_duplicate_guard(batch_env) -> None:
    wav = _wav_bytes(3)
    first = _post_batch(files=[("song.wav", wav)], urls="https://youtu.be/abcdefghijk").json()
    assert len(first["accepted"]) == 2

    again = _post_batch(
        files=[("copy-of-song.wav", wav)],
        urls="https://www.youtube.com/watch?v=abcdefghijk&t=5s\nhttps://youtu.be/zzzzzzzzzzz\nhttps://youtu.be/zzzzzzzzzzz",
    ).json()
    reasons = {r["name"]: r for r in again["rejected"]}
    assert reasons["copy-of-song.wav"]["existing_project_id"] == first["accepted"][0]["project_id"]
    assert any(r["existing_project_id"] == first["accepted"][1]["project_id"] for r in again["rejected"])
    assert any("同一批次" in r["reason"] for r in again["rejected"])  # repeated line inside one paste
    assert [j["source_type"] for j in again["accepted"]] == ["url"]  # only the new link got in

    forced = _post_batch(files=[("copy-of-song.wav", wav)], allow_duplicates="true").json()
    assert len(forced["accepted"]) == 1 and not forced["rejected"]
    assert canonical_url("https://youtu.be/abc") == canonical_url("https://m.youtube.com/watch?v=abc&list=x")


def test_cancel_queued_job_only(batch_env) -> None:
    body = _post_batch(files=[("a.wav", _wav_bytes(4)), ("b.wav", _wav_bytes(5)), ("c.wav", _wav_bytes(6))]).json()
    a, b, c = (j["job_id"] for j in body["accepted"])
    _wait(lambda: batch_env.mgr.get_job(a).status == "running")

    assert client.post(f"/api/jobs/{a}/cancel").status_code == 409  # running jobs are not killed
    assert client.post("/api/jobs/missing/cancel").status_code == 404
    res = client.post(f"/api/jobs/{c}/cancel")
    assert res.status_code == 200 and res.json()["status"] == "cancelled"
    assert not (batch_env.projects / body["accepted"][2]["project_id"]).exists()  # its own empty project dir is removed
    assert batch_env.mgr.get_job(b).queue_position == 1

    batch_env.gate.set()
    _wait(lambda: batch_env.mgr.get_job(b).status == "done")
    assert batch_env.mgr.get_job(c).status == "cancelled"
    assert body["accepted"][2]["project_id"] not in batch_env.runs
    assert client.post(f"/api/jobs/{b}/cancel").status_code == 409  # finished


def test_queue_survives_restart_and_reports_orphans(batch_env) -> None:
    body = _post_batch(
        files=[("a.wav", _wav_bytes(7)), ("b.wav", _wav_bytes(8))], urls="https://example.com/track", bpm_hint="1x"
    ).json()
    a, b, u = body["accepted"]
    _wait(lambda: batch_env.mgr.get_job(a["job_id"]).status == "running")

    persisted = json.loads((batch_env.data / "jobs" / "queue.json").read_text(encoding="utf-8"))["jobs"]
    by_id = {r["job"]["job_id"]: r for r in persisted}
    assert by_id[b["job_id"]]["payload"]["audio_path"].endswith("source.wav")
    assert by_id[u["job_id"]]["payload"]["url"] == "https://example.com/track"
    assert by_id[b["job_id"]]["payload"]["bpm_hint"] == "1x"
    assert {by_id[x["job_id"]]["job"]["batch_id"] for x in (a, b, u)} == {body["batch_id"]}
    assert by_id[a["job_id"]]["job"]["status"] == "running" and by_id[b["job_id"]]["job"]["status"] == "queued"
    snapshot = (batch_env.data / "jobs" / "queue.json").read_text(encoding="utf-8")

    # "crash": let the old manager finish, then put the file back as it was while jobs were unfinished
    batch_env.gate.set()
    _wait(lambda: batch_env.mgr.get_job(u["job_id"]).status == "done")
    batch_env.mgr.shutdown()
    (batch_env.data / "jobs" / "queue.json").write_text(snapshot, encoding="utf-8")
    batch_env.runs.clear()

    restarted = JobManager()
    try:
        assert restarted.recover() == 3  # the running one restarts from scratch, the queued ones come back in order
        assert restarted.recover() == 0
        _wait(lambda: all(restarted.get_job(x["job_id"]).status == "done" for x in (a, b, u)))
        assert batch_env.runs == [a["project_id"], b["project_id"], u["project_id"]]
        assert restarted.get_job(u["job_id"]).batch_id == body["batch_id"]
    finally:
        restarted.shutdown()


def test_recover_marks_jobs_with_missing_inputs_as_error(batch_env) -> None:
    body = _post_batch(files=[("a.wav", _wav_bytes(9)), ("b.wav", _wav_bytes(10))]).json()
    a, b = body["accepted"]
    _wait(lambda: batch_env.mgr.get_job(a["job_id"]).status == "running")
    snapshot = (batch_env.data / "jobs" / "queue.json").read_text(encoding="utf-8")
    batch_env.gate.set()
    _wait(lambda: batch_env.mgr.get_job(b["job_id"]).status == "done")
    batch_env.mgr.shutdown()
    shutil.rmtree(batch_env.projects / b["project_id"])
    (batch_env.data / "jobs" / "queue.json").write_text(snapshot, encoding="utf-8")

    restarted = JobManager()
    try:
        assert restarted.recover() == 1
        assert restarted.get_job(b["job_id"]).status == "error"
    finally:
        restarted.shutdown()


def test_orphan_projects_are_reported_not_deleted(batch_env) -> None:
    (batch_env.projects / "half-done").mkdir(parents=True)
    (batch_env.projects / "half-done" / "source.mp3").write_bytes(b"x" * 2048)
    (batch_env.projects / "finished").mkdir()
    (batch_env.projects / "finished" / "source.mp3").write_bytes(b"x" * 2048)
    (batch_env.projects / "finished" / "score.json").write_text("{}", encoding="utf-8")
    (batch_env.projects / "empty-dir").mkdir()

    res = client.get("/api/jobs/orphans")  # must not be swallowed by /jobs/{job_id}
    assert res.status_code == 200
    assert [o["project_id"] for o in res.json()["orphan_projects"]] == ["half-done"]

    body = _post_batch(files=[("live.wav", _wav_bytes(11))]).json()  # a queued/running project is not an orphan
    ids = [o["project_id"] for o in client.get("/api/jobs/orphans").json()["orphan_projects"]]
    assert body["accepted"][0]["project_id"] not in ids
    assert (batch_env.projects / "half-done" / "source.mp3").exists()


def test_heavy_lock_waits_for_other_holder_and_is_released_after_error(batch_env, monkeypatch: pytest.MonkeyPatch) -> None:
    batch_env.gate.set()
    # keep every lock object alive: otherwise garbage collection closes the fd and hides a missing release()
    kept: list[HeavyWorkLock] = []

    class KeptLock(HeavyWorkLock):
        def __init__(self, path):
            super().__init__(path)
            kept.append(self)

    monkeypatch.setattr("app.api.job_manager.HeavyWorkLock", KeptLock)
    try:
        outside = HeavyWorkLock(batch_env.mgr.lock_path)  # e.g. an experiment runner holding the shared lock
        assert outside.try_acquire()
        job = _post_batch(files=[("a.wav", _wav_bytes(12))]).json()["accepted"][0]
        waiting = _wait(lambda: (j := batch_env.mgr.get_job(job["job_id"])).waiting_for_lock and j)
        assert "等待另一個分析完成" in waiting.message and waiting.status == "running"
        assert batch_env.runs == []  # Stage 1 has not started
        outside.release()
        _wait(lambda: batch_env.mgr.get_job(job["job_id"]).status == "done")

        batch_env.mode["fail"] = True
        bad = _post_batch(files=[("b.wav", _wav_bytes(13))]).json()["accepted"][0]
        _wait(lambda: batch_env.mgr.get_job(bad["job_id"]).status == "error")
        probe = HeavyWorkLock(batch_env.mgr.lock_path)
        assert probe.try_acquire()  # the failed job released it
        probe.release()
    finally:
        for lk in kept:  # a leaked lock must fail this test, not hang the worker thread on teardown
            lk.release()


def test_beat_tracker_reads_m4a(tmp_path: Path) -> None:
    """Uploads accept .m4a; BeatThis' own loader cannot read AAC, so Stage 2 must fall back."""
    from app.pipeline.stage2_structure import _load_for_beat_this

    sr = 44100
    t = np.arange(int(1.5 * sr)) / sr
    wav = tmp_path / "tone.wav"
    sf.write(wav, np.stack([np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 330 * t)], axis=1) * 0.3, sr)
    m4a = tmp_path / "tone.m4a"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), "-c:a", "aac", "-b:a", "128k", str(m4a)], check=True)
    y, out_sr = _load_for_beat_this(m4a)
    assert out_sr == sr
    assert y.ndim == 2 and y.shape[1] == 2
    assert abs(y.shape[0] - len(t)) < 0.05 * sr
    assert float(np.sqrt(np.mean(y ** 2))) > 0.05


def test_song_form_segmentation_labels_verse_chorus(tmp_path: Path) -> None:
    from app.pipeline.stage2_structure import _segment_song_structure

    sr = 22050
    bar_dur = 2.0
    n_bars = 64
    y = np.zeros(int(n_bars * bar_dur * sr), dtype=np.float32)

    # Distinct harmonic progressions, spectral tilt, and dynamics per song section
    prog_verse = [(220.0, 261.63, 329.63), (174.61, 220.0, 261.63), (261.63, 329.63, 392.0), (196.0, 246.94, 293.66)]
    prog_chorus = [(293.66, 369.99, 440.0), (220.0, 277.18, 329.63), (246.94, 293.66, 369.99), (196.0, 246.94, 293.66)]
    prog_bridge = [(174.61, 207.65, 261.63), (233.08, 293.66, 349.23), (155.56, 196.0, 233.08), (207.65, 261.63, 311.13)]
    prog_outro = [(164.81, 196.0, 246.94), (130.81, 164.81, 196.0), (146.83, 185.0, 220.0), (246.94, 311.13, 369.99)]

    def _fill_bars(start_bar: int, end_bar: int, prog, amp: float, harmonics: int) -> None:
        t_bar = np.arange(int(bar_dur * sr), dtype=np.float64) / sr
        for bi in range(start_bar, end_bar):
            freqs = prog[(bi - start_bar) % len(prog)]
            sig = np.zeros_like(t_bar)
            for f in freqs:
                for h in range(1, harmonics + 1):
                    sig += (1.0 / h) * np.sin(2.0 * np.pi * (f * h) * t_bar)
            sig /= max(1e-6, float(np.max(np.abs(sig))))
            i0 = int(bi * bar_dur * sr)
            y[i0 : i0 + len(t_bar)] = (amp * sig).astype(np.float32)

    _fill_bars(4, 12, prog_verse, amp=0.08, harmonics=1)
    _fill_bars(12, 20, prog_chorus, amp=0.30, harmonics=4)
    _fill_bars(20, 28, prog_verse, amp=0.09, harmonics=1)
    _fill_bars(28, 36, prog_chorus, amp=0.31, harmonics=4)
    _fill_bars(36, 44, prog_bridge, amp=0.16, harmonics=2)
    _fill_bars(44, 52, prog_chorus, amp=0.32, harmonics=4)
    _fill_bars(52, 60, prog_outro, amp=0.18, harmonics=3)

    wav = tmp_path / "song_form.wav"
    sf.write(wav, y, sr)

    bar_frames: list[dict] = []
    for idx in range(n_bars):
        bnum = idx + 1
        t0 = idx * bar_dur
        t1 = t0 + bar_dur
        is_tacet = idx < 4 or idx >= 60
        in_chorus = (12 <= idx < 20) or (28 <= idx < 36) or (44 <= idx < 52)
        in_bridge = 36 <= idx < 44
        if is_tacet:
            rms_db, dyn, feel, hh_r, rd_r, cr_r = -90.0, "p", "tacet", 0.0, 0.0, 0.0
        elif in_chorus:
            rms_db, dyn, feel, hh_r, rd_r, cr_r = -12.0, "ff", "standard", 0.06, 0.01, 0.04
        elif in_bridge:
            rms_db, dyn, feel, hh_r, rd_r, cr_r = -20.0, "mf", "half_time", 0.03, 0.01, 0.005
        else:
            rms_db, dyn, feel, hh_r, rd_r, cr_r = -24.0, "mp", "standard", 0.03, 0.01, 0.002

        bar_frames.append(
            {
                "bar": bnum,
                "start_sec": t0,
                "end_sec": t1,
                "beat_times": [t0 + k * 0.5 for k in range(4)],
                "local_bpm": 120.0,
                "is_tacet": is_tacet,
                "drums_rms_db": rms_db,
                "hh_rms": hh_r,
                "ride_rms": rd_r,
                "crash_rms": cr_r,
                "dynamics": dyn,
                "feel": feel,
            }
        )

    sections = _segment_song_structure(wav, bar_frames)
    assert sections
    assert sections[0].code == "Intro"
    assert sections[-1].code == "Outro"

    choruses = [s for s in sections if s.code.startswith("Chorus")]
    verses = [s for s in sections if s.code.startswith("Verse")]
    assert len(choruses) >= 2, f"Expected >=2 choruses, got {[s.code for s in sections]}"
    assert len(verses) >= 2, f"Expected >=2 verses, got {[s.code for s in sections]}"

    named_codes = [s.code for s in sections if s.code not in ("Intro", "Break", "Outro")]
    assert len(named_codes) == len(set(named_codes)), f"Duplicate section codes: {named_codes}"

    outro_indices = [i for i, s in enumerate(sections) if s.code == "Outro" and s.feel != "tacet"]
    if outro_indices:
        first_outro = outro_indices[0]
        assert not any(s.code.startswith("Verse") for s in sections[first_outro + 1 :])


def test_vocal_aware_intro_and_verse_ab_splitting(tmp_path: Path) -> None:
    from app.pipeline.stage2_structure import _segment_song_structure

    sr = 22050
    bar_dur = 2.0
    n_bars = 92
    y_mix = np.zeros(int(n_bars * bar_dur * sr), dtype=np.float32)
    y_voc = np.zeros_like(y_mix)

    prog_intro = [(261.63, 329.63, 392.0), (220.0, 261.63, 329.63), (174.61, 220.0, 261.63), (196.0, 246.94, 293.66)]
    prog_verse = [(220.0, 261.63, 329.63), (174.61, 220.0, 261.63), (261.63, 329.63, 392.0), (196.0, 246.94, 293.66)]
    prog_chorus = [(293.66, 369.99, 440.0), (220.0, 277.18, 329.63), (246.94, 293.66, 369.99), (196.0, 246.94, 293.66)]
    prog_interlude = [(164.81, 196.0, 246.94), (196.0, 246.94, 293.66), (146.83, 185.0, 220.0), (220.0, 277.18, 329.63)]
    prog_outro = [(164.81, 196.0, 246.94), (130.81, 164.81, 196.0), (146.83, 185.0, 220.0), (246.94, 311.13, 369.99)]

    def _fill_bars(target: np.ndarray, start_bar: int, end_bar: int, prog, amp: float, harmonics: int) -> None:
        t_bar = np.arange(int(bar_dur * sr), dtype=np.float64) / sr
        for bi in range(start_bar, end_bar):
            freqs = prog[(bi - start_bar) % len(prog)]
            sig = np.zeros_like(t_bar)
            for f in freqs:
                for h in range(1, harmonics + 1):
                    sig += (1.0 / h) * np.sin(2.0 * np.pi * (f * h) * t_bar)
            sig /= max(1e-6, float(np.max(np.abs(sig))))
            i0 = int(bi * bar_dur * sr)
            target[i0 : i0 + len(t_bar)] = (amp * sig).astype(np.float32)

    # Instrumental intro (B5-B19), pickup + Verse 1 (B20-B35), Chorus 1 (B36-B43),
    # instrumental Interlude (B44-B51), Verse 2 half->std (B52-B67), Chorus 2 (B68-B75), Outro (B76-B87)
    _fill_bars(y_mix, 4, 19, prog_intro, amp=0.14, harmonics=2)
    _fill_bars(y_mix, 19, 35, prog_verse, amp=0.10, harmonics=1)
    _fill_bars(y_mix, 35, 43, prog_chorus, amp=0.30, harmonics=4)
    _fill_bars(y_mix, 43, 51, prog_interlude, amp=0.22, harmonics=3)
    _fill_bars(y_mix, 51, 67, prog_verse, amp=0.11, harmonics=1)
    _fill_bars(y_mix, 67, 75, prog_chorus, amp=0.31, harmonics=4)
    _fill_bars(y_mix, 75, 87, prog_outro, amp=0.19, harmonics=3)

    # Vocal track: quiet pickup in bar 20 (idx 19), full Verse 1 with breath dip at bar 28 (idx 27),
    # louder Chorus 1 & 2, Verse 2 (B52-B67), zero vocals in Intro / Interlude / Outro
    t_bar = np.arange(int(bar_dur * sr), dtype=np.float64) / sr
    voc_tone = np.sin(2.0 * np.pi * 440.0 * t_bar).astype(np.float32)

    def _set_voc(start_bar: int, end_bar: int, amp: float) -> None:
        for bi in range(start_bar, end_bar):
            i0 = int(bi * bar_dur * sr)
            y_voc[i0 : i0 + len(t_bar)] = amp * voc_tone

    _set_voc(19, 20, 0.0045)  # ~ -50 dB pickup on Bar 20 -> snaps Verse start back from Bar 21 to Bar 20
    _set_voc(20, 27, 0.14)    # Verse 1A strong vocals (~ -20 dB)
    _set_voc(27, 28, 0.012)   # Bar 28 breath dip (> 12 dB below median) -> splits Verse 1 into 1A/1B
    _set_voc(28, 35, 0.15)    # Verse 1B strong vocals
    _set_voc(35, 43, 0.34)    # Chorus 1 louder vocals
    _set_voc(51, 59, 0.14)    # Verse 2A (half_time)
    _set_voc(59, 67, 0.16)    # Verse 2B (standard)
    _set_voc(67, 75, 0.35)    # Chorus 2 louder vocals

    mix_wav = tmp_path / "song_v.wav"
    voc_wav = tmp_path / "vocals.wav"
    silent_voc_wav = tmp_path / "vocals_silent.wav"
    sf.write(mix_wav, y_mix, sr)
    sf.write(voc_wav, y_voc, sr)
    sf.write(silent_voc_wav, np.zeros_like(y_voc), sr)

    bar_frames: list[dict] = []
    for idx in range(n_bars):
        bnum = idx + 1
        t0 = idx * bar_dur
        t1 = t0 + bar_dur
        is_tacet = idx < 4 or idx >= 87
        in_chorus = (35 <= idx < 43) or (67 <= idx < 75)
        if is_tacet:
            rms_db, dyn, feel, hh_r, rd_r, cr_r = -90.0, "p", "tacet", 0.0, 0.0, 0.0
        elif in_chorus:
            rms_db, dyn, feel, hh_r, rd_r, cr_r = -12.0, "ff", "standard", 0.06, 0.01, 0.04
        elif 51 <= idx < 59:
            rms_db, dyn, feel, hh_r, rd_r, cr_r = -23.0, "mp", "half_time", 0.03, 0.01, 0.002
        else:
            rms_db, dyn, feel, hh_r, rd_r, cr_r = -22.0, "mf", "standard", 0.03, 0.01, 0.003

        bar_frames.append(
            {
                "bar": bnum,
                "start_sec": t0,
                "end_sec": t1,
                "beat_times": [t0 + k * 0.5 for k in range(4)],
                "local_bpm": 120.0,
                "is_tacet": is_tacet,
                "drums_rms_db": rms_db,
                "hh_rms": hh_r,
                "ride_rms": rd_r,
                "crash_rms": cr_r,
                "dynamics": dyn,
                "feel": feel,
            }
        )

    sections = _segment_song_structure(mix_wav, bar_frames, stems={"vocals": voc_wav})
    assert sections
    # 1. Instrumental Intro stays Intro all the way up to pickup Bar 20 (end_bar == 19)
    active_intro = [s for s in sections if s.code == "Intro" and s.feel != "tacet"]
    assert active_intro and active_intro[-1].end_bar == 19, [s.model_dump() for s in sections[:4]]

    # 2. Verse 1 splits into Verse 1A (B20-27) & Verse 1B (B28-35); Verse 2 splits into Verse 2A & 2B
    by_code = {s.code: s for s in sections}
    assert "Verse 1A" in by_code and "Verse 1B" in by_code, [s.code for s in sections]
    assert by_code["Verse 1A"].start_bar == 20 and by_code["Verse 1B"].end_bar == 35
    assert "主歌 1A" in by_code["Verse 1A"].name and "主歌 1B" in by_code["Verse 1B"].name
    assert "Verse 2A" in by_code and "Verse 2B" in by_code, [s.code for s in sections]

    # 3. Instrumental Interlude (B44-51) must not be mislabeled Verse or Chorus
    interludes = [s for s in sections if s.code.startswith("Interlude")]
    assert any(s.start_bar <= 45 and s.end_bar >= 50 for s in interludes), [s.code for s in sections]

    # 4. No Pre-Chorus or Interlude may appear before Verse 1A
    assert not any(
        (s.code.startswith("Pre-Chorus") or s.code.startswith("Interlude"))
        and s.end_bar < by_code["Verse 1A"].start_bar
        for s in sections
    ), [s.code for s in sections]

    # 5. Strict uniqueness of non-fixed section codes
    named_codes = [s.code for s in sections if s.code not in ("Intro", "Break", "Outro")]
    assert len(named_codes) == len(set(named_codes)), f"Duplicate section codes: {named_codes}"

    # 6. Silent vocals WAV gracefully falls back without failing
    fallback_secs = _segment_song_structure(mix_wav, bar_frames, stems={"vocals": silent_voc_wav})
    assert len(fallback_secs) >= 4
    assert fallback_secs[0].code == "Intro" and fallback_secs[-1].code == "Outro"


def test_pdf_renders_song_form_section_pills() -> None:
    from app.pipeline.stage5_pdf import render_score_html, render_score_systems_payload

    if not REAL_PROJECT.exists():
        pytest.skip("xiangyang-sen benchmark project missing")

    sc = ScoreDocument.model_validate_json((REAL_PROJECT / "score.json").read_text(encoding="utf-8")).model_copy(deep=True)
    sample_roles = [
        ("Intro", "前奏 (無鼓)"),
        ("Verse 1A", "主歌 1A"),
        ("Pre-Chorus 1", "導歌 1"),
        ("Chorus 1", "副歌 1"),
        ("Bridge", "橋段"),
        ("Interlude", "間奏"),
        ("Outro", "尾奏"),
    ]
    for idx, sec in enumerate(sc.sections):
        code, name = sample_roles[idx % len(sample_roles)]
        if idx >= len(sample_roles) and code not in ("Intro", "Break", "Outro"):
            code = f"{code}-{idx}"
        sec.code = code
        sec.name = name
        for b in sc.bars:
            if sec.start_bar <= b.bar <= sec.end_bar:
                b.section_code = code

    html_out = render_score_html(sc)
    payload = render_score_systems_payload(sc)
    assert "Verse 1A" in html_out
    assert "Pre-Chorus 1" in html_out
    assert "Chorus 1" in html_out
    assert "#b45309" in html_out

    all_svgs = "\n".join(sys_obj["svg"] for sys_obj in payload["systems"])
    assert "Verse 1A" in all_svgs
    assert "Pre-Chorus 1" in all_svgs
    assert "Chorus 1" in all_svgs
    assert 'fill="#b45309"' in all_svgs
    assert 'width="90.8"' in all_svgs  # Pre-Chorus 1 pill widens dynamically past 44px


def test_joint_beat_downbeat_dp_preserves_phase_across_eighth_note_glitches() -> None:
    from app.pipeline.stage2_structure import _clean_beats_and_downbeats_joint

    # 16 bars at 0.44 s/beat: bars 1..6 suffer 8th-note double-tracking, noisy early downbeat detections,
    # and a missing Beat 4 in bar 5 before locking onto solid beats in bars 6..16.
    beat_dur = 0.44
    true_beats = np.array([0.84 + k * beat_dur for k in range(64)], dtype=np.float64)
    true_dbs = true_beats[::4]

    # Build noisy raw detections in the intro (bars 1..5):
    # - Add spurious half-beat 8th-note peaks in bars 2 & 5
    # - Drift beat 22 (bar 6 beat 2 before bar 6) slightly / drop beats 21..22 so a naive phase-blind DP
    #   could fit k=3 compressed 367ms beats across a 1.10s gap instead of k=2 locking bar phase.
    raw = list(true_beats)
    # Remove Beat 22 (5*4 + 1? Keep downbeat at idx 24 = bar 7 = 0.84 + 24*0.44 = 11.40)
    # Inject 8th-note spurious peaks around bar 2 and bar 5
    extra_eighths = [true_beats[k] + 0.22 for k in (4, 5, 6, 7, 17, 18, 19, 20)]
    # Remove Beat 22 (idx 21) and Beat 23 (idx 22) and add an offbeat at true_beats[20] + 0.22 and true_beats[23] - 0.16
    raw_set = [t for idx, t in enumerate(raw) if idx not in (21, 22)] + extra_eighths + [true_beats[20] + 0.22]
    # Also add competing shifted raw downbeats near bar 2..5 (like 2.38 vs 2.60)
    raw_dbs = np.sort(np.concatenate([true_dbs, np.array([true_beats[4] - 0.22, true_beats[12] - 0.20, true_beats[20] - 0.20])]))

    cleaned_beats, cleaned_dbs = _clean_beats_and_downbeats_joint(
        np.array(sorted(raw_set), dtype=np.float64),
        raw_dbs,
        beats_per_bar=4,
        beat_dur_med=beat_dur,
    )

    # All downbeats from bar 7 onward must remain exact, and intro bars must stay aligned with true_dbs
    # without compressing any bar beat interval below 0.82 * beat_dur.
    diffs = np.diff(cleaned_beats)
    assert float(diffs.min()) >= 0.82 * beat_dur, f"Compressed beat detected: {diffs.min():.3f}s"
    assert len(cleaned_dbs) >= 15
    for idx in range(min(5, len(cleaned_dbs))):
        assert abs(float(cleaned_dbs[idx]) - float(true_dbs[idx])) <= 0.12, (
            f"Intro downbeat {idx} drifted: got {cleaned_dbs[idx]:.3f}, expected {true_dbs[idx]:.3f}"
        )
    for t_db in true_dbs[6:15]:
        assert float(np.min(np.abs(cleaned_dbs - t_db))) <= 0.02
