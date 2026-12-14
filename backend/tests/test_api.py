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

    res_put = client.put("/api/songs/tmp-edit-test/score?reexport=true", json=doc.model_dump())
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
