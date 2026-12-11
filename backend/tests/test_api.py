"""FastAPI integration tests for Drum Transcriber Studio API."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.score import HitEvent, ScoreDocument
from app.pipeline.drum_track import detach_drum_track, estimate_alignment, source_is_drums_only
from app.pipeline.orchestrator import _stored_bpm_hint

client = TestClient(app)

BENCHMARKS_ROOT = Path(__file__).resolve().parents[2] / "data" / "benchmarks"
REAL_PROJECT = BENCHMARKS_ROOT / "xiangyang-sen"


@pytest.fixture(autouse=True)
def _serve_benchmark_projects(monkeypatch: pytest.MonkeyPatch) -> None:
    # Read the frozen benchmark copies, never the user's live library (tests needing a writable root override this).
    monkeypatch.setenv("DRUM_PROJECTS_DIR", str(BENCHMARKS_ROOT))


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
