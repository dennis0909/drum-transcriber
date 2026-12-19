import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.api import job_manager as jobs
from app.main import app
from app.storage import LINKS, StorageUnavailable, check_storage
from tools import ssd_release as release


def offline(tmp_path, monkeypatch):
    home = tmp_path / "repo"
    data = home / "data"
    data.mkdir(parents=True)
    (data / "projects").symlink_to(tmp_path / "missing")
    monkeypatch.setattr(jobs, "DATA_PROJECTS_DIR", data / "projects")
    monkeypatch.delenv("DRUM_PROJECTS_DIR", raising=False)
    monkeypatch.setenv("DRUM_DATA_DIR", str(tmp_path / "jobs"))
    return data


def test_offline_refuses_read_write_and_recovery(tmp_path, monkeypatch):
    data = offline(tmp_path, monkeypatch)
    recovered = []
    monkeypatch.setattr(jobs.job_manager, "recover", lambda: recovered.append(True))
    with TestClient(app) as client:
        for method, url in [("GET", "health"), ("GET", "library"), ("GET", "songs"),
                            ("GET", "jobs"), ("POST", "jobs/upload"), ("DELETE", "songs/test")]:
            response = client.request(method, "/api/" + url)
            assert response.status_code == 503
            assert "外接" in response.json()["detail"]
            assert response.headers["cache-control"] == "no-store"
        with pytest.raises(StorageUnavailable):
            jobs.get_projects_root()
        assert not (tmp_path / "missing").exists()
        assert not recovered
        (tmp_path / "missing").mkdir()
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/songs").json() == []
        assert recovered == [True]
        assert data.joinpath("projects").is_symlink()


def test_isolation_and_dangling_override(tmp_path, monkeypatch):
    offline(tmp_path, monkeypatch)
    monkeypatch.setenv("DRUM_PROJECTS_DIR", str(tmp_path / "isolated"))
    assert jobs.get_projects_root().is_dir()
    (tmp_path / "offline").symlink_to(tmp_path / "unmounted")
    monkeypatch.setenv("DRUM_PROJECTS_DIR", str(tmp_path / "offline/projects"))
    with pytest.raises(StorageUnavailable):
        jobs.get_projects_root()
    assert not (tmp_path / "unmounted").exists()


def test_bound_repository_detects_missing_replaced_or_unmounted_volume(tmp_path, monkeypatch):
    repo, mount = tmp_path / "repo", tmp_path / "disk"
    root = mount / "library"
    for key in LINKS:
        (root / key).mkdir(parents=True)
        (repo / key).parent.mkdir(parents=True, exist_ok=True)
        (repo / key).symlink_to(root / key)
    (repo / "data/ssd.json").write_text(json.dumps(dict(root=str(root), mount=str(mount), uuid="id")))
    marker = root / ".drumforge-volume"
    marker.write_text("id")
    monkeypatch.setattr("os.path.ismount", lambda p: p == mount)
    path = repo / "data/projects"
    check_storage(repo, path)
    marker.write_text("wrong")
    with pytest.raises(StorageUnavailable):
        check_storage(repo, path)
    marker.write_text("id")
    monkeypatch.setattr("os.path.ismount", lambda p: False)
    with pytest.raises(StorageUnavailable):
        check_storage(repo, path)
    monkeypatch.setattr("os.path.ismount", lambda p: p == mount)
    path.unlink()
    with pytest.raises(StorageUnavailable):
        check_storage(repo, path)
    assert not path.exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS APFS directory exchange")
def test_release_exchange_and_automatic_rollback(tmp_path, monkeypatch):
    root = tmp_path / "ssd"
    live = root / "data/projects"
    (live / "demo").mkdir(parents=True)
    for parent in ["backups", "staging"]:
        (root / parent).mkdir()
    source = Path(__file__).resolve().parents[2] / "frontend/public/demo/demo-rock-anthem/score.json"
    doc = json.loads(source.read_text())
    doc["exports"] = {}
    (live / "demo/score.json").write_text(json.dumps(doc))
    (live / "_library.json").write_text("{}")
    stage = release.clone(root, "staging")
    candidate = stage / "projects"
    doc["meta"]["title"] = "verified"
    (candidate / "demo/score.json").write_text(json.dumps(doc))
    before, after = release.validate(root, stage)
    (stage / "verified.json").write_text(json.dumps(after))
    (candidate / "_library.json").write_text("changed")
    with pytest.raises(ValueError):
        release.publish(root, stage)
    (candidate / "_library.json").write_text("{}")
    (live / "demo/corrections.jsonl").write_text("concurrent edit")
    with pytest.raises(ValueError):
        release.publish(root, stage)
    (live / "demo/corrections.jsonl").unlink()
    original = release.exchange
    moves = []

    def simulate_bad_install(a, b):
        original(a, b)
        if not moves:
            (a / "_library.json").write_text("invalid")
        moves.append(1)

    monkeypatch.setattr(release, "exchange", simulate_bad_install)
    with pytest.raises(ValueError, match="Post-exchange"):
        release.publish(root, stage)
    assert len(moves) == 2 and release.manifest(live) == before
    monkeypatch.setattr(release, "exchange", original)
    (candidate / "_library.json").write_text("{}")
    release.publish(root, stage)
    assert release.manifest(live) == after
    assert release.manifest(candidate) == before
    assert any(release.manifest(p / "projects") == before for p in (root / "backups").iterdir())
