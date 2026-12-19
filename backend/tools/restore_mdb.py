"""Rebuild the local MDB Drums evaluation set from upstream and the retained split CSV."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import subprocess
from urllib.parse import quote

import soundfile as sf

COMMIT = "b29e2d63c3a023506f4bf353c5b2e8a558eed135"
URL = f"https://raw.githubusercontent.com/CarlSouthall/MDBDrums/{COMMIT}/"
FILES = ("audio/full_mix/{}_MIX.wav", "audio/drum_only/{}_Drum.wav",
         "annotations/beats/{}_MIX.beats", "annotations/class/{}_class.txt",
         "annotations/subclass/{}_subclass.txt")


def download(root, rows):
    tree = json.loads(subprocess.check_output([
        "curl", "-fsSL", "--retry", "3",
        f"https://api.github.com/repos/CarlSouthall/MDBDrums/git/trees/{COMMIT}?recursive=1"
    ]))
    if tree["sha"] != COMMIT or tree["truncated"]:
        raise ValueError("Unexpected upstream tree")
    entries = {entry["path"]: entry for entry in tree["tree"]}
    paths = ["README.md"] + ["MDB Drums/" + spec.format(name)
                              for name, *_ in rows for spec in FILES]
    manifest = {}
    for name in paths:
        entry = entries[name]
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".partial")
        if not path.exists():
            subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "180",
                            URL + quote(name), "-o", str(tmp)], check=True)
        src = path if path.exists() else tmp
        digest = hashlib.sha1(b"blob %d\0" % entry["size"] + src.read_bytes()).hexdigest()
        if digest != entry["sha"]:
            raise ValueError(f"Upstream blob mismatch for {name}")
        if src == tmp:
            tmp.rename(path)
        manifest[name] = digest
    (root / "source.json").write_text(json.dumps(dict(url=URL, files=manifest), indent=2))


def labels(path):
    return [line.split() for line in path.read_text().splitlines() if line.strip()]


def build(root, csv_path):
    with csv_path.open(encoding="utf-8-sig") as stream:
        rows = list(csv.reader(stream))[1:]
    if (len(rows) != 23 or len({r[0] for r in rows}) != 23 or
            sum(r[1] == "開發" for r in rows) != 12 or
            any(not r[0].startswith("MusicDelta_") or not r[0][11:].isalnum() for r in rows)):
        raise ValueError("Invalid 23-track split")
    output = root / "paired.sqlite"
    if output.exists():
        raise FileExistsError(output)
    download(root, rows)
    tmp = root / "paired.sqlite.partial"
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    try:
        db.executescript("""
        PRAGMA foreign_keys=ON;
        CREATE TABLE tracks(name TEXT PRIMARY KEY, role TEXT, duration REAL,
                            mix_path TEXT, drum_path TEXT, license TEXT);
        CREATE TABLE beats(track TEXT REFERENCES tracks(name), second REAL, beat INTEGER);
        CREATE TABLE onsets(track TEXT REFERENCES tracks(name), second REAL,
                            articulation TEXT, class TEXT);
        CREATE INDEX by_time ON onsets(track,second);
        CREATE UNIQUE INDEX by_beat ON beats(track,second);
        """)
        for name, split, duration, count, *rest in rows:
            mix, drum, beats, classes, techniques = [
                root / "MDB Drums" / f.format(name) for f in FILES]
            info, other = sf.info(str(mix)), sf.info(str(drum))
            if ((info.frames, info.samplerate) != (other.frames, other.samplerate)
                    or abs(info.duration - float(duration)) > .0001):
                raise ValueError(name)
            role = {"開發": "dev", "保留測試": "holdout"}[split]
            db.execute("INSERT INTO tracks VALUES(?,?,?,?,?,?)", (
                name, role, info.duration, str(mix.relative_to(root)), str(drum.relative_to(root)), rest[-1]))
            pulses = [(name, float(t), int(i)) for t, i in labels(beats)]
            if not pulses or pulses != sorted(pulses) or any(
                    not math.isfinite(t) or not 1 <= i <= 4 for _, t, i in pulses):
                raise ValueError(name)
            db.executemany("INSERT INTO beats VALUES(?,?,?)", pulses)
            events = []
            for (t, code), (u, family) in zip(labels(techniques), labels(classes), strict=True):
                if abs(float(t) - float(u)) > 1e-6 or not 0 <= float(t) <= info.duration:
                    raise ValueError((name, t))
                events.append((name, float(t), code, family))
            if len(events) != int(count):
                raise ValueError(name)
            db.executemany("INSERT INTO onsets VALUES(?,?,?,?)", events)
        db.commit()
        if (db.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or
                db.execute("SELECT count(*) FROM onsets").fetchone()[0] != 7994):
            raise ValueError("Unexpected annotations")
    finally:
        db.close()
    (root / "split.csv").write_bytes(csv_path.read_bytes())
    tmp.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("split", type=Path)
    args = parser.parse_args()
    build(args.directory, args.split)
