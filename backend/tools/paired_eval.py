"""Replay the local MDB Drums split. Full four-beat measures only, no tuning from labels."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import shutil
import sqlite3

from app.api.heavy_lock import HeavyWorkLock, lock_path_for
from app.pipeline.orchestrator import LOADED_PIPELINE_REV, MODEL_CACHE_DIR
from app.pipeline.recovery import _slots
from app.pipeline.stage1_separate import CANONICAL_STEMS, split_drum_stems
from app.pipeline.stage3_transcribe import transcribe_drums
from tools.score_recall import count_matches, metrics

VOICES = {
    "CHC": "CR", "CHH": "HH", "CRC": "CR", "HFT": "FT", "HIT": "T1", "KD": "BD",
    "LFT": "FT", "MHT": "T2", "OHH": "HO", "PHH": "HF", "RDB": "RB", "RDC": "RD",
    "SD": "SD", "SDB": "SD", "SDD": "SD", "SDF": "SD", "SDG": "SG", "SDNS": "SD",
    "SPC": "CR", "SST": "SR", "TMB": None,
}


def measures(beats):
    groups = []
    group = []
    for index in range(len(beats) - 4):
        if beats[index][1] != 1:
            continue
        row = beats[index:index + 5]
        if [n for _, n in row] != [1, 2, 3, 4, 1]:
            if group:
                groups.append(group)
                group = []
            continue
        times = [t for t, _ in row]
        start, end = times[0], times[-1]
        group.append(dict(bar=index + 1, start_sec=start, end_sec=end, beat_times=times[:4],
                          local_bpm=round(240 / (end - start), 1), is_tacet=False,
                          feel="standard", dynamics="mf", section_code="V"))
    if group:
        groups.append(group)
    return groups


def compare(truth, events, tolerance):
    actual, played = defaultdict(list), defaultdict(list)
    for pairs, dest in [(truth, actual), (events, played)]:
        for t, v in pairs:
            if v:
                dest[v].append(t)
    result = {v: metrics(len(actual[v]), len(played[v]),
                         count_matches(actual[v], played[v], tolerance))
              for v in sorted(set(actual) | set(played))}
    result["all"] = metrics(*(sum(row[k] for row in result.values())
                              for k in ("reference", "predicted", "matched")))
    return result


def prepare(dataset, takes, name, mix, drums, models):
    folder = takes / name
    folder.mkdir(parents=True, exist_ok=True)
    for src, dst in [(drums, "drums.wav"), (mix, "mix.wav")]:
        source = (dataset / src).resolve(strict=True)
        if not source.is_relative_to(dataset):
            raise ValueError("Unexpected source path")
        target = folder / dst
        if not target.exists():
            shutil.copy2(source, target)
        elif source.read_bytes() != target.read_bytes():
            raise ValueError(f"Stale source for {name}. Use a fresh cache directory.")
    if not all((folder / f"{v}.wav").is_file() for v in ("kick", "snare", "toms", "hh", "ride", "crash")):
        split_drum_stems(folder / "drums.wav", folder, models)
    return folder


def evaluate(db, dataset, takes, output, models):
    output.mkdir(parents=True, exist_ok=True)
    tracks = db.execute("SELECT name, role, mix_path, drum_path FROM tracks ORDER BY name").fetchall()
    if len(tracks) != 23 or db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
        raise ValueError("Expected complete MDB Drums database")
    results = {}
    for name, role, mix, drums in tracks:
        if not name.startswith("MusicDelta_") or not name[11:].isalnum():
            raise ValueError("Unexpected track name")
        folder = prepare(dataset, takes, name, mix, drums, models)
        stems = {v: folder / f"{v}.wav" for v in CANONICAL_STEMS}
        groups = measures(db.execute("SELECT second,beat FROM beats WHERE track=? ORDER BY second",
                                     (name,)).fetchall())
        intervals = [(r["start_sec"], r["end_sec"]) for group in groups for r in group]
        bars = []
        for group in groups:
            meta = {}
            bars.extend(transcribe_drums(stems, group, [], 4, models_used_out=meta,
                                         clean_drums=False, mix_audio=folder / "mix.wav"))
            if "ADTOF" not in meta["drum_transcriber"]:
                raise RuntimeError("ADTOF unavailable")
        truth = [(t, VOICES[v]) for t, v in db.execute(
            "SELECT second,articulation FROM onsets WHERE track=? ORDER BY second", (name,))
            if any(a - .00001 <= t < b - .00001 for a, b in intervals)]
        played = [(t, e.v) for _, t, slot in _slots(bars) for e in slot]
        results[name] = dict(role=role, exact=compare(truth, played, .05),
                             strict=compare(truth, played, .02))
        (output / f"{name}.json").write_text(json.dumps(dict(
            rev=LOADED_PIPELINE_REV, bars=[bar.model_dump() for bar in bars])))
        print(name, results[name]["exact"]["all"]["matched"], flush=True)
    (output / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["dataset", "takes", "output", "data-dir"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--models", type=Path, default=MODEL_CACHE_DIR)
    args = parser.parse_args()
    lock = HeavyWorkLock(lock_path_for(args.data_dir.resolve(strict=True)))
    lock.acquire()
    try:
        dataset = args.dataset.resolve(strict=True)
        db = sqlite3.connect((dataset / "paired.sqlite").as_uri() + "?mode=ro", uri=True)
        evaluate(db, dataset, args.takes.resolve(), args.output.resolve(), args.models.resolve())
    finally:
        lock.release()
