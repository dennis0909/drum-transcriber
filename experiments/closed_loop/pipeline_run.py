"""Offline Stage 1-3 transcription pipeline runner for closed-loop videos (M4).

Runs the app's existing Stage 1 (Demucs + MDX23C DrumSep), Stage 2 (BeatThis structure),
and Stage 3 (ADTOF + 6-stem fusion, plus mix-ADTOF second opinion) completely isolated inside
work/<video_id>/pipeline/ without modifying backend/, data/projects/, or calling the app API.

Protected by locks.heavy_lock() for 16 GB Apple Silicon RAM safety.
Resumable via work/<video_id>/manifest.json (re-runs Stage 2-3 automatically if pipeline_rev changes,
reusing cached stems unless --force-separate is given).

Usage:
    python pipeline_run.py <video_id> [<video_id> ...] [--force] [--force-separate] [--bpm-hint auto|1x|2x]
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np

from common import (
    REPO_ROOT,
    atomic_write_json,
    load_manifest,
    stage_is_completed,
    update_stage,
    video_work_dir,
)
from locks import heavy_lock

_BACKEND_DIR = REPO_ROOT / "backend"
_ADT_DIR = REPO_ROOT / "experiments" / "adt_benchmark"
for _p in (_BACKEND_DIR, _ADT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bench_common import write_hits  # noqa: E402
from run_modes import peaks_official, peaks_pipeline, score_hits  # noqa: E402


EXPECTED_OUTPUTS = (
    "score.json",
    "meta.json",
    "hits_A_fusion.csv",
    "hits_A_fusion_grid.csv",
    "hits_B_adtof_mix.csv",
    "hits_C_adtof_stem.csv",
    "hits_C_pipe_adtof_stem_projthr.csv",
    "act_B_mix.npy",
    "act_C_stem.npy",
)


def _find_input_audio(video_id: str) -> Path:
    wdir = video_work_dir(video_id)
    for name in ("audio.m4a", "audio.mp3", "audio.wav", "audio.opus", "audio.webm"):
        cand = wdir / name
        if cand.exists() and cand.stat().st_size > 1024:
            return cand
    m = load_manifest(video_id)
    ap = m.get("stages", {}).get("fetch", {}).get("outputs", {}).get("audio_path")
    if ap and Path(ap).exists():
        return Path(ap)
    raise FileNotFoundError(f"No fetched audio found for {video_id} in {wdir}")


def _prepare_source_wav(src_audio: Path, dst_wav: Path, force: bool = False) -> Path:
    """Decode fetched audio to zero-priming-delay 44.1 kHz stereo PCM WAV."""
    if dst_wav.exists() and dst_wav.stat().st_size > 4096 and not force:
        return dst_wav
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_wav.with_suffix(".tmp.wav")
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src_audio),
        "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le",
        str(tmp),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not tmp.exists():
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(f"ffmpeg decode failed for {src_audio}: {proc.stderr.strip()}")
    tmp.replace(dst_wav)
    return dst_wav


def _outputs_complete(pipe_dir: Path) -> bool:
    if not all((pipe_dir / name).exists() for name in EXPECTED_OUTPUTS):
        return False
    stems_dir = pipe_dir / "stems"
    for s in ("drums", "no_drums", "kick", "snare", "toms", "hh", "ride", "crash"):
        p = stems_dir / f"{s}.wav"
        if not p.exists() or p.stat().st_size <= 1024:
            return False
    return True


def _release_memory() -> None:
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def run_pipeline_for_video(
    video_id: str,
    *,
    force: bool = False,
    force_separate: bool = False,
    bpm_hint: str | None = None,
    reuse_stems_dir: Path | None = None,
) -> dict[str, Any]:
    """Run offline Stage 1-3 pipeline into work/<video_id>/pipeline/."""
    from app.models.score import ScoreDocument
    from app.pipeline.adtof_adapter import (
        ACT_CACHE_NAME,
        MIX_ACT_CACHE_NAME,
        _load_cached_act,
        run_adtof_on_drums,
        run_adtof_on_mix,
    )
    from app.pipeline.drum_track import source_is_drums_only
    from app.pipeline.orchestrator import LOADED_PIPELINE_REV, MODEL_CACHE_DIR
    from app.pipeline.stage1_separate import CANONICAL_STEMS, separate_audio
    from app.pipeline.stage2_structure import analyze_structure, build_beat_points, sync_section_times
    from app.pipeline.stage3_transcribe import transcribe_drums

    wdir = video_work_dir(video_id)
    pipe_dir = wdir / "pipeline"
    stems_dir = pipe_dir / "stems"
    manifest = load_manifest(video_id)

    prev_stage = manifest.get("stages", {}).get("pipeline", {})
    prev_rev = (prev_stage.get("metrics") or {}).get("pipeline_rev")
    if (
        not force
        and not force_separate
        and stage_is_completed(manifest, "pipeline", force=False)
        and prev_rev == LOADED_PIPELINE_REV
        and _outputs_complete(pipe_dir)
    ):
        return prev_stage

    t_start = time.time()
    try:
        src_audio = _find_input_audio(video_id)
        pipe_dir.mkdir(parents=True, exist_ok=True)
        stems_dir.mkdir(parents=True, exist_ok=True)
        source_wav = _prepare_source_wav(src_audio, pipe_dir / "source.wav", force=force_separate)

        if reuse_stems_dir is not None and not force_separate:
            for name in CANONICAL_STEMS:
                src_s = Path(reuse_stems_dir) / f"{name}.wav"
                dst_s = stems_dir / f"{name}.wav"
                if src_s.exists() and not dst_s.exists():
                    shutil.copy2(str(src_s), str(dst_s))

        title = (manifest.get("meta") or {}).get("title") or video_id
        with heavy_lock():
            try:
                t1 = time.time()
                stems = separate_audio(
                    source_wav,
                    stems_dir=stems_dir,
                    model_cache_dir=MODEL_CACHE_DIR,
                    force=force_separate,
                )
                s1_sec = round(time.time() - t1, 2)

                t2 = time.time()
                meta, beat_points, sections, bar_frames = analyze_structure(
                    source_wav,
                    stems=stems,
                    title=str(title),
                    bpm_hint=bpm_hint,
                )
                s2_sec = round(time.time() - t2, 2)

                t3 = time.time()
                drums_only = source_is_drums_only(stems_dir)
                bars = transcribe_drums(
                    stems=stems,
                    bar_frames=bar_frames,
                    sections=sections,
                    beats_per_bar=meta.beats_per_bar,
                    models_used_out=meta.models_used,
                    clean_drums=drums_only,
                    mix_audio=source_wav,
                )
                beat_points = build_beat_points(bar_frames)
                sync_section_times(sections, bar_frames)
                s3_sec = round(time.time() - t3, 2)

                meta.models_used["pipeline_rev"] = LOADED_PIPELINE_REV
                if bpm_hint in ("1x", "2x"):
                    meta.models_used["bpm_hint"] = bpm_hint
                if drums_only:
                    meta.models_used["drum_audio"] = "drums_only"

                score = ScoreDocument(
                    meta=meta,
                    beats=beat_points,
                    sections=sections,
                    bars=bars,
                )
                score_path = pipe_dir / "score.json"
                score_path.write_text(score.model_dump_json(indent=2), encoding="utf-8")

                # Retrieve or compute stem and mix ADTOF activations
                act_c = _load_cached_act(stems["drums"], ACT_CACHE_NAME)
                if act_c is None:
                    out_c = run_adtof_on_drums(stems["drums"], use_cache=True)
                    if out_c is None:
                        raise RuntimeError("ADTOF on drums stem returned None")
                    act_c = out_c.act

                act_b = _load_cached_act(source_wav, MIX_ACT_CACHE_NAME)
                if act_b is None:
                    out_b = run_adtof_on_mix(source_wav)
                    if out_b is None:
                        raise RuntimeError("ADTOF on mix audio returned None")
                    act_b = out_b.act

                np.save(pipe_dir / "act_C_stem.npy", act_c.astype(np.float32))
                np.save(pipe_dir / "act_B_mix.npy", act_b.astype(np.float32))

                hits_a = score_hits(score, use_grid=False)
                hits_a_grid = score_hits(score, use_grid=True)
                hits_b = peaks_official(act_b)
                hits_c = peaks_official(act_c)
                hits_cp = peaks_pipeline(act_c)

                write_hits(pipe_dir / "hits_A_fusion.csv", hits_a)
                write_hits(pipe_dir / "hits_A_fusion_grid.csv", hits_a_grid)
                write_hits(pipe_dir / "hits_B_adtof_mix.csv", hits_b)
                write_hits(pipe_dir / "hits_C_adtof_stem.csv", hits_c)
                write_hits(pipe_dir / "hits_C_pipe_adtof_stem_projthr.csv", hits_cp)

                total_sec = round(time.time() - t_start, 2)
                pipe_meta = {
                    "video_id": video_id,
                    "title": str(title),
                    "primary_bpm": round(float(score.meta.primary_bpm), 3),
                    "duration_sec": round(float(score.meta.duration_sec), 3),
                    "beats_per_bar": int(score.meta.beats_per_bar),
                    "n_bars": len(score.bars),
                    "pipeline_rev": LOADED_PIPELINE_REV,
                    "clean_drums": bool(drums_only),
                    "act_frames_stem": int(len(act_c)),
                    "act_frames_mix": int(len(act_b)),
                    "hit_counts": {
                        "A_fusion": len(hits_a),
                        "B_adtof_mix": len(hits_b),
                        "C_adtof_stem": len(hits_c),
                    },
                    "runtime_s": {
                        "stage1_separate": s1_sec,
                        "stage2_structure": s2_sec,
                        "stage3_transcribe": s3_sec,
                        "total": total_sec,
                    },
                }
                atomic_write_json(pipe_dir / "meta.json", pipe_meta)
            finally:
                _release_memory()

        outputs = {
            "pipeline_dir": str(pipe_dir),
            "stems_dir": str(stems_dir),
            "score_json": str(pipe_dir / "score.json"),
            "meta_json": str(pipe_dir / "meta.json"),
            "hits_A_fusion": str(pipe_dir / "hits_A_fusion.csv"),
            "hits_B_adtof_mix": str(pipe_dir / "hits_B_adtof_mix.csv"),
            "hits_C_adtof_stem": str(pipe_dir / "hits_C_adtof_stem.csv"),
            "act_B_mix": str(pipe_dir / "act_B_mix.npy"),
            "act_C_stem": str(pipe_dir / "act_C_stem.npy"),
        }
        metrics = {
            "primary_bpm": pipe_meta["primary_bpm"],
            "duration_sec": pipe_meta["duration_sec"],
            "n_bars": pipe_meta["n_bars"],
            "pipeline_rev": LOADED_PIPELINE_REV,
            "clean_drums": pipe_meta["clean_drums"],
            "hit_counts": pipe_meta["hit_counts"],
            "runtime_s": pipe_meta["runtime_s"],
        }
        return update_stage(video_id, "pipeline", "done", outputs=outputs, metrics=metrics)["stages"]["pipeline"]
    except Exception as exc:
        return update_stage(video_id, "pipeline", "failed", error=f"{type(exc).__name__}: {exc}")["stages"]["pipeline"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run offline Stage 1-3 transcription pipeline into work/<id>/pipeline/.")
    ap.add_argument("video_ids", nargs="+", help="YouTube video ID(s)")
    ap.add_argument("--force", action="store_true", help="Re-run Stage 2-3 even if manifest is done")
    ap.add_argument("--force-separate", action="store_true", help="Also re-run Stage 1 Demucs + DrumSep")
    ap.add_argument("--bpm-hint", choices=("auto", "1x", "2x"), default=None)
    ap.add_argument("--reuse-stems", type=Path, default=None, help="Optional read-only stems dir to copy before running")
    args = ap.parse_args()

    out = {}
    for vid in args.video_ids:
        res = run_pipeline_for_video(
            vid,
            force=args.force,
            force_separate=args.force_separate,
            bpm_hint=args.bpm_hint,
            reuse_stems_dir=args.reuse_stems,
        )
        out[vid] = {"status": res["status"], "metrics": res.get("metrics"), "error": res.get("error")}
        print(
            f"[pipeline] {vid}: status={res['status']} bpm={res.get('metrics', {}).get('primary_bpm')} "
            f"runtime={res.get('metrics', {}).get('runtime_s', {}).get('total')}s",
            file=sys.stderr,
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
