"""Produce unified hit lists for modes A (pipeline), B (ADTOF on mix), C (ADTOF on Demucs drum stem), R (silver ref)."""

from __future__ import annotations

import json
import time

import numpy as np

from bench_common import (ADTOF_COL_CLASS, CLASS_DEFAULT_VOICE, OFFICIAL_THRESHOLDS, OUT, SONGS, VOICE_CLASS,
                          HitRow, write_hits)
import adtof_pytorch as adtof
from app.models.score import ScoreDocument
from app.pipeline.adtof_adapter import ADTOF_FPS, DEFAULT_THRESHOLDS, ADTOF_CLASS_ORDER, _load_cached_act, _pick_peaks
from app.pipeline.diagnostics import iter_events


def adtof_activations(audio_path) -> tuple[np.ndarray, float]:
    """Run the same packaged Frame_RNN weights the pipeline uses, on CPU, without touching any project cache."""
    import torch
    t0 = time.time()
    model = adtof.create_frame_rnn_model(adtof.calculate_n_bins())
    model.eval()
    model = adtof.load_pytorch_weights(model, adtof.get_default_weights_path(), strict=False)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        x = adtof.load_audio_for_model(str(audio_path))
    with torch.no_grad():
        act = model(x).detach().cpu().numpy()[0].astype(np.float32)
    return act, time.time() - t0


def peaks_official(act: np.ndarray, thresholds=OFFICIAL_THRESHOLDS) -> list[HitRow]:
    picker = adtof.PeakPicker(thresholds=list(thresholds), fps=ADTOF_FPS)
    picked = picker.pick(act[None, :, :], labels=adtof.LABELS_5, label_offset=0)[0]
    rows: list[HitRow] = []
    for col, (cls, midi) in enumerate(zip(ADTOF_COL_CLASS, adtof.LABELS_5)):
        for t in picked.get(int(midi), []):
            p = float(act[int(np.clip(round(t * ADTOF_FPS), 0, len(act) - 1)), col])
            rows.append((float(t), cls, CLASS_DEFAULT_VOICE[cls], int(np.clip(40 + 87 * p, 1, 127)), p))
    return rows


def peaks_pipeline(act: np.ndarray) -> list[HitRow]:
    """What Stage 3 receives from the adapter: project thresholds + per-class min-wait dedup."""
    picked = _pick_peaks(adtof, act, DEFAULT_THRESHOLDS)
    cls_of = dict(zip(ADTOF_CLASS_ORDER, ADTOF_COL_CLASS))
    return [(t, cls_of[k], CLASS_DEFAULT_VOICE[cls_of[k]], int(np.clip(40 + 87 * p, 1, 127)), p)
            for k, lst in picked.items() for t, p in lst]


def score_hits(score: ScoreDocument, use_grid: bool) -> list[HitRow]:
    rows = []
    for bar in score.bars:
        bts = list(bar.beat_times) + [bar.end_sec]

        def grid_t(beat: int, frac: float) -> float:
            b = min(max(beat, 0), len(bar.beat_times) - 1)
            return bts[b] + frac * (bts[b + 1] - bts[b])

        for k, sl in enumerate(bar.grid_16):
            for e in sl:
                t = grid_t(k // 4, (k % 4) / 4) if use_grid or e.time_sec is None else e.time_sec
                rows.append((t, VOICE_CLASS[e.v], e.v, e.vel, e.confidence))
        for tg in bar.tuplets:
            for k, sl in enumerate(tg.hits):
                for e in sl:
                    t = grid_t(tg.beat, k / tg.division) if use_grid or e.time_sec is None else e.time_sec
                    rows.append((t, VOICE_CLASS[e.v], e.v, e.vel, e.confidence))
    return rows


def main(keys: list[str]) -> None:
    meta_path = OUT / "modes_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    for key in keys or list(SONGS):
        song = SONGS[key]
        out = OUT / key
        out.mkdir(parents=True, exist_ok=True)
        score = ScoreDocument.model_validate_json((song.bench_dir / "score.json").read_text(encoding="utf-8"))
        write_hits(out / "hits_A_fusion.csv", score_hits(score, use_grid=False))
        write_hits(out / "hits_A_fusion_grid.csv", score_hits(score, use_grid=True))

        act_c = _load_cached_act(song.drum_stem)
        assert act_c is not None, "pipeline ADTOF cache missing or stale"
        np.save(out / "act_C_stem.npy", act_c)
        write_hits(out / "hits_C_adtof_stem.csv", peaks_official(act_c))
        write_hits(out / "hits_C_pipe_adtof_stem_projthr.csv", peaks_pipeline(act_c))

        act_b_path = out / "act_B_mix.npy"
        if act_b_path.exists():
            act_b, secs = np.load(act_b_path), float("nan")
        else:
            act_b, secs = adtof_activations(song.mix)
            np.save(act_b_path, act_b)
        write_hits(out / "hits_B_adtof_mix.csv", peaks_official(act_b))
        info = {"title": score.meta.title, "bpm": score.meta.primary_bpm, "duration_sec": score.meta.duration_sec,
                "pipeline_rev": score.meta.models_used.get("pipeline_rev"), "adtof_mix_seconds": round(secs, 1),
                "act_frames_mix": int(len(act_b)), "act_frames_stem": int(len(act_c))}

        if song.clean_dir is not None:
            act_r = _load_cached_act(song.clean_dir / "stems" / "drums.wav")
            assert act_r is not None
            np.save(out / "act_R_drumtrack.npy", act_r)
            write_hits(out / "hits_R_adtof_drumtrack.csv", peaks_official(act_r))
            clean = ScoreDocument.model_validate_json((song.clean_dir / "score.json").read_text(encoding="utf-8"))
            write_hits(out / "hits_A_fusion_drumtrack.csv", score_hits(clean, use_grid=False))
            info["drum_track"] = json.loads((song.clean_dir / "drum_track.json").read_text(encoding="utf-8"))
        meta[key] = info
        print(key, info)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
