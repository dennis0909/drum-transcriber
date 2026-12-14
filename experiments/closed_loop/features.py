"""M4 per-hit feature extraction for a future learned drum arbiter (M5).

Builds a candidate-hit dataset per video (kept pages only, 5 classes, no HF) combining:
  - stem- and mix-ADTOF 5-class activations
  - song-normalized 6 sub-stem energies, onset rises, decay ratios, kick-beater click,
    snare wire/body ratio, and non-drum backing bleed rise
  - Stage 2 rhythmic grid features & audio-only neighbor/simultaneous hit context
    (zero leakage from OMR/gold timing or labels)
  - OMR-derived targets + page quality gate sample weights (strictly separated from features)

Outputs:
  - Per-video: work/<id>/features/<engine>.csv.gz + <engine>_summary.json
  - Merged:    reports/m4_features.csv.gz + reports/m4_features_summary.json

Usage:
    python features.py <video_id> [<video_id> ...] [--engine D] [--force]
    python features.py --all [--engine D]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from common import (
    REPO_ROOT,
    REPORTS_DIR,
    WORK_DIR,
    atomic_write_json,
    load_manifest,
    stage_is_completed,
    update_stage,
    video_work_dir,
)
from notation import video_channel
from omr_eval import _aligned_events_to_hit_rows, _filter_hits_to_kept_pages

_ADT_DIR = REPO_ROOT / "experiments" / "adt_benchmark"
if str(_ADT_DIR) not in sys.path:
    sys.path.insert(0, str(_ADT_DIR))

from bench_common import ADTOF_COL_CLASS, CLASSES, match, read_hits  # noqa: E402

ADTOF_FPS = 100
CLASS_TO_COL = {c: i for i, c in enumerate(ADTOF_COL_CLASS)}
SUB_STEMS = ("kick", "snare", "toms", "hh", "ride", "crash")
RMS_HOP_S = 0.002
RMS_WIN_S = 0.004
LOW_ACT_THR = 0.05
LOW_ACT_MIN_WAIT_S = 0.045
CLUSTER_TOL_S = 0.035

META_COLS: tuple[str, ...] = (
    "video_id",
    "channel",
    "engine",
    "class5",
    "page",
    "bar",
    "time_sec",
    "proposed_by_audio",
    "A_voice",
    "page_hit_rate_25ms",
    "page_control_100ms",
    "page_sanity_ratio",
    "page_flagged",
    "sample_weight",
)

FEATURE_COLS: tuple[str, ...] = (
    # ADTOF stem & mix 5-class activations
    "stem_act_kick",
    "stem_act_snare",
    "stem_act_tom",
    "stem_act_hat",
    "stem_act_cymbal",
    "mix_act_kick",
    "mix_act_snare",
    "mix_act_tom",
    "mix_act_hat",
    "mix_act_cymbal",
    "stem_act_self",
    "mix_act_self",
    "act_diff_mix_minus_stem",
    "act_max_other_stem",
    "act_max_other_mix",
    # Detector flags & fusion scores
    "in_A_fusion",
    "in_B_mix",
    "in_C_stem",
    "A_vel_norm",
    "A_conf",
    # 6 sub-stem song-normalized level & onset rise (dB)
    "stem_rel_db_kick",
    "stem_rel_db_snare",
    "stem_rel_db_toms",
    "stem_rel_db_hh",
    "stem_rel_db_ride",
    "stem_rel_db_crash",
    "stem_rise_db_kick",
    "stem_rise_db_snare",
    "stem_rise_db_toms",
    "stem_rise_db_hh",
    "stem_rise_db_ride",
    "stem_rise_db_crash",
    # Specialized spectral/decay/bleed discriminators
    "kick_click_rise_db",
    "kick_click_to_body_db",
    "snare_wire_to_body_db",
    "hh_decay_db",
    "crash_decay_db",
    "crash_pre_level_db",
    "no_drums_rise_db",
    # Stage 2 rhythmic grid & audio-only context (zero OMR leakage)
    "beat_phase_in_bar",
    "dist_to_beat",
    "dist_to_slot16",
    "is_downbeat_s2",
    "is_backbeat_s2",
    "is_onbeat_s2",
    "prev_self_cand_dt_ms",
    "next_self_cand_dt_ms",
    "sim_audio_kick",
    "sim_audio_snare",
    "sim_audio_tom",
    "sim_audio_hat",
    "sim_audio_cymbal",
)

TARGET_COLS: tuple[str, ...] = (
    "y_hit",
    "y_any_class",
    "y_ref_voice",
    "y_dt_ms",
)

ALL_COLS: tuple[str, ...] = META_COLS + FEATURE_COLS + TARGET_COLS


def _load_mono(wav_path: Path) -> tuple[np.ndarray, int]:
    y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    return y.mean(axis=1), int(sr)


def _bandpass(y: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> np.ndarray:
    nyq = 0.5 * sr
    lo = max(10.0, lo_hz) / nyq
    hi = min(nyq * 0.96, hi_hz) / nyq
    if lo >= hi:
        return y
    sos = butter(4, [lo, hi], btype="bandpass", output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def _rms_db_envelope(y: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """2 ms hop RMS envelope in dB, returning (env_db, actual_hop_s)."""
    hop = max(1, int(round(RMS_HOP_S * sr)))
    win = max(hop, int(round(RMS_WIN_S * sr)))
    n_frames = max(1, (len(y) - win) // hop + 1)
    if len(y) < win:
        rms = np.array([float(np.sqrt(np.mean(y * y) + 1e-12))], dtype=np.float32)
    else:
        csum = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
        starts = np.arange(n_frames, dtype=np.int64) * hop
        rms = np.sqrt(np.maximum(0.0, (csum[starts + win] - csum[starts]) / win) + 1e-12).astype(np.float32)
    env_db = (20.0 * np.log10(np.maximum(rms, 1e-5))).astype(np.float32)  # floor -100 dB
    return env_db, hop / float(sr)


def _active_ref_db(env_db: np.ndarray) -> float:
    active = env_db[env_db > -65.0]
    if len(active) < 50:
        return float(np.percentile(env_db, 90)) if len(env_db) else -60.0
    return float(np.percentile(active, 75))


def _win_stat(env_db: np.ndarray, hop_s: float, t0: float, t1: float, stat: str = "max") -> float:
    n = len(env_db)
    if n == 0:
        return -100.0
    i0 = int(np.clip(np.floor(t0 / hop_s), 0, n - 1))
    i1 = int(np.clip(np.ceil(t1 / hop_s), i0 + 1, n))
    seg = env_db[i0:i1]
    if len(seg) == 0:
        return -100.0
    if stat == "max":
        return float(np.max(seg))
    if stat == "median":
        return float(np.median(seg))
    return float(np.mean(seg))


def _build_acoustic_cache(stems_dir: Path) -> dict[str, Any]:
    cache: dict[str, Any] = {}
    for name in SUB_STEMS + ("no_drums",):
        p = stems_dir / f"{name}.wav"
        if not p.exists():
            continue
        y, sr = _load_mono(p)
        env, hop_s = _rms_db_envelope(y, sr)
        cache[name] = {"env": env, "hop_s": hop_s, "ref_db": _active_ref_db(env)}
        if name == "kick":
            env_click, h_c = _rms_db_envelope(_bandpass(y, sr, 1500.0, 8000.0), sr)
            env_body, h_b = _rms_db_envelope(_bandpass(y, sr, 35.0, 180.0), sr)
            cache["kick_click"] = {"env": env_click, "hop_s": h_c, "ref_db": _active_ref_db(env_click)}
            cache["kick_body"] = {"env": env_body, "hop_s": h_b, "ref_db": _active_ref_db(env_body)}
        elif name == "snare":
            env_wire, h_w = _rms_db_envelope(_bandpass(y, sr, 3000.0, 10000.0), sr)
            env_sbody, h_sb = _rms_db_envelope(_bandpass(y, sr, 150.0, 400.0), sr)
            cache["snare_wire"] = {"env": env_wire, "hop_s": h_w, "ref_db": _active_ref_db(env_wire)}
            cache["snare_body"] = {"env": env_sbody, "hop_s": h_sb, "ref_db": _active_ref_db(env_sbody)}
    return cache


def _low_threshold_peaks(act: np.ndarray | None, col: int) -> list[float]:
    """Local maxima >= LOW_ACT_THR with greedy min-wait dedup (captures sub-threshold missed hits)."""
    if act is None or len(act) < 3:
        return []
    x = act[:, col]
    cand_idx = np.where((x[1:-1] >= LOW_ACT_THR) & (x[1:-1] >= x[:-2]) & (x[1:-1] >= x[2:]))[0] + 1
    if len(cand_idx) == 0:
        return []
    # Sort descending by activation to keep highest local peak within min-wait window
    order = cand_idx[np.argsort(x[cand_idx])[::-1]]
    min_frames = int(round(LOW_ACT_MIN_WAIT_S * ADTOF_FPS))
    kept: list[int] = []
    for idx in order:
        if all(abs(int(idx) - k) >= min_frames for k in kept):
            kept.append(int(idx))
    kept.sort()
    return [k / float(ADTOF_FPS) for k in kept]


def _act_vec(act: np.ndarray | None, t_sec: float, half_win_s: float = 0.030) -> np.ndarray:
    if act is None or len(act) == 0:
        return np.zeros(5, dtype=np.float32)
    lo = max(0, int(np.floor((t_sec - half_win_s) * ADTOF_FPS)))
    hi = min(len(act), int(np.ceil((t_sec + half_win_s) * ADTOF_FPS)) + 1)
    if lo >= hi:
        return np.zeros(5, dtype=np.float32)
    return np.max(act[lo:hi], axis=0).astype(np.float32)


def _stage2_rhythmic_features(t_sec: float, s2_bars: list[dict[str, Any]]) -> tuple[float, float, float, int, int, int]:
    """Compute Stage 2 bar phase & grid distance strictly from pipeline score.json (zero OMR leakage)."""
    if not s2_bars:
        return 0.0, 0.25, 0.25, 0, 0, 0
    # Binary search bar by start_sec
    lo, hi = 0, len(s2_bars) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if s2_bars[mid]["start_sec"] <= t_sec:
            lo = mid
        else:
            hi = mid - 1
    bar = s2_bars[lo]
    bts = list(bar.get("beat_times") or [])
    end_s = float(bar.get("end_sec", t_sec + 1.0))
    if not bts:
        dur = max(0.2, end_s - float(bar.get("start_sec", 0.0)))
        phase = float(np.clip(((t_sec - float(bar["start_sec"])) / dur) * 4.0, 0.0, 4.0))
    else:
        edges = bts + [end_s]
        n_beats = len(bts)
        if t_sec <= edges[0]:
            b_dur = max(0.1, edges[1] - edges[0])
            phase = (t_sec - edges[0]) / b_dur
        elif t_sec >= edges[-1]:
            b_dur = max(0.1, edges[-1] - edges[-2])
            phase = n_beats + (t_sec - edges[-1]) / b_dur
        else:
            bi = int(np.searchsorted(edges, t_sec, side="right")) - 1
            bi = max(0, min(bi, n_beats - 1))
            b_dur = max(0.05, edges[bi + 1] - edges[bi])
            phase = bi + (t_sec - edges[bi]) / b_dur
        phase = float(np.clip(phase % max(1, n_beats), 0.0, float(n_beats)))

    dist_beat = abs(phase - round(phase))
    slot16 = phase * 4.0
    dist_slot16 = abs(slot16 - round(slot16))
    is_downbeat = int(phase <= 0.15 or abs(phase - 4.0) <= 0.15)
    is_backbeat = int(abs(phase - 1.0) <= 0.15 or abs(phase - 3.0) <= 0.15)
    is_onbeat = int(dist_beat <= 0.15)
    return round(phase, 4), round(dist_beat, 4), round(dist_slot16, 4), is_downbeat, is_backbeat, is_onbeat


def _page_for_time(t_sec: float, page_spans: list[tuple[float, float, dict[str, Any]]]) -> tuple[dict[str, Any] | None, int]:
    """Return (page_stat, bar_num) for t_sec if inside a kept page span."""
    for lo, hi, pstat in page_spans:
        if lo <= t_sec <= hi:
            bstarts = pstat.get("bar_starts_s") or []
            bar_idx = 0
            if bstarts:
                bi = int(np.searchsorted(bstarts, t_sec, side="right")) - 1
                bar_idx = max(0, min(bi, len(bstarts) - 1))
            return pstat, int(pstat.get("first_bar", 1)) + bar_idx
    return None, -1


def _page_sample_weight(pstat: dict[str, Any]) -> float:
    hr = pstat.get("hit_rate_25ms")
    ctrl = pstat.get("control_100ms")
    if hr is None or ctrl is None:
        w = 0.50
    else:
        w = float(np.clip((float(hr) - float(ctrl)) / 0.70, 0.25, 1.0))
    if pstat.get("flagged"):
        w *= 0.50
    return round(float(np.clip(w, 0.10, 1.0)), 4)


def _cluster_candidates(
    a_rows: list[tuple[float, str, str, int, float]],
    b_times: np.ndarray,
    c_times: np.ndarray,
    low_times: list[float],
    ref_times: np.ndarray,
) -> list[dict[str, Any]]:
    """Cluster per-class candidate times within +-CLUSTER_TOL_S into unique physical onsets."""
    # Priority: A_fusion (0) > B_mix (1) > C_stem (2) > low_act (3) > ref_only (4)
    raw: list[tuple[int, float, dict[str, Any]]] = []
    for t, _, voice, vel, conf in a_rows:
        raw.append((0, float(t), {"src": "A", "voice": voice, "vel": vel, "conf": conf}))
    for t in b_times:
        raw.append((1, float(t), {"src": "B"}))
    for t in c_times:
        raw.append((2, float(t), {"src": "C"}))
    for t in low_times:
        raw.append((3, float(t), {"src": "low"}))
    for t in ref_times:
        raw.append((4, float(t), {"src": "ref"}))

    raw.sort(key=lambda x: (x[0], x[1]))
    clusters: list[dict[str, Any]] = []
    for prio, t, info in raw:
        # Match to nearest existing cluster within CLUSTER_TOL_S
        best_idx = -1
        best_dt = CLUSTER_TOL_S + 1.0
        for idx, cl in enumerate(clusters):
            dt = abs(cl["t"] - t)
            if dt <= CLUSTER_TOL_S and dt < best_dt:
                best_dt = dt
                best_idx = idx
        if best_idx < 0:
            cl = {
                "t": t,
                "in_A": 0,
                "in_B": 0,
                "in_C": 0,
                "proposed_by_audio": 0 if prio == 4 else 1,
                "A_voice": "",
                "A_vel": 0,
                "A_conf": 0.0,
            }
            clusters.append(cl)
        else:
            cl = clusters[best_idx]
            if prio < 4:
                cl["proposed_by_audio"] = 1
        src = info["src"]
        if src == "A" and not cl["in_A"]:
            cl["in_A"] = 1
            cl["A_voice"] = info["voice"]
            cl["A_vel"] = info["vel"]
            cl["A_conf"] = info["conf"]
        elif src == "B":
            cl["in_B"] = 1
        elif src == "C":
            cl["in_C"] = 1

    clusters.sort(key=lambda x: x["t"])
    return clusters


def extract_features_for_video(
    video_id: str,
    *,
    engine: str = "D",
    tol: float = 0.050,
    force: bool = False,
) -> dict[str, Any]:
    """Extract per-hit feature table for one video into work/<id>/features/<engine>.csv.gz."""
    wdir = video_work_dir(video_id)
    feat_dir = wdir / "features"
    csv_path = feat_dir / f"{engine}.csv.gz"
    sum_path = feat_dir / f"{engine}_summary.json"

    manifest = load_manifest(video_id)
    prev = manifest.get("stages", {}).get("features", {})
    pipe_rev = ((manifest.get("stages", {}).get("pipeline", {}) or {}).get("metrics") or {}).get("pipeline_rev")
    if (
        not force
        and stage_is_completed(manifest, "features", force=False)
        and (prev.get("metrics") or {}).get("engine") == engine
        and (prev.get("metrics") or {}).get("pipeline_rev") == pipe_rev
        and csv_path.exists()
        and sum_path.exists()
    ):
        return prev

    try:
        align_path = wdir / "align" / f"{engine}.json"
        pipe_dir = wdir / "pipeline"
        stems_dir = pipe_dir / "stems"
        if not align_path.exists():
            raise FileNotFoundError(f"Missing alignment file {align_path}")
        if not (pipe_dir / "score.json").exists():
            raise FileNotFoundError(f"Missing pipeline outputs in {pipe_dir}")

        aligned = json.loads(align_path.read_text(encoding="utf-8"))
        score_doc = json.loads((pipe_dir / "score.json").read_text(encoding="utf-8"))
        s2_bars = score_doc.get("bars", [])
        eff_bar_s = float(aligned["alignment_info"]["effective_bar_s"])

        kept_pages = {int(p["page"]) for p in aligned["pages"] if not p["dropped"]}
        page_spans: list[tuple[float, float, dict[str, Any]]] = []
        for p in aligned["pages"]:
            if int(p["page"]) not in kept_pages:
                continue
            bs = p.get("bar_starts_s") or []
            if bs:
                page_spans.append((float(bs[0]) - 0.15, float(bs[-1]) + eff_bar_s + 0.15, p))

        ref_rows = _aligned_events_to_hit_rows(aligned, kept_pages)
        raw_a = _filter_hits_to_kept_pages(read_hits(pipe_dir / "hits_A_fusion.csv"), aligned, kept_pages)
        raw_b = _filter_hits_to_kept_pages(read_hits(pipe_dir / "hits_B_adtof_mix.csv"), aligned, kept_pages)
        raw_c = _filter_hits_to_kept_pages(read_hits(pipe_dir / "hits_C_adtof_stem.csv"), aligned, kept_pages)

        act_stem = np.load(pipe_dir / "act_C_stem.npy")
        act_mix = np.load(pipe_dir / "act_B_mix.npy")
        ac_cache = _build_acoustic_cache(stems_dir)

        # Build per-class clusters
        clusters_by_cls: dict[str, list[dict[str, Any]]] = {}
        audio_times_by_cls: dict[str, np.ndarray] = {}
        ref_by_cls: dict[str, list[tuple[float, str]]] = {}
        all_ref_times = np.array(sorted(r[0] for r in ref_rows), dtype=np.float64)

        for c in CLASSES:
            col = CLASS_TO_COL[c]
            a_c = [r for r in raw_a if r[1] == c]
            b_c = np.array(sorted(r[0] for r in raw_b if r[1] == c), dtype=np.float64)
            c_c = np.array(sorted(r[0] for r in raw_c if r[1] == c), dtype=np.float64)
            low_all = _low_threshold_peaks(act_mix, col) + _low_threshold_peaks(act_stem, col)
            low_kept = [t for t in low_all if any(lo <= t <= hi for lo, hi, _ in page_spans)]
            r_c = sorted((float(r[0]), r[2]) for r in ref_rows if r[1] == c)
            ref_by_cls[c] = r_c
            r_times = np.array([x[0] for x in r_c], dtype=np.float64)

            cls_clusters = _cluster_candidates(a_c, b_c, c_c, low_kept, r_times)
            # Keep only clusters inside kept page spans
            cls_clusters = [cl for cl in cls_clusters if _page_for_time(cl["t"], page_spans)[0] is not None]
            clusters_by_cls[c] = cls_clusters
            audio_times_by_cls[c] = np.array(
                sorted(cl["t"] for cl in cls_clusters if cl["proposed_by_audio"] == 1),
                dtype=np.float64,
            )

        ch = video_channel(video_id) or aligned.get("profile") or ""
        rows: list[dict[str, Any]] = []
        cls_pos_counts: dict[str, list[int]] = {c: [0, 0] for c in CLASSES}  # [n_total, n_pos]

        for c in CLASSES:
            col = CLASS_TO_COL[c]
            cls_clusters = clusters_by_cls[c]
            cand_times = np.array([cl["t"] for cl in cls_clusters], dtype=np.float64)
            r_c = ref_by_cls[c]
            r_times = np.array([x[0] for x in r_c], dtype=np.float64)

            # One-to-one target matching against aligned OMR ref of same class
            pairs, _, _ = match(cand_times, r_times, tol=tol)
            match_map = {ci: ri for ci, ri in pairs}
            self_audio_t = audio_times_by_cls[c]

            for ci, cl in enumerate(cls_clusters):
                t = cl["t"]
                pstat, bar_num = _page_for_time(t, page_spans)
                if pstat is None:
                    continue

                # Model activations
                s_vec = _act_vec(act_stem, t)
                m_vec = _act_vec(act_mix, t)
                other_mask = [i for i in range(5) if i != col]
                s_self = float(s_vec[col])
                m_self = float(m_vec[col])

                # 6 sub-stem levels and onset rises
                rel_db = {}
                rise_db = {}
                for sname in SUB_STEMS:
                    sc = ac_cache.get(sname)
                    if sc is None:
                        rel_db[sname] = -60.0
                        rise_db[sname] = 0.0
                    else:
                        peak = _win_stat(sc["env"], sc["hop_s"], t - 0.005, t + 0.035, "max")
                        pre = _win_stat(sc["env"], sc["hop_s"], t - 0.055, t - 0.012, "median")
                        rel_db[sname] = round(peak - sc["ref_db"], 3)
                        rise_db[sname] = round(peak - pre, 3)

                # Specialized features
                kc = ac_cache.get("kick_click")
                kb = ac_cache.get("kick_body")
                if kc and kb:
                    kc_pk = _win_stat(kc["env"], kc["hop_s"], t - 0.005, t + 0.030, "max")
                    kc_pre = _win_stat(kc["env"], kc["hop_s"], t - 0.055, t - 0.012, "median")
                    kb_pk = _win_stat(kb["env"], kb["hop_s"], t - 0.005, t + 0.035, "max")
                    kick_click_rise = round(kc_pk - kc_pre, 3)
                    kick_click_to_body = round(kc_pk - kb_pk, 3)
                else:
                    kick_click_rise = 0.0
                    kick_click_to_body = 0.0

                sw = ac_cache.get("snare_wire")
                sb = ac_cache.get("snare_body")
                if sw and sb:
                    sw_pk = _win_stat(sw["env"], sw["hop_s"], t - 0.005, t + 0.035, "max")
                    sb_pk = _win_stat(sb["env"], sb["hop_s"], t - 0.005, t + 0.035, "max")
                    snare_wire_to_body = round(sw_pk - sb_pk, 3)
                else:
                    snare_wire_to_body = 0.0

                hhc = ac_cache.get("hh")
                if hhc:
                    hh_pk = _win_stat(hhc["env"], hhc["hop_s"], t - 0.005, t + 0.035, "max")
                    hh_tail = _win_stat(hhc["env"], hhc["hop_s"], t + 0.080, t + 0.200, "mean")
                    hh_decay = round(hh_tail - hh_pk, 3)
                else:
                    hh_decay = 0.0

                crc = ac_cache.get("crash")
                if crc:
                    cr_pk = _win_stat(crc["env"], crc["hop_s"], t - 0.005, t + 0.035, "max")
                    cr_tail = _win_stat(crc["env"], crc["hop_s"], t + 0.100, t + 0.280, "mean")
                    cr_pre = _win_stat(crc["env"], crc["hop_s"], t - 0.060, t - 0.015, "median")
                    crash_decay = round(cr_tail - cr_pk, 3)
                    crash_pre_level = round(cr_pre - crc["ref_db"], 3)
                else:
                    crash_decay = 0.0
                    crash_pre_level = -60.0

                ndc = ac_cache.get("no_drums")
                if ndc:
                    nd_pk = _win_stat(ndc["env"], ndc["hop_s"], t - 0.005, t + 0.035, "max")
                    nd_pre = _win_stat(ndc["env"], ndc["hop_s"], t - 0.055, t - 0.012, "median")
                    no_drums_rise = round(nd_pk - nd_pre, 3)
                else:
                    no_drums_rise = 0.0

                # Stage 2 rhythmic + audio-only neighbor context (zero OMR leakage)
                phase, dist_b, dist_16, is_db, is_bb, is_ob = _stage2_rhythmic_features(t, s2_bars)
                prev_dt = 2000.0
                next_dt = 2000.0
                if len(self_audio_t) > 0:
                    pos_l = int(np.searchsorted(self_audio_t, t - 0.010, side="left")) - 1
                    if pos_l >= 0:
                        prev_dt = min(2000.0, round((t - float(self_audio_t[pos_l])) * 1000.0, 1))
                    pos_r = int(np.searchsorted(self_audio_t, t + 0.010, side="right"))
                    if pos_r < len(self_audio_t):
                        next_dt = min(2000.0, round((float(self_audio_t[pos_r]) - t) * 1000.0, 1))

                sim_flags = {}
                for c2 in CLASSES:
                    arr = audio_times_by_cls[c2]
                    if len(arr) == 0:
                        sim_flags[c2] = 0
                    else:
                        idx_n = int(np.searchsorted(arr, t))
                        dmin = 1.0
                        if idx_n < len(arr):
                            dmin = min(dmin, abs(float(arr[idx_n]) - t))
                        if idx_n > 0:
                            dmin = min(dmin, abs(float(arr[idx_n - 1]) - t))
                        sim_flags[c2] = int(dmin <= CLUSTER_TOL_S)

                # Target matching
                ri = match_map.get(ci)
                y_hit = 1 if ri is not None else 0
                y_ref_voice = r_c[ri][1] if ri is not None else ""
                y_dt_ms = round((t - r_c[ri][0]) * 1000.0, 2) if ri is not None else ""
                y_any = 0
                if len(all_ref_times) > 0:
                    idx_a = int(np.searchsorted(all_ref_times, t))
                    dmin_a = 1.0
                    if idx_a < len(all_ref_times):
                        dmin_a = min(dmin_a, abs(float(all_ref_times[idx_a]) - t))
                    if idx_a > 0:
                        dmin_a = min(dmin_a, abs(float(all_ref_times[idx_a - 1]) - t))
                    y_any = int(dmin_a <= tol)

                cls_pos_counts[c][0] += 1
                cls_pos_counts[c][1] += y_hit

                rows.append({
                    # Meta
                    "video_id": video_id,
                    "channel": ch,
                    "engine": engine,
                    "class5": c,
                    "page": int(pstat["page"]),
                    "bar": bar_num,
                    "time_sec": round(t, 4),
                    "proposed_by_audio": cl["proposed_by_audio"],
                    "A_voice": cl["A_voice"],
                    "page_hit_rate_25ms": "" if pstat.get("hit_rate_25ms") is None else pstat["hit_rate_25ms"],
                    "page_control_100ms": "" if pstat.get("control_100ms") is None else pstat["control_100ms"],
                    "page_sanity_ratio": "" if pstat.get("sanity_ratio") is None else pstat["sanity_ratio"],
                    "page_flagged": int(bool(pstat.get("flagged"))),
                    "sample_weight": _page_sample_weight(pstat),
                    # Features
                    "stem_act_kick": round(float(s_vec[0]), 4),
                    "stem_act_snare": round(float(s_vec[1]), 4),
                    "stem_act_tom": round(float(s_vec[2]), 4),
                    "stem_act_hat": round(float(s_vec[3]), 4),
                    "stem_act_cymbal": round(float(s_vec[4]), 4),
                    "mix_act_kick": round(float(m_vec[0]), 4),
                    "mix_act_snare": round(float(m_vec[1]), 4),
                    "mix_act_tom": round(float(m_vec[2]), 4),
                    "mix_act_hat": round(float(m_vec[3]), 4),
                    "mix_act_cymbal": round(float(m_vec[4]), 4),
                    "stem_act_self": round(s_self, 4),
                    "mix_act_self": round(m_self, 4),
                    "act_diff_mix_minus_stem": round(m_self - s_self, 4),
                    "act_max_other_stem": round(float(np.max(s_vec[other_mask])), 4),
                    "act_max_other_mix": round(float(np.max(m_vec[other_mask])), 4),
                    "in_A_fusion": cl["in_A"],
                    "in_B_mix": cl["in_B"],
                    "in_C_stem": cl["in_C"],
                    "A_vel_norm": round(float(cl["A_vel"]) / 127.0, 4),
                    "A_conf": round(float(cl["A_conf"]), 4),
                    "stem_rel_db_kick": rel_db["kick"],
                    "stem_rel_db_snare": rel_db["snare"],
                    "stem_rel_db_toms": rel_db["toms"],
                    "stem_rel_db_hh": rel_db["hh"],
                    "stem_rel_db_ride": rel_db["ride"],
                    "stem_rel_db_crash": rel_db["crash"],
                    "stem_rise_db_kick": rise_db["kick"],
                    "stem_rise_db_snare": rise_db["snare"],
                    "stem_rise_db_toms": rise_db["toms"],
                    "stem_rise_db_hh": rise_db["hh"],
                    "stem_rise_db_ride": rise_db["ride"],
                    "stem_rise_db_crash": rise_db["crash"],
                    "kick_click_rise_db": kick_click_rise,
                    "kick_click_to_body_db": kick_click_to_body,
                    "snare_wire_to_body_db": snare_wire_to_body,
                    "hh_decay_db": hh_decay,
                    "crash_decay_db": crash_decay,
                    "crash_pre_level_db": crash_pre_level,
                    "no_drums_rise_db": no_drums_rise,
                    "beat_phase_in_bar": phase,
                    "dist_to_beat": dist_b,
                    "dist_to_slot16": dist_16,
                    "is_downbeat_s2": is_db,
                    "is_backbeat_s2": is_bb,
                    "is_onbeat_s2": is_ob,
                    "prev_self_cand_dt_ms": prev_dt,
                    "next_self_cand_dt_ms": next_dt,
                    "sim_audio_kick": sim_flags["kick"],
                    "sim_audio_snare": sim_flags["snare"],
                    "sim_audio_tom": sim_flags["tom"],
                    "sim_audio_hat": sim_flags["hat"],
                    "sim_audio_cymbal": sim_flags["cymbal"],
                    # Targets
                    "y_hit": y_hit,
                    "y_any_class": y_any,
                    "y_ref_voice": y_ref_voice,
                    "y_dt_ms": y_dt_ms,
                })

        # Sanity-check zero NaNs / Infs across all numeric FEATURE_COLS
        bad_vals = 0
        for r in rows:
            for fc in FEATURE_COLS:
                v = r[fc]
                if not np.isfinite(float(v)):
                    bad_vals += 1
                    r[fc] = 0.0

        feat_dir.mkdir(parents=True, exist_ok=True)
        tmp_gz = csv_path.with_suffix(".tmp.gz")
        with gzip.open(tmp_gz, "wt", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=ALL_COLS)
            w.writeheader()
            w.writerows(rows)
        tmp_gz.replace(csv_path)

        n_audio_prop = sum(1 for r in rows if r["proposed_by_audio"] == 1)
        n_ref_only = len(rows) - n_audio_prop
        summary = {
            "video_id": video_id,
            "channel": ch,
            "engine": engine,
            "pipeline_rev": pipe_rev,
            "n_rows": len(rows),
            "n_feature_cols": len(FEATURE_COLS),
            "n_proposed_by_audio": n_audio_prop,
            "n_ref_only": n_ref_only,
            "non_finite_replaced": bad_vals,
            "by_class": {
                c: {
                    "n_rows": cls_pos_counts[c][0],
                    "n_pos": cls_pos_counts[c][1],
                    "pos_rate": round(cls_pos_counts[c][1] / max(1, cls_pos_counts[c][0]), 4),
                }
                for c in CLASSES
            },
        }
        atomic_write_json(sum_path, summary)
        return update_stage(
            video_id,
            "features",
            "done",
            outputs={"features_csv_gz": str(csv_path), "summary_json": str(sum_path)},
            metrics=summary,
        )["stages"]["features"]
    except Exception as exc:
        return update_stage(video_id, "features", "failed", error=f"{type(exc).__name__}: {exc}")["stages"]["features"]


def merge_feature_tables(
    video_ids: list[str] | None = None,
    *,
    engine: str = "D",
    out_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Merge per-video feature CSV.GZ files into reports/m4_features.csv.gz + summary JSON."""
    if video_ids is None:
        video_ids = sorted(
            p.name
            for p in WORK_DIR.iterdir()
            if p.is_dir() and (p / "features" / f"{engine}.csv.gz").exists()
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_path = out_dir / "m4_features.csv.gz"
    tmp_path = merged_path.with_suffix(".tmp.gz")

    per_song: dict[str, Any] = {}
    cls_stats: dict[str, dict[str, Any]] = {
        c: {"n": 0, "pos": 0, "pos_mix": [], "neg_mix": [], "pos_stem": [], "neg_stem": []}
        for c in CLASSES
    }
    total_rows = 0
    bad_vals = 0

    with gzip.open(tmp_path, "wt", encoding="utf-8", newline="") as out_fh:
        w = csv.DictWriter(out_fh, fieldnames=ALL_COLS)
        w.writeheader()
        for vid in video_ids:
            fp = video_work_dir(vid) / "features" / f"{engine}.csv.gz"
            sp = video_work_dir(vid) / "features" / f"{engine}_summary.json"
            if not fp.exists():
                continue
            if sp.exists():
                per_song[vid] = json.loads(sp.read_text(encoding="utf-8"))
            with gzip.open(fp, "rt", encoding="utf-8", newline="") as in_fh:
                for row in csv.DictReader(in_fh):
                    w.writerow(row)
                    total_rows += 1
                    c = row["class5"]
                    y = int(row["y_hit"])
                    cs = cls_stats[c]
                    cs["n"] += 1
                    cs["pos"] += y
                    if int(row["proposed_by_audio"]) == 1:
                        mv = float(row["mix_act_self"])
                        sv = float(row["stem_act_self"])
                        if not (np.isfinite(mv) and np.isfinite(sv)):
                            bad_vals += 1
                        elif y == 1:
                            cs["pos_mix"].append(mv)
                            cs["pos_stem"].append(sv)
                        else:
                            cs["neg_mix"].append(mv)
                            cs["neg_stem"].append(sv)

    tmp_path.replace(merged_path)

    by_cls_out = {}
    for c in CLASSES:
        cs = cls_stats[c]
        by_cls_out[c] = {
            "n_rows": cs["n"],
            "n_pos": cs["pos"],
            "pos_rate": round(cs["pos"] / max(1, cs["n"]), 4),
            "med_mix_act_pos": round(float(np.median(cs["pos_mix"])), 4) if cs["pos_mix"] else None,
            "med_mix_act_neg": round(float(np.median(cs["neg_mix"])), 4) if cs["neg_mix"] else None,
            "med_stem_act_pos": round(float(np.median(cs["pos_stem"])), 4) if cs["pos_stem"] else None,
            "med_stem_act_neg": round(float(np.median(cs["neg_stem"])), 4) if cs["neg_stem"] else None,
        }

    summary = {
        "engine": engine,
        "merged_csv_gz": str(merged_path),
        "n_songs": len(per_song),
        "total_rows": total_rows,
        "non_finite_count": bad_vals,
        "meta_cols": list(META_COLS),
        "feature_cols": list(FEATURE_COLS),
        "target_cols": list(TARGET_COLS),
        "leakage_check_disjoint": len(set(FEATURE_COLS) & set(TARGET_COLS)) == 0
        and len(set(FEATURE_COLS) & set(META_COLS)) == 0,
        "by_class": by_cls_out,
        "per_song": {v: {"n_rows": s["n_rows"], "channel": s["channel"], "n_ref_only": s["n_ref_only"]} for v, s in per_song.items()},
    }
    atomic_write_json(out_dir / "m4_features_summary.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract per-hit features for closed-loop videos (M4).")
    ap.add_argument("video_ids", nargs="*", help="YouTube video ID(s)")
    ap.add_argument("--all", action="store_true", help="Run on all videos with completed align+pipeline")
    ap.add_argument("--merge-only", action="store_true", help="Only merge existing per-video feature files")
    ap.add_argument("--engine", default="D")
    ap.add_argument("--tol", type=float, default=0.050)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    vids = list(args.video_ids)
    if args.all or args.merge_only:
        vids = sorted(
            p.name
            for p in WORK_DIR.iterdir()
            if p.is_dir()
            and (p / "align" / f"{args.engine}.json").exists()
            and (p / "pipeline" / "score.json").exists()
        )
    if not vids:
        ap.error("Provide video_ids or --all")

    if not args.merge_only:
        for vid in vids:
            res = extract_features_for_video(vid, engine=args.engine, tol=args.tol, force=args.force)
            m = res.get("metrics") or {}
            print(
                f"[features] {vid}: status={res['status']} rows={m.get('n_rows')} "
                f"audio_prop={m.get('n_proposed_by_audio')} ref_only={m.get('n_ref_only')}",
                file=sys.stderr,
            )

    merged = merge_feature_tables(vids, engine=args.engine)
    print(json.dumps({k: merged[k] for k in ("n_songs", "total_rows", "non_finite_count", "leakage_check_disjoint", "by_class")}, indent=2))


if __name__ == "__main__":
    main()
