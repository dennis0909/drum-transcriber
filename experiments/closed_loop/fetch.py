"""Stage 3: Fetch best available video-only <=1080p (mp4) and audio-only (m4a).

Separate video.mp4 and audio.m4a files, throttled 10-30s between remote downloads,
capped at 20 downloads per run unless --max-downloads overrides.

Usage:
    python fetch.py <video_id> [<video_id> ...] [--force] [--max-downloads 20]
    python fetch.py <video_id> --local-video /path/to/local.mp4 [--force]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from common import (
    YT_DLP_BIN,
    load_config,
    load_manifest,
    probe_media,
    sha1_file,
    stage_is_completed,
    throttle_sleep,
    update_stage,
    video_work_dir,
)


def _probe_remote_formats(video_id: str) -> tuple[dict[str, Any], str]:
    url = f"https://www.youtube.com/watch?v={video_id}"
    proc = subprocess.run(
        [str(YT_DLP_BIN), "--dump-single-json", "--skip-download", url],
        capture_output=True,
        text=True,
    )
    stderr = proc.stderr or ""
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"yt-dlp metadata failed: {stderr.strip()[:300]}")
    return json.loads(proc.stdout), stderr


def _pick_formats(info: dict[str, Any], max_height: int = 1080) -> tuple[dict[str, Any] | None, dict[str, Any] | None, int]:
    formats = info.get("formats") or []
    v_only = [
        f for f in formats
        if f.get("vcodec") not in (None, "none") and f.get("acodec") in (None, "none")
    ]
    a_only = [
        f for f in formats
        if f.get("acodec") not in (None, "none") and f.get("vcodec") in (None, "none")
    ]
    max_avail_h = max(((f.get("height") or 0) for f in formats), default=0)

    # Prefer mp4 video-only <= max_height, highest resolution then highest fps/tbr
    v_elig = [f for f in v_only if 0 < (f.get("height") or 0) <= max_height]
    v_mp4 = [f for f in v_elig if f.get("ext") == "mp4"]
    v_pool = v_mp4 if v_mp4 else v_elig
    best_v = max(
        v_pool,
        key=lambda f: (f.get("height") or 0, f.get("fps") or 0, f.get("tbr") or 0),
        default=None,
    )

    # Prefer m4a audio-only, highest abr
    a_m4a = [f for f in a_only if f.get("ext") == "m4a"]
    a_pool = a_m4a if a_m4a else a_only
    best_a = max(
        a_pool,
        key=lambda f: (f.get("abr") or f.get("tbr") or 0),
        default=None,
    )
    return best_v, best_a, int(max_avail_h)


def fetch_local(video_id: str, local_video: Path, force: bool = False) -> dict[str, Any]:
    """Populate work/<id>/video.mp4 (and audio.m4a if audio stream exists) from a local file."""
    m = load_manifest(video_id)
    if stage_is_completed(m, "fetch", force=force):
        return m["stages"]["fetch"]

    if not local_video.exists():
        update_stage(video_id, "fetch", "failed", error=f"Local video not found: {local_video}")
        return load_manifest(video_id)["stages"]["fetch"]

    wdir = video_work_dir(video_id)
    vid_out = wdir / "video.mp4"
    aud_out = wdir / "audio.m4a"

    # Symlink video to avoid duplicating 100MB local reference files
    if vid_out.exists() or vid_out.is_symlink():
        vid_out.unlink()
    vid_out.symlink_to(local_video.resolve())

    v_info = probe_media(vid_out)
    audio_extracted = False
    if v_info.get("audio_duration_s") is not None:
        if aud_out.exists() or aud_out.is_symlink():
            aud_out.unlink()
        proc = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-i", str(vid_out), "-vn", "-c:a", "copy", str(aud_out)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            # Transcode to AAC m4a if stream copy is incompatible
            proc2 = subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-y", "-i", str(vid_out), "-vn", "-c:a", "aac", "-b:a", "192k", str(aud_out)],
                capture_output=True,
                text=True,
            )
            audio_extracted = proc2.returncode == 0 and aud_out.exists()
        else:
            audio_extracted = aud_out.exists()

    outputs: dict[str, Any] = {
        "video_path": str(vid_out),
        "audio_path": str(aud_out) if audio_extracted else None,
        "source": "local",
    }
    metrics: dict[str, Any] = {
        "video_sha1": sha1_file(vid_out),
        "audio_sha1": sha1_file(aud_out) if audio_extracted else None,
        "video_duration_s": round(v_info.get("video_duration_s", v_info.get("duration_s", 0.0)), 3),
        "audio_duration_s": round(probe_media(aud_out).get("duration_s", 0.0), 3) if audio_extracted else None,
        "width": v_info.get("width"),
        "height": v_info.get("height"),
        "fps": round(v_info.get("fps", 0.0), 3),
        "video_format_id": "local",
        "audio_format_id": "local_extracted" if audio_extracted else None,
    }
    m = update_stage(video_id, "fetch", "done", outputs=outputs, metrics=metrics)
    return m["stages"]["fetch"]


def fetch_remote(video_id: str, cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Download video-only <=1080p (mp4) and audio-only (m4a) for a YouTube video_id."""
    m = load_manifest(video_id)
    if stage_is_completed(m, "fetch", force=force):
        return m["stages"]["fetch"]

    fcfg = cfg["fetch"]
    max_h = int(fcfg.get("max_height", 1080))
    t_min = float(fcfg.get("throttle_min_s", 10.0))
    t_max = float(fcfg.get("throttle_max_s", 30.0))

    wdir = video_work_dir(video_id)
    vid_out = wdir / "video.mp4"
    aud_out = wdir / "audio.m4a"
    url = f"https://www.youtube.com/watch?v={video_id}"

    try:
        slept = throttle_sleep(t_min, t_max)
        if slept > 0.1:
            print(f"[fetch] throttled {slept:.1f}s before {video_id}", file=sys.stderr)

        info, stderr_meta = _probe_remote_formats(video_id)
        js_warn = "No supported JavaScript runtime" in stderr_meta
        best_v, best_a, max_avail_h = _pick_formats(info, max_height=max_h)
        if best_v is None:
            raise RuntimeError(f"No video-only stream <= {max_h}p available (max_avail_h={max_avail_h})")
        if best_a is None:
            raise RuntimeError("No audio-only stream available")

        v_fid = str(best_v["format_id"])
        a_fid = str(best_a["format_id"])

        # Download video-only stream
        tmp_v = wdir / f"_video_dl.{best_v.get('ext', 'mp4')}"
        if tmp_v.exists():
            tmp_v.unlink()
        if vid_out.exists() or vid_out.is_symlink():
            vid_out.unlink()
        cmd_v = [
            str(YT_DLP_BIN),
            "-f",
            v_fid,
            "--no-playlist",
            "--no-part",
            "-o",
            str(tmp_v),
            url,
        ]
        pv = subprocess.run(cmd_v, capture_output=True, text=True)
        if pv.returncode != 0 or not tmp_v.exists():
            raise RuntimeError(f"video download failed (fmt {v_fid}): {pv.stderr.strip()[:300]}")
        if tmp_v.suffix.lower() == ".mp4":
            shutil.move(str(tmp_v), str(vid_out))
        else:
            # Remux to mp4 if only non-mp4 video-only was available
            remux = subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-y", "-i", str(tmp_v), "-c:v", "copy", str(vid_out)],
                capture_output=True,
                text=True,
            )
            tmp_v.unlink(missing_ok=True)
            if remux.returncode != 0 or not vid_out.exists():
                raise RuntimeError(f"remux to mp4 failed: {remux.stderr.strip()[:200]}")

        # Download audio-only stream
        tmp_a = wdir / f"_audio_dl.{best_a.get('ext', 'm4a')}"
        if tmp_a.exists():
            tmp_a.unlink()
        if aud_out.exists() or aud_out.is_symlink():
            aud_out.unlink()
        cmd_a = [
            str(YT_DLP_BIN),
            "-f",
            a_fid,
            "--no-playlist",
            "--no-part",
            "-o",
            str(tmp_a),
            url,
        ]
        pa = subprocess.run(cmd_a, capture_output=True, text=True)
        if pa.returncode != 0 or not tmp_a.exists():
            raise RuntimeError(f"audio download failed (fmt {a_fid}): {pa.stderr.strip()[:300]}")
        if tmp_a.suffix.lower() == ".m4a":
            shutil.move(str(tmp_a), str(aud_out))
        else:
            conv = subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-y", "-i", str(tmp_a), "-c:a", "aac", "-b:a", "192k", str(aud_out)],
                capture_output=True,
                text=True,
            )
            tmp_a.unlink(missing_ok=True)
            if conv.returncode != 0 or not aud_out.exists():
                raise RuntimeError(f"audio transcode to m4a failed: {conv.stderr.strip()[:200]}")

        v_probe = probe_media(vid_out)
        a_probe = probe_media(aud_out)
        outputs = {
            "video_path": str(vid_out),
            "audio_path": str(aud_out),
            "source": "youtube",
        }
        metrics = {
            "video_sha1": sha1_file(vid_out),
            "audio_sha1": sha1_file(aud_out),
            "video_duration_s": round(v_probe.get("video_duration_s", v_probe.get("duration_s", 0.0)), 3),
            "audio_duration_s": round(a_probe.get("audio_duration_s", a_probe.get("duration_s", 0.0)), 3),
            "width": v_probe.get("width"),
            "height": v_probe.get("height"),
            "fps": round(v_probe.get("fps", 0.0), 3),
            "video_format_id": v_fid,
            "audio_format_id": a_fid,
            "video_ext_chosen": best_v.get("ext"),
            "audio_ext_chosen": best_a.get("ext"),
            "max_available_height": max_avail_h,
            "has_1080p_without_js_runtime": max_avail_h >= 1080,
            "js_runtime_warning": js_warn,
        }
        meta = {
            "title": info.get("title"),
            "channel": info.get("channel") or info.get("uploader"),
        }
        m = update_stage(video_id, "fetch", "done", outputs=outputs, metrics=metrics, meta=meta)
        return m["stages"]["fetch"]
    except Exception as exc:
        update_stage(video_id, "fetch", "failed", error=str(exc))
        return load_manifest(video_id)["stages"]["fetch"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch video-only <=1080p (mp4) and audio-only (m4a).")
    ap.add_argument("video_ids", nargs="+", help="YouTube video ID(s)")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--local-video", type=Path, default=None, help="Use a local mp4 instead of downloading (single ID)")
    ap.add_argument("--max-downloads", type=int, default=None, help="Override max downloads per run (default 20)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    max_dl = args.max_downloads if args.max_downloads is not None else int(cfg["fetch"].get("max_downloads_per_run", 20))

    if args.local_video:
        if len(args.video_ids) != 1:
            ap.error("--local-video requires exactly one video_id")
        res = fetch_local(args.video_ids[0], args.local_video, force=args.force)
        print(json.dumps({args.video_ids[0]: res}, indent=2))
        return

    downloaded = 0
    results = {}
    for vid in args.video_ids:
        m = load_manifest(vid)
        if stage_is_completed(m, "fetch", force=args.force):
            print(f"[fetch] {vid}: already done (use --force to re-fetch)", file=sys.stderr)
            results[vid] = m["stages"]["fetch"]
            continue
        if downloaded >= max_dl:
            print(f"[fetch] reached max_downloads={max_dl}; stopping", file=sys.stderr)
            break
        res = fetch_remote(vid, cfg, force=args.force)
        results[vid] = res
        downloaded += 1
        print(
            f"[fetch] {vid}: {res['status']} "
            f"res={res['metrics'].get('width')}x{res['metrics'].get('height')} "
            f"fmts=({res['metrics'].get('video_format_id')},{res['metrics'].get('audio_format_id')})",
            file=sys.stderr,
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
