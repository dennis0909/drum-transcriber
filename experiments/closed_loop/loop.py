"""Stage orchestrator: run closed-loop M1-M4 stages in order for a list of video IDs.

Stages (resumable via work/<id>/manifest.json):
    screen -> fetch -> pages -> cursor -> omr_d -> pipeline -> align -> compare -> features

Usage:
    python loop.py <video_id> [<video_id> ...] [--stages screen,fetch,pages,cursor] [--force]
    python loop.py <video_id> [<video_id> ...] --m4 [--profile drummerfrank]
    python loop.py <video_id> [<video_id> ...] --all-stages
    python loop.py --candidates reports/candidates.json --limit 10 [--stages screen,fetch,pages,cursor]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from align import run_align_for_video
from common import REPORTS_DIR, load_config, load_manifest, stage_is_completed
from compare import aggregate_compare_report, compare_video
from cursor import track_cursor
from features import extract_features_for_video, merge_feature_tables
from fetch import fetch_local, fetch_remote
from omr_d import run_omr_d_for_video
from pages import extract_pages
from pipeline_run import run_pipeline_for_video
from screen import screen_video, update_screened_report

M12_STAGES = ("screen", "fetch", "pages", "cursor")
M4_STAGES = ("omr_d", "pipeline", "align", "compare", "features")
ALL_STAGES = M12_STAGES + M4_STAGES


def run_for_video(
    video_id: str,
    cfg: dict[str, Any],
    stages: tuple[str, ...],
    local_video: Path | None = None,
    force: bool = False,
    meta: dict[str, Any] | None = None,
    can_download: bool = True,
    *,
    engine: str = "D",
    profile: str | None = None,
    bpm: float | None = None,
    force_separate: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Run requested stages in order for one video. Returns (stage_results, did_remote_fetch)."""
    results: dict[str, Any] = {}
    did_remote_fetch = False

    if "screen" in stages:
        res = screen_video(video_id, cfg, local_video=local_video, force=force, meta=meta)
        results["screen"] = res
        if res["status"] != "done":
            return results, did_remote_fetch

    if "fetch" in stages:
        m = load_manifest(video_id)
        screen_st = m.get("stages", {}).get("screen", {}).get("status")
        if screen_st in ("failed", "skipped") and not force and local_video is None:
            results["fetch"] = {"status": "skipped", "error": f"screen={screen_st}"}
            return results, did_remote_fetch
        if local_video is not None:
            res = fetch_local(video_id, local_video, force=force)
        else:
            already = stage_is_completed(m, "fetch", force=force)
            if not already and not can_download:
                results["fetch"] = {"status": "skipped", "error": "max_downloads_reached"}
                return results, did_remote_fetch
            res = fetch_remote(video_id, cfg, force=force)
            if not already:
                did_remote_fetch = True
        results["fetch"] = res
        if res["status"] != "done":
            return results, did_remote_fetch

    if "pages" in stages:
        res = extract_pages(video_id, cfg, video_path=local_video, force=force)
        results["pages"] = res
        if res["status"] != "done":
            return results, did_remote_fetch

    if "cursor" in stages:
        res = track_cursor(video_id, cfg, video_path=local_video, force=force)
        results["cursor"] = res

    if "omr_d" in stages:
        res = run_omr_d_for_video(video_id, profile_name=profile, force=force)
        results["omr_d"] = res
        if res["status"] != "done":
            return results, did_remote_fetch

    if "pipeline" in stages:
        res = run_pipeline_for_video(video_id, force=force, force_separate=force_separate)
        results["pipeline"] = res
        if res["status"] != "done":
            return results, did_remote_fetch

    if "align" in stages:
        res = run_align_for_video(video_id, engine=engine, bpm=bpm, profile_override=profile, force=force)
        results["align"] = res
        if res["status"] != "done":
            return results, did_remote_fetch

    if "compare" in stages:
        res = compare_video(video_id, engine=engine, force=force)
        results["compare"] = res

    if "features" in stages:
        res = extract_features_for_video(video_id, engine=engine, force=force)
        results["features"] = res

    return results, did_remote_fetch


def main() -> None:
    ap = argparse.ArgumentParser(description="Run closed-loop M1-M4 stages in order.")
    ap.add_argument("video_ids", nargs="*", help="YouTube video ID(s)")
    ap.add_argument("--candidates", type=Path, default=None, help="Load IDs from candidates.json")
    ap.add_argument("--limit", type=int, default=10, help="Max videos from --candidates")
    ap.add_argument("--stages", type=str, default=None, help=f"Comma-separated subset of {','.join(ALL_STAGES)}")
    ap.add_argument("--m4", action="store_true", help=f"Shortcut for --stages {','.join(M4_STAGES)}")
    ap.add_argument("--all-stages", action="store_true", help=f"Shortcut for --stages {','.join(ALL_STAGES)}")
    ap.add_argument("--engine", default="D", help="OMR engine name for align/compare/features")
    ap.add_argument("--profile", default=None, help="Optional notation profile override")
    ap.add_argument("--bpm", type=float, default=None, help="Optional explicit notated BPM for align")
    ap.add_argument("--local-dir", type=Path, default=None, help="Directory with <id>.mp4 local videos")
    ap.add_argument("--max-downloads", type=int, default=None, help="Override max remote downloads per run")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--force-separate", action="store_true", help="Also force Stage 1 Demucs/DrumSep re-run")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.all_stages:
        stages = ALL_STAGES
    elif args.m4:
        stages = M4_STAGES
    elif args.stages:
        stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())
    else:
        stages = M12_STAGES

    for s in stages:
        if s not in ALL_STAGES:
            ap.error(f"Unknown stage {s!r}; expected subset of {ALL_STAGES}")

    targets: list[tuple[str, dict[str, Any]]] = []
    if args.candidates:
        data = json.loads(args.candidates.read_text(encoding="utf-8"))
        for c in data.get("candidates", [])[: args.limit]:
            targets.append((c["id"], {"title": c.get("title"), "channel": c.get("channel"), "query": c.get("query")}))
    for vid in args.video_ids:
        targets.append((vid, {}))
    if not targets:
        ap.error("Provide video_ids or --candidates")

    max_dl = args.max_downloads if args.max_downloads is not None else int(cfg["fetch"].get("max_downloads_per_run", 20))
    dl_count = 0
    screen_entries: dict[str, dict[str, Any]] = {}
    summary: dict[str, Any] = {}

    for idx, (vid, meta) in enumerate(targets, 1):
        local_vp = None
        if args.local_dir is not None:
            cand_vp = args.local_dir / f"{vid}.mp4"
            if cand_vp.exists():
                local_vp = cand_vp

        res, did_dl = run_for_video(
            vid,
            cfg,
            stages=stages,
            local_video=local_vp,
            force=args.force,
            meta=meta or None,
            can_download=(dl_count < max_dl),
            engine=args.engine,
            profile=args.profile,
            bpm=args.bpm,
            force_separate=args.force_separate,
        )
        if did_dl:
            dl_count += 1
        summary[vid] = {k: v.get("status") for k, v in res.items()}

        if "screen" in res:
            m = load_manifest(vid)
            screen_entries[vid] = {
                "id": vid,
                "title": m.get("meta", {}).get("title"),
                "channel": m.get("meta", {}).get("channel"),
                "status": res["screen"]["status"],
                "error": res["screen"].get("error"),
                "contact_sheet": res["screen"].get("outputs", {}).get("contact_sheet"),
                "metrics": res["screen"].get("metrics", {}),
            }

        status_str = " ".join(f"{k}={v.get('status')}" for k, v in res.items())
        print(f"[loop] ({idx}/{len(targets)}) {vid}: {status_str}", file=sys.stderr)

    if screen_entries:
        update_screened_report(REPORTS_DIR / "screened.json", screen_entries)
    if "compare" in stages:
        aggregate_compare_report(engine=args.engine)
    if "features" in stages:
        merge_feature_tables(engine=args.engine)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
