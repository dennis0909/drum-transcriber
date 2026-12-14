"""Stage orchestrator: run M1-M2 stages in order for a list of video IDs.

Stages: screen -> fetch -> pages -> cursor (resumable via work/<id>/manifest.json).

Usage:
    python loop.py <video_id> [<video_id> ...] [--stages screen,fetch,pages,cursor] [--force]
    python loop.py --candidates reports/candidates.json --limit 10 [--stages screen,fetch,pages,cursor]
    python loop.py CTgcCjyceuM ofUPpBLmfPA QrN9X6SF-Uk --local-dir ../adt_benchmark/reference_video
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from common import REPORTS_DIR, load_config, load_manifest, stage_is_completed
from cursor import track_cursor
from fetch import fetch_local, fetch_remote
from pages import extract_pages
from screen import screen_video, update_screened_report

ALL_STAGES = ("screen", "fetch", "pages", "cursor")


def run_for_video(
    video_id: str,
    cfg: dict[str, Any],
    stages: tuple[str, ...],
    local_video: Path | None = None,
    force: bool = False,
    meta: dict[str, Any] | None = None,
    can_download: bool = True,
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

    return results, did_remote_fetch


def main() -> None:
    ap = argparse.ArgumentParser(description="Run closed-loop M1-M2 stages in order.")
    ap.add_argument("video_ids", nargs="*", help="YouTube video ID(s)")
    ap.add_argument("--candidates", type=Path, default=None, help="Load IDs from candidates.json")
    ap.add_argument("--limit", type=int, default=10, help="Max videos from --candidates")
    ap.add_argument("--stages", type=str, default="screen,fetch,pages,cursor", help="Comma-separated stages")
    ap.add_argument("--local-dir", type=Path, default=None, help="Directory with <id>.mp4 local videos")
    ap.add_argument("--max-downloads", type=int, default=None, help="Override max remote downloads per run")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())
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

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
