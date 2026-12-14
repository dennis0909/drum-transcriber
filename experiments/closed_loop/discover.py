"""Stage 1: Discover candidate YouTube drum-cover videos with on-screen scores.

Metadata-only via yt-dlp --flat-playlist -J.
Usage:
    python discover.py [--config config.yaml] [--out reports/candidates.json] [--max-queries 10]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import Any

from common import (
    REPORTS_DIR,
    YT_DLP_BIN,
    atomic_write_json,
    load_config,
)

# Patterns stripped when normalizing (song, artist) from YouTube titles
_NOISE_PATTERNS = [
    r"\[[^\]]*\]",
    r"【[^】]*】",
    r"\([^)]*(?:drum|cover|score|sheet|tab|playthrough|official|video|mv|hq|hd|4k|1080p|60fps|譜|叩いてみた|鼓)[^)]*\)",
    r"\b(?:drum\s*cover|drum\s*score|drum\s*sheet|sheet\s*music|drum\s*transcription|"
    r"drum\s*playthrough|playthrough|with\s*drum\s*score|with\s*sheet\s*music|"
    r"with\s*score|with\s*tabs?|scrolling|drum\s*tabs?|drums?\s*only|cover|drums?)\b",
    r"動態鼓譜|鼓譜|ドラム譜|譜面付き|譜面あり|譜面|楽譜|叩いてみた|ドラムカバー|ドラム",
    r"\bby\s+[\w\s.&'-]+$",
]
_NOISE_RE = re.compile("|".join(_NOISE_PATTERNS), re.IGNORECASE)


def _run_yt_dlp_flat(target: str, playlist_end: int | None = None) -> list[dict[str, Any]]:
    cmd = [
        str(YT_DLP_BIN),
        target,
        "--flat-playlist",
        "-J",
        "--no-warnings",
    ]
    if playlist_end is not None:
        cmd += ["--playlist-end", str(playlist_end)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not proc.stdout.strip():
        print(f"[discover] warn: yt-dlp failed for {target!r}: {proc.stderr.strip()[:200]}", file=sys.stderr)
        return []
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []
    entries = data.get("entries") or []
    # Flatten nested playlists if any
    flat: list[dict[str, Any]] = []
    for e in entries:
        if not isinstance(e, dict):
            continue
        if e.get("entries"):
            flat.extend(x for x in e["entries"] if isinstance(x, dict))
        else:
            flat.append(e)
    return flat


def _clean_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[^\w\s\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def guess_song_artist_key(title: str) -> str:
    """Heuristically extract normalized (song, artist) dedupe key from a video title."""
    t = unicodedata.normalize("NFKC", title or "")
    # Extract artist from leading 【Artist】 before stripping brackets
    lead_bracket = re.match(r"^\s*[【\[]([^】\]]{1,40})[】\]]\s*(.*)$", t)
    lead_artist = ""
    if lead_bracket:
        cand = lead_bracket.group(1).strip()
        # Only treat as artist if not a generic tag like "Drum Cover"
        if not re.search(r"drum|cover|score|sheet|鼓譜|譜面|叩いてみた", cand, re.I):
            lead_artist = cand
            t = lead_bracket.group(2)

    # Remove noise tags and descriptors
    t = _NOISE_RE.sub(" ", t)
    # Split on common title separators
    parts = [p.strip() for p in re.split(r"\s*(?:/|\||—|–|－|-|~|〜|「|」)\s*", t) if p.strip()]
    cleaned_parts = [_clean_text(p) for p in parts]
    cleaned_parts = [p for p in cleaned_parts if len(p) >= 2]

    if lead_artist:
        la = _clean_text(lead_artist)
        song = cleaned_parts[0] if cleaned_parts else ""
        tokens = sorted(x for x in (la, song) if x)
        if tokens:
            return " :: ".join(tokens)

    if len(cleaned_parts) >= 2:
        # Take first two meaningful segments (usually Artist - Song or Song - Artist); sort for order invariance
        pair = sorted(cleaned_parts[:2])
        return " :: ".join(pair)
    if cleaned_parts:
        return cleaned_parts[0]
    return _clean_text(title) or "unknown"


def is_excluded(entry: dict[str, Any], exclude_keywords: list[str], dur_min: float, dur_max: float) -> tuple[bool, str]:
    vid = entry.get("id")
    if not vid:
        return True, "no_id"
    url = str(entry.get("url") or entry.get("webpage_url") or "")
    if "/shorts/" in url:
        return True, "shorts_url"
    live_status = entry.get("live_status")
    if live_status in ("is_live", "is_upcoming", "was_live", "post_live"):
        return True, f"live:{live_status}"
    dur = entry.get("duration")
    if dur is None:
        return True, "no_duration"
    try:
        dur_f = float(dur)
    except (TypeError, ValueError):
        return True, "bad_duration"
    if dur_f < dur_min or dur_f > dur_max:
        return True, f"duration:{dur_f:.0f}s"

    text = f"{entry.get('title') or ''} {entry.get('description') or ''}".lower()
    for kw in exclude_keywords:
        if kw.lower() in text:
            return True, f"exclude_kw:{kw}"
    return False, ""


def compute_keyword_score(
    entry: dict[str, Any],
    pos_kws: list[dict[str, Any]],
    neg_kws: list[dict[str, Any]],
    whitelisted: bool,
    whitelist_bonus: float,
) -> float:
    title = (entry.get("title") or "").lower()
    desc = (entry.get("description") or "").lower()
    score = 0.0
    for item in pos_kws:
        term = item["term"].lower()
        w = float(item["weight"])
        if term in title:
            score += w
        elif term in desc:
            score += 0.5 * w
    for item in neg_kws:
        term = item["term"].lower()
        w = float(item["weight"])
        if term in title:
            score += w
        elif term in desc:
            score += 0.5 * w
    if whitelisted:
        score += whitelist_bonus
    return round(score, 2)


def run_discover(
    cfg: dict[str, Any],
    out_path: Path,
    max_queries: int | None = None,
    include_whitelist: bool = True,
) -> dict[str, Any]:
    dcfg = cfg["discover"]
    hard_cap = int(dcfg.get("max_queries_per_run", 10))
    cap = min(hard_cap, max_queries) if max_queries is not None else hard_cap
    n_res = int(dcfg.get("search_results_per_query", 50))
    dur_min = float(dcfg.get("duration_min_s", 120))
    dur_max = float(dcfg.get("duration_max_s", 480))
    exclude_kws = list(dcfg.get("exclude_keywords", []))
    pos_kws = list(dcfg.get("positive_keywords", []))
    neg_kws = list(dcfg.get("negative_keywords", []))
    wl_bonus = float(dcfg.get("whitelist_bonus", 2.0))

    queries = list(dcfg.get("queries", []))[:cap]
    whitelist = list(dcfg.get("whitelist_channels", [])) if include_whitelist else []
    wl_names_lower = {w["name"].lower() for w in whitelist}
    wl_max = int(dcfg.get("whitelist_max_videos", 60))

    raw_by_id: dict[str, dict[str, Any]] = {}
    stats = {
        "queries_run": 0,
        "whitelist_channels_run": 0,
        "raw_entries": 0,
        "filtered_out": 0,
        "unique_videos_before_song_dedupe": 0,
        "final_candidates": 0,
    }

    def ingest_entries(entries: list[dict[str, Any]], source_label: str, is_wl_source: bool, channel_fallback: str = "") -> None:
        for e in entries:
            stats["raw_entries"] += 1
            excluded, _reason = is_excluded(e, exclude_kws, dur_min, dur_max)
            if excluded:
                stats["filtered_out"] += 1
                continue
            vid = str(e["id"])
            channel = str(e.get("channel") or e.get("uploader") or channel_fallback or "")
            is_wl = is_wl_source or any(wn in channel.lower() for wn in wl_names_lower)
            kw_score = compute_keyword_score(e, pos_kws, neg_kws, is_wl, wl_bonus)
            rec = {
                "id": vid,
                "title": str(e.get("title") or ""),
                "channel": channel,
                "duration": int(round(float(e["duration"]))),
                "query": source_label,
                "keyword_score": kw_score,
                "whitelisted": is_wl,
                "view_count": int(e.get("view_count") or 0),
                "song_key": guess_song_artist_key(str(e.get("title") or "")),
            }
            prev = raw_by_id.get(vid)
            if prev is None or rec["keyword_score"] > prev["keyword_score"]:
                raw_by_id[vid] = rec

    for q in queries:
        stats["queries_run"] += 1
        print(f"[discover] query ({stats['queries_run']}/{len(queries)}): {q}", file=sys.stderr)
        entries = _run_yt_dlp_flat(f"ytsearch{n_res}:{q}")
        ingest_entries(entries, q, is_wl_source=False)

    for wl in whitelist:
        stats["whitelist_channels_run"] += 1
        name = wl["name"]
        url = wl["url"]
        print(f"[discover] whitelist channel: {name}", file=sys.stderr)
        entries = _run_yt_dlp_flat(url, playlist_end=wl_max)
        ingest_entries(entries, f"channel:{name}", is_wl_source=True, channel_fallback=name)

    stats["unique_videos_before_song_dedupe"] = len(raw_by_id)

    # Dedupe by normalized (song, artist) guess, keeping highest keyword_score (tie-break by view_count)
    by_song: dict[str, dict[str, Any]] = {}
    for rec in raw_by_id.values():
        key = rec["song_key"]
        prev = by_song.get(key)
        if prev is None or (rec["keyword_score"], rec["view_count"]) > (prev["keyword_score"], prev["view_count"]):
            by_song[key] = rec

    candidates = sorted(
        by_song.values(),
        key=lambda r: (r["keyword_score"], r["view_count"]),
        reverse=True,
    )
    stats["final_candidates"] = len(candidates)

    payload = {
        "stats": stats,
        "candidates": candidates,
    }
    atomic_write_json(out_path, payload)
    print(
        f"[discover] wrote {len(candidates)} candidates to {out_path} "
        f"(raw={stats['raw_entries']}, unique_ids={stats['unique_videos_before_song_dedupe']})",
        file=sys.stderr,
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Discover YouTube drum-cover videos with on-screen scores.")
    ap.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "candidates.json", help="Output JSON path")
    ap.add_argument("--max-queries", type=int, default=None, help="Cap queries (never exceeds config max_queries_per_run)")
    ap.add_argument("--no-whitelist", action="store_true", help="Skip whitelisted channel listing")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_discover(cfg, args.out, max_queries=args.max_queries, include_whitelist=not args.no_whitelist)


if __name__ == "__main__":
    main()
