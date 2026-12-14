"""Engine A: Claude API vision on score pages (full page pass + per-bar crop pass) -> per-bar schema JSON.

Needs ANTHROPIC_API_KEY in the environment (never printed or stored). Run with .venv-omr/bin/python.
  python omr_a.py estimate <video_id>...                      # cost estimate only, no API call
  python omr_a.py run <video_id>... --model claude-sonnet-5-5 [--approve-usd N] [--pages 0,5]
Responses are cached on disk by sha256(image + prompt + model + schema version + effort) in work/omr_cache/.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from bars import detect_barlines_on_page
from common import WORK_DIR, atomic_write_json, video_work_dir
from locks import heavy_lock
from notation import profile_for_video, prompt_text
from schema import JSON_SCHEMA, SCHEMA_VERSION, SLOTS_PER_BAR, check_bar

CACHE_DIR = WORK_DIR / "omr_cache"
LEDGER = WORK_DIR / ".omr_spend.json"
PRICE = {"claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}  # USD per 1M tokens (input, output)
CONFIRM_ABOVE_USD = 15.0
HARD_STOP_USD = 30.0
PAGE_SCALE, BAR_SCALE = 2, 3
EFFORT = "medium"
MAX_TOKENS = 16000
BOX_COLORS = [(220, 40, 40), (30, 110, 220), (30, 160, 60), (230, 140, 0), (150, 50, 200), (0, 160, 170)]

SYSTEM = (
    "You transcribe drum notation from images of one staff system into JSON. Every bar is 4/4 = 16 sixteenth-note slots; "
    "slot 0 is beat 1, slot 4 is beat 2, and so on. Give each slot as a string; use fractions such as \"8/3\" only for tuplets "
    "or 32nds. Report only what is printed. Do not apply text directions yourself, only report them in `text`. "
    "kind: notes = bar with notehead(s); rest = empty or whole-rest bar; repeat1 = one-bar % repeat; repeat2 = two-bar repeat "
    "(set repeat2_counter if a counter is printed); multirest = multi-bar rest (set multirest_count). For repeat/rest kinds leave "
    "events empty. flags: repeat barlines (repeat_start, repeat_end), endings (ending_1, ending_2), ds, dc, coda, segno, fine. "
    "Put anything you are unsure about in `uncertain`. Output must match the JSON schema exactly."
)


def _png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def page_image(gray: np.ndarray, boxes: dict[str, Any]) -> bytes:
    im = Image.fromarray(gray).convert("RGB")
    im = im.resize((im.width * PAGE_SCALE, im.height * PAGE_SCALE), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    y0, y1 = (boxes["staff_y0"] - 3 * boxes["spacing_px"]) * PAGE_SCALE, (boxes["staff_y1"] + 3 * boxes["spacing_px"]) * PAGE_SCALE
    for i, b in enumerate(boxes["bars"]):
        c = BOX_COLORS[i % len(BOX_COLORS)]
        d.rectangle([b["x0"] * PAGE_SCALE, y0, b["x1"] * PAGE_SCALE, y1], outline=c, width=2)
        d.text((b["x0"] * PAGE_SCALE + 6, max(2, y0 - 16)), str(i + 1), fill=c)
    return _png_bytes(im)


def bar_image(gray: np.ndarray, box: dict[str, Any], spacing: float) -> bytes:
    pad = int(round(0.4 * spacing))
    x0, x1 = max(0, int(box["x0"]) - pad), min(gray.shape[1], int(box["x1"]) + pad)
    im = Image.fromarray(gray[:, x0:x1]).convert("RGB")
    return _png_bytes(im.resize((im.width * BAR_SCALE, im.height * BAR_SCALE), Image.LANCZOS))


def cache_key(image: bytes, prompt: str, model: str) -> str:
    h = hashlib.sha256()
    for part in (image, prompt.encode(), model.encode(), SCHEMA_VERSION.encode(), EFFORT.encode()):
        h.update(hashlib.sha256(part).digest())
    return h.hexdigest()


def image_tokens(png: bytes) -> int:
    """Estimate: w*h/750, with the long edge capped at ~1568 px by the API (assumption, verified by real usage later)."""
    w, h = Image.open(io.BytesIO(png)).size
    f = min(1.0, 1568 / max(w, h))
    return int(math.ceil(w * f * h * f / 750))


def spent_usd() -> float:
    return json.loads(LEDGER.read_text())["usd"] if LEDGER.exists() else 0.0


def add_spend(usd: float) -> None:
    atomic_write_json(LEDGER, {"usd": round(spent_usd() + usd, 6)})


def call_cost(model: str, tin: int, tout: int) -> float:
    pin, pout = PRICE[model]
    return tin / 1e6 * pin + tout / 1e6 * pout


def user_text(kind: str, profile: dict[str, Any], n_bars: int) -> str:
    key = prompt_text(profile)
    if kind == "page":
        return (f"{key}\n\nThe image shows one staff system with {n_bars} bars outlined by coloured rectangles and numbered 1..{n_bars} "
                f"(the rectangles and numbers are overlays, not notation). Return exactly {n_bars} bars, index 1..{n_bars}.")
    return (f"{key}\n\nThe image is a single bar cropped from a staff system; its two neighbouring barlines are at the left and right "
            "edges. Return exactly one bar with index 1.")


def call_model(client: Any, model: str, png: bytes, text: str) -> dict[str, Any]:
    """One cached call. Returns {data, input_tokens, output_tokens, cached, latency_s, error}."""
    key = cache_key(png, SYSTEM + "\n" + text, model)
    f = CACHE_DIR / f"{key}.json"
    if f.exists():
        r = json.loads(f.read_text(encoding="utf-8"))
        return {**r, "cached": True, "key": key}
    est_in = image_tokens(png) + int(len(SYSTEM + text) / 3.5)
    if spent_usd() + call_cost(model, est_in, 4000) > HARD_STOP_USD:
        raise RuntimeError(f"hard stop: spend {spent_usd():.2f} USD would exceed {HARD_STOP_USD} USD")
    t0 = time.time()
    resp = client.messages.create(
        model=model, max_tokens=MAX_TOKENS, system=SYSTEM,
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.standard_b64encode(png).decode()}},
            {"type": "text", "text": text}]}],
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": JSON_SCHEMA}},
    )
    out: dict[str, Any] = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens,
                           "latency_s": round(time.time() - t0, 2), "stop_reason": resp.stop_reason, "data": None, "error": None}
    add_spend(call_cost(model, out["input_tokens"], out["output_tokens"]))
    if resp.stop_reason in ("refusal", "max_tokens"):
        out["error"] = resp.stop_reason
    else:
        try:
            out["data"] = json.loads(next(b.text for b in resp.content if b.type == "text"))
        except Exception as e:  # noqa: BLE001
            out["error"] = f"bad_json:{type(e).__name__}"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(f, out)
    return {**out, "cached": False, "key": key}


def _sig(bar: dict[str, Any]) -> tuple:
    return (bar["kind"], tuple(sorted((e["voice"], str(e["slot"]), tuple(sorted(e["marks"]))) for e in bar["events"])))


def merge_bar(page_bar: dict[str, Any] | None, crop_bar: dict[str, Any] | None) -> dict[str, Any]:
    primary = crop_bar or page_bar
    if primary is None:
        return {"index": 0, "kind": "rest", "multirest_count": None, "repeat2_counter": None, "text": [], "section_label": None,
                "bar_number": None, "flags": [], "events": [], "uncertain": ["no_engine_output"], "low_confidence": True}
    bar = json.loads(json.dumps(primary))
    flags = check_bar(bar, SLOTS_PER_BAR)
    if page_bar is not None and crop_bar is not None and _sig(page_bar) != _sig(crop_bar):
        flags.append("passes_disagree")
        bar["alt_page_pass"] = page_bar
    bar["uncertain"] = list(dict.fromkeys(bar.get("uncertain", []) + flags))
    bar["low_confidence"] = bool(flags)
    return bar


def estimate(video_ids: list[str], models: list[str]) -> dict[str, Any]:
    """Pre-run cost estimate from real image geometry. Output-token figures are assumptions (see constants)."""
    OUT_PER_BAR_PAGE, OUT_PER_BAR_CROP = 900, 700  # JSON ~300 tok/bar plus adaptive-thinking allowance
    rows = {}
    for m in models:
        tin = tout = calls = 0
        for vid in video_ids:
            profile = profile_for_video(vid)
            meta = json.loads((video_work_dir(vid) / "pages" / "pages.json").read_text(encoding="utf-8"))
            for pg in meta["pages"]:
                gray = np.asarray(Image.open(video_work_dir(vid) / "pages" / pg["masked_png"]).convert("L"))
                bx = detect_barlines_on_page(gray, meta["band"]["spacing_px"])
                n = len(bx["bars"])
                tin += image_tokens(page_image(gray, bx)) + int(len(SYSTEM + user_text("page", profile, n)) / 3.5)
                tout += n * OUT_PER_BAR_PAGE
                calls += 1
                for b in bx["bars"]:
                    tin += image_tokens(bar_image(gray, b, bx["spacing_px"])) + int(len(SYSTEM + user_text("bar", profile, 1)) / 3.5)
                    tout += OUT_PER_BAR_CROP
                    calls += 1
        rows[m] = {"calls": calls, "input_tokens": tin, "output_tokens": tout, "usd": round(call_cost(m, tin, tout), 2)}
    return {"models": rows, "total_usd": round(sum(r["usd"] for r in rows.values()), 2), "already_spent_usd": round(spent_usd(), 2)}


def run_video(client: Any, video_id: str, model: str, pages_sel: list[int] | None) -> None:
    profile = profile_for_video(video_id)
    wdir = video_work_dir(video_id)
    meta = json.loads((wdir / "pages" / "pages.json").read_text(encoding="utf-8"))
    out_m = wdir / "omr" / f"A_{model}"
    out_p = wdir / "omr" / f"A_{model}_pagepass"
    out_m.mkdir(parents=True, exist_ok=True)
    out_p.mkdir(parents=True, exist_ok=True)
    for pg in meta["pages"]:
        if pages_sel is not None and pg["page"] not in pages_sel:
            continue
        dst = out_m / f"page_{pg['page']:03d}.json"
        if dst.exists():
            continue
        gray = np.asarray(Image.open(wdir / "pages" / pg["masked_png"]).convert("L"), dtype=np.uint8)
        bx = detect_barlines_on_page(gray, meta["band"]["spacing_px"])
        n = len(bx["bars"])
        rows, runtime, errors = [], 0.0, []

        def one(png: bytes, text: str, tag: str) -> dict[str, Any] | None:
            nonlocal runtime
            r = call_model(client, model, png, text)
            runtime += 0.0 if r["cached"] else r["latency_s"]
            rows.append({"key": r["key"], "page": pg["page"], "pass": tag, "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"], "cached": r["cached"]})
            if r["error"]:
                errors.append(f"{tag}:{r['error']}")
            return r["data"]

        page_data = one(page_image(gray, bx), user_text("page", profile, n), "page")
        page_bars = (page_data or {"bars": []})["bars"]
        crop_bars: list[dict[str, Any] | None] = []
        for i, b in enumerate(bx["bars"]):
            d = one(bar_image(gray, b, bx["spacing_px"]), user_text("bar", profile, 1), f"bar{i + 1}")
            crop_bars.append(d["bars"][0] if d and d["bars"] else None)
        merged, pageonly = [], []
        for i in range(n):
            pb = page_bars[i] if i < len(page_bars) else None
            m = merge_bar(pb, crop_bars[i])
            m["index"] = i + 1
            merged.append(m)
            po = merge_bar(pb, None)
            po["index"] = i + 1
            pageonly.append(po)
        mismatch = len(page_bars) != n
        if mismatch:
            errors.append(f"page_bar_count:{len(page_bars)}!={n}")
            for b in merged + pageonly:
                b["low_confidence"] = True
        base = {"page": pg["page"], "engine": f"claude:{model}", "ok": not any(k in e for e in errors for k in ("refusal", "max_tokens", "bad_json")),
                "runtime_s": round(runtime, 2), "warnings": errors, "n_boxes": n, "n_measures": n}
        atomic_write_json(dst, {**base, "variant": "merged", "bars": merged})
        atomic_write_json(out_p / dst.name, {**base, "variant": "page_pass", "bars": pageonly})
        with open(out_m / "calls.jsonl", "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print(f"[omr_a] {video_id} {model} page {pg['page']}: bars={len(page_bars)}/{n} spent={spent_usd():.2f} USD", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["estimate", "run"])
    ap.add_argument("video_ids", nargs="+")
    ap.add_argument("--model", action="append", help="repeatable; default claude-sonnet-5-5")
    ap.add_argument("--pages")
    ap.add_argument("--approve-usd", type=float, default=0.0, help="required when the estimate exceeds 15 USD")
    a = ap.parse_args()
    models = a.model or ["claude-sonnet-5-5"]
    est = estimate(a.video_ids, models)
    print(json.dumps(est, indent=1))
    if a.cmd == "estimate":
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set; stopping.")
    if est["total_usd"] > CONFIRM_ABOVE_USD and a.approve_usd < est["total_usd"]:
        sys.exit(f"estimate {est['total_usd']} USD exceeds {CONFIRM_ABOVE_USD} USD: re-run with --approve-usd {est['total_usd']} after confirming.")
    import anthropic

    client = anthropic.Anthropic()
    sel = [int(x) for x in a.pages.split(",")] if a.pages else None
    with heavy_lock():
        for m in models:
            for vid in a.video_ids:
                run_video(client, vid, m, sel)


if __name__ == "__main__":
    main()
