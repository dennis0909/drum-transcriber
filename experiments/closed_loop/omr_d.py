"""Engine D: Audiveris (headless) on score-page images -> per-bar schema JSON.

Usage: python omr_d.py <video_id> [--profile NAME] [--pages 0,5] [--force]
Outputs work/<id>/omr/D/page_NNN.json (+ raw .mxl in work/<id>/omr/D/raw/).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from bars import detect_barlines_on_page
from common import (
    atomic_write_json,
    load_manifest,
    stage_is_completed,
    update_stage,
    video_work_dir,
)
from locks import heavy_lock
from notation import drum_set_xml, pitch_position, profile_for_video
from schema import SLOTS_PER_BAR, check_bar, engine_capabilities, sanitize_bar_events

APP = Path.home() / "Applications" / "Audiveris.app" / "Contents"
JAVA = APP / "runtime" / "Contents" / "Home" / "bin" / "java"
CONFIG_DIR = Path.home() / "Library" / "Application Support" / "AudiverisLtd" / "audiveris" / "config"
TARGET_INTERLINE_PX = 22.0
HEAP = "-Xmx4g"
TIMEOUT_S = 300


def install_drum_set(profile: dict[str, Any]) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    (CONFIG_DIR / "drum-set.xml").write_text(drum_set_xml(profile), encoding="utf-8")


def _scale_to_interline(img: Image.Image, spacing_px: float) -> tuple[Image.Image, float]:
    f = TARGET_INTERLINE_PX / spacing_px
    return img.resize((round(img.width * f), round(img.height * f)), Image.LANCZOS), f


def run_audiveris(png: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(JAVA), HEAP, "-Djava.awt.headless=true", "-cp", str(APP / "app" / "*"), "Audiveris",
           "-batch", "-export", "-constant", "org.audiveris.omr.sheet.ProcessingSwitches.drumNotation=true",
           "-output", str(out_dir), str(png)]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S)
        log, rc = proc.stdout + proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as e:
        log, rc = (e.stdout or b"").decode(errors="ignore") if isinstance(e.stdout, bytes) else (e.stdout or ""), -9
    mxl = out_dir / f"{png.stem}.mxl"
    warns = [l.split("|", 1)[-1].strip() for l in log.splitlines() if l.startswith(("WARN ", "ERROR"))]
    return {"ok": rc == 0 and mxl.exists(), "runtime_s": round(time.time() - t0, 2), "warnings": warns, "mxl": mxl if mxl.exists() else None}


def _read_mxl(path: Path) -> ET.Element:
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith(".xml") and not n.startswith("META-INF"))
        return ET.fromstring(z.read(name))


def _head_class(note: ET.Element, profile: dict[str, Any]) -> tuple[str, bool]:
    nh = note.find("notehead")
    tag = (nh.text or "normal").strip() if nh is not None else "normal"
    paren = nh is not None and nh.get("parentheses") == "yes"
    return profile["musicxml_notehead"].get(tag, tag), paren


def _voice_for(step: str, head: str, paren: bool, sound: str, profile: dict[str, Any]) -> str | None:
    alias = profile.get("audiveris_head_alias") or {}
    cands = [v for v, d in profile["voices"].items() if d["step"] == step and alias.get(d["head"], d["head"]) == head]
    if not cands:
        cands = [v for v, d in profile["voices"].items() if d["step"] == step and profile["audiveris"].get(v, {}).get("sound") == sound]
    if not cands:
        return None
    v = next((c for c in cands if bool(profile["voices"][c].get("parenthesized")) == paren), cands[0])
    if v in profile["hat_voices"] and sound in profile["hat_sounds"]:
        v = profile["hat_sounds"][sound]
    return v


def mxl_to_bars(
    root: ET.Element,
    profile: dict[str, Any],
    engine: str = "D",
) -> tuple[list[dict[str, Any]], Counter, list[str]]:
    """MusicXML (first part) -> schema bars. Returns (bars, raw head counter, unmapped notes)."""
    caps = engine_capabilities(engine)
    hat_art = caps.get("hat_articulation", True)
    sounds = {si.get("id"): (si.findtext("instrument-name") or "") for si in root.iter("score-instrument")}
    part = root.find("part")
    bars: list[dict[str, Any]] = []
    raw: Counter = Counter()
    unmapped: list[str] = []
    divisions = 4
    repeat_style: tuple[str, int] | None = None
    for m in part.findall("measure"):
        d = m.find("attributes/divisions")
        if d is not None and int(d.text) > 0:
            divisions = int(d.text)
        for ms in m.findall("attributes/measure-style"):
            mr = ms.find("multiple-rest")
            rp = ms.find("measure-repeat")
            if mr is not None:
                repeat_style = ("multirest", int(mr.text or 1))
            elif rp is not None:
                repeat_style = ("repeat1" if int(rp.get("slashes", "1")) == 1 else "repeat2", 1) if rp.get("type") == "start" else None
            else:
                repeat_style = None
        t = Fraction(0)
        last_onset = Fraction(0)
        events, voice_dur, texts, notes_seen, rests_seen = [], Counter(), [], 0, 0
        for el in m:
            if el.tag == "note":
                dur = Fraction(int(el.findtext("duration") or 0), divisions) * 4  # in 16th slots
                chord = el.find("chord") is not None
                grace = el.find("grace") is not None
                onset = last_onset if chord else t
                vid = el.findtext("voice") or "1"
                if not chord and not grace:
                    t += dur
                    voice_dur[vid] += dur
                    last_onset = onset
                if el.find("rest") is not None:
                    rests_seen += 1
                    continue
                if grace:
                    continue
                un = el.find("unpitched")
                if un is None:
                    continue
                notes_seen += 1
                step = f"{un.findtext('display-step')}{un.findtext('display-octave')}"
                head, paren = _head_class(el, profile)
                snd = sounds.get((el.find("instrument").get("id") if el.find("instrument") is not None else ""), "")
                raw[(step, head, "paren" if paren else "", snd)] += 1
                v = _voice_for(step, head, paren, snd, profile)
                if v is None:
                    unmapped.append(f"{step}/{head}/{snd}")
                    continue
                ev = {"voice": v, "slot": str(onset), "marks": [], "tuplet": None}
                if v == "SG":
                    ev.update(voice="SD", marks=["ghost"])
                elif v in profile["hat_voices"] and not hat_art:
                    # Engine lacks hat articulation capability: emit upper hats as HX
                    ev.update(voice="HX", marks=[])
                elif v == "HO":
                    ev.update(voice="HH", marks=["o"])
                elif v == "HHh":
                    ev.update(voice="HH", marks=["half"])
                events.append(ev)
            elif el.tag == "backup":
                t -= Fraction(int(el.findtext("duration")), divisions) * 4
            elif el.tag == "forward":
                f = Fraction(int(el.findtext("duration")), divisions) * 4
                t += f
                voice_dur[el.findtext("voice") or "1"] += f
            elif el.tag == "direction":
                texts += [w.text for w in el.iter("words") if w.text]
        kind = "notes" if events else "rest"
        mr_n = None
        if repeat_style and not events:
            kind, mr_n = repeat_style[0], (repeat_style[1] if repeat_style[0] == "multirest" else None)
        bar = {"index": len(bars) + 1, "kind": kind, "multirest_count": mr_n,
               "repeat2_counter": None, "text": texts, "section_label": None, "bar_number": None, "flags": [],
               "events": events, "uncertain": []}
        bar["_durations"] = {v: d for v, d in voice_dur.items()}
        bar["_has_glyph"] = (notes_seen > 0) or (rests_seen > 0) or (repeat_style is not None)
        bars.append(bar)
    return bars, raw, unmapped


def _finalize(bars: list[dict[str, Any]], unmapped: list[str], n_boxes: int | None = None) -> dict[str, int]:
    """Attach consistency flags, drop spurious empty leading bars, and drop out-of-range/duplicate events."""
    # Drop spurious empty leading bar (e.g., boxed section label adjacent to clef with zero note/rest glyphs)
    while n_boxes is not None and len(bars) > n_boxes and bars and not bars[0].get("_has_glyph", True):
        bars.pop(0)
    dropped = {"out_of_range": 0, "duplicate": 0, "total": 0}
    for i, b in enumerate(bars, 1):
        b["index"] = i
        dur = b.pop("_durations", {})
        b.pop("_has_glyph", None)
        flags = check_bar(b, SLOTS_PER_BAR, {v: d for v, d in dur.items() if d != SLOTS_PER_BAR} or None)
        d = sanitize_bar_events(b, SLOTS_PER_BAR)
        for k in dropped:
            dropped[k] += d[k]
        b["uncertain"] = flags
        b["low_confidence"] = bool(flags)
    return dropped


def _boxes_split(gray: np.ndarray, spacing: float, scale: float, boxes: dict[str, Any]) -> list[tuple[Image.Image, int]]:
    """Two halves split at the barline nearest the page middle; the right half gets the clef strip prepended."""
    xs = boxes["barlines_x"]
    inner = xs[1:-1]
    if not inner:
        return []
    mid = (xs[0] + xs[-1]) / 2
    xb = min(inner, key=lambda x: abs(x - mid))
    n_left = sum(1 for x in inner if x < xb) + 1
    img = Image.fromarray(gray)
    margin = int(round(0.5 * spacing))
    left = img.crop((0, 0, int(xb) + margin, img.height))
    clef = img.crop((0, 0, int(xs[0]) + margin, img.height))
    right_body = img.crop((int(xb) - margin, 0, img.width, img.height))
    right = Image.new("L", (clef.width + right_body.width, img.height), 255)
    right.paste(clef, (0, 0))
    right.paste(right_body, (clef.width, 0))
    return [(left, n_left), (right, len(xs) - 1 - n_left)]


def process_page(video_id: str, page: dict[str, Any], profile: dict[str, Any], variant: str, work: Path, clean_left: bool = True) -> dict[str, Any]:
    png_path = video_work_dir(video_id) / "pages" / page["masked_png"]
    gray = np.asarray(Image.open(png_path).convert("L"), dtype=np.uint8)
    spacing = float(page["_spacing"])
    boxes = detect_barlines_on_page(gray, spacing)
    n_boxes = len(boxes["bars"])
    if clean_left:
        # Boxed section labels / bar numbers left of the staff hide the percussion clef from Audiveris
        gray = gray.copy()
        gray[:, : max(0, int(boxes["x_left"] - 0.4 * boxes["spacing_px"]))] = 255
    raw_dir = work / "raw"
    stem = f"page_{page['page']:03d}"
    tried = []
    best: dict[str, Any] | None = None
    for var in (["full", "halves"] if variant == "auto" else [variant]):
        if var == "full":
            parts = [(Image.fromarray(gray), n_boxes)]
        else:
            parts = _boxes_split(gray, boxes["spacing_px"], 1.0, boxes)
            if not parts:
                continue
        bars_all: list[dict[str, Any]] = []
        raw_all: Counter = Counter()
        unm_all: list[str] = []
        runtime, warns, ok, factors = 0.0, [], True, []
        with tempfile.TemporaryDirectory(prefix="omr_in_") as tmp:
            for k, (im, _) in enumerate(parts):
                scaled, f = _scale_to_interline(im, boxes["spacing_px"])
                factors.append(round(f, 3))
                src = Path(tmp) / f"{stem}_{var}{k}.png"
                scaled.save(src)
                r = run_audiveris(src, raw_dir)
                runtime += r["runtime_s"]
                warns += r["warnings"]
                ok = ok and r["ok"]
                if r["mxl"]:
                    b, raw, unm = mxl_to_bars(_read_mxl(r["mxl"]), profile)
                    bars_all += b
                    raw_all += raw
                    unm_all += unm
        dropped = _finalize(bars_all, unm_all, n_boxes=n_boxes)
        res = {"variant": var, "ok": ok, "runtime_s": round(runtime, 2), "warnings": sorted(set(warns)), "scale": factors,
               "n_measures": len(bars_all), "bars": bars_all, "dropped_events": dropped,
               "raw_heads": {"|".join(k): v for k, v in raw_all.items()}, "unmapped": unm_all}
        tried.append({"variant": var, "ok": ok, "n_measures": len(bars_all), "runtime_s": res["runtime_s"]})
        if best is None or abs(res["n_measures"] - n_boxes) < abs(best["n_measures"] - n_boxes):
            best = res
        if res["ok"] and res["n_measures"] == n_boxes:
            break
    best = best or {"variant": variant, "ok": False, "runtime_s": 0.0, "warnings": [], "n_measures": 0, "bars": [], "raw_heads": {}, "unmapped": []}
    best.update(page=page["page"], engine="audiveris", n_boxes=n_boxes, spacing_px=boxes["spacing_px"], tried=tried)
    return best


def reparse_video(video_id: str, profile_name: str | None, engine: str = "D") -> None:
    """Rebuild page JSON from stored raw .mxl after a profile/converter change (no Audiveris run)."""
    profile = profile_for_video(video_id, profile_name)
    out = video_work_dir(video_id) / "omr" / engine
    for f in sorted(out.glob("page_*.json")):
        res = json.loads(f.read_text(encoding="utf-8"))
        stem = f.stem
        parts = ["full0"] if res["variant"] == "full" else ["halves0", "halves1"]
        bars_all, raw_all, unm_all = [], Counter(), []
        for p in parts:
            mxl = out / "raw" / f"{stem}_{p}.mxl"
            if mxl.exists():
                b, raw, unm = mxl_to_bars(_read_mxl(mxl), profile)
                bars_all += b; raw_all += raw; unm_all += unm
        dropped = _finalize(bars_all, unm_all, n_boxes=res.get("n_boxes"))
        res.update(bars=bars_all, n_measures=len(bars_all), dropped_events=dropped,
                   raw_heads={"|".join(k): v for k, v in raw_all.items()}, unmapped=unm_all)
        atomic_write_json(f, res)


def run_video(video_id: str, profile_name: str | None, pages_sel: list[int] | None, variant: str, force: bool, clean_left: bool = True) -> Path:
    profile = profile_for_video(video_id, profile_name)
    wdir = video_work_dir(video_id)
    meta = json.loads((wdir / "pages" / "pages.json").read_text(encoding="utf-8"))
    out = wdir / "omr" / ("D" if clean_left else "D_noclean")
    out.mkdir(parents=True, exist_ok=True)
    with heavy_lock():
        install_drum_set(profile)
        for pg in meta["pages"]:
            if pages_sel is not None and pg["page"] not in pages_sel:
                continue
            dst = out / f"page_{pg['page']:03d}.json"
            if dst.exists() and not force:
                continue
            pg["_spacing"] = meta["band"]["spacing_px"]
            res = process_page(video_id, pg, profile, variant, out, clean_left)
            atomic_write_json(dst, res)
            print(f"[omr_d] {video_id} page {pg['page']}: ok={res['ok']} variant={res['variant']} "
                  f"measures={res['n_measures']}/{res['n_boxes']} {res['runtime_s']}s", flush=True)
    return out


def run_omr_d_for_video(
    video_id: str,
    *,
    profile_name: str | None = None,
    variant: str = "auto",
    force: bool = False,
    clean_left: bool = True,
) -> dict[str, Any]:
    """Manifest-tracked stage wrapper for engine D (Audiveris)."""
    engine = "D" if clean_left else "D_noclean"
    manifest = load_manifest(video_id)
    prev = manifest.get("stages", {}).get("omr_d", {})
    wdir = video_work_dir(video_id)
    out = wdir / "omr" / engine
    pages_json = wdir / "pages" / "pages.json"
    if not pages_json.exists():
        return update_manifest_stage(video_id, "omr_d", "failed", error=f"missing {pages_json}")
    pages_list = json.loads(pages_json.read_text(encoding="utf-8")).get("pages", [])
    all_done = bool(pages_list) and all((out / f"page_{int(p['page']):03d}.json").exists() for p in pages_list)
    if not force and stage_is_completed(manifest, "omr_d", force=False) and all_done:
        return prev

    try:
        out_dir = run_video(video_id, profile_name, None, variant, force, clean_left=clean_left)
        ok_pages = 0
        exact_box_pages = 0
        dropped_total = 0
        total_runtime = 0.0
        for p in pages_list:
            pf = out_dir / f"page_{int(p['page']):03d}.json"
            if not pf.exists():
                continue
            d = json.loads(pf.read_text(encoding="utf-8"))
            if d.get("ok"):
                ok_pages += 1
            if d.get("n_measures") == d.get("n_boxes"):
                exact_box_pages += 1
            dropped_total += int((d.get("dropped_events") or {}).get("total", 0))
            total_runtime += float(d.get("runtime_s") or 0.0)
        profile = profile_for_video(video_id, profile_name)
        metrics = {
            "engine": engine,
            "profile": profile["name"],
            "pages_total": len(pages_list),
            "pages_ok": ok_pages,
            "pages_box_match": exact_box_pages,
            "dropped_events_total": dropped_total,
            "runtime_s": round(total_runtime, 2),
        }
        return update_stage(
            video_id,
            "omr_d",
            "done" if ok_pages == len(pages_list) else "failed",
            outputs={"omr_dir": str(out_dir)},
            metrics=metrics,
            error=None if ok_pages == len(pages_list) else f"only {ok_pages}/{len(pages_list)} pages ok",
        )["stages"]["omr_d"]
    except Exception as exc:
        return update_stage(video_id, "omr_d", "failed", error=f"{type(exc).__name__}: {exc}")["stages"]["omr_d"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video_id")
    ap.add_argument("--profile")
    ap.add_argument("--pages", help="comma list of page indexes")
    ap.add_argument("--variant", default="auto", choices=["auto", "full", "halves"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reparse", action="store_true", help="re-convert stored .mxl, do not run Audiveris")
    ap.add_argument("--no-clean-left", action="store_true", help="do not blank the region left of the staff (engine D_noclean)")
    a = ap.parse_args()
    if a.reparse:
        reparse_video(a.video_id, a.profile, "D_noclean" if a.no_clean_left else "D")
        return
    sel = [int(x) for x in a.pages.split(",")] if a.pages else None
    run_video(a.video_id, a.profile, sel, a.variant, a.force, not a.no_clean_left)


if __name__ == "__main__":
    main()
