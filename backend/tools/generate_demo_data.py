"""Generate static JSON demo assets (scores, waveforms, vector SVG systems) for Render UI demos.

Run from backend/:
    .venv/bin/python -m tools.generate_demo_data

Outputs lightweight JSON files only (no audio files) under ../frontend/public/demo/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

from app.models.score import BarData, BeatPoint, HitEvent, ScoreDocument, ScoreMeta, SectionInfo
from app.pipeline.stage5_pdf import SCORE_LAYOUTS, render_score_systems_payload

OUT_ROOT = Path(__file__).resolve().parents[2] / "frontend" / "public" / "demo"


def _make_grid(events_by_slot: dict[int, list[tuple[str, int]]], start_sec: float, beat_dur: float) -> list[list[HitEvent]]:
    grid: list[list[HitEvent]] = [[] for _ in range(16)]
    for slot, items in events_by_slot.items():
        if not 0 <= slot < 16:
            continue
        t_ev = round(start_sec + slot * (beat_dur / 4.0), 4)
        grid[slot] = [HitEvent(v=v, vel=vel, time_sec=t_ev, confidence=0.96) for v, vel in items]  # type: ignore[arg-type]
    return grid


def _build_bars_and_beats(
    bpm: float,
    patterns: list[dict],
) -> tuple[list[BarData], list[BeatPoint], float]:
    beat_dur = 60.0 / bpm
    bar_dur = 4.0 * beat_dur
    bars: list[BarData] = []
    beats: list[BeatPoint] = []
    for idx, spec in enumerate(patterns, start=1):
        start_sec = round((idx - 1) * bar_dur, 4)
        end_sec = round(idx * bar_dur, 4)
        beat_times = [round(start_sec + k * beat_dur, 4) for k in range(4)]
        for k, bt in enumerate(beat_times, start=1):
            beats.append(
                BeatPoint(
                    bar=idx,
                    beat=k,
                    time_sec=bt,
                    is_downbeat=(k == 1),
                    local_bpm=round(bpm, 1),
                )
            )
        is_tacet = bool(spec.get("is_tacet", False))
        grid = [[] for _ in range(16)] if is_tacet else _make_grid(spec["hits"], start_sec, beat_dur)
        bars.append(
            BarData(
                bar=idx,
                start_sec=start_sec,
                end_sec=end_sec,
                beat_times=beat_times,
                local_bpm=round(bpm, 1),
                is_tacet=is_tacet,
                feel=spec.get("feel", "tacet" if is_tacet else "standard"),
                dynamics=spec.get("dynamics", "mf"),
                confidence=spec.get("confidence", 0.96 if not is_tacet else 1.0),
                needs_review=bool(spec.get("needs_review", False)),
                review_reason=spec.get("review_reason", ""),
                grid_16=grid,
                tuplets=[],
                cue=spec.get("cue", ""),
                section_code=spec["section_code"],
            )
        )
    return bars, beats, round(len(patterns) * bar_dur, 3)


def _build_sections(
    bars: list[BarData],
    section_specs: Iterable[tuple[str, str, str, int, int, str, str]],
) -> list[SectionInfo]:
    out: list[SectionInfo] = []
    by_bar = {b.bar: b for b in bars}
    for idx, (sec_id, code, name, s_bar, e_bar, cymbal, note) in enumerate(section_specs, start=1):
        b0, b1 = by_bar[s_bar], by_bar[e_bar]
        sub = [by_bar[n] for n in range(s_bar, e_bar + 1)]
        all_tacet = all(b.is_tacet for b in sub)
        feel = "tacet" if all_tacet else ("half_time" if any(b.feel == "half_time" for b in sub) else "standard")
        dyns = [b.dynamics for b in sub if not b.is_tacet] or ["p"]
        dyn_str = dyns[0] if dyns[0] == dyns[-1] else f"{dyns[0]} → {dyns[-1]}"
        out.append(
            SectionInfo(
                id=f"sec_{idx}_{sec_id}",
                code=code,
                name=name,
                start_bar=s_bar,
                end_bar=e_bar,
                start_sec=round(b0.start_sec, 3),
                end_sec=round(b1.end_sec, 3),
                avg_bpm=round(sum(b.local_bpm for b in sub) / len(sub), 1),
                feel=feel,
                dynamics=dyn_str,
                primary_cymbal=cymbal,
                note=note,
            )
        )
    return out


def _build_waveform(bars: list[BarData], duration_sec: float, n_peaks: int = 800) -> dict:
    dyn_amp = {"p": 0.25, "mp": 0.40, "mf": 0.58, "f": 0.78, "ff": 0.90, "fff": 0.98}
    peaks: list[float] = []
    bar_idx = 0
    for i in range(n_peaks):
        t = (i + 0.5) / n_peaks * duration_sec
        while bar_idx + 1 < len(bars) and t >= bars[bar_idx].end_sec:
            bar_idx += 1
        bar = bars[bar_idx]
        if bar.is_tacet:
            val = 0.07 + 0.04 * abs(math.sin(i * 0.7))
        else:
            base = dyn_amp.get(bar.dynamics, 0.6)
            bar_pos = (t - bar.start_sec) / max(0.01, bar.end_sec - bar.start_sec)
            slot = int(bar_pos * 16) % 16
            slot_hits = len(bar.grid_16[slot])
            val = min(1.0, base * (0.55 + 0.22 * slot_hits) + 0.08 * abs(math.sin(i * 1.9)))
        peaks.append(round(val, 4))
    return {"duration_sec": duration_sec, "peaks": peaks}


def _rock_anthem_score() -> ScoreDocument:
    def rock_hh_bar(*, open_end: bool = False, crash_on_one: bool = False) -> dict[int, list[tuple[str, int]]]:
        hits: dict[int, list[tuple[str, int]]] = {}
        for s in range(0, 16, 2):
            cym = "CR" if (s == 0 and crash_on_one) else ("HO" if (open_end and s == 14) else "HH")
            hits.setdefault(s, []).append((cym, 118 if s == 0 and crash_on_one else 92))
        hits[0].append(("BD", 118))
        hits[4].append(("SD", 116))
        hits.setdefault(7, []).append(("SG", 42))
        hits[8].append(("BD", 114))
        hits[10].append(("BD", 108))
        hits[12].append(("SD", 118))
        return hits

    def chorus_ride_bar(*, crash_on_one: bool = False, bell_accent: bool = True) -> dict[int, list[tuple[str, int]]]:
        hits: dict[int, list[tuple[str, int]]] = {}
        for s in range(0, 16, 2):
            cym = "CR" if (s == 0 and crash_on_one) else ("RB" if (bell_accent and s in (4, 12)) else "RD")
            hits.setdefault(s, []).append((cym, 120 if cym == "CR" else 102))
        hits[0].append(("BD", 120))
        hits[4].append(("SR", 122))
        hits[6].append(("BD", 112))
        hits[8].append(("BD", 118))
        hits[12].append(("SR", 120))
        hits[14].append(("CR2" if not crash_on_one else "BD", 114))
        if not crash_on_one:
            hits[14].append(("BD", 112))
        return hits

    patterns: list[dict] = []
    # B1-2: tacet Intro, B3-4: snare/tom buildup
    patterns.append({"section_code": "Intro", "is_tacet": True, "dynamics": "p"})
    patterns.append({"section_code": "Intro", "is_tacet": True, "dynamics": "p"})
    patterns.append({
        "section_code": "Intro", "dynamics": "mp",
        "hits": {0: [("BD", 104), ("FT", 96)], 4: [("SD", 106), ("FT", 98)], 8: [("BD", 108), ("FT", 102)], 12: [("SD", 112), ("T2", 104)], 14: [("SD", 114)]},
    })
    patterns.append({
        "section_code": "Intro", "dynamics": "f", "cue": "鼓組進拍過門",
        "hits": {0: [("CR", 120), ("BD", 118)], 4: [("SD", 116)], 8: [("T1", 112)], 10: [("T2", 114)], 12: [("FT", 116), ("SD", 118)], 14: [("FT", 118), ("BD", 112)]},
    })
    # B5-8: Verse 1A
    for i in range(4):
        patterns.append({"section_code": "Verse 1A", "dynamics": "mf", "hits": rock_hh_bar(crash_on_one=(i == 0), open_end=(i == 3))})
    # B9-12: Verse 1B (B12 fill marked needs_review for demo UX)
    for i in range(3):
        h = rock_hh_bar(crash_on_one=(i == 0), open_end=(i == 2))
        for s in range(0, 16, 2):
            h[s] = [("HO" if v == "HH" else v, vel) for v, vel in h[s]]
        patterns.append({"section_code": "Verse 1B", "dynamics": "f", "hits": h})
    patterns.append({
        "section_code": "Verse 1B", "dynamics": "f", "cue": "進副歌過門",
        "confidence": 0.68, "needs_review": True, "review_reason": "過門桶鼓密集",
        "hits": {0: [("HO", 102), ("BD", 116)], 4: [("SR", 120)], 6: [("T1", 110)], 8: [("T1", 114), ("BD", 112)], 10: [("T2", 116)], 12: [("FT", 118), ("SD", 116)], 14: [("FT", 120), ("BD", 116)]},
    })
    # B13-16: Chorus 1
    for i in range(3):
        patterns.append({"section_code": "Chorus 1", "dynamics": "ff", "hits": chorus_ride_bar(crash_on_one=(i == 0))})
    patterns.append({
        "section_code": "Chorus 1", "dynamics": "ff", "cue": "轉入 Half-Time",
        "hits": {0: [("CR", 122), ("BD", 120)], 4: [("SR", 122)], 8: [("T1", 112), ("BD", 116)], 10: [("T2", 115)], 12: [("FT", 118)], 14: [("SD", 122), ("CR2", 118)]},
    })
    # B17-20: Bridge (half_time feel)
    for i in range(4):
        is_rev = i == 2
        patterns.append({
            "section_code": "Bridge", "feel": "half_time", "dynamics": "f",
            "confidence": 0.66 if is_rev else 0.94,
            "needs_review": is_rev, "review_reason": "Half-Time 鈸面動態" if is_rev else "",
            "hits": {
                0: [("CR" if i == 0 else "RD", 118), ("BD", 120)],
                2: [("RD", 96)],
                4: [("RB", 104)],
                6: [("RD", 96), ("BD", 112)],
                8: [("SR", 124), ("CR2" if i == 0 else "RD", 116)],
                10: [("SG", 52), ("RD", 96)],
                12: [("RB", 106)],
                14: [("BD", 116), ("RD", 98)] if i < 3 else [("SD", 118), ("FT", 116), ("BD", 116)],
            },
        })
    # B21-24: Outro with Crash Roll and final hit
    patterns.append({"section_code": "Outro", "dynamics": "fff", "hits": chorus_ride_bar(crash_on_one=True)})
    patterns.append({"section_code": "Outro", "dynamics": "fff", "hits": chorus_ride_bar(crash_on_one=True)})
    patterns.append({
        "section_code": "Outro", "dynamics": "fff", "cue": "鈸滾奏收尾",
        "hits": {0: [("CR", 122), ("BD", 120)], 4: [("SR", 124)], 8: [("RC", 95), ("BD", 118)], 12: [("SD", 116), ("FT", 116)], 14: [("BD", 120), ("SD", 120)]},
    })
    patterns.append({
        "section_code": "Outro", "dynamics": "fff",
        "hits": {0: [("CR", 126), ("CR2", 124), ("BD", 126)], 8: [("HF", 82)]},
    })

    bars, beats, dur = _build_bars_and_beats(124.0, patterns)
    sections = _build_sections(
        bars,
        [
            ("intro_t", "Intro", "前奏 (無鼓)", 1, 2, "Tacet (無鼓)", "前奏吉他鋪陳（示範無鼓段）"),
            ("intro", "Intro", "前奏", 3, 4, "Tom / Crash", "軍鼓桶鼓漸強進拍"),
            ("v1a", "Verse 1A", "主歌 1A", 5, 8, "Closed HH", "穩健搖滾 8 分 Hi-Hat + 鬼音"),
            ("v1b", "Verse 1B", "主歌 1B", 9, 12, "Open HH", "開鈸推高能量 + 12 小節過門"),
            ("ch1", "Chorus 1", "副歌 1", 13, 16, "Crash + Ride Bell", "Ride 鈸面／鈸心切分"),
            ("br1", "Bridge", "橋段 · Half-Time", 17, 20, "Ride + Crash", "Half-Time 半拍感（重拍在第 3 拍）"),
            ("out", "Outro", "尾奏", 21, 24, "Crash Roll", "大鈸滾奏與齊奏收尾"),
        ],
    )
    return ScoreDocument(
        schema_version="1.0",
        meta=ScoreMeta(
            title="Demo · Classic Rock Anthem",
            source_file="demo_synthesized.wav",
            duration_sec=dur,
            time_signature="4/4",
            beats_per_bar=4,
            primary_bpm=124.0,
            double_time_bpm=248.0,
            bpm_range=(124.0, 124.0),
            total_bars=len(bars),
            active_drum_bars=sum(1 for b in bars if not b.is_tacet),
            anacrusis_beats=0,
            drum_kit="black_pearl",
            models_used={"drum_source": "Browser Synth Demo (24 Bars)", "pipeline_rev": "demo-static-v1"},
        ),
        beats=beats,
        sections=sections,
        bars=bars,
        exports={},
    )


def _funk_pocket_score() -> ScoreDocument:
    def funk_groove(*, bell: bool = False, bark_on_4a: bool = False, crash: bool = False) -> dict[int, list[tuple[str, int]]]:
        hits: dict[int, list[tuple[str, int]]] = {}
        cym_base = "RB" if bell else "HH"
        for s in (0, 2, 4, 6, 8, 10, 12, 14):
            voice = "CR" if (crash and s == 0) else ("HO" if (bark_on_4a and s == 14) else cym_base)
            vel = 116 if voice == "CR" else (96 if s % 4 == 0 else 78)
            hits.setdefault(s, []).append((voice, vel))
        hits[0].append(("BD", 118))
        hits.setdefault(3, []).append(("SG", 44))
        hits[4].append(("SR", 120))
        hits.setdefault(7, []).append(("SG", 40))
        hits.setdefault(9, []).append(("SG", 46))
        hits[10].append(("BD", 114))
        hits[12].append(("SD", 116))
        if not bell:
            hits.setdefault(15, []).append(("HF", 72))
        return hits

    patterns: list[dict] = []
    # B1-4 Intro
    for i in range(4):
        patterns.append({
            "section_code": "Intro", "dynamics": "mp" if i < 2 else "mf",
            "hits": funk_groove(crash=(i == 0), bark_on_4a=(i % 2 == 1)),
        })
    # B5-12 Verse 1
    for i in range(7):
        is_rev = i == 5
        patterns.append({
            "section_code": "Verse 1", "dynamics": "mf",
            "confidence": 0.69 if is_rev else 0.96,
            "needs_review": is_rev, "review_reason": "鬼音力度確認" if is_rev else "",
            "hits": funk_groove(crash=(i == 0), bark_on_4a=(i in (1, 3, 6))),
        })
    patterns.append({
        "section_code": "Verse 1", "dynamics": "f", "cue": "Linear Funk Fill",
        "hits": {
            0: [("HH", 96), ("BD", 116)], 2: [("SD", 114)], 3: [("SG", 48)],
            4: [("SR", 120)], 6: [("BD", 114)], 7: [("T1", 108)],
            8: [("T1", 112)], 9: [("T2", 114)], 10: [("BD", 116)],
            12: [("FT", 116), ("SD", 118)], 14: [("T2", 114), ("BD", 116)],
        },
    })
    # B13-20 Chorus 1
    for i in range(7):
        patterns.append({
            "section_code": "Chorus 1", "dynamics": "f",
            "hits": funk_groove(bell=True, crash=(i in (0, 4))),
        })
    patterns.append({
        "section_code": "Chorus 1", "dynamics": "f", "cue": "過門收尾前奏段",
        "hits": {
            0: [("CR", 120), ("BD", 118)], 4: [("SR", 120)], 6: [("BD", 114)],
            8: [("SD", 114), ("T1", 108)], 10: [("T2", 112)], 12: [("FT", 116)], 14: [("HO", 108), ("BD", 118)],
        },
    })
    # B21-24 Outro
    for i in range(3):
        patterns.append({
            "section_code": "Outro", "dynamics": "ff",
            "hits": funk_groove(crash=(i == 0), bark_on_4a=(i == 2)),
        })
    patterns.append({
        "section_code": "Outro", "dynamics": "ff",
        "hits": {0: [("CR", 124), ("BD", 122)], 4: [("SR", 120)], 6: [("BD", 116)], 8: [("CR2", 124), ("BD", 122), ("SR", 120)]},
    })

    bars, beats, dur = _build_bars_and_beats(104.0, patterns)
    sections = _build_sections(
        bars,
        [
            ("intro", "Intro", "前奏", 1, 4, "Closed + Open HH", "16 分放克切分與開鈸呼吸"),
            ("v1", "Verse 1", "主歌 1", 5, 12, "Closed HH", "小鼓鬼音＋切分大鼓＋Linear 過門"),
            ("ch1", "Chorus 1", "副歌 1", 13, 20, "Ride Bell", "鈸心節奏型態推進"),
            ("out", "Outro", "尾奏", 21, 24, "Crash + Open HH", "雙鈸齊奏收尾"),
        ],
    )
    return ScoreDocument(
        schema_version="1.0",
        meta=ScoreMeta(
            title="Demo · Funk & Fusion Pocket",
            source_file="demo_synthesized.wav",
            duration_sec=dur,
            time_signature="4/4",
            beats_per_bar=4,
            primary_bpm=104.0,
            double_time_bpm=208.0,
            bpm_range=(104.0, 104.0),
            total_bars=len(bars),
            active_drum_bars=len(bars),
            anacrusis_beats=0,
            drum_kit="pop_bright",
            models_used={"drum_source": "Browser Synth Demo (24 Bars)", "pipeline_rev": "demo-static-v1"},
        ),
        beats=beats,
        sections=sections,
        bars=bars,
        exports={},
    )


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    demos = [
        ("demo-rock-anthem", _rock_anthem_score()),
        ("demo-funk-pocket", _funk_pocket_score()),
    ]
    summaries: list[dict] = []
    for song_id, score in demos:
        song_dir = OUT_ROOT / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        (song_dir / "score.json").write_text(score.model_dump_json(indent=2), encoding="utf-8")
        wf = _build_waveform(score.bars, score.meta.duration_sec)
        (song_dir / "waveform.json").write_text(json.dumps(wf), encoding="utf-8")
        for layout in SCORE_LAYOUTS:
            payload = render_score_systems_payload(score, layout=layout)
            (song_dir / f"systems_{layout}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        summaries.append({
            "id": song_id,
            "title": score.meta.title,
            "duration_sec": score.meta.duration_sec,
            "primary_bpm": score.meta.primary_bpm,
            "double_time_bpm": score.meta.double_time_bpm,
            "time_signature": score.meta.time_signature,
            "total_bars": score.meta.total_bars,
            "active_drum_bars": score.meta.active_drum_bars,
            "sections_count": len(score.sections),
            "has_pdf": False,
            "updated_at": 1766000000,
        })

    index_payload = {
        "songs": summaries,
        "library": {
            "song_order": [s["id"] for s in summaries],
            "playlists": [
                {
                    "id": "pl_demo_showcase",
                    "name": "示範練習歌單",
                    "song_ids": [s["id"] for s in summaries],
                    "created_at": 1766000000,
                    "updated_at": 1766000000,
                }
            ],
        },
    }
    (OUT_ROOT / "index.json").write_text(json.dumps(index_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    total_kb = sum(p.stat().st_size for p in OUT_ROOT.rglob("*.json")) / 1024.0
    print(f"Generated {len(demos)} demo songs in {OUT_ROOT} ({total_kb:.1f} KB total)")


if __name__ == "__main__":
    main()
