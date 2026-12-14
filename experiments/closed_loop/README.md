# Closed-Loop Drum Benchmark (M1–M4)

Automated discovery, visual screening, download, timed score-page extraction, playback-cursor timing, OMR, offline pipeline execution, aligned comparison, and per-hit feature extraction for YouTube drum-cover videos showing an on-screen drum score.

> **Scope:** M1–M2 (`discover → screen → fetch → pages → cursor`), M3 (OMR engines A & D, notation profiles, page-anchored alignment, quality gate), and M4 (`pipeline_run → align → compare → features`, cross-song systematic error report + per-hit arbiter dataset). Does not modify `backend/` / `frontend/`. Personal non-commercial use only; all downloaded media, frames, stems, and reports live in git-ignored `work/` and `reports/`.

## Requirements
- Python environment: `backend/.venv/bin/python` (`numpy`, `PIL`, `scipy`, `PyYAML`, `yt-dlp`)
- System binaries on `PATH`: `ffmpeg`, `ffprobe`

## How to Run

All scripts are run from `experiments/closed_loop/` using `../../backend/.venv/bin/python` and are resumable via `work/<video_id>/manifest.json` (completed/skipped stages are skipped unless `--force` is passed).

```bash
PY=../../backend/.venv/bin/python

# 1. Discover candidates (metadata only, capped at config max_queries_per_run=10)
$PY discover.py

# 2. Screen candidates at <=360p (writes work/<id>/contact_sheet.png + reports/screened.json)
$PY screen.py --candidates reports/candidates.json --limit 15
# Or screen specific IDs (use -- if any video ID starts with '-'):
$PY screen.py -- Hw3pYPeQupc coEFuFNq3oc

# 3. Fetch separate <=1080p video-only (mp4) and audio-only (m4a), throttled 10-30s, cap 20/run
$PY fetch.py Hw3pYPeQupc coEFuFNq3oc

# 4. Extract timed score pages (re-detects band at full resolution, masks overlays, splits near-identical pages)
$PY pages.py Hw3pYPeQupc

# 5. Track playback cursor & map barlines to bar start times
$PY cursor.py Hw3pYPeQupc

# Orchestrate stages in order for multiple IDs:
$PY loop.py --candidates reports/candidates.json --limit 10 --stages screen,fetch,pages,cursor

# Run M1-M2 acceptance checks (A-D):
$PY check_m2.py
# Or re-run all local reference videos first:
$PY check_m2.py --run-local --force
```

## Stage Outputs

| Stage | Script | Outputs |
|---|---|---|
| 1. Discover | `discover.py` | `reports/candidates.json` (`id`, `title`, `channel`, `duration`, `query`, `keyword_score`, `song_key`) |
| 2. Screen | `screen.py` | `work/<id>/contact_sheet.png` (4×3 grid with band outlines), `reports/screened.json`, `manifest.json` |
| 3. Fetch | `fetch.py` | `work/<id>/video.mp4` (video-only ≤1080p), `work/<id>/audio.m4a` (audio-only), sha1/format metrics in `manifest.json` |
| 4. Pages | `pages.py` | `work/<id>/pages/pages.json`, `page_NNN.png` (raw crop), `page_NNN_masked.png` (colored overlays masked/composited) |
| 5. Cursor | `cursor.py` | `work/<id>/cursor.json` (per-page bar boxes `[x0, x1]`, `x_beat1`, bar `start_s`, wrap-around page-turn cross-check; or `{"cursor": false}`) |
| Orchestrator | `loop.py` | Runs `screen -> fetch -> pages -> cursor` in order, skipping downstream stages when screening fails/skips |
| Verification | `check_m2.py` | Acceptance summary table (A–D), worst 5 cursor bars, long-page candidates, and contact-sheet index |

## Configuration (`config.yaml`)
- Query list, whitelisted channel URLs, keyword weights, duration bounds (`120–480 s`), and rate-limit caps (`max_queries_per_run: 10`, `max_downloads_per_run: 20`, fetch throttle `10–30 s`).
- All visual detection thresholds are relative to detected staff-line spacing `s`, crop area, frame height, or per-video noise statistics (no song-, channel-, or timestamp-specific hardcoding in code).

## Known Limits
1. **Multi-system / vertically scrolling full-page sheets:** `screen.py` requires a single consistent horizontal staff band (±2% of frame height in ≥9/12 frames), so full-page multi-system PDFs that scroll vertically (e.g., 6–7 stacked staves) or narrow dual-system strips with `< 4 px` spacing at 360p are rejected.
2. **Horizontal scrolling scores:** Detected via closely spaced frame gradient cross-correlation and marked `skipped` (`scrolling_unsupported`).
3. **Highlight-box cursors vs thin line cursors:** `cursor.py` tracks thin high-saturation vertical line cursors (e.g., blue playhead). Wide translucent highlight boxes (e.g., gray/pastel bar/beat shading) are not treated as thin vertical cursors and currently write `{"cursor": false}`.
4. **In-page splits on identical multi-bar repeats:** Pages that are pixel-identical to the prior page (e.g., a repeated 8-bar section shown without bar numbers or a moving cursor) cannot be separated visually without a cursor or audio cue; `check_m2.py` flags pages >1.5× median duration as candidates.
5. **yt-dlp without a JS runtime:** yt-dlp prints a deprecation warning (`No supported JavaScript runtime`). In testing, separate 1080p MP4 video-only and M4A audio-only streams remain available, though occasional videos may have restricted formats if YouTube tightens extraction.
6. **Leading-dash YouTube IDs:** Pass `--` before video IDs on the CLI if any ID begins with `-` (e.g. `screen.py -- -ynRk6MEfXI`).

## M3: OMR (engines A and D)

```bash
PY=../../backend/.venv/bin/python
$PY omr_d.py <video_id>                 # engine D: Audiveris 5.11.0 headless -> work/<id>/omr/D/page_NNN.json
$PY omr_d.py <video_id> --no-clean-left # baseline without blanking the region left of the staff (omr/D_noclean)
$PY omr_d.py <video_id> --reparse       # re-convert stored .mxl after changing a profile
.venv-omr/bin/python omr_a.py estimate <video_id>... --model claude-sonnet-5-5 --model claude-opus-5-5
.venv-omr/bin/python omr_a.py run <video_id>... --model claude-sonnet-5-5 [--approve-usd N]   # needs ANTHROPIC_API_KEY
$PY align.py <video_id> --bpm 140 --stems-dir <stems_dir> --engine gold|D  # page-anchored alignment + quality gate
$PY omr_eval.py --crops                 # reports/omr_eval.{md,json} (OMR + alignment validation + downstream gap)
```

- Audiveris: `~/Applications/Audiveris.app` (official 5.11.0 arm64 release, bundled Java 25). The per-profile `drum-set.xml` is written to `~/Library/Application Support/AudiverisLtd/audiveris/config/` before each run. No OCR language data is installed, so Audiveris returns no text (section labels, bar numbers, "H.H OPEN").
- Engine A needs `.venv-omr` (git-ignored: `anthropic`, `pillow`, `numpy`, `pyyaml`, `scipy`). Responses are cached in `work/omr_cache/`; spend is tracked in `work/.omr_spend.json` (confirm above 15 USD, hard stop at 30 USD).
- Notation lives in `profiles/<channel>.yaml` (data only); `expand.py` turns per-page bars into a linear bar list.

## M4: Offline Pipeline, Aligned Comparison, and Per-Hit Features

```bash
PY=../../backend/.venv/bin/python
# Run full M4 stages (omr_d -> pipeline -> align -> compare -> features) on already-paged videos:
$PY loop.py CTgcCjyceuM ofUPpBLmfPA --m4
$PY loop.py QrN9X6SF-Uk --m4 --profile drummerfrank
# Or run all M1-M4 stages end-to-end on a newly screened video:
$PY loop.py Hw3pYPeQupc --all-stages

# Individual resumable stage CLIs:
$PY pipeline_run.py <video_id>          # offline Stage 1-3 -> work/<id>/pipeline/ (heavy-locked)
$PY align.py <video_id> --engine D      # auto-BPM (pages/cursor + BeatThis octave match) -> work/<id>/align/D.json
$PY compare.py --all --engine D         # per-video compare + reports/m4_compare.{json,md}
$PY features.py --all --engine D        # per-video + merged reports/m4_features.csv.gz & summary JSON
$PY check_m4.py --engine D              # M4 acceptance & integrity verification
```

- `pipeline_run.py` decodes `work/<id>/audio.m4a` to zero-priming-delay 44.1 kHz PCM `work/<id>/pipeline/source.wav`, runs Stage 1–3 under `locks.heavy_lock()` (skipping Stage 4–5 synth/PDF), and caches `stems/`, `score.json`, `hits_{A,B,C}.csv`, and `act_{B_mix,C_stem}.npy`.
- `features.py` strictly separates `META_COLS`, `FEATURE_COLS` (53 audio/ADTOF/Stage-2 features with zero OMR leakage), and `TARGET_COLS` (`y_hit`, `y_any_class`, `y_ref_voice`, `y_dt_ms`), plus `sample_weight` derived from the page quality gate.
