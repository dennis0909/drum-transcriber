# DrumForge AI (`drum-transcriber`) — 專案架構與交接指南

> 本文件彙整截至 **2026-12-10** 的完整系統架構、5 階段 AI 採譜與音訊管線實作細節、API / 資料格式、測試基準與開發踩坑紀錄，供後續接手開發或除錯的 AI 模型與工程師快速上手。
> 2026-12-10 晚間更新：Stage 2/3 改為「ADTOF 證據仲裁」、拍點與大鼓時間修正、證據式測試與獨立鼓軌參考答案、前端 score-first 介面重構（見第 3、5、6、7 節）。
> 2026-12-11 更新：基準曲移到 `data/benchmarks/`（與使用者曲庫分開）、「掛原始鼓軌採譜」功能、乾淨鼓軌的 Crash 門檻與鈸滾奏前導判定（見第 3、4、5 節）；「快速雙踏」試做後撤回（Stage 3 第 8 點）。
> 2026-12-14 更新：以人工譜（Songsterr、鼓手影片下方的鼓譜）對答案找系統性錯誤，Stage 3 加入「ADTOF 跑原始混音」當第二意見（Stage 3 第 12 點、第 6 節第 10 點）。

---

## 1. 專案總覽與線上入口

- **專案根目錄**：`/Users/po-chengchan/Documents/drum-transcriber`
- **執行環境**：macOS (Apple Silicon / MPS，Python 3.11 venv + Node.js + Google Chrome + FFmpeg + yt-dlp)
- **Web / PWA 服務入口**：
  - 本機 FastAPI + SPA：`http://127.0.0.1:8000`
  - Tailscale HTTPS 遠端存取（手機 / 桌機 PWA）：`https://po-chengmac-mini.tail8b99d8.ts.net:8000`
  - 前端開發模式：`./start.sh --dev`（Backend `:8000` + Vite `:5173`）
  - 正式環境起動：`./start.sh`（或 macOS LaunchAgent 常駐）
- **常駐背景服務 (LaunchAgent)**：
  - 設定檔：`/Users/po-chengchan/Library/LaunchAgents/com.dennis.drum-transcriber.plist`
  - Label：`com.dennis.drum-transcriber`（執行 `backend/.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000`，自動帶 `PYTORCH_ENABLE_MPS_FALLBACK=1`）
  - 重載服務：`launchctl kickstart -k gui/$(id -u)/com.dennis.drum-transcriber`（任務佇列已持久化：重啟後排隊中的歌會自動重排、執行中的那首從頭再跑（沿用已有的分軌）；仍建議先確認 `/api/jobs` 沒有 running）
  - 查看 Log：`/tmp/drum-transcriber.log` 與 `/tmp/drum-transcriber.err`
  - **注意**：服務程序啟動時就載入 pipeline 模組；改了 Stage 2/3 程式碼後若不重載，線上新分析仍跑舊程式。

---

## 2. 目錄結構與關鍵檔案索引

```text
drum-transcriber/
├── HANDOFF.md                         # 本交接文件
├── start.sh                           # 本機/開發啟動腳本
├── 啟動鼓譜分析.command               # Finder 雙擊啟動器
├── model_cache/                       # Demucs / MDX23C / BeatThis 模型快取
├── data/benchmarks/<song_id>/         # 4 首基準曲的凍結複本（APFS clone，測試/工具專用，git 忽略）
├── data/projects/<song_id>/           # 使用者曲庫（線上服務讀這裡，git 忽略）
│   ├── source.mp3, score.json, waveform.json, exports/
│   ├── stems/                         # 6 子軌 + drums/no_drums；adtof_act.npz = ADTOF 逐幀機率快取
│   ├── backups/                       # 重產或掛鼓軌前的 score.json 備份
│   ├── drum_track.<ext> / drum_track.json  # 掛上的原始鼓軌與對齊資訊（shift_sec、相關係數）
│   ├── stems_separated/               # 掛鼓軌時保存的 AI 分軌（「改回」時還原）
│   └── corrections.jsonl              # 使用者在編輯器儲存的小節修正（改前/改後，供評估用）
├── backend/
│   ├── pyproject.toml                 # Python 3.11 依賴設定（app 以 editable 安裝）
│   ├── app/
│   │   ├── main.py                    # FastAPI 進入點、/api/health、CORS、掛載 frontend/dist
│   │   ├── cli.py                     # CLI 工具 (analyze / re-export)
│   │   ├── models/score.py            # ScoreDocument Pydantic v2 單一真實來源架構
│   │   ├── api/
│   │   │   ├── jobs.py                # 上傳 / URL / 批次匯入、取消、孤兒專案與 SSE 進度串流 (/api/jobs/*)
│   │   │   ├── job_manager.py         # max_workers=1 單工背景執行緒池（避免 16GB MPS OOM）、佇列持久化與啟動還原、重工作鎖
│   │   │   ├── job_store.py           # 佇列檔 data/jobs/queue.json 的原子寫入／讀取（完成的任務只留最新 300 筆）
│   │   │   ├── heavy_lock.py          # data/.heavy_work.lock 的 flock 封裝（跨程序共用）
│   │   │   ├── ingest_guard.py        # 重複偵測（音檔 sha1、規格化網址）與孤兒專案掃描
│   │   │   ├── library.py             # 播放清單 / 群組與曲譜自訂排序 API (/api/library/*)
│   │   │   ├── library_store.py       # _library.json 讀寫；VALID_SONG_ID_RE（接受中文等 Unicode 字元）
│   │   │   └── songs.py               # 曲庫、讀寫鼓譜（含 corrections.jsonl）、鼓組、波形、串流與匯出
│   │   ├── assets/avl_drumkits/       # AVL Drumkits v1.1.0 實錄 44.1kHz FLAC 音色庫 (CC BY-SA 3.0)
│   │   └── pipeline/
│   │       ├── orchestrator.py        # 串接 Stage 1–5、pipeline_revision() 指紋、re_export / re_synth
│   │       ├── adtof_adapter.py       # ADTOF-pytorch 推論（CPU）＋逐幀機率快取，回傳 AdtofOutput(peaks, act)
│   │       ├── drum_track.py          # 原始鼓軌：起音包絡互相關對齊、DrumSep 細分、換入/還原分軌
│   │       ├── diagnostics.py         # 證據診斷：與 ADTOF 的家族矛盾、漏掉的高信心峰值、同時擊打偏差、拍格抖動
│   │       ├── stage0_ingest.py       # yt-dlp + FFmpeg 下載轉檔 MP3
│   │       ├── stage1_separate.py     # Demucs (htdemucs_ft) + MDX23C-DrumSep 6 軌分離
│   │       ├── stage2_structure.py    # BeatThis 逐幀 logits + 次幀精修、Viterbi、Half-Time、段落、力度平滑
│   │       ├── stage3_transcribe.py   # ADTOF 證據仲裁 + 6 軌融合、拍格相位對齊、量化與平滑
│   │       ├── stage4_audio.py        # AVL 多力度鼓組合成、HO Choke、動態 Tempo Map MIDI 與混音 MP3
│   │       └── stage5_pdf.py          # 向量五線鼓譜 SVG（render-systems 帶每拍 x 座標）與 Chrome PDF
│   ├── tools/
│   │   ├── regen_benchmarks.py        # 以現行程式重產 Stage 2–5（預設 data/benchmarks；--library 改曲庫）
│   │   └── diag_report.py             # 證據報告（量測基準；--library 改曲庫）
│   └── tests/
│       ├── test_benchmark.py          # 4 首基準曲 + 證據式回歸 + 獨立鼓軌參考答案（25 cases）
│       ├── test_api.py                # FastAPI 整合測試（21 cases，含修正紀錄、中文 song_id、鼓軌對齊與端點、批次匯入／佇列持久化／重工作鎖）
│       └── fixtures/xiangyang_drum_track_reference.json  # 《向陽 x 森》獨立鼓軌的高信心事件（參考答案）
└── frontend/
    ├── package.json                   # React 19 + Vite 6 + TypeScript + Tailwind v4
    └── src/
        ├── App.tsx                    # score-first 工作台、批次儲存、待覆核導覽、鍵盤快捷鍵
        ├── hooks/playbackClock.ts     # 播放時間外部 store（useSyncExternalStore 選擇器，避免每幀重繪整個 App）
        ├── hooks/useIsMobile.ts       # Viewport + touch + UA 自動手機版偵測與手動切換
        ├── types/score.ts             # 與後端 score.py 對齊的 TS 型別
        ├── api/client.ts              # Fetch 封裝、媒體 URL 與匯出 URL Helper
        └── components/
            ├── MultiTrackPlayer.tsx   # 底部播放列、A/B 試聽、混音側欄、預排程節拍器、預備拍、漸進加速
            ├── DrumScoreView.tsx      # 向量鼓譜、逐拍對齊播放線、信心度底色、Shift 延伸循環
            ├── BarEditorDrawer.tsx    # 停靠式小節編輯器（連音轉換、複製貼上、復原、暫存修改）
            ├── StructureTimeline.tsx  # 細結構條（段落、波形、BPM、待覆核 ◀ ▶）
            ├── SongLibrary.tsx        # 曲庫側欄 / 手機抽屜
            ├── IngestPanel.tsx        # 多檔拖曳／複選 + 多行網址 + 每首可改名 + 整批 BPM 提示
            └── BatchQueue.tsx         # 批次佇列：每首狀態／進度、取消排隊中、被擋下的項目與原因、開啟鼓譜（SSE 最多 4 條，其餘輪詢）
```

---

## 3. 5 階段 AI 採譜與音訊管線技術細節

### Stage 0 (`stage0_ingest.py`)
- 使用 `yt_dlp` 擷取公開 HTTP/HTTPS 音訊/影片連結，透過 `FFmpegExtractAudio` 轉存 `source.mp3` (192k)。

### Stage 1 (`stage1_separate.py`)
- 兩階段神經網路分軌：
  1. `htdemucs_ft.yaml`：原曲分離為 `drums.wav` 與非鼓混合伴奏 `no_drums.wav`。
  2. `MDX23C-DrumSep-aufr33-jarredou.ckpt`：將 `drums.wav` 拆為 6 條標準子軌：`kick`, `snare`, `toms`, `hh`, `ride`, `crash`（全部位於 `stems/`）。
- 若 `CANONICAL_STEMS` 均已存在且 > 1KB，預設命中快取（`force_separate=False` 時跳過 Stage 1）。
- **已知限制**：MDX23C 常把高音桶鼓分進 snare 軌、在混音中把 crash 分得很弱；Stage 3 以 ADTOF 決定鼓的家族來補救。混音分離也會讓部分鼓點被遮蔽（例：《向陽 x 森》混音中約一半的 Crash 與部分桶鼓），這類情況只能靠「掛原始鼓軌」。
- `split_drum_stems()`：Stage 1B（MDX23C 6 軌細分）獨立函式，原始鼓軌也走這裡。

### Stage 2 (`stage2_structure.py`)
- **讀檔**：BeatThis 自帶的 `load_audio`（torchaudio / soundfile / madmom）在本環境讀不了 AAC（.m4a），曾讓 m4a 上傳在 Stage 1 跑完後才失敗；`_load_for_beat_this` 失敗時改用 librosa（audioread/ffmpeg），與 Stage 1 相同。AAC 曾讓結果明顯變差（再出發 mp3 0.911 vs AAC 0.855，主因：`crash_is_clean` 開關在 0.55 附近翻轉、DrumSep 把開鈸分進 ride 軌）；2026-12-15 Stage 3 第 11、14 點修正後 AAC 0.898（見 `experiments/codec_study`、`experiments/codec_dev`）。全流程重跑本身的雜訊約 ±0.007 macro-F（Stage 1 分軌不固定；同一份分軌重跑 Stage 2–3 完全相同）。
- `_track_beats()`：`beat_this` 的 `Audio2Frames` 取 50 fps beat/downbeat logits → `Postprocessor(minimal)` 取峰 → **`_refine_peak_times()` 拋物線次幀內插**（原本拍點被量化在 20ms 幀格上，相鄰拍長交替跳 20ms）；downbeat 吸附到最近的精修 beat。
- **拍速倍率消歧 (`_disambiguate_tempo`)**：參考小鼓反拍週期與 `bpm_hint` (`auto` / `1x` / `2x`)，在 > 148 BPM 且反拍週期 > 0.95s 時自動折半。非 auto 的提示存在 `meta.models_used.bpm_hint`，之後不帶提示的重跑（掛/改回鼓軌、`regen_benchmarks`）會沿用（`orchestrator._stored_bpm_hint`），小節結構才不會變。
- **Viterbi 相位鎖定與多速保護**：`_has_sustained_tempo_change()` 判斷持續變速曲（多速曲保留原始區域拍速）；單一主速曲進入 `_clean_beat_grid()` 與 `_align_downbeats_viterbi()`。
- **有無鼓 / Half-Time / 段落切分**：`_compute_bar_activity_and_feel()`、`_segment_song_structure()`（SSM Checkerboard Novelty）。
- **力度平滑 (`_smooth_bar_dynamics`)**：段落內 5 小節中位數濾波，記譜只在變化處標力度（原本逐小節 RMS 造成 p→mf→f 每小節跳動）。
- `build_beat_points()` / `sync_section_times()`：Stage 3 相位對齊移動格點後，由 orchestrator 重建 `score.beats` 與段落時間。

### Stage 3 (`stage3_transcribe.py` + `adtof_adapter.py`)
- **ADTOF (`adtof_adapter.py`)**：於 `drums.wav` 執行 `ADTOF-pytorch FrameRNN`（**強制 CPU**），回傳 `AdtofOutput(peaks, act)`；`act` 為 `[T, 5]` 逐幀機率（BD/SD/TT/HH/CY，CY 含 ride），快取於 `stems/adtof_act.npz`（以 drums.wav 大小 + mtime 為鍵）。
- **證據仲裁 (`_Evidence`)**：查詢任一時間點 ±30ms 的各家族 ADTOF 機率；無 ADTOF 時一律回 1.0（DSP 後備行為不變）。核心原則：**ADTOF 決定家族、分軌負責子聲部與時間**。
  1. **桶鼓改道**：snare 軌的鼓點若 ADTOF 判 TT（TT ≥ 0.40、TT ≥ 1.5×SD、SD < 0.45）→ 改走桶鼓；SD < 0.20 直接改，0.20–0.45 模糊區另需 snare 軌響線/鼓身比低於該曲真小鼓 4dB（敲桶鼓也會讓響線共振，不能只看響線）。高信心 ADTOF 桶鼓若 toms 軌為空而 snare 軌有能量，也以 snare 軌補回。音高用 toms+snare 合軌估（見已知限制）。
  2. **救援門檻**：只靠分軌偵測、ADTOF 沒出峰的鼓點，需該家族次門檻機率：BD ≥ 0.06、桶鼓 TT ≥ 0.10、鈸 HH/CY ≥ 0.06；鬼音 SG 需 SD ≥ 0.08（否則是串音）。響亮的 SD 不設門檻（例：fe01a4 B128–139 換了音色的反拍，ADTOF 聽成大鼓但確為反拍）。
  3. **Crash 升格（crash 軌不乾淨時）**：延音/洗鈸規則升 CR 需 CY ≥ 0.12；另有相對證據路徑 CY ≥ 0.15 且 CY ≥ 0.25×HH 也升 CR。以獨立鼓軌驗證：舊規則 52 顆 HH 全被升成 Crash（精確率 13%），新門檻精確率 67%、召回 75%。升格後還有一道 `_demote_hat_like_crashes`：ADTOF 很確定是 HH（≥ 0.5）、CY < 0.2，且 Crash 軌 300ms 能量比本曲 ADTOF 確認 Crash（CY ≥ 0.5）的第 10 百分位低 6dB 以上 → 改回 HH/HO（例：Scorpions 反拍開鈸被寫成 Crash）。本曲確認 Crash 少於 8 顆就不套用：混音遮蔽時 ADTOF 也會把真 Crash 聽成 HH（《向陽 x 森》混音只有 5 顆）。
  4. **補點規則需打擊證據**：`_recover_wash_cymbal_beats` 只在 ADTOF HH/CY ≥ 0.06 或鈸頻帶起音 ≥ 2.5dB 時補鈸（餘音不是新的一擊）。
  5. **Disco 開合鈸**：反拍 HO 之後的正拍若 ADTOF HH ≥ 0.25，記為 `HF`（腳踩合鈸），不再整個刪掉。
  6. **大鼓起音**：`_align_kick_onset()` 對齊 kick 軌 1.5–8 kHz 擊槌聲（35–180Hz 鼓身慢 15–20ms，過去 BD 比同時擊打的鈸/小鼓晚 12–22ms）。
  7. **拍格相位對齊 (`_phase_align_grid`)**：融合 kick/snare 後，以其相對最近拍點的中位偏移（2–25ms 內）平移整個小節格點。
  8. **大鼓去重窗維持 65ms**：《向陽 x 森》原始鼓軌上約 30 處大鼓是「裝飾音＋主擊」，兩下都有擊槌聲、相隔 45–50ms（86 BPM 下不到一個 32 分音符）。2026-12-11 曾縮到 35ms 並把兩下寫成 32 分音符，使用者覺得大鼓太多而撤回；現在 65ms 內只寫較強的主擊。真正的 32 分雙踏（相隔約 85ms，例：B33–34、B46–50 的「a＋32 分」）不受影響：第二下在擊槌頻帶有獨立起音（中位數 +40dB，一般單擊同延遲只有 +6dB），不是殘響。（更正：之前寫的「80% 大鼓有前置弱低頻層」來自時間換算錯誤的量測，加對照組後不成立。）
  9. **乾淨鼓軌模式 (`clean_drums`)**：orchestrator 偵測到 `drum_track.json`，或上傳的歌本身就是純鼓錄音（`drum_track.source_is_drums_only`：no_drums 比 drums 低 20dB 以上；一般混音是 +3～+7dB、純鼓錄音 −40dB，`meta.models_used.drum_audio` 會標示）時傳入；Crash 升格改用 CY ≥ 0.30、相對路徑 CY ≥ 0.40（乾淨鼓軌上開鈸的 CY 可達 0.15–0.22，混音門檻會誤升 Crash）。
  10. **鈸滾奏 (`_detect_cymbal_rolls` + Stage 2 前導判定)**：包絡先經 `swell_envelope_db()`（-100dB 地板 + 2 幀最大值保持，填平滾奏起伏但保留 Crash 的突然起音）；漸強在下一個有鼓小節的正拍截止；落在無鼓小節且下一小節有鼓時，該小節改為有鼓並記 RC（原始鼓軌前面是數位靜音時 Stage 2 會漏判）。
  11. **Crash 延音中的再敲擊（乾淨鼓軌，`_demote_ringing_crashes`）**：原始鼓軌上 Crash 會響好幾秒，期間 ADTOF 的鈸類在每個大鼓/HH 底下被推到 0.3–0.44，過去被寫成一整排 Crash（例：開鈸 16 分音符全標成 Crash）。前一下 Crash 1.4 秒內、CY < 0.44 的 Crash 不算新敲擊：ADTOF HH ≥ 0.06 改成 HH/HO，否則視為延音刪除。原始鼓軌上確認過的 Crash 全部 ≥ 0.4455。混音版 crash 軌乾淨時（`crash_is_clean`）也有同類過濾：前一下 1.4 秒內 crash 軌沒有新起音的 Crash 會被丟掉；現在 stem ADTOF CY ≥ 0.44（同一常數）的不套用。起因：`crash_is_clean`（crash/hh 軌 p95 比 ≥ 0.55）會被音檔格式翻轉（再出發 mp3 0.53、AAC 0.68），翻成乾淨後八分音符整排 Crash 被這道過濾刪掉（CR 102→66），而 ADTOF CY 在兩種格式都約 0.75。修正後把這個開關強制翻轉對再出發只差 0.010–0.011（原本 0.030–0.034）；開關本身仍在（Slash 0.86、hue 0.875、傷心的人 0.96–1.0，沒有可放死區的空間），其餘用途（ADTOF 鈸候選放寬收錄、HH→Crash 升格規則組）在乾淨歌上有用、在再出發上略差。
  12. **混音第二意見 (`run_adtof_on_mix` → `ev_mix`)**：非乾淨鼓軌時，ADTOF 也跑一次原始 `source.*`（CPU 約 3 秒，快取於專案目錄 `adtof_act_mix.npz`）。鼓 stem 上的 ADTOF 會被 Demucs/DrumSep 的分離錯誤帶偏，混音版不會。三條規則，門檻都以人工譜驗證：
     - kick 軌補回的大鼓（stem ADTOF 沒出峰）需混音 BD ≥ 0.15（`RESCUE_MIX_MIN_BD`）；被擋下的多是貝斯滲進 kick 軌。傷心的人別聽慢歌 大鼓 F 0.80→0.83。
     - HO → CR：混音 CY ≥ 0.5、HH < 0.1，且 crash 軌不低於 hh 軌 18dB（`_promote_mix_crashes`）。Slash 的 crash 被寫成 HO 的 131 顆中 125 顆答案是 crash；dB 條件擋掉《向陽 x 森》混音裡被混音 ADTOF 聽成鈸的開鈸（crash 軌低 34dB）。Slash 鈸 F 0.51→0.78。
     - tom → 小鼓：混音 SD ≥ 0.3 且 ≥ 2×TT（`_reroute_mix_snares`）；Slash 多出的 tom 有 83% 在答案的小鼓上。真的 SD+FT 齊奏混音 TT 也高，不受影響。Slash tom F 0.47→0.57、小鼓 0.85→0.90。
  13. **Floor tom 滲進 kick 軌的假大鼓（`KICK_TOM_BLEED_*`）**：以本曲 ADTOF 確定（BD ≥ 0.60、TT < 0.10）的大鼓算擊槌聲（kick 軌 1.5–8kHz）基準；候選大鼓若 ADTOF 偏向 tom（TT ≥ 0.35、BD < 0.70）、toms 軌能量 ≥ kick 軌 0.2 倍，且擊槌聲比基準低 10dB 以上就否決。基準需至少 10 顆確定大鼓。再出發 30 顆 floor tom 假大鼓全數擋下，hue 的 BD+Tom 齊奏 0/25 誤擋（調參與驗證用的是同兩首人工答案，尚無保留集）。
  14. **Ride 滲漏門檻依本曲基準**：hh → ride 的小節比、單擊比、壓倒比門檻改為 `max(原門檻, k × 本曲小節 ride/hh 比中位數)`（中位數上限 0.35，真 Ride 歌不受影響），ride 軌救援另需 ADTOF 鈸證據。起因是 128k AAC 音訊讓開鈸大量翻成 RD（168 → 18）。另加 **hi-hat → Ride 否決**（`RIDE_VETO_*`）：stem ADTOF HH ≥ 0.5 且 ride 軌頻譜重心 < 1.10 × 本曲 ADTOF HH 峰（≥ 0.5）在 ride 軌的頻譜重心中位數 → 不改 RD，照 HH/HO 分類。只看 ADTOF HH 不行：Songsterr 確認的 Slash Ride（B162–172）stem HH 也有 0.59–0.87；區分兩者的是重心比（再出發 mp3/AAC 假 RD 0.85–1.07，Slash Ride 1.12–1.65；1.05–1.15 結果相同）。再出發 AAC RD 33→3、hat F 0.918→0.947；hue（Ride 的 HH 約 0.01）不受影響、Slash RD 35→34、ride F 0.571→0.579。只用兩首歌定門檻，尚無保留集。
- 既有融合規則仍在：`_suppress_decay_echoes` 餘音回彈、kick/snare 低頻串音比、Floor Tom 共振誤觸防護、`KMeans(log2 F0)` 分 T1/T2/FT、`_detect_cymbal_rolls`（因果濾波 RC）、Ride 起音上升比、Crash Wash Bloom、`_smooth_cymbal_consistency`、`_quantize_bars`（16 分 / 3 / 6 / 32 分）與四肢 + 單鈸互斥。
- **Cue**：「32分音符過門」只標含小鼓/桶鼓的 32 分音型（單純 32 分雙踏不標）。

### Stage 4 (`stage4_audio.py`)
- **AVL Drumkits v1.1.0 實錄音色庫 (`DRUM_KIT_CATALOG`)**：`black_pearl`（預設）、`red_zeppelin`、`pop_bright`。
- **合成 (`_render_drums_wav`)**：事件放在**量化格點時間**（`beat_times` 插值，不是 `time_sec`），因此拍格品質直接決定合成鼓與節拍器的準度；5 層力度、Anti-machine-gun、`HO` 遇 `HH/HF` 悶音、早期反射、`-15.5 dBFS`。
- **動態 Tempo Map MIDI (`_export_midi`)**：每小節 `set_tempo`，GM Channel 9，`HF` = 44。
- `ffmpeg` 產出 `compare_mix.mp3`、`backing_plus_drums.mp3`、`drums_ab.mp3`、`stream_synth.mp3`。

### Stage 5 (`stage5_pdf.py`)
- 向量 SVG（雙聲部、32 分複音軌、三/六連音）→ Chrome Headless PDF；`render_score_systems_payload()` 每個小節框附 `beat_times` / `beat_x`（每拍音符頭 x，與 `BAR_INNER_PAD` / `SLOT_X_OFFSET` 同步）、`confidence`、`review_reason`。

---

## 4. REST API 與資料結構速查

- **15 種標準鼓聲代碼**：上鈸 `CR2` `CR` `RC` `HO` `HH` `RD` `RB`；鼓/桶 `T1` `T2` `SD` `SR`(重音) `SG`(鬼音) `FT`；下肢 `BD` `HF`。
- **meta.models_used**：`drum_transcriber`、`pipeline_rev`（Stage 2/3 + ADTOF adapter 原始碼雜湊，用來偵測過期的轉譜）。新譜蓋的是 `LOADED_PIPELINE_REV`（服務啟動時載入的程式），不是磁碟上的最新原始碼；改了 Stage 2/3 沒重啟服務，新上傳的譜會被測試標成過期。
- **關鍵 API 端點**：
  - `GET /api/health` → `{"status": "ok", "mps": true}`
  - `POST /api/jobs/upload` / `POST /api/jobs/url` → 建立單首分析任務（行為不變、不做重複檢查），`GET /api/jobs/{job_id}/events` (SSE)
  - `POST /api/jobs/batch`（multipart：`files` 多檔、`urls` 每行一個網址、`bpm_hint`、`allow_duplicates`、選填 `file_titles`＝與 files 對齊的 JSON 陣列、`url_titles`＝`{網址: 名稱}` JSON）→ `{batch_id, accepted:[JobState], rejected:[{name, reason, existing_project_id?}]}`。每首各成一個一般任務、依序進同一個單工佇列；壞項目（副檔名不符、檔案過小、網址無效、同批重複）只進 `rejected`，不影響其他項目；完全沒有檔案與網址才回 400。重複檢查（預設開啟）：音檔 sha1 對「已有 score.json 或佇列中」專案的 source.*（雜湊快取在專案目錄 `source.sha1.json`）、網址規格化後（YouTube 只比影片 ID）對專案目錄 `source_url.json`；之前匯入、沒存網址的舊歌無法比對。`allow_duplicates=true` 略過。
  - `GET /api/jobs?batch_id=…` → 該批次的任務；`JobState` 多了 `batch_id`、`queue_position`（排隊中才有，1 = 下一首）、`waiting_for_lock`，`status` 多了 `cancelled`。
  - `POST /api/jobs/{job_id}/cancel` → 只能取消排隊中的任務（執行中回 409、不存在 404）；該任務自己建的專案目錄若只有 `source.*`／`source_url.json`／`source.sha1.json`（沒有 score.json）會一併刪除。
  - `GET /api/jobs/orphans` → `{orphan_projects:[{project_id, source_file, size_bytes, modified_at}]}`：有 source.* 但沒有 score.json、也沒有排隊／執行中任務的專案目錄（例如當機遺留）。只回報、**不會自動刪除**。`/jobs/batch`、`/jobs/orphans` 等固定路徑必須註冊在 `/jobs/{job_id}` 之前。
  - `GET /api/songs` / `GET /api/songs/{song_id}` / `DELETE /api/songs/{song_id}`（song_id 可含中文，例：`向陽-x-森-drum`）
  - `GET /api/songs/drum-kits`（**必須註冊於 `/{song_id}` 之前**）
  - `POST /api/songs/{song_id}/kit` (Body: `{"drum_kit": "<kit_id>"}`) → 重算 Stage 4
  - `GET /api/library` / `PUT /api/library/order`、`/api/library/playlists*`
  - `PUT /api/songs/{song_id}/score?reexport=true` → 儲存並重跑 Stage 4–5；**有變動的小節（改前/改後聲部）追加寫入 `corrections.jsonl`**
  - `POST /api/songs/{song_id}/drum-track`（multipart `file`）→ 回傳 JobState（`source_type: "drum_track"`）：自動對齊（±30 秒、相關 < 0.15 拒絕）→ DrumSep → 重跑 Stage 2–5；`DELETE /api/songs/{song_id}/drum-track` → 還原 AI 分軌並重跑。`meta.models_used.drum_source` 標示來源。
  - `GET /api/songs/{song_id}/render-systems`、`GET /api/songs/{song_id}/waveform`
  - `GET /api/songs/{song_id}/media/{track}`、`GET /api/songs/{song_id}/exports/{kind}`
  - `GET /api/songs/{song_id}/media/custom_mix?mix=original:0.78:-0.85,synth:0.95:0.85` → 依自訂混音（音軌:音量:聲像，聲像公式同 Web Audio StereoPannerNode）由 ffmpeg 混成一軌 mp3，快取為 `exports/mix_<hash>.mp3`（每首保留最新 4 個），供慢速播放用。
  - `POST /api/songs/{song_id}/stems-pack` → JobState（`source_type: "stems_pack"`）：第一次會用 htdemucs_6s（`stage1_separate.split_instruments`，約 40 秒，權重在 `model_cache/`）把吉他/貝斯/人聲/鋼琴/其他分到 `stems/instruments/`，再由 `stems_pack.build_stems_pack` 打包 `exports/stems_pack.zip`（不壓縮，約 0.5GB/首）；`GET .../exports/stems_pack?download=1` 下載。內容：01_drums（掛鼓軌時是原始鼓軌）、02–06 樂器、07 無鼓伴奏、08 採譜合成鼓、09 節拍器（`exports/metronome_click.wav`，AI 拍點上的四分音符、第 1 拍重音，score.json 更新後重產）、drum_parts/ 6 軌，全部從第 0 秒逐點對齊。
  - `GET/POST /api/songs/{song_id}/instruments` → 是否已分離 / 只分離樂器（`source_type: "instruments"`）；`GET /media/{guitar|bass|vocals|piano|other}` 串流，也可用在 `custom_mix`。

### 任務佇列持久化與重工作鎖（2026-12-14）
- **佇列檔**：`data/jobs/queue.json`（`DRUM_DATA_DIR` 可改資料根目錄；測試一律指到 tmp）。每筆含 JobState 與來源參數（音檔路徑或網址、標題、bpm_hint、批次 ID）；狀態改變時立即原子寫入（tmp + `os.replace`），純進度更新最多每 2 秒寫一次。
- **啟動還原**：`app.main` 的 lifespan 呼叫 `job_manager.recover()`（TestClient 不進 `with` 就不會觸發，import 本身也不會）：`queued` / `running` 依建立時間重新排入，執行中的從頭再跑（pipeline 會沿用現有分軌）；來源檔已不在的標成 `error`。完成／失敗／取消的紀錄保留供批次畫面查看。
- **重工作鎖**：每個任務在進入 Stage 1 之前（網址任務在 Stage 0 下載之後、鼓軌／樂器分離／分軌包任務在動作開始前）對 `data/.heavy_work.lock` 取 `fcntl.flock(LOCK_EX)`，取不到就阻塞並把任務標成 `waiting_for_lock`、訊息「等待另一個分析完成...」，結束（含出錯）時釋放。**任何在 app 之外跑 pipeline 的工具（例如 `experiments/closed_loop`）都要對同一個檔案取同樣的排他鎖**，否則兩個 pipeline 會同時吃光 16GB。
- 取消只作用於排隊中；執行中的任務不會被中斷。

---

## 5. 基準歌曲、參考答案與常用指令

### 基準曲目 (`data/benchmarks/`，與曲庫 `data/projects/` 的同名歌互不影響)
1. `xiangyang-sen`（《向陽 x 森》86.3 BPM, 76 小節）：Bar 8 `RC`、Half-Time、B33–34 32 分雙踏與桶鼓。高潮 B62–64 是大聲的 Open HH（不是 Crash Wash，已用獨立鼓軌確認）。
2. `link-song`（Slash - Nothing to Say, 170.2 BPM, 238 小節）：多速前奏、Ride 獨立性；B35/B81/B193 等桶鼓過門曾被分進 snare 軌；副歌第 3 拍多為空（第 1 拍 crash 餘音），不再補鈸。
3. `link-song-fe01a4`（美秀集團 - 我要你愛, 148.0 BPM, 158 小節）：Disco 反拍 HO + 正拍 HF 合鈸、大量 Tom 過門、0 Ride。
4. `link-song-b6bbf3`（hue 爛情歌, 103.0 BPM, 154 小節）：恆定拍速、B53–59 Ride + HH、B61–68 副歌 Open HH、B148 收尾。
- **獨立鼓軌參考答案**：使用者上傳的 `向陽-x-森-drum`（《向陽 x 森(Drum)》）是同一次錄音的原始鼓軌（比混音早 23ms），曲庫的《向陽 x 森》已掛上它採譜（精確率/召回：大鼓 0.89/0.98、小鼓 0.91/0.99、桶鼓 0.62/0.87、HH 0.51/0.96、Crash 0.35/1.00；參考答案只收高信心事件，精確率是下限）。其高信心 ADTOF 事件已存成 `backend/tests/fixtures/xiangyang_drum_track_reference.json`，`test_xiangyang_matches_isolated_drum_track` 以此量原曲轉譜的各聲部精確率/召回率（2026-12-10：大鼓 0.87/0.95、小鼓 0.91/0.97、桶鼓 0.61/0.73、HH 召回 0.93、Crash 0.44/0.50；舊版 Crash 為 0.15/0.43）。

### 常用指令（皆在 `backend/` 下）
- **後端測試（48 項）**：`PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/pytest tests/test_benchmark.py tests/test_api.py -v`
- **改了 Stage 2/3 之後必做**：`PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m tools.regen_benchmarks`（約 2 分鐘；`test_benchmarks_match_current_pipeline_revision` 會擋下過期輸出）
- **重產曲庫歌曲**：`... -m tools.regen_benchmarks --library <song_id> [...]`（先備份到 `<project>/backups/`；掛了鼓軌的歌會沿用鼓軌）
- **證據報告**：`PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m tools.diag_report [--library] [<song_id> ...]`
- **前端**：`cd frontend && npx tsc --noEmit && npm run build`
- **CLI 分析新歌**：`PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m app.cli analyze /path/to/song.mp3 --title "Song Title"`

---

## 6. 給後續模型的開發守則與踩坑清單

1. **嚴禁對特定歌曲硬編碼規則**：Stage 2/3 門檻須基於通用聲學/證據（頻帶能量比、衰減、ADTOF 家族機率、相對於同曲的參考）。
2. **先看證據，再動規則或測試**：用 `tools.diag_report` 與 `app/pipeline/diagnostics.py` 看「與 ADTOF 的家族矛盾、漏掉的高信心峰值、無證據的鈸」。若既有測試的期望與 ADTOF + 分軌 + 鼓軌參考三方證據相反，應修正測試並在測試註解寫明證據（本次已修：xiangyang 高潮 Crash Wash、link-song 副歌四分鈸骨幹、fe01a4 Disco 正拍）。
3. **比對社群譜前先驗證分軌與 ADTOF**：Songsterr 常簡化；判斷前檢查 `stems/*.wav` 與 `stems/adtof_act.npz`。
4. **時間量測**：同時擊打偏差用 `diagnostics.unison_offset_ms`（應在 ±5ms 內）；音訊同步用 2ms RMS 起音交叉相關，勿用 `librosa.onset_strength`。2ms 幀的 hop 是 `int(round(0.002*sr))` = 88 樣本（1.9955ms），時間換幀要除以 `hop/sr`，不能除以 0.002，否則 100 秒處偏 230ms。用能量上升當證據時一定要加對照組（同樣窗格放在沒有該鼓的時間點）。ADTOF 峰值幀本身落在起音之後，拿來當時間參考會偏。
5. **測試讀的是 `data/benchmarks/` 的 `score.json`**：改 Stage 2/3 後一定要 `tools.regen_benchmarks`（`pipeline_rev` 測試會提醒）；曲庫歌曲（`data/projects/`）由使用者自行編輯/掛鼓軌，不影響測試。
6. **FastAPI 靜態路由順序**：`/drum-kits` 須在 `/{song_id}` 之前。
7. **16GB 記憶體防護**：`max_workers=1`、ADTOF 跑 CPU、Stage 1/2 後 `_release_mps()`。
8. **已知限制 / 後續方向**：
   - 混音中被遮蔽的 Crash：原曲 ADTOF CY 常只有 0.01–0.15，鼓軌確認的 30 顆 Crash 仍有約一半記成 HO。
   - 從 snare 軌改道的桶鼓，音高估在 snare 共振附近（約 156Hz），多被分到 T1，T1/T2 區分不可靠。
   - 仍待人工聽辨：link-song B159–172 是 Ride 還是 HH（ride 軌有能量但 ADTOF 判 HH；Songsterr 譜寫 Ride，與我們的 RD 吻合 22 顆，傾向 Ride）、b6bbf3 B53–59 尚有約 30 顆高信心 CY 未入譜、xiangyang/link-song 的 HO 比例偏高（HH/HO 高頻衰減只差 4–8dB）。
   - 三連音偵測只看上肢且需 3 個時點；shuffle/swing 未測試。
   - 預備拍在「同步混音」模式以 `setTimeout` 延後 `audio.play()`，iOS 若未先播放過可能被擋。

---
9. **別用 ADTOF 驗證 ADTOF 門檻**：`xiangyang_drum_track_reference.json` 是原始鼓軌上 ADTOF ≥ 0.5 的峰值，任何「ADTOF 分數低就刪」的規則拿它量，精確率都會自動變好。2026-12-11 的「裝飾音合併＋乾淨鼓軌 ADTOF 門檻」就是這樣誤判的：刪掉的 8 顆小鼓、7 顆桶鼓、1 顆大鼓在分軌上的起音（+11～+70dB）和音量都跟正常音一樣，使用者聽了覺得前一版較對，已撤回。刪音前要有獨立證據（分軌起音、頻譜、對照組）。
10. **用人工譜對答案（`experiments/adt_benchmark/`，分支 `exp/adt-benchmark`）**：Songsterr MIDI（`reference.py`）或鼓手影片下方的鼓譜（`strips.py` 抓頁面 → 人工讀成 `reference_tabs/<歌>/bars.txt` → `reference_omr.py` 以 2ms RMS kick/snare 起音對齊）。`run_modes.py <id>` 產生各方法的鼓點、`evaluate_ref.py` 算 P/R/F、`diff_ref.py` 列出「我們的譜 vs 答案」缺/多/標錯與最差小節。參考檔與影片只供個人非商業使用，留在 git 忽略的目錄。踏鈸 HF 譜上有但沒有模型聽得到，另算不含 HF 的分數。影片譜換頁偵測要用變化像素數，否則幾乎相同的兩頁會被合併。目前仍待處理的模式：傷心的人 約 90 顆 stem ADTOF 自己多出的反拍大鼓（混音 ADTOF 也有一部分認同，擋掉會傷 Slash）、再出發 SD+FT 齊奏被寫成大鼓、開鈸四分音符被寫成 Ride、閉鈸被寫成 HO、整排八分音符 crash 只抓到正拍。


## 7. 前端架構與操作

- **播放時間**：`hooks/playbackClock.ts` 外部 store；播放器每幀 `playbackClock.set()`，只有播放線（命令式更新）、時間讀數（0.1s）、目前小節（選擇器）會更新。
- **版面**：頂部精簡標頭（BPM 點擊切 2x、匯出選單）→ 細結構條 → 鼓譜為主體；桌機底部固定播放列（速度滑桿 0.25–1.0x（每格 0.1）、A-B 循環、節拍器、預備拍、漸進加速、A/B 試聽、混音側欄）；手機保留底部迷你播放器（A-B 單鍵：設 A → 設 B → 取消；速度鍵輪換 1/0.8/0.6/0.5/0.25，混音抽屜內可細調）與混音抽屜。
- **A-B 循環**：起訖對齊小節線。播放中按下時，A 在小節最後 1/4 視為下一小節、B 在小節前 1/4 視為上一小節（反應延遲）；暫停時就是游標所在小節。只設了 A 時顯示「Bar n–?」，B 才生效。
- **變速與播放引擎**：試聽預設是單一 `<audio>`，以 `preservesPitch` 變速不變調。自訂混音在 1x 用 Web Audio 即時混音；低於 1x 改播伺服器混好的 `custom_mix`（AudioBufferSourceNode 調速會變調），慢速下調混音會延遲約 0.6 秒再重新混音（首次約 1.7 秒）。
- **編輯**：桌機為底部停靠面板（鼓譜仍可見）；每拍可轉 16 分 / 三連音 / 六連音 / 32 分；複製/貼上/復原；修改先暫存（鼓譜紫框），一次「儲存 n 個小節」只重跑一次 Stage 4–5。
- **快捷鍵**：Space 播放/暫停、A/B 循環起點/終點、←/→ 上/下一小節、J/K 下/上一個待覆核、L 循環小節、E 編輯、Shift+點擊延伸循環、Esc 關閉、⌘Z 復原（編輯器內）。
- **節拍器**：在 AudioContext 時鐘上預先排程（lookahead 120ms）。播放列「節拍器」右側箭頭開設定面板（手機在混音抽屜）：Click 開關（播放中即時生效）、4/8/16 分音符可複選（8/16 分由相鄰 AI 拍點等分，跟著速度變化）、第 1 拍重音、音量。點擊時間表 `buildClickTrack()`，切換時從最後一個已排程的 click 之後接續，不會重複響。
- **原始鼓軌**：標頭「上傳原始鼓軌」→ 確認會覆蓋目前鼓譜 → 任務進度（SSE）→ 完成後重新載入；已掛鼓軌時顯示「原始鼓軌採譜｜改回」。改回時還原的分軌會更新修改時間（`os.utime`），播放快取（`stream_drums.mp3`、`drums_ab.mp3`、`mix_*.mp3`）才會重新轉檔。
- **鼓譜排版**：鼓譜上方切換每行「4 小節 / 2 小節 / 4 拍（一小節）/ 2 拍」（`GET /render-systems?layout=bars|two|bar|half`；2 小節時新段落一律換行，存在 localStorage）；PDF 固定 4 小節一行。
- **WAV 分軌**：「匯出」選單最後一項開視窗，逐檔下載（`GET /api/songs/{id}/stems-files` 列表、`/stems-files/{key}` 下載，檔名「歌名_編號_軌名.wav」），或全部打包 zip；樂器沒分離時視窗內可直接分離。
- **樂器混音**：混音台多了吉他/貝斯/人聲/鋼琴/其他（預設靜音）；還沒分離的歌顯示「分離樂器」按鈕。注意「無鼓伴奏」已包含這些樂器，同時打開會疊兩次。
