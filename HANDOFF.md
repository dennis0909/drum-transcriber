# DrumForge AI (`drum-transcriber`) — 專案架構與交接指南

> 本文件彙整截至 **2026-12-10** 的完整系統架構、5 階段 AI 採譜與音訊管線實作細節、API / 資料格式、測試基準與開發踩坑紀錄，供後續接手開發或除錯的 AI 模型與工程師快速上手。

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
  - 重載服務：`launchctl kickstart -k gui/$(id -u)/com.dennis.drum-transcriber`
  - 查看 Log：`/tmp/drum-transcriber.log` 與 `/tmp/drum-transcriber.err`

---

## 2. 目錄結構與關鍵檔案索引

```text
drum-transcriber/
├── HANDOFF.md                         # 本交接文件
├── start.sh                           # 本機/開發啟動腳本
├── 啟動鼓譜分析.command               # Finder 雙擊啟動器
├── model_cache/                       # Demucs / MDX23C / BeatThis 模型快取
├── data/projects/<song_id>/           # 各歌曲專案目錄（source.mp3, stems/, exports/, score.json, waveform.json）
├── backend/
│   ├── pyproject.toml                 # Python 3.11 依賴設定
│   ├── app/
│   │   ├── main.py                    # FastAPI 進入點、/api/health、CORS、掛載 frontend/dist
│   │   ├── cli.py                     # CLI 工具 (analyze / re-export)
│   │   ├── models/score.py            # ScoreDocument Pydantic v2 單一真實來源架構
│   │   ├── api/
│   │   │   ├── jobs.py                # 上傳 / URL 匯入與 SSE 進度串流 (/api/jobs/*)
│   │   │   ├── job_manager.py         # max_workers=1 單工背景執行緒池（避免 16GB MPS OOM）
│   │   │   ├── library.py             # 播放清單 / 群組與曲譜自訂排序 API (/api/library/*)
│   │   │   ├── library_store.py       # 執行緒安全寫入 _library.json（曲序 + playlists）
│   │   │   └── songs.py               # 曲庫、讀寫鼓譜、切換鼓組音色、波形、音訊串流與匯出 (/api/songs/*)
│   │   ├── assets/avl_drumkits/       # AVL Drumkits v1.1.0 實錄 44.1kHz FLAC 音色庫 (CC BY-SA 3.0)
│   │   └── pipeline/
│   │       ├── orchestrator.py        # 串接 Stage 1–5、re_export_project()、re_synth_project()
│   │       ├── adtof_adapter.py       # ADTOF-pytorch FrameRNN 推論與峰值去重（預設強制 CPU）
│   │       ├── stage0_ingest.py       # yt-dlp + FFmpeg 下載轉檔 MP3
│   │       ├── stage1_separate.py     # Demucs (htdemucs_ft) + MDX23C-DrumSep 6 軌分離
│   │       ├── stage2_structure.py    # BeatThis 節拍追蹤、Viterbi 相位鎖定、Half-Time 與段落切分
│   │       ├── stage3_transcribe.py   # ADTOF + 6 軌融合、物理防串音、Tom F0 聚類、量化與平滑
│   │       ├── stage4_audio.py        # AVL 多力度鼓組合成、HO Choke、動態 Tempo Map MIDI 與混音 MP3
│   │       └── stage5_pdf.py          # 向量五線鼓譜 SVG 渲染與 Chrome Headless A4 PDF 匯出
│   └── tests/
│       ├── test_benchmark.py          # 4 首真實曲目端對端鼓譜品質基準回歸測試 (20 cases)
│       └── test_api.py                # FastAPI 整合測試 (8 cases，含鼓組切換與播放清單/排序)
└── frontend/
    ├── package.json                   # React 19 + Vite 6 + TypeScript + Tailwind v4
    └── src/
        ├── App.tsx                    # 桌面 + 手機自適應工作台主頁
        ├── hooks/useIsMobile.ts       # Viewport + touch + UA 自動手機版偵測與手動切換
        ├── types/score.ts             # 與後端 score.py 對齊的 TS 型別
        ├── api/client.ts              # Fetch 封裝、媒體 URL 與匯出 URL Helper
        └── components/
            ├── MultiTrackPlayer.tsx   # Preset/Custom WebAudio 多軌混音器、A-B Loop、鼓組音色切換
            ├── DrumScoreView.tsx      # 互動式向量五線鼓譜渲染與即時遊標同步
            ├── BarEditorDrawer.tsx    # 單小節 16 分音符格子鼓譜編輯器（儲存後重跑 Stage 4-5）
            ├── StructureTimeline.tsx  # 歌曲波形時間軸與段落快速跳轉
            ├── SongLibrary.tsx        # 曲庫側欄 / 手機抽屜
            └── IngestPanel.tsx        # 本機上傳 / URL 貼上 + BPM 提示 + SSE 即時進度條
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

### Stage 2 (`stage2_structure.py`)
- 使用 `CPJKU/beat_this` (`File2Beats(checkpoint_path="final0", dbn=False)`) 追蹤全曲 `beats` 與 `downbeats`。
- **拍速倍率消歧 (`_disambiguate_tempo`)**：參考小鼓反拍週期與 `bpm_hint` (`auto` / `1x` / `2x`)，在 > 148 BPM 且反拍週期 > 0.95s 時自動折半，防止如《向陽 x 森》(~86 BPM) 被判為倍速 (~173 BPM)。
- **純 NumPy Viterbi 相位鎖定與多速保護**：
  - `_has_sustained_tempo_change()` 先判斷是否為真正含有持續變速段落的曲目（例如《Nothing to Say》含 ~100 BPM 前奏與 ~170 BPM 主段）；**多速曲保留原始區域拍速，不強行鎖成單一全域拍速**。
  - 單一主速曲進入 `_clean_beat_grid()`（去除高速 double-time 樂句如《爛情歌》尾奏造成的 290ms 偽倍頻拍點並內插漏拍）與 `_align_downbeats_viterbi()`（對齊各小節第 1 拍、禁止 `0 -> 0` 單拍偽小節，消滅相位翻轉）。
- **有無鼓 / Half-Time / 段落切分**：`_compute_bar_activity_and_feel()` 判斷每小節 `is_tacet`、動態等級與 Beat 3 vs Beat 2/4 `half_time` 律動，並偵測無鼓前導小節內的因果鈸漸強 (`has_cymbal_roll`)；`_segment_song_structure()` 以 Chroma + MFCC + Spectral Contrast + 鼓組能量比計算 SSM Checkerboard Novelty 產生段落標記。

### Stage 3 (`stage3_transcribe.py` + `adtof_adapter.py`)
- **主神經網路骨架 (`adtof_adapter.py`)**：於 `drums.wav` 上執行 `ADTOF-pytorch` (`FrameRNN`, `DEFAULT_THRESHOLDS` + `MIN_WAIT_SEC` 去重)。**注意：強制於 CPU 執行 (`device="auto"` 選 `"cpu"`)**，因 Apple Silicon 上序列化 GRU 在 CPU 比 MPS 快約 2.5x 且不佔用 MPS GPU 記憶體。
- **6 軌融合與已驗證的關鍵物理防呆規則**：
  1. **小鼓 (`_fuse_snare_hits`)**：ADTOF Snare + `snare.wav` 對齊起音與救回漏拍，依音色質心/振幅分為重音 `SR`、一般 `SD`、鬼音 `SG`，搭配 `_suppress_decay_echoes` 過濾餘音回彈。
  2. **大鼓 (`_fuse_kick_hits`)**：ADTOF Kick + `kick.wav` 救回，於小鼓同時點檢查次低頻比 (`40–110 Hz` / `180–420 Hz`) 以濾除小鼓低頻串音，`65–115ms` 衰減漣漪抑制。
  3. **桶鼓 (`_fuse_tom_hits` + `_assign_tom_voices`)**：
     - 跨軌抑制（同時點與 snare / kick 能量比 + `110–450 Hz` 頻帶比較）。
     - **Floor Tom 48–64ms 共振誤觸防護**：對前導 Hit 後 120ms 內補救的 `raw_toms`，額外計算 `450–4000 Hz` 鼓棒敲擊頻帶的 `_valley_rms` 與起音上升比（需 `>= 1.65x` 且高頻峰值 `>= 0.008`），可保留 41ms 真實快速滾奏（如《向陽 x 森》B34 `T1->T2`）同時消滅 Floor Tom 鼓皮餘振偽連擊。
     - 以對數基頻 `log2(F0)`（含次諧波檢查防誤抓二倍頻）透過 `KMeans (k=2..3)` 分群為 `T1` / `T2` / `FT`。
  4. **鈸漸強 (`_detect_cymbal_rolls`)**：使用因果濾波 (`causal=True`) 防止前向洩漏，專抓前導小節鈸漸強 `RC` (Crash Roll / Roll Cym)。
  5. **鈸類 (`_fuse_cymbal_hits`)**：
     - **Section A / C Ride 防餘音淹沒**：不論從 `ADTOF cymbals`（Section A）或 `hh_cands`（Section C）匯入 Ride (`RD/RB`)，皆檢查 `1.8–10 kHz` Ride 頻帶起音上升比 `rd_att >= 1.45 * rd_pre`；純餘音直接丟棄，真 HH 覆蓋微弱 Ride 餘音者退回 HH 判定（`if is_rd_dominant: continue`）。
     - **Crash Wash Bloom 保護**：`raw_crash` 防重窗口 `0.175s`；純淨分離曲（`crash_is_clean`）於 `1.40s` 內比較前導窗與 `max([t, t+32ms], [t+30ms, t+120ms])` Bloom 能量（`>= 1.12x`），避免連續大 Crash 的慢膨脹餘音製造晚 1 格假 Crash，並保住高能量收尾過門第一拍 Crash（如《爛情歌》B148）。
     - **Offbeat 識別 (`_detect_offbeat_cymbal_bars`)** 與 `_recover_wash_cymbal_beats`（Disco 正拍洗淨 / 補反拍、標準四分音符骨幹補漏、尾隨 16 分音符餘波修剪）。
     - **鈸一致性平滑 (`_smooth_cymbal_consistency`)**：消除孤立偽 `RD`，並依據各小節與相鄰小節的 Open-HH 佔比，同時對**正拍與 8 分音符反拍**進行邊界 `HH -> HO` 衰減時間平滑（`decay_ms >= 135` 或 `>= 115 & tail_ratio >= 0.25` 或 `sustain >= 0.50`）。
  6. **量化與限制 (`_quantize_bars` + `_limit_slot_limbs`)**：
     - 支援 16 分音符網格 `grid_16` 與每拍獨立三連音 (`3`) / 六連音 (`6`) / 32 分音符 (`8`) `tuplets`。
     - **32 分音符觸發規則**：僅在 `beat_dur >= 0.48s`、排除鬼音 `SG`，且同一 **Drum Family**（Kick / Snare / Toms）存在間隔 `0.055..0.155` 拍的配對擊點時才切為 `division=8`。
     - 強制四肢約束（上肢最多 2、下肢最多 2）與**單鈸互斥**（同拍點最多 1 種上鈸，僅允許 `CR + CR2` 雙 Crash 齊擊）。

### Stage 4 (`stage4_audio.py`)
- **AVL Drumkits v1.1.0 實錄音色庫 (`DRUM_KIT_CATALOG`)**：
  - `black_pearl`：Pearl 錄音室搖滾（預設）
  - `red_zeppelin`：Ludwig 重搖滾
  - `pop_bright`：Pearl 清脆流行
- **零漂移音訊合成 (`_render_drums_wav`)**：
  - 依 `beat_times` 精準插值對齊原始音軌毫秒時間戳（2ms RMS 起音相關誤差實測 `0–8 ms`）。
  - 5 層力度取樣、`< 240ms` 同聲部相鄰層交替（Anti-machine-gun）、`HO` 遇 `HH/HF` 快速悶音與連續 `HO` 柔切音、<= 26ms 早期反射錄音室空間感、`-15.5 dBFS` 響度校準。
- **動態 Tempo Map MIDI (`_export_midi`)**：隨每小節實際秒數寫入 `set_tempo`（Channel 9 GM 對應，附對應 kit `program_change`，`SG` 上限力度 `48`，`RC` 展開為漸強 32 分滾奏）。
- 透過 `ffmpeg` 產出 `compare_mix.mp3`（左原曲/右採譜）、`backing_plus_drums.mp3`（無鼓伴奏+採譜鼓）、`drums_ab.mp3`（純鼓+採譜鼓）、`stream_synth.mp3`。

### Stage 5 (`stage5_pdf.py`)
- 依 `ScoreDocument` 產出向量 SVG（支援雙聲部反向符桿、32 分音符複音軌渲染、三/六連音弧線、小節線安全保護），經 Google Chrome Headless `--headless=new --print-to-pdf` 產出 `drum_score.pdf`；同時提供 `/api/songs/{song_id}/render-systems` JSON 供前端即時渲染與編輯重繪。

---

## 4. REST API 與資料結構速查

- **15 種標準鼓聲代碼 (`VOICE_CODES` / `app/models/score.py`)**：
  - 上鈸：`CR2` (Crash 2), `CR` (Crash 1), `RC` (Crash Roll), `HO` (Open HH), `HH` (Closed HH), `RD` (Ride), `RB` (Ride Bell)
  - 鼓 / 桶：`T1` (High Tom), `T2` (Mid Tom), `SD` (Snare), `SR` (Snare Rim/Accent), `SG` (Snare Ghost), `FT` (Floor Tom)
  - 下肢：`BD` (Kick), `HF` (Foot Hi-Hat)
- **關鍵 API 端點**：
  - `GET /api/health` → `{"status": "ok", "mps": true}`
  - `POST /api/jobs/upload` / `POST /api/jobs/url` → 建立分析任務，搭配 `GET /api/jobs/{job_id}/events` (SSE)
  - `GET /api/songs` / `GET /api/songs/{song_id}` / `DELETE /api/songs/{song_id}`
  - `GET /api/songs/drum-kits` → 回傳 3 組可選鼓組清單（**必須註冊於 `/{song_id}` 之前**）
  - `POST /api/songs/{song_id}/kit` (Body: `{"drum_kit": "<kit_id>"}`) → 約 2–3 秒重算 Stage 4 音訊與 MIDI，回傳更新後 `ScoreDocument`
  - `GET /api/library` / `PUT /api/library/order` → 讀取與更新全局自訂曲譜順序（儲存於 `data/projects/_library.json`）
  - `POST /api/library/playlists` / `PUT /api/library/playlists/{id}` / `PUT /api/library/playlists-order` / `DELETE /api/library/playlists/{id}` → 新增、改名、增刪排曲與刪除播放清單（不刪音檔）
  - `PUT /api/songs/{song_id}/score?reexport=true` → 儲存編輯並重跑 Stage 4–5
  - `GET /api/songs/{song_id}/render-systems`、`GET /api/songs/{song_id}/waveform`
  - `GET /api/songs/{song_id}/media/{track}` (`original | drums | no_drums | synth | compare_mix | drums_ab | backing_plus_drums`)
  - `GET /api/songs/{song_id}/exports/{kind}` (`pdf | midi | compare_mp3 | backing_plus_mp3 | html`, 加 `?download=1` 觸發附件下載)

---

## 5. 4 首基準歌曲與常用指令

### 基準曲目清單 (`data/projects/`)
1. `xiangyang-sen`（*《向陽 x 森》*, `86.3 BPM`, `76` 小節）：含 Bar 8 `RC` 鈸漸強、多段 Half-Time、Bar 33–34 32 分音符雙踏 / Tom 滾奏與 FT 分類驗證。
2. `link-song`（*Slash - Nothing to Say*, `170.2 BPM`, `238` 小節）：~100 BPM 前奏切入 170 BPM 主歌多速轉換、Ride 獨立性、Chorus 四分鈸骨幹與零多餘奇數 16 分反拍。
3. `link-song-fe01a4`（*美秀集團 - 我要你愛*, `148.1 BPM`, `158` 小節）：Disco 反拍 `HO` / `HH` 清理、大量 16 分音符 Tom 過門與 0 Ride 串音。
4. `link-song-b6bbf3`（*hue【爛情歌 Sick Love Song】*, `102.6 BPM`, `154` 小節）：`B5–B148` 恆定拍速零異常、`B53–59` 3-3-3-3-4 Ride + HH、`B61–68` 副歌 Open HH 穩定度、`B141–147` double-time feel Crash Wash 尾奏與 `B148` 第 1 拍 Crash + 過門收尾、`B149` 休止。

### 常用開發與驗證指令
- **執行完整 28 項後端基準 + API 測試**（耗時約 18 秒）：
  ```bash
  cd /Users/po-chengchan/Documents/drum-transcriber/backend
  PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/pytest tests/test_benchmark.py tests/test_api.py -v
  ```
- **前端型別檢查與正式打包**（輸出至 `frontend/dist/`）：
  ```bash
  cd /Users/po-chengchan/Documents/drum-transcriber/frontend
  npx tsc --noEmit && npm run build
  ```
- **跳過分軌重跑指定歌曲（Stage 2–5）**：
  ```bash
  cd /Users/po-chengchan/Documents/drum-transcriber/backend
  PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python - <<'EOF'
  import json
  from pathlib import Path
  from app.pipeline.orchestrator import run_full_pipeline

  pid = "link-song-b6bbf3"
  root = Path("../data/projects")
  meta = json.loads((root / pid / "score.json").read_text())["meta"]
  run_full_pipeline(root / pid / "source.mp3", title=meta["title"], project_id=pid, force_separate=False, projects_root=root)
  EOF
  ```
- **CLI 分析新歌 / 重新匯出**：
  ```bash
  cd /Users/po-chengchan/Documents/drum-transcriber/backend
  PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m app.cli analyze /path/to/song.mp3 --title "Song Title"
  ```

---

## 6. 給後續模型的開發守則與踩坑清單

1. **嚴禁對特定歌曲硬編碼規則**：所有 Stage 2 / Stage 3 的門檻與啟發式必須基於通用聲學/音樂物理（頻帶能量比、衰減斜率、小節內相對參考），修改後務必重跑 **全部 4 首基準曲與 27 項 pytest**，確認未造成跨曲退化。
2. **比對社群譜時先驗證原曲分軌波形**：社群鼓譜（如 Songsterr）常會簡化或省略實際演奏（例如《爛情歌》`B53–59` 實錄有 3-3-3-3-4 Ride + HH、`B93–98` 實錄有切分 16 分 HH、`B148` 最後四顆實錄為小鼓而非 T1）。判別誤抓前務必檢視 `stems/*.wav` 的 16 分音符槽位峰值與 `ADTOF` 輸出，再決定修演算法還是保留真實採譜。
3. **音訊同步請用 2ms RMS 起音瞬態交叉相關，不要用 `librosa.onset_strength`**：真實錄音鼓組音色（如 AVL Small/Kick 起音較飽滿）經 46ms STFT `onset_strength` 測得會產生約 15–18ms 的群延遲假象；直接用 `stems/kick + stems/snare` 與 `drums_synth.wav` 做 2ms 分塊微分 RMS 交叉相關才是真正的波形起音對齊誤差。
4. **FastAPI 靜態路由順序不可亂調**：`songs.py` 中的 `@router.get("/drum-kits")` 必須定義於 `@router.get("/{song_id}")` **之前**，否則 `"drum-kits"` 會被當成 `song_id` 吃掉回傳 400/404。
5. **16GB Apple Silicon 記憶體防護**：`job_manager.py` 故意設為 `ThreadPoolExecutor(max_workers=1)` 且 Stage 1/2 完會顯式 `_release_mps()`；切勿任意併發多支分軌任務或把 ADTOF 移至 MPS，以免 MPS Cache 擠爆或變慢。
6. **未來可優化方向（非 bug，屬進階打磨）**：
   - `stage2_structure.py` 在 `BeatThis` 於少數多速曲的前奏/間奏過度期仍有局部細微拍長浮動（可考慮以滑動視窗局域中位數做分段 Viterbi，而非全域二分法）。
   - `stage3_transcribe.py` 目前 `B117 / B142` 等極個別切分小節仍有 1 拍誤判為 32 分音符或少數高強 Crash 伴隨 `SG` 鬼音，可在保有現有高召回率前提下持續微調鬼音與鄰近音門檻。
