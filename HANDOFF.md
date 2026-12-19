# DrumForge AI 交接

## 啟動與資料

- 本機完整版用 [localhost:8000](http://localhost:8000/)。先查 [服務狀態](http://127.0.0.1:8000/api/health)，未啟動時在專案根目錄執行 `./start.sh`。開發模式 `./start.sh --dev` 也會占用 8000。
- [Render Demo](https://drumforge-ai-demo.onrender.com/) 只提供靜態示範。驗證採譜、真實音軌和匯出時使用本機隔離副本。
- `data/projects/` 含曲庫、音檔、`score.json`、歷版 `.score-editions/` 和匯出檔。更新前備份，更新後核對檔案與播放清單。私人音檔、鼓譜留在本機。
- 測試時將 `DRUM_PROJECTS_DIR` 和 `DRUM_DATA_DIR` 分別指向隔離曲庫和暫存資料目錄。服務啟動會恢復未完成任務，重啟前查 [任務佇列](http://127.0.0.1:8000/api/jobs)。

## 外接 SSD 與發布

- 正式機在內接的 `data/ssd.json` 記錄磁碟掛載點、儲存根目錄與卷宗識別碼。保留 `data/projects`、`data/benchmarks`、`data/closed_loop`、`model_cache`、`experiments` 五條連結。離線時 API 回 503，接回原磁碟後重新連線。不要用空目錄替代斷掉的連結。
- `datasets/` 永久保存配對音訊、標註、資料庫和分組，`backups/` 保存發布前的完整曲庫與 SHA-256。兩者不可當作暫存清理。同碟複製只能防止誤改，硬碟故障仍需另一份異地備份。`work/` 放實驗，`staging/` 放隔離曲庫。確認是否仍有唯一成果或待回復版本後再清理。
- 從正式 repo 的 `backend/` 執行下列命令。只有首次建立設定時才需要 `.venv/bin/python -m tools.ssd_release bind --root "$SSD"`，其中 `SSD` 指向外接 APFS 上已存在的儲存根目錄。

```sh
PY=.venv/bin/python
SSD=$("$PY" -c 'import json;print(json.load(open("../data/ssd.json"))["root"])')
"$PY" -m tools.ssd_release backup
STAGE=$("$PY" -m tools.ssd_release stage)
# 測試程序單獨設定 DRUM_PROJECTS_DIR="$STAGE/projects" 和 DRUM_DATA_DIR="$STAGE/jobs"
# 逐曲驗收後封存校驗值。verify 只檢查結構與檔案，準確度須另驗。
"$PY" -m tools.ssd_release verify --stage "$STAGE"
# 確認任務閒置並停止正式服務，保留上述變數，再執行發布
"$PY" -m tools.ssd_release publish --stage "$STAGE"
```

發布前自動備份，正式曲庫有異動時停止。交換兩個實體目錄，原連結保持不變，舊版留在該次 staging。交換後檢查失敗會嘗試換回。重啟後核對 API 與曲庫。要重建配對資料時使用新的空目錄，原始資料只供本機評測。

```sh
DB="$SSD/datasets/mdb-drums"
RUN=$(mktemp -d "$SSD/work/eval-XXXXXXXX")
# 只有資料遺失時才執行重建，SPLIT 指向保存的 23 組配對 CSV
# "$PY" -m tools.restore_mdb "$SSD/datasets/new-mdb" "$SPLIT"
# 只在工作副本寫快取。沒有預先計算的分軌時，評測器會自行重建。
if [ -d "$DB/takes" ]; then cp -cRp "$DB/takes" "$RUN/takes"; fi
"$PY" -m tools.paired_eval --dataset "$DB" --takes "$RUN/takes" \
  --output "$RUN/results" --data-dir ../data
```

## 定位問題

| 情境 | 先看哪裡 |
|---|---|
| 漏音、鼓件分類、變速 | [採譜管線](backend/app/pipeline/) 的 `stage2_structure.py`、`stage3_transcribe.py`、`recovery.py`、`nuance.py`、`tempo.py`。用獨立人工標註比較漏抓及誤抓，分開記錄各鼓件。 |
| 儲存、版本、匯出 | [歌曲 API](backend/app/api/songs.py) 的 `ETag`、`If-Match` 和 `X-Export-Status`。人工修正見 [本機學習](backend/app/api/correction_learning.py)。 |
| 播放等待、Click、循環 | [播放器](frontend/src/components/MultiTrackPlayer.tsx) 在 Click 有聲時以同一個 AudioContext 排程。載入看 `DecodeCache.ts`，音軌看 `clockTrack.ts`，節拍看 `clickSchedule.ts`。 |
| 現場演出 | [演出模式](frontend/src/stage/) 提供離線讀譜和分流模擬。外場與耳機分流仍需在目標裝置、介面和控台逐路錄回及彩排。 |

## 驗收

- 前端在 `frontend/` 執行 `npm run test:unit`、`npm run test:e2e`。可用 `CHROME_BIN` 指定 Chrome。完整版與 Demo 分別用 `npm run build`、`npm run build:demo`，兩者預設都會寫入 `dist/`，請分開建置。
- 後端在 `backend/` 執行 `.venv/bin/python -m pytest -q tests/test_workspace_isolated.py tests/test_timing_synthetic.py tests/test_tempo.py`。基準曲另見 `data/benchmarks/`。
- 播放分別量首次出聲、續播、跳小節和 Click 相對原曲的起音差。涵蓋預備拍、變速及 A–B 循環。瀏覽器排程、數位輸出與耳機實聽分開回報。
