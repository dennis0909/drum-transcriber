# 鼓採譜 pipeline 實測比較：現有 fusion vs ADTOF 直跑 vs ADT_STR（以人工譜評分）

更新：2026-12-13。實驗程式在 `experiments/adt_benchmark/`（分支 `exp/adt-benchmark`），不改 pipeline 預設行為。
- 主體（第 2–4 節）：以 Songsterr 人工鼓譜評分 hue《爛情歌》與 Slash《Nothing to Say》，算的是**真正的 P/R/F**（±50ms）。
- 附錄 A：12/12 用「ADTOF 跑原始鼓軌」當銀標的《向陽 x 森》分析。
- 數字來源：表格由 `make_report.py` 從 `out/ref_results.json`、`out/reference_alignment.json`、`out/fusion_only_false_visual.json` 等結果檔產生。
- 參考檔：`reference_tabs/`，僅供個人非商業使用，不進 git、不散佈。

## 0. 摘要

- **兩首歌結論不同：**
  - hue：fusion（A）和 ADTOF 直跑混音（B）幾乎一樣，macro-F1 0.775 vs 0.778；fusion 精確率較高（0.82 vs 0.78）。
  - Slash：B 明顯較好，0.771 vs 0.675；fusion 精確率也較低（0.77 vs 0.83）。
- **最大的落差來自 ADTOF 吃什麼，不是 fusion 規則：**
  - Slash 上 ADTOF 跑 Demucs 鼓軌（C）只有 0.624，跑混音（B）是 0.771。
  - fusion 在自己的輸入上其實有改善（Cp 0.633 → A 0.675）。
- **fusion 比 B 多出來的音，只有約四成在參考譜裡**（hue 51/129、Slash 184/492），**錯法兩首不同：**
  - 有效的部分：fusion 刪掉的音大多本來就是錯的；大鼓（Slash 召回 0.92 vs B 0.84）和奏法標籤有用。
  - hue：抽樣 20 個「fusion 獨有、參考譜沒有」的音，17 個頻譜上沒有起音（鬼音、安靜段的 hat、桶鼓餘音）。
  - Slash：15 個是類別標錯（Crash 寫成開鈸、小鼓被改道成桶鼓），真正的假音只有 1 個。
- **奏法：**
  - hi-hat 開/閉在兩首分別對 341/390、291/344；錯的幾乎都是閉鈸被寫成開鈸。
  - Ride vs Crash 對 105/105、93/126（Slash 的錯多半是「第二片 Crash」被記成 CR）。
  - 桶鼓高低只對約一半。
  - 參考譜沒有鬼音或重音記號，所以 SG/SR 無法評估。
- **混合版 H**（大鼓用 fusion、其餘用 B）：hue 0.780、Slash 0.781，兩首都是最高。
- **建議：** 改成 ADTOF 跑混音決定「哪一類鼓」，fusion 只負責大鼓時間和奏法標籤。但要先處理 B 在《向陽 x 森》上把 hat 判成鈸的問題（附錄 A）。細節見第 3 節。
- **ADT_STR：** 兩首都明顯較差（hue 0.519、Slash 0.466）。MuScriptor 沒有測（權重要申請）。

## 1. Pipeline 現況（以程式碼為準）

| 項目 | 實際情況 | 位置 |
|---|---|---|
| 混音分離 | Demucs `htdemucs_ft` → drums + no_drums | `backend/app/pipeline/stage1_separate.py:21` |
| 鼓六軌 | `MDX23C-DrumSep-aufr33-jarredou` → kick/snare/toms/hh/ride/crash | `stage1_separate.py:22` |
| 抓拍 | CPJKU beat_this `final0`（Audio2Frames） | `backend/app/pipeline/stage2_structure.py:888` |
| **ADTOF 的輸入** | **`stems["drums"]`＝Demucs 鼓軌**（掛原始鼓軌時是原始鼓軌），不是混音 | `stage3_transcribe.py:2825` |
| ADTOF 執行 | ADTOF-pytorch Frame_RNN，套件內建權重，固定跑 CPU | `adtof_adapter.py:162` |
| ADTOF 門檻 | **專案值** BD .22 / SD .22 / TT .28 / HH .21 / CY .24（官方 `FRAME_RNN_THRESHOLDS` 為 .22/.24/.32/.22/.30），另加每類最小間隔去重（BD 65ms、SD 55、HH 55、TT 60、CY 95ms） | `adtof_adapter.py:21`、`:29` |
| 奏法種類 | 實際 15 種：BD SD SR SG T1 T2 FT HH HO HF RD **RB** CR **CR2** RC（比你列的多 Ride Bell 與第二片 Crash） | `frontend/src/types/score.ts:1` |

**Fusion 規則（誰決定什麼）：**
- **ADTOF 決定「是不是這一類鼓」；分軌負責時間點和奏法：**
  - 每個 ADTOF peak 要在對應分軌有足夠峰值才收。
  - 時間點對齊到分軌起音：大鼓對齊踏板敲擊聲頻帶（`stage3_transcribe.py:1208`），小鼓 `:1281`，鈸 `:1672`。
- **只在分軌偵測到、ADTOF 沒出峰的音（救援），需要該類 ADTOF 分數過低門檻：** BD ≥ .06、TT ≥ .10、鈸 ≥ .06（`:33`、`:1218`、`:1462`）。小鼓若夠響則不設門檻。
- **去殘響：** `_suppress_decay_echoes` 移除殘響造成的再觸發（`:1250`、`:1300`、`:1479`）。
- **各奏法怎麼決定：**
  - SR / SD / SG：看小鼓分軌峰值相對全曲中位數（`:1343`）。
  - 桶鼓 T1 / T2 / FT：依音高用 KMeans 分群（`:1498`）。
  - HH / HO / HF：看 hh 分軌的衰減長度（`:2014`）。
  - Crash：要 ADTOF CY ≥ .12，或相對路徑 CY ≥ .15 且 ≥ .25×HH（`:1997`、`:2003`）。
  - 之後再過「其實是 HH 的 Crash」（`:2052`）和「Crash 延音中的再敲擊」（`:2054`，只在原始鼓軌模式）。
- **量化：** 量化到 16 分音符；某拍有 3 個以上清楚的時間點時改三連音或六連音，快速同鼓連打改 32 分音符（`:924`–`:983`）。

## 2. 人工參考譜評分（hue《爛情歌》、Slash《Nothing to Say》）

### 2.1 參考檔與對齊

| | hue《爛情歌》 | Slash《Nothing to Say》 |
|---|---|---|
| 參考檔 | Songsterr s736916，rev 2026-11-09，MIDI 第 0 軌（另有 .gp） | Songsterr s1471116（Right version），rev 2025-05-14，MIDI 第 3 軌（另有 .gp） |
| 鼓音數 / 小節 | 1983 / 149（第 5 小節起） | 2164 / 211 |
| 譜長 vs 我們的音訊 | 349.51s vs 358.29s（MV 有片頭片尾） | 323.1s vs 328.57s |
| 對齊 | 時間 × 1.0 + 0.325s；每 10 秒局部修正 -6.0～0.0ms | 時間 × 0.9996 + 3.59s；局部修正 -52.0～22.0ms |
| 驗證：±25ms 內有分軌起音（對照組：平移 100ms） | 大鼓 56%（3%）、小鼓 86%（1%） | 大鼓 60%（12%）、小鼓 88%（9%） |
| GH chart | 不存在 | 沒有放進資料夾（`reference_tabs/` 和 `~/Downloads` 都找不到），未使用 |

**對齊方法**（`reference.py`）：
- 用 DrumSep 大鼓、小鼓分軌的 2ms RMS 起音對時，沒有用任何採譜模型的輸出，也沒有用 `librosa.onset_strength`。
- 第一版對齊用三個頻帶的起音曲線，結果錯了（被 hi-hat 帶偏，F1 全部只有 0.1–0.3），已經捨棄。
- 二次確認：所有變體對參考譜的命中數，都在平移 0ms 附近最高（`ref_results.json` → `alignment_check`）。
- 評分範圍只限參考譜有鼓的區間（hue [9.35, 345.33]、Slash [3.29, 312.42] 秒）。

### 2.2 逐類 P/R/F（±50ms，最近的先配，一對一）

**hue《爛情歌》**（參考譜：kick 590、snare 372、tom 230、hat 648、cymbal 143）

| 變體 | 全部 P | 全部 R | macro-F1 (5類) | macro-F1 (hat+鈸合併) | kick P/R/F | snare P/R/F | tom P/R/F | hat P/R/F | cymbal P/R/F |
|---|---:|---:|---:|---:|---|---|---|---|---|
| A fusion（現有，量化前時間） | 0.82 | 0.80 | **0.775** | 0.859 | 0.99/0.98/0.98 | 0.84/0.89/0.86 | 0.82/0.78/0.80 | 0.82/0.60/0.69 | 0.42/0.73/0.53 |
| A fusion（量化後，app 實際播放） | 0.82 | 0.80 | **0.775** | 0.857 | 0.99/0.98/0.99 | 0.83/0.88/0.86 | 0.82/0.78/0.80 | 0.82/0.60/0.69 | 0.42/0.74/0.54 |
| B ADTOF×混音 | 0.78 | 0.84 | **0.778** | 0.872 | 0.99/0.96/0.98 | 0.84/0.87/0.86 | 0.78/0.83/0.81 | 0.80/0.70/0.75 | 0.34/0.92/0.50 |
| C ADTOF×Demucs 鼓軌（官方門檻） | 0.78 | 0.81 | **0.765** | 0.859 | 0.99/0.98/0.98 | 0.82/0.88/0.85 | 0.79/0.81/0.80 | 0.83/0.61/0.71 | 0.33/0.88/0.48 |
| Cp ADTOF×鼓軌（專案門檻，fusion 的輸入） | 0.77 | 0.82 | **0.760** | 0.857 | 0.99/0.98/0.98 | 0.82/0.88/0.85 | 0.76/0.83/0.80 | 0.82/0.62/0.71 | 0.31/0.89/0.46 |
| H 混合：fusion 的大鼓＋B 的其餘類別 | 0.78 | 0.85 | **0.780** | 0.873 | 0.99/0.98/0.98 | 0.84/0.87/0.86 | 0.78/0.83/0.81 | 0.80/0.70/0.75 | 0.34/0.92/0.50 |
| D ADT_STR τ0.8×鼓軌 | 0.62 | 0.68 | **0.519** | 0.667 | 0.81/0.97/0.89 | 0.80/0.87/0.83 | 0.29/0.50/0.37 | 0.51/0.51/0.51 | 0.00/0.00/0.00 |
| D' ADT_STR τ0.8×混音 | 0.41 | 0.56 | **0.421** | 0.519 | 0.77/0.82/0.80 | 0.48/0.63/0.54 | 0.09/0.35/0.14 | 0.57/0.44/0.50 | 0.13/0.13/0.13 |

**Slash《Nothing to Say》**（參考譜：kick 743、snare 500、tom 97、hat 479、cymbal 345）

| 變體 | 全部 P | 全部 R | macro-F1 (5類) | macro-F1 (hat+鈸合併) | kick P/R/F | snare P/R/F | tom P/R/F | hat P/R/F | cymbal P/R/F |
|---|---:|---:|---:|---:|---|---|---|---|---|
| A fusion（現有，量化前時間） | 0.77 | 0.74 | **0.675** | 0.763 | 0.85/0.92/0.89 | 0.96/0.77/0.85 | 0.36/0.61/0.46 | 0.62/0.72/0.67 | 0.86/0.36/0.51 |
| A fusion（量化後，app 實際播放） | 0.77 | 0.73 | **0.671** | 0.760 | 0.85/0.92/0.88 | 0.96/0.77/0.86 | 0.36/0.60/0.45 | 0.62/0.71/0.66 | 0.85/0.36/0.51 |
| B ADTOF×混音 | 0.83 | 0.79 | **0.771** | 0.797 | 0.83/0.84/0.83 | 0.96/0.86/0.91 | 0.62/0.59/0.60 | 0.83/0.65/0.73 | 0.73/0.84/0.78 |
| C ADTOF×Demucs 鼓軌（官方門檻） | 0.75 | 0.69 | **0.624** | 0.701 | 0.86/0.92/0.89 | 0.99/0.70/0.82 | 0.24/0.56/0.34 | 0.59/0.58/0.59 | 0.87/0.34/0.49 |
| Cp ADTOF×鼓軌（專案門檻，fusion 的輸入） | 0.73 | 0.70 | **0.633** | 0.700 | 0.86/0.92/0.89 | 0.99/0.71/0.83 | 0.20/0.60/0.30 | 0.59/0.60/0.60 | 0.85/0.41/0.55 |
| H 混合：fusion 的大鼓＋B 的其餘類別 | 0.84 | 0.82 | **0.781** | 0.810 | 0.85/0.92/0.89 | 0.96/0.86/0.91 | 0.62/0.59/0.60 | 0.83/0.65/0.73 | 0.73/0.84/0.78 |
| D ADT_STR τ0.8×鼓軌 | 0.59 | 0.62 | **0.466** | 0.613 | 0.81/0.91/0.86 | 0.96/0.80/0.87 | 0.12/0.46/0.18 | 0.34/0.44/0.39 | 0.42/0.01/0.03 |
| D' ADT_STR τ0.8×混音 | 0.35 | 0.42 | **0.353** | 0.417 | 0.72/0.54/0.61 | 0.57/0.36/0.44 | 0.03/0.26/0.06 | 0.36/0.48/0.41 | 0.23/0.25/0.23 |

容許度改成 ±30ms 時排名不變（`scores_tol30`）。

### 2.3 fusion 有沒有多加假音？（全部清點，不是抽樣）

**hue《爛情歌》**

| 類別 | A 有、B 沒有 | 其中參考譜有 | B 有、A 沒有 | 其中參考譜有 | A 有、Cp 沒有（fusion 加的） | 其中參考譜有 | Cp 有、A 沒有（fusion 刪的） | 其中參考譜有 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| kick | 13 | 11 | 1 | 1 | 5 | 3 | 0 | 0 |
| snare | 38 | 13 | 30 | 8 | 4 | 3 | 7 | 1 |
| tom | 24 | 8 | 50 | 20 | 4 | 2 | 37 | 15 |
| hat | 43 | 16 | 135 | 83 | 39 | 16 | 47 | 27 |
| cymbal | 11 | 3 | 146 | 30 | 4 | 1 | 157 | 23 |
| **合計** | **129** | **51** | **362** | **142** | **56** | **25** | **248** | **66** |

**Slash《Nothing to Say》**

| 類別 | A 有、B 沒有 | 其中參考譜有 | B 有、A 沒有 | 其中參考譜有 | A 有、Cp 沒有（fusion 加的） | 其中參考譜有 | Cp 有、A 沒有（fusion 刪的） | 其中參考譜有 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| kick | 88 | 76 | 40 | 17 | 14 | 7 | 11 | 6 |
| snare | 27 | 16 | 73 | 60 | 42 | 30 | 3 | 2 |
| tom | 95 | 13 | 25 | 11 | 14 | 7 | 136 | 7 |
| hat | 246 | 56 | 62 | 20 | 132 | 58 | 71 | 4 |
| cymbal | 36 | 23 | 283 | 185 | 44 | 32 | 61 | 45 |
| **合計** | **492** | **184** | **483** | **293** | **246** | **134** | **282** | **64** |

**讀法：**
- **A 對 B：**
  - hue：fusion 獨有的音有 51/129 個在參考譜裡；B 獨有的是 142/362 個。比例差不多。
  - Slash：fusion 獨有的只有 184/492 對；B 獨有的有 293/483 對，B 明顯較好。
- **fusion 相對它自己的輸入（Cp）：**
  - 加上去的音：約一半是真的（hue 25/56，Slash 134/246）。
  - 刪掉的音：大多本來就是錯的，刪掉的裡面真的只有 hue 66/248、Slash 64/282。
  - 所以 fusion 的「刪」有用，「加」的品質普通。

### 2.4 抽樣：fusion 獨有、參考譜也沒有的音，到底是什麼？

- **抽樣方式：** 每首從「A 有、B 沒有、參考譜同類也沒有」的音裡隨機抽 20 個（seed 7）。
- **判斷方式：** 畫出 Demucs 鼓軌 ±250ms 的頻譜，標上參考譜的音（綠色＝同類、灰色＝其他類），由我目視判斷（推測）。
- **頻譜圖：** `out/<歌>/fusion_only_false_sheet.png`。
- **結果：**
  - hue：{'wrong_class': 3, 'false': 17}
  - Slash：{'wrong_class': 15, 'tab_missing': 2, 'uncertain': 2, 'false': 1}
- **`wrong_class` 的意思：** 那個時間點確實有鼓，參考譜也有，只是類別不同，例如 fusion 寫開鈸、譜上是 Crash。

**hue《爛情歌》**

| # | 秒 | 類別 | 判定 | 說明 |
|---:|---:|---|---|---|
| 1 | 82.744 | kick | wrong_class | tab: tom; no clear kick onset |
| 2 | 126.841 | hat | false | quiet passage, no onset |
| 3 | 132.409 | hat | false | hat wash, no onset |
| 4 | 133.856 | hat | false | no onset |
| 5 | 161.532 | cymbal | false? | kick at marker per tab; ride not visible |
| 6 | 164.454 | snare | false | ghost from bleed, no onset |
| 7 | 166.19 | cymbal | false? | kick at marker per tab; ride doubtful |
| 8 | 169.116 | snare | false | ghost, no onset |
| 9 | 205.424 | snare | false | ghost, no onset |
| 10 | 222.061 | hat | false | no onset |
| 11 | 222.645 | hat | false | no onset |
| 12 | 244.214 | tom | false | tom ringing, no new attack |
| 13 | 244.708 | tom | false | tom ringing |
| 14 | 246.902 | tom | false | no onset |
| 15 | 277.514 | snare | false | ghost, no onset |
| 16 | 277.743 | snare | false | ghost, no onset |
| 17 | 278.329 | hat | false | kick only per tab, no hat onset |
| 18 | 293.62 | cymbal | wrong_class | tab: hat+kick; written as ride |
| 19 | 331.844 | cymbal | false | no onset |
| 20 | 341.088 | hat | wrong_class | tab: crash+kick; written as HO |

**Slash《Nothing to Say》**

| # | 秒 | 類別 | 判定 | 說明 |
|---:|---:|---|---|---|
| 1 | 13.159 | snare | wrong_class | tab: crash+kick at drum entry; written as snare |
| 2 | 87.658 | tom | wrong_class | tab: snare; rerouted to tom |
| 3 | 97.978 | hat | wrong_class | tab: crash+kick; written as HO |
| 4 | 99.033 | hat | wrong_class | tab: crash+snare; written as HO |
| 5 | 102.2 | hat | wrong_class | tab: crash+kick; written as HO |
| 6 | 108.928 | hat | wrong_class | tab: crash+snare; written as HO |
| 7 | 114.225 | tom | wrong_class | tab: snare; rerouted to tom |
| 8 | 130.798 | tom | wrong_class | tab: hat+snare; written as tom |
| 9 | 171.311 | hat | tab_missing? | onset ~+20 ms, tab has nothing |
| 10 | 177.735 | hat | wrong_class | tab: crash+kick; written as HO |
| 11 | 200.84 | tom | wrong_class | tab: snare; rerouted to tom |
| 12 | 223.425 | hat | uncertain | tab: kick+snare; hat not visible |
| 13 | 229.259 | hat | wrong_class | tab: crash+kick; written as HO |
| 14 | 240.879 | hat | wrong_class | tab: crash+snare; written as HO |
| 15 | 241.248 | hat | wrong_class | tab: crash+snare; written as HO |
| 16 | 272.621 | hat | wrong_class | tab: crash+snare; written as HO |
| 17 | 278.291 | hat | wrong_class | tab: crash+snare; written as HO |
| 18 | 279.237 | kick | tab_missing? | kick-stem burst at marker; tab: crash+snare |
| 19 | 302.352 | cymbal | false | ride decay, no onset |
| 20 | 307.026 | hat | uncertain | onset -50 ms is the tab kick |

### 2.5 奏法（A 和參考譜都抓到的同一下）

**hi-hat 開/閉：**
- hue：{'HH->HH': 167, 'HO->HO': 174, 'HH->HO': 47, 'HO->HH': 2}
- Slash：{'HH->HH': 46, 'HO->HO': 245, 'HH->HO': 52, 'HO->HH': 1}

**鈸（Ride/Crash）：**
- hue：{'RD->RD': 28, 'CR->CR': 77}
- Slash：{'CR->CR': 67, 'CR2->CR': 26, 'RD->RD': 26, 'CR->RD': 5, 'CR2->RD': 2}

**桶鼓：**
- hue：{'FT->T2': 68, 'FT->FT': 89, 'T2->T1': 19, 'T2->FT': 3, 'FT->T1': 1}
- Slash：{'FT->T2': 15, 'T2->T2': 13, 'FT->FT': 15, 'T2->T1': 6, 'T1->T2': 1, 'T2->FT': 5, 'FT->T1': 2, 'T1->T1': 2}

**hat 和鈸的大類混淆：**
- A：hue {'ref hat -> A hat': 390, 'ref hat -> A cymbal': 96, 'ref cymbal -> A hat': 5, 'ref cymbal -> A cymbal': 105}；Slash {'ref hat -> A hat': 344, 'ref hat -> A cymbal': 9, 'ref cymbal -> A hat': 176, 'ref cymbal -> A cymbal': 126}
- B：hue {'ref hat -> B hat': 456, 'ref hat -> B cymbal': 150, 'ref cymbal -> B hat': 11, 'ref cymbal -> B cymbal': 132}；Slash {'ref hat -> B hat': 309, 'ref hat -> B cymbal': 76, 'ref cymbal -> B hat': 50, 'ref cymbal -> B cymbal': 289}

觀察：
- **Slash 的鈸被大量寫成 hat：** 參考譜的鈸有 176 次被 A 寫成 hat，B 只有 50 次。這是 Slash 上 fusion 鈸召回只有 0.36 的主因。
- **hue 反過來：** 參考譜的 hat 被寫成鈸，A 96 次、B 150 次。這也是 hue 每種變體鈸精確率都只有 0.33–0.42 的原因。也有一部分可能是社群譜把 Crash 記成 hat，或簡化了。
- **一旦大類對了，細分奏法大致可信：**
  - 開/閉 hat 正確率 85–87%，錯的幾乎都是閉鈸寫成開鈸。
  - Ride/Crash 74–100%。
  - 桶鼓高低只有約一半對，參考譜和我們的桶鼓編號方式也不一定一致。

### 2.6 量化與門檻

- **量化影響：** 量化前後的 macro-F1 只差 +0.000（hue）、+0.004（Slash），影響很小。這兩首的參考譜沒有快於 32 分音符的裝飾音。
- **門檻掃描**（ADTOF activation 每 0.02 一格，對參考譜）：

**hue《爛情歌》**

| 來源 | 類別 | 官方門檻 P/R/F (n) | 最佳門檻 | 最佳 P/R/F (n) |
|---|---|---|---:|---|
| B_mix | kick | 0.99/0.96/0.98 (574) | 0.10 | 0.99/0.97/0.98 (581) |
| B_mix | snare | 0.84/0.87/0.86 (386) | 0.26 | 0.85/0.87/0.86 (381) |
| B_mix | tom | 0.78/0.83/0.81 (245) | 0.36 | 0.84/0.81/0.83 (223) |
| B_mix | hat | 0.80/0.70/0.75 (569) | 0.18 | 0.78/0.73/0.75 (604) |
| B_mix | cymbal | 0.34/0.92/0.50 (386) | 0.58 | 0.45/0.71/0.55 (229) |
| C_stem | kick | 0.99/0.98/0.98 (581) | 0.08 | 0.99/0.98/0.99 (587) |
| C_stem | snare | 0.82/0.88/0.85 (397) | 0.34 | 0.87/0.87/0.87 (371) |
| C_stem | tom | 0.79/0.81/0.80 (235) | 0.36 | 0.84/0.81/0.82 (222) |
| C_stem | hat | 0.83/0.61/0.71 (478) | 0.16 | 0.80/0.65/0.72 (527) |
| C_stem | cymbal | 0.33/0.88/0.48 (380) | 0.52 | 0.39/0.77/0.52 (279) |

**Slash《Nothing to Say》**

| 來源 | 類別 | 官方門檻 P/R/F (n) | 最佳門檻 | 最佳 P/R/F (n) |
|---|---|---|---:|---|
| B_mix | kick | 0.83/0.84/0.83 (751) | 0.06 | 0.79/0.93/0.85 (875) |
| B_mix | snare | 0.96/0.86/0.91 (446) | 0.14 | 0.94/0.89/0.92 (476) |
| B_mix | tom | 0.62/0.59/0.60 (92) | 0.26 | 0.56/0.69/0.62 (120) |
| B_mix | hat | 0.83/0.65/0.73 (370) | 0.08 | 0.73/0.82/0.78 (538) |
| B_mix | cymbal | 0.73/0.84/0.78 (394) | 0.32 | 0.75/0.82/0.79 (378) |
| C_stem | kick | 0.86/0.92/0.89 (796) | 0.14 | 0.85/0.94/0.89 (819) |
| C_stem | snare | 0.99/0.70/0.82 (353) | 0.08 | 0.95/0.80/0.87 (424) |
| C_stem | tom | 0.24/0.56/0.34 (224) | 0.46 | 0.45/0.30/0.36 (64) |
| C_stem | hat | 0.59/0.58/0.59 (475) | 0.14 | 0.53/0.69/0.60 (624) |
| C_stem | cymbal | 0.87/0.34/0.49 (137) | 0.08 | 0.63/0.66/0.65 (362) |

**門檻結論：**
- 大鼓、小鼓、桶鼓的官方門檻已經接近最佳。
- 鈸的最佳門檻兩首方向相反（hue 鼓軌要 0.52，Slash 鼓軌要 0.08），**不能設成一個全域值**。
- Slash 混音上的 hat 降到 0.08 有 +5pp，但 hue 上沒有效果。
- 結論：門檻不是主要的槓桿。

## 3. 結論與建議

1. **fusion 是幫忙還是幫倒忙？**
   - hue：持平。fusion 刪掉 B 的假鈸，精確率較高；但多了鬼音、hat、桶鼓餘音這類假音，漏抓也較多。
   - Slash：幫倒忙，約 −10 分 macro-F1。主因有三：
     - ADTOF 吃的是 Demucs 鼓軌，而不是混音。
     - Crash 被寫成開鈸。
     - 小鼓被改道成桶鼓的規則誤判（Slash 桶鼓精確率 0.36）。
   - fusion 真正有貢獻的地方：大鼓（Slash 召回 +8pp）、刪掉 ADTOF 的錯誤、奏法細分。
2. **改成「ADTOF 跑混音為主、fusion 只負責奏法」的預期：**
   - 用混合版 H 粗估：hue 0.775→0.780，Slash 0.675→0.781。
   - 但附錄 A 的《向陽 x 森》顯示，ADTOF 跑混音會把大量 hat 判成鈸。所以 hat 和鈸的分界應該交給 fusion 的分軌特徵，ADTOF 只決定「這裡有沒有金屬類的音」。hat＋鈸合併後的偵測 F1，B 和 A 的差距在 0.01 以內或更好（《向陽 x 森》銀標 0.76 vs 0.755）：hue 0.84 vs 0.79、Slash 0.85 vs 0.86。
   - 這是推測，要實作後在三首上重新驗證。
3. **門檻：** 不建議改全域值（見 2.6）。
4. **ADT_STR / MuScriptor：** 不整合。ADT_STR 在兩首人工譜上都明顯落後，而且慢約 8–35 倍。

**下一步（依效益排序）：**
1. 在實驗分支做「ADTOF 跑混音偵測、fusion 分奏法」的版本，用這三首（兩首人工譜＋《向陽 x 森》銀標）評分。
2. 修 Crash→開鈸的判定：Slash 上參考譜的鈸有 176 次被寫成 hat。
3. 收緊「小鼓改道成桶鼓」規則：Slash 上 fusion 獨有的桶鼓 95 顆，只有 13 顆是真的。
4. 鬼音和安靜段 hat 的門檻：hue 抽樣的假音主要就是這兩種。
5. 補更多人工譜（Scorpions、Ozzy 等），兩首歌的結論還不夠穩。

## 4. 試聽檔（`exports/benchmark/<歌>/vs_reference/`）

- 每首都有以下檔案，全部用 app 同一套鼓組合成：
  - `REF_songsterr_over_mix.mp3`：社群譜合成的鼓疊在原曲上，用來確認對齊。
  - `<變體>_over_mix.mp3`：各變體的合成鼓疊在原曲上（原曲 −6dB）。
  - `LR_REF-left_vs_<變體>-right.mp3`：左聲道是社群譜、右聲道是該變體。
- 變體：A_fusion_grid、B_adtof_mix、C_adtof_stem、D_adtstr_stem、H_hybrid。
- 社群譜沒有鬼音和重音，所以它的合成鼓聽起來會比較平。

---

# 附錄 A：《向陽 x 森》銀標與 agreement 分析（2026-12-12）

### A.0 當時的摘要

- **ADTOF 吃的不是混音，是 Demucs 鼓軌**（若有掛原始鼓軌則是原始鼓軌）；門檻也不是官方值。你給的現況描述在這兩點與程式不符。
- **大鼓、小鼓：** fusion 沒有降低 precision。對銀標 R，A 0.95/0.94 vs B 0.96/0.94；A 比 B 多出來的大鼓/小鼓/桶鼓，抽樣目視幾乎都是真的（xiangyang 7/7、link-song 12/15，另 3 不確定）。
- **最大的誤差在 hi-hat 和鈸，原因有兩種：**
  - ADTOF 直接跑混音時，會把大量 hat 判成鈸（xiangyang 有 233 顆 R 的 hat 被 B 標成鈸），所以 B 的 hat/cymbal F1 很差。
  - fusion 在開鈸持續響的段落會多出假 hat（xiangyang 抽 13 顆 A 獨有的 hat/鈸，目視 9 顆看不到起音，推測為假）。
- **hat 和鈸合併成一類看「有沒有抓到」時，三種做法幾乎一樣：** 對 R 的 F1 是 A 0.76、B 0.76、C 0.77。差別在分類，不在偵測。
- **ADT_STR τ0.8 不值得整合：** 在這兩首歌的 Demucs 鼓軌上，小鼓漏掉約六成（對 R 召回 0.37），幾乎不輸出鈸，也比 ADTOF 慢約 8–35 倍。MuScriptor 因為權重需要 HuggingFace 登入申請，本機沒有登入，所以跳過。


### A.2. 方法

| 模式 | 內容 | 產出 |
|---|---|---|
| A | 既有產出 `data/benchmarks/<歌>/score.json`（以混音分離的 Demucs 鼓軌採譜，pipeline rev 63135f6b8655），不重跑。時間用 fusion 對齊後的 `time_sec`；另存量化後版本 | `hits_A_fusion.csv`、`hits_A_fusion_grid.csv` |
| B | ADTOF-pytorch（同一份權重）直接跑 `source.mp3`，官方門檻 | `hits_B_adtof_mix.csv`、`act_B_mix.npy` |
| C | ADTOF 跑 Demucs 鼓軌，官方門檻（activation 直接讀 pipeline 現有快取，不重跑） | `hits_C_adtof_stem.csv` |
| Cp | 同 C，但用專案門檻＋最小間隔去重，等於 fusion 實際收到的輸入 | `hits_C_pipe_adtof_stem_projthr.csv` |
| D | ADT_STR τ=0.8（獨立 venv `.venv-adtstr`，torch 2.8，MPS），分別跑 Demucs 鼓軌和混音 | `hits_D_adtstr_stem.csv`、`hits_D_adtstr_mix.csv` |
| R | **銀標（只有 xiangyang）**：ADTOF 跑使用者提供的原始鼓軌（已對齊混音，時間差 -23ms），官方門檻 | `hits_R_adtof_drumtrack.csv` |

- **歌曲：**
  - xiangyang-sen《向陽 x 森》，86.3 BPM，213 秒，搖滾。
  - link-song《Slash - Nothing to Say (feat. M. Shadows)》，170.2 BPM，329 秒，hard rock / metal，密度高。
- **比對方式：** 只統計有鼓的小節（score 的非 tacet 小節 ±40ms）。逐類一對一配對，容許 ±50ms，最近的先配。
- **R 的偏差（要注意）：**
  - R 和 B、C 是同一個模型，有共同偏差。
  - fusion 的一部分參數（Crash 門檻、原始鼓軌模式）以前就是在這首歌、拿類似的 ADTOF 原始鼓軌參考調出來的，所以 **xiangyang 上 A 對 R 的分數偏樂觀**。
  - link-song 沒有獨立參考，只能拿 D（另一個模型）當弱參考；D 幾乎不輸出鈸，所以鈸那一欄沒有參考價值。
- **授權（僅限個人非商業使用）：**
  - ADTOF 權重：CC BY-NC-SA。
  - ADT_STR 程式與權重：CC BY-SA 4.0（`vendor/ADT_STR/LICENSE`）。
  - MuScriptor 權重：CC BY-NC，需申請，未下載。
  - 第三方程式與權重放在 `vendor/`，不進 git。

### A.3. 結果

#### 3.1 各模式 hit 數（有鼓的小節內）

**xiangyang-sen**（`out/results.json` → `xiangyang-sen.counts`）

| 模式 | kick | snare | tom | hat | cymbal | 合計 |
|---|---:|---:|---:|---:|---:|---:|
| A fusion（現有） | 378 | 214 | 38 | 487 | 38 | 1155 |
| B ADTOF×混音 | 359 | 211 | 47 | 153 | 365 | 1135 |
| C ADTOF×Demucs 鼓軌（官方門檻） | 382 | 204 | 45 | 484 | 7 | 1122 |
| Cp ADTOF×鼓軌（專案門檻＋去重，fusion 的輸入） | 380 | 206 | 55 | 490 | 10 | 1141 |
| D ADT_STR τ0.8×鼓軌 | 390 | 88 | 68 | 464 | 3 | 1013 |
| D' ADT_STR τ0.8×混音 | 321 | 146 | 309 | 288 | 253 | 1317 |
| R ADTOF×原始鼓軌（銀標） | 416 | 219 | 38 | 463 | 59 | 1195 |
| A' fusion×原始鼓軌 | 378 | 217 | 42 | 460 | 60 | 1157 |

**link-song**

| 模式 | kick | snare | tom | hat | cymbal | 合計 |
|---|---:|---:|---:|---:|---:|---:|
| A fusion（現有） | 802 | 400 | 165 | 554 | 147 | 2068 |
| B ADTOF×混音 | 753 | 446 | 97 | 370 | 394 | 2060 |
| C ADTOF×Demucs 鼓軌（官方門檻） | 800 | 353 | 229 | 475 | 137 | 1994 |
| Cp ADTOF×鼓軌（專案門檻＋去重，fusion 的輸入） | 800 | 361 | 290 | 493 | 164 | 2108 |
| D ADT_STR τ0.8×鼓軌 | 847 | 420 | 389 | 612 | 12 | 2280 |
| D' ADT_STR τ0.8×混音 | 545 | 308 | 771 | 623 | 355 | 2602 |

執行時間：
- ADTOF 跑整首混音約 nans / nans（CPU）。
- ADT_STR 鼓軌 36.9s / 70.7s，混音 90.7s / 147.2s（MPS，`out/adtstr_meta.json`）。
- ADT_STR 另輸出鈴鼓（54）與響板（58），未列入：xiangyang 鼓軌 {'54': 115, '58': 1}，link-song 鼓軌 {'58': 15, '54': 150}。

#### 3.2 逐類 agreement（±50ms；格式：共同 / 左方獨有 / 右方獨有）

**xiangyang-sen**

| 對照 | kick | snare | tom | hat | cymbal | hat+cymbal 合併 |
|---|---|---|---|---|---|---|
| A~B | 358 / 20 / 1 | 202 / 12 / 9 | 31 / 7 / 16 | 139 / 348 / 14 | 34 / 4 / 331 | 423 / 102 / 95 |
| C~B | 358 / 24 / 1 | 194 / 10 / 17 | 29 / 16 / 18 | 143 / 341 / 10 | 7 / 0 / 358 | 410 / 81 / 108 |
| A~C | 376 / 2 / 6 | 200 / 14 / 4 | 31 / 7 / 14 | 447 / 40 / 37 | 7 / 31 / 0 | 482 / 43 / 9 |
| A~Cp | 375 / 3 / 5 | 202 / 12 / 4 | 33 / 5 / 22 | 452 / 35 / 38 | 10 / 28 / 0 | 487 / 38 / 13 |
| D_stem~B | 352 / 38 / 7 | 85 / 3 / 126 | 21 / 47 / 26 | 110 / 354 / 43 | 3 / 0 / 362 | 300 / 167 / 218 |
| D_stem~C | 371 / 19 / 11 | 83 / 5 / 121 | 23 / 45 / 22 | 307 / 157 / 177 | 0 / 3 / 7 | 308 / 159 / 183 |

**link-song**

| 對照 | kick | snare | tom | hat | cymbal | hat+cymbal 合併 |
|---|---|---|---|---|---|---|
| A~B | 712 / 90 / 41 | 373 / 27 / 73 | 70 / 95 / 27 | 308 / 246 / 62 | 111 / 36 / 283 | 634 / 67 / 130 |
| C~B | 714 / 86 / 39 | 344 / 9 / 102 | 70 / 159 / 27 | 294 / 181 / 76 | 131 / 6 / 263 | 545 / 67 / 219 |
| A~C | 788 / 14 / 12 | 350 / 50 / 3 | 139 / 26 / 90 | 407 / 147 / 68 | 90 / 57 / 47 | 566 / 135 / 46 |
| A~Cp | 788 / 14 / 12 | 358 / 42 / 3 | 151 / 14 / 139 | 422 / 132 / 71 | 103 / 44 / 61 | 596 / 105 / 61 |
| D_stem~B | 704 / 143 / 49 | 381 / 39 / 65 | 49 / 340 / 48 | 183 / 429 / 187 | 7 / 5 / 387 | 375 / 249 / 389 |
| D_stem~C | 763 / 84 / 37 | 316 / 104 / 37 | 95 / 294 / 134 | 254 / 358 / 221 | 1 / 11 / 136 | 328 / 296 / 284 |

**hat / 鈸分類混淆**（兩邊都抓到、但標的類別不同；`metal_label_confusion`）：
- xiangyang：A~B {'cymbal->cymbal': 34, 'hat->cymbal': 278, 'hat->hat': 110, 'cymbal->hat': 1}；B~R {'cymbal->cymbal': 48, 'cymbal->hat': 233, 'hat->hat': 113, 'hat->cymbal': 1}；A~R {'cymbal->cymbal': 14, 'hat->hat': 332, 'hat->cymbal': 32, 'cymbal->hat': 17}
- link-song：A~B {'hat->cymbal': 226, 'cymbal->cymbal': 111, 'hat->hat': 270, 'cymbal->hat': 27}；C~B {'cymbal->cymbal': 130, 'hat->hat': 251, 'hat->cymbal': 161, 'cymbal->hat': 3}

讀法：「A~Cp」是 fusion 相對於它實際收到的 ADTOF peak，加了多少（左方獨有）、刪了多少（右方獨有）：
- 大鼓：幾乎原樣通過。
- 小鼓：多半是補上的。
- 桶鼓：link-song 刪掉 139 顆 ADTOF 桶鼓。
- hat：link-song 補了 132 顆。

#### 3.3 對銀標 R 的 P/R/F（只有 xiangyang；有偏差，見第 2 節）

| 模式 | kick | snare | tom | hat | cymbal | hat+cymbal | macro-F1(5類) |
|---|---|---|---|---|---|---|---:|
| A fusion（現有） | 0.95/0.86/0.90 | 0.94/0.91/0.92 | 0.66/0.66/0.66 | 0.72/0.76/0.74 | 0.45/0.29/0.35 | 0.75/0.76/0.76 | 0.715 |
| B ADTOF×混音 | 0.96/0.83/0.89 | 0.94/0.90/0.92 | 0.57/0.71/0.64 | 0.92/0.30/0.46 | 0.13/0.81/0.23 | 0.76/0.76/0.76 | 0.626 |
| C ADTOF×Demucs 鼓軌（官方門檻） | 0.93/0.85/0.89 | 0.94/0.87/0.90 | 0.53/0.63/0.58 | 0.76/0.80/0.78 | 0.57/0.07/0.12 | 0.79/0.75/0.77 | 0.653 |
| Cp ADTOF×鼓軌（專案門檻＋去重，fusion 的輸入） | 0.93/0.85/0.88 | 0.94/0.88/0.91 | 0.49/0.71/0.58 | 0.75/0.80/0.77 | 0.60/0.10/0.17 | 0.79/0.75/0.77 | 0.664 |
| D ADT_STR τ0.8×鼓軌 | 0.89/0.83/0.86 | 0.93/0.37/0.53 | 0.27/0.47/0.34 | 0.60/0.60/0.60 | 0.67/0.03/0.07 | 0.63/0.56/0.59 | 0.480 |
| D' ADT_STR τ0.8×混音 | 0.83/0.64/0.73 | 0.51/0.34/0.41 | 0.04/0.32/0.07 | 0.65/0.40/0.49 | 0.07/0.29/0.11 | 0.53/0.55/0.54 | 0.361 |
| A' fusion×原始鼓軌 | 0.98/0.89/0.93 | 0.96/0.95/0.96 | 0.74/0.82/0.78 | 0.91/0.90/0.91 | 0.80/0.81/0.81 | 0.92/0.92/0.92 | 0.875 |

對弱參考 D（ADT_STR 鼓軌）的結果放在 `results.json` → `vs_ref.D_stem`。D 的小鼓召回只有 0.37、幾乎沒有鈸，不適合當主要依據，所以不列表。

#### 3.4 A 獨有 hit 抽樣檢查（相對 B，hat 與鈸合併成一類）

- **抽樣方式：** 依類別比例分層，隨機抽 20 個（seed 1234）。xiangyang 母體 141（{'kick': 20, 'snare': 12, 'tom': 7, 'metal': 102}），link-song 母體 279（{'kick': 90, 'snare': 27, 'tom': 95, 'metal': 67}）。
- **自動判定：**
  - xiangyang 用「原始鼓軌」的六軌分軌（與混音無關的獨立音訊）。看該類分軌的起音上升；對照組是隨機選、離任何 hit 都超過 120ms 的時間點。上升 ≥ 對照組 p95，或 R 在該處 ≥ 官方門檻，就判真。
  - link-song 只能用 Demucs→DrumSep 分軌，這正是 fusion 自己用的分軌，所以有循環，可信度較低。
- **目視判定：** 每個點畫出鼓軌 ±250ms 的頻譜和分軌波形（`out/<歌>/sample_sheet.png`），由我逐張判斷。屬於推測。

| 歌 | 鼓（大鼓/小鼓/桶鼓）目視 | hat/鈸 目視 | 自動判定合計 |
|---|---|---|---|
| xiangyang | {'real': 7} | {'false': 9, 'real': 3, 'uncertain': 1} | {'real': 16, 'uncertain': 2, 'false': 2} |
| link-song | {'real': 12, 'uncertain': 3} | {'real': 2, 'false': 2, 'uncertain': 1} | {'real': 11, 'uncertain': 3, 'false': 6} |

- 自動判定和目視不一致，主要在開鈸持續響的 hat：ADTOF 在原始鼓軌上對持續的開鈸也會給 0.2–0.4 的分數，自動規則把這些算成真的。目視只看有沒有新的起音，所以結論以目視為準，但標為推測。
- link-song 被自動判假的 4 顆桶鼓，在桶鼓分軌幾乎無聲，ADTOF 在鼓軌上卻判桶鼓 0.53–0.81。推測是 DrumSep 把桶鼓分進了小鼓軌（已知問題），fusion 再改道回桶鼓；頻譜上有起音，目視列為「真？」或「不確定」。

**xiangyang 明細**

| # | 小節 | 秒 | 類別/奏法 | ADTOF 混音 | ADTOF 鼓軌 | ADTOF 原始鼓軌 | 起音上升 dB（對照 p80/p95） | 自動判定 | 目視判定 |
|---:|---:|---:|---|---:|---:|---:|---|---|---|
| 1 | 14 | 38.466 | hat/HO | 0.27 | 0.31 | 0.33 | 5.0 (4.9/11.1) | real | false no onset at marker; open-hat wash, strokes at -160/+200 ms |
| 2 | 15 | 41.965 | snare/SD | 0.19 | 0.25 | 0.07 | 35.4 (12.8/21.2) | real | real snare attack ~+20 ms |
| 3 | 16 | 45.101 | tom/T2 | 0.74 | 0.77 | 0.37 | 21.8 (25.3/33.1) | real | real tom burst at marker |
| 4 | 25 | 69.7 | hat/HH | 0.27 | 0.43 | 0.43 | 19.1 (4.9/11.1) | real | false no onset; hat stroke +200 ms |
| 5 | 26 | 71.264 | hat/HH | 0.26 | 0.54 | 0.32 | 33.7 (4.9/11.1) | real | real hh spike at marker |
| 6 | 26 | 73.047 | tom/T2 | 0.5 | 0.37 | 0.32 | 51.7 (25.3/33.1) | real | real tom burst |
| 7 | 34 | 93.869 | hat/HH | 0.34 | 0.27 | 0.14 | 4.8 (4.9/11.1) | uncertain | false no onset in hat band |
| 8 | 40 | 110.716 | hat/HH | 0.14 | 0.31 | 0.02 | 1.9 (4.9/11.1) | false | false no onset |
| 9 | 43 | 119.059 | hat/HH | 0.3 | 0.33 | 0.25 | 1.8 (4.9/11.1) | real | uncertain kick line at marker, hat unclear |
| 10 | 46 | 128.948 | hat/HO | 0.36 | 0.41 | 0.36 | 3.5 (4.9/11.1) | real | real line ~-15 ms |
| 11 | 51 | 143.333 | hat/HH | 0.3 | 0.46 | 0.51 | 10.9 (4.9/11.1) | real | false no onset; hh blip +170 ms |
| 12 | 52 | 144.711 | hat/HH | 0.2 | 0.11 | 0.27 | 12.2 (4.9/11.1) | real | false no onset |
| 13 | 56 | 156.441 | hat/HH | 0.18 | 0.21 | 0.25 | 7.8 (4.9/11.1) | real | false no onset |
| 14 | 57 | 157.49 | kick/BD | 0.17 | 0.35 | 0.66 | 68.8 (20.6/27.2) | real | real kick burst |
| 15 | 62 | 173.164 | snare/SD | 0.27 | 0.22 | 0.71 | 42.8 (12.8/21.2) | real | real snare burst |
| 16 | 62 | 173.769 | kick/BD | 0.2 | 0.49 | 0.61 | 22.7 (20.6/27.2) | real | real kick burst |
| 17 | 63 | 174.706 | hat/HH | 0.07 | 0.28 | 0.15 | 2.3 (4.9/11.1) | uncertain | false no onset |
| 18 | 63 | 176.436 | hat/HO | 0.23 | 0.58 | 0.43 | 7.5 (4.9/11.1) | real | real line at marker |
| 19 | 63 | 176.519 | kick/BD | 0.32 | 0.67 | 0.68 | 18.7 (20.6/27.2) | real | real kick burst |
| 20 | 64 | 179.191 | hat/HH | 0.1 | 0.24 | 0.0 | 0.0 (4.9/11.1) | false | false digital silence (drums ended) |

**link-song 明細**

| # | 小節 | 秒 | 類別/奏法 | ADTOF 混音 | ADTOF 鼓軌 | ADTOF 原始鼓軌 | 起音上升 dB（對照 p80/p95） | 自動判定 | 目視判定 |
|---:|---:|---:|---|---:|---:|---:|---|---|---|
| 1 | 25 | 31.002 | snare/SD | 0.08 | 0.0 | – | 129.2 (13.0/31.4) | real | real first hit after silence |
| 2 | 26 | 32.4 | snare/SD | 0.01 | 0.02 | – | 83.8 (13.0/31.4) | real | real first hit after silence |
| 3 | 36 | 46.51 | hat/HO | 0.23 | 0.34 | – | 14.2 (6.5/10.3) | real | real? faint line at marker |
| 4 | 88 | 119.876 | kick/BD | 0.03 | 0.63 | – | 69.5 (21.8/31.4) | real | real kick burst near marker |
| 5 | 115 | 157.709 | tom/T2 | 0.38 | 0.72 | – | 63.0 (28.1/41.7) | real | real tom burst |
| 6 | 134 | 184.779 | hat/HO | 0.4 | 0.24 | – | 7.6 (6.5/10.3) | uncertain | false no line at marker |
| 7 | 141 | 194.674 | hat/HO | 0.06 | 0.35 | – | 9.5 (6.5/10.3) | uncertain | uncertain  |
| 8 | 153 | 211.506 | tom/FT | 0.17 | 0.48 | – | 6.2 (28.1/41.7) | false | real? tom stem starts after marker |
| 9 | 161 | 223.071 | hat/HH | 0.02 | 0.45 | – | 17.2 (6.5/10.3) | real | real line at marker |
| 10 | 165 | 228.527 | cymbal/RD | 0.26 | 0.36 | – | 10.9 (6.9/12.7) | uncertain | false no line at marker |
| 11 | 179 | 247.686 | kick/BD | 0.51 | 0.62 | – | 31.9 (21.8/31.4) | real | real dense kicks, onset at marker |
| 12 | 184 | 255.651 | kick/BD | 0.38 | 0.37 | – | 33.4 (21.8/31.4) | real | real kick activity |
| 13 | 184 | 255.974 | kick/BD | 0.44 | 0.65 | – | 20.8 (21.8/31.4) | false | real line at marker |
| 14 | 189 | 262.757 | tom/T2 | 0.04 | 0.55 | – | 74.3 (28.1/41.7) | real | uncertain no clear line |
| 15 | 193 | 268.046 | tom/T1 | 0.24 | 0.72 | – | 20.0 (28.1/41.7) | false | uncertain rerouted tom? tom stem silent |
| 16 | 197 | 272.999 | kick/BD | 0.12 | 0.61 | – | 73.7 (21.8/31.4) | real | real kick burst |
| 17 | 197 | 273.945 | tom/T1 | 0.28 | 0.71 | – | 9.6 (28.1/41.7) | false | real? line near marker, tom stem faint |
| 18 | 200 | 278.631 | tom/T1 | 0.11 | 0.81 | – | 42.2 (28.1/41.7) | false | uncertain  |
| 19 | 201 | 279.947 | tom/T1 | 0.03 | 0.53 | – | 18.5 (28.1/41.7) | false | real? line at marker |
| 20 | 232 | 319.173 | kick/BD | 0.01 | 0.65 | – | 54.9 (21.8/31.4) | real | real kick burst |

#### 3.5 奏法擴展（A 模式）

**xiangyang 各段落**

| 段落 | HH | HO | HF | RD | CR | RC | SG | SR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A B8-24 | 7 | 85 | 0 | 0 | 9 | 2 | 1 | 2 |
| B B25-50 | 113 | 157 | 0 | 0 | 13 | 0 | 1 | 19 |
| C B51-55 | 14 | 28 | 0 | 0 | 5 | 0 | 4 | 0 |
| D B56-60 | 15 | 27 | 0 | 0 | 4 | 0 | 0 | 0 |
| E B61-65 | 8 | 33 | 0 | 0 | 5 | 0 | 0 | 0 |

**link-song 各段落**

| 段落 | HH | HO | HF | RD | CR | RC | SG | SR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A B3-17 | 0 | 0 | 0 | 0 | 8 | 0 | 0 | 0 |
| B B23-58 | 35 | 83 | 0 | 4 | 10 | 0 | 0 | 24 |
| C B59-80 | 0 | 68 | 0 | 0 | 10 | 0 | 0 | 1 |
| D B81-106 | 13 | 68 | 0 | 3 | 7 | 0 | 0 | 3 |
| E B107-115 | 0 | 32 | 0 | 0 | 1 | 0 | 0 | 1 |
| F B116-131 | 0 | 38 | 0 | 0 | 20 | 0 | 0 | 0 |
| G B132-140 | 0 | 34 | 0 | 0 | 0 | 0 | 0 | 0 |
| H B141-161 | 6 | 64 | 0 | 2 | 6 | 0 | 0 | 0 |
| I B162-169 | 0 | 10 | 0 | 22 | 0 | 0 | 0 | 0 |
| J B170-177 | 1 | 15 | 0 | 8 | 4 | 0 | 0 | 0 |
| K B178-185 | 1 | 29 | 0 | 0 | 0 | 0 | 0 | 0 |
| L B186-206 | 0 | 35 | 0 | 0 | 23 | 0 | 0 | 0 |
| M B207-213 | 0 | 11 | 0 | 0 | 2 | 0 | 0 | 3 |
| N B214-228 | 0 | 11 | 0 | 5 | 12 | 0 | 0 | 2 |

- **Crash 位置：** xiangyang 36 顆中，28 顆在小節第一拍、33 顆在拍點上；link-song 103 顆中，66 顆在小節第一拍、94 顆在拍點上。分佈合理。
- **Ride：** link-song 的 Ride 主要在 I 段（B162–169，22 顆），J、N 段也有少量；這附近也是之前就知道 Ride/HH 容易混淆的地方。
- **開鈸 vs 閉鈸：** 兩首歌 HO 都遠多於 HH。ADT_STR 對同一批 hat 的看法很不同：
  - xiangyang：A 的 HO 被 ADT_STR 標成 HH 118 次、HF 85 次、HO 只有 5 次。
  - link-song：HO→HH 87、HO→HF 81、HO→HO 97。
  - 推測：A 的開鈸判定偏多，特別是 link-song 這種金屬歌，閉鈸才是常態。但 ADT_STR 本身在這些鼓軌上也不可靠，**需要人耳確認**。
- **SG / SR：** xiangyang 的 SR 集中在 B 段（19 顆），SG 很少；無法驗證。

#### 3.6 量化的影響（A：fusion 對齊後的時間 vs 量化後的時間）

| 歌 | 事件數 | 偏移絕對值 p50 / p90 (ms) | 超過 25ms | 超過半個 32 分音符 | 三連音/32分拍數 | 比 0.7×32 分音符還近的同類音對（會被量化吃掉）|
|---|---:|---|---:|---:|---|---|
| xiangyang | 1155 | 4.7 / 12.2 | 1.7% | 1.4% | {'8': 24, '3': 2} | {'B': 1, 'C': 3, 'D_stem': 25, 'R': 55, 'A': 3} |
| link-song | 2068 | 5.6 / 16.5 | 3.6% | 5.4% | {} | {'B': 0, 'C': 0, 'D_stem': 49, 'A': 0} |

- 量化本身的偏移很小，96% 以上的事件不超過 25ms。
- 但原始鼓軌上有 55 組「比 32 分音符還近」的同鼓音對（裝飾音或 flam），A 只留下 3 組。這些都被合併成一顆。ADTOF 在混音或鼓軌上本來就抓不出這種音對（B 1、C 3），所以這是記譜上的取捨，不是 fusion 的錯誤。
- link-song 沒有三連音。xiangyang 有 2 拍三連音、24 拍 32 分音符。

#### 3.7 門檻掃描（ADTOF activation，每 0.02 一格；`results.json` → `sweep`）

**xiangyang**（參考 R）

| 來源 | 類別 | 參考 | 官方門檻 P/R/F (n) | 最佳門檻 | 最佳 P/R/F (n) |
|---|---|---|---|---:|---|
| B_mix | kick | R | 0.96/0.83/0.89 (359) | 0.10 | 0.96/0.85/0.90 (370) |
| B_mix | snare | R | 0.94/0.90/0.92 (211) | 0.22 | 0.94/0.91/0.92 (212) |
| B_mix | tom | R | 0.57/0.71/0.64 (47) | 0.34 | 0.61/0.71/0.66 (44) |
| B_mix | hat | R | 0.92/0.30/0.46 (153) | 0.10 | 0.82/0.49/0.61 (279) |
| B_mix | cymbal | R | 0.13/0.81/0.23 (365) | 0.58 | 0.28/0.54/0.37 (115) |
| C_stem | kick | R | 0.93/0.85/0.89 (382) | 0.22 | 0.93/0.85/0.89 (382) |
| C_stem | snare | R | 0.94/0.87/0.90 (204) | 0.14 | 0.94/0.92/0.93 (215) |
| C_stem | tom | R | 0.53/0.63/0.58 (45) | 0.30 | 0.51/0.68/0.58 (51) |
| C_stem | hat | R | 0.76/0.80/0.78 (484) | 0.22 | 0.76/0.80/0.78 (484) |
| C_stem | cymbal | R | 0.57/0.07/0.12 (7) | 0.10 | 0.45/0.36/0.40 (47) |

**link-song**（參考 D，弱參考，鈸那一欄沒有意義）

| 來源 | 類別 | 參考 | 官方門檻 P/R/F (n) | 最佳門檻 | 最佳 P/R/F (n) |
|---|---|---|---|---:|---|
| B_mix | kick | D_stem | 0.94/0.83/0.88 (753) | 0.10 | 0.90/0.88/0.89 (825) |
| B_mix | snare | D_stem | 0.85/0.91/0.88 (446) | 0.20 | 0.84/0.92/0.88 (458) |
| B_mix | tom | D_stem | 0.51/0.13/0.20 (97) | 0.10 | 0.41/0.24/0.30 (233) |
| B_mix | hat | D_stem | 0.49/0.30/0.37 (370) | 0.10 | 0.46/0.37/0.41 (491) |
| B_mix | cymbal | D_stem | 0.02/0.58/0.03 (394) | 0.56 | 0.03/0.50/0.06 (202) |
| C_stem | kick | D_stem | 0.95/0.90/0.93 (800) | 0.12 | 0.94/0.92/0.93 (829) |
| C_stem | snare | D_stem | 0.90/0.75/0.82 (353) | 0.12 | 0.87/0.84/0.85 (404) |
| C_stem | tom | D_stem | 0.41/0.24/0.31 (229) | 0.16 | 0.34/0.44/0.38 (496) |
| C_stem | hat | D_stem | 0.54/0.41/0.47 (475) | 0.12 | 0.51/0.55/0.53 (659) |
| C_stem | cymbal | D_stem | 0.01/0.08/0.01 (137) | 0.58 | 0.03/0.08/0.04 (38) |

### A.4. A/B 試聽檔

- **位置：** `experiments/adt_benchmark/exports/benchmark/<歌>/`。
- **檔案：** 每種模式兩個檔：
  - `*_synth.mp3`：採譜結果合成的鼓。
  - `*_LR_stem-vs-synth.mp3`：左聲道是 Demucs 鼓軌，右聲道是合成鼓。
- **合成方式：** 全部用 app 本身的合成器與鼓組（`black_pearl`），樣本、力度、悶音規則都相同。
  - B/C/D/R 只有 5 類，以 BD/SD/T2/HH/CR 代表。
  - A 有兩個版本：`A_fusion_grid` 是量化後、app 實際播的版本；`A_fusion_unquantized` 是量化前的時間。
- 合成鼓與鼓軌的對齊誤差 0–10ms。
- **建議先聽：**
  - xiangyang：`B_adtof_mix_LR` vs `A_fusion_grid_LR`，聽 hat 被當成鈸的差別；`R_adtof_drumtrack_synth` 是最接近真實的參考。
  - link-song：`C_adtof_stem_LR` vs `A_fusion_grid_LR`，聽桶鼓和 hat 的差別。

### A.5. 結論

**1. fusion 幫忙還是幫倒忙？**
- **大鼓、小鼓、桶鼓：幫忙或中性。**
  - 對 R：大鼓 A 0.95/0.86 vs C 0.93/0.85 vs B 0.96/0.83；小鼓相同；桶鼓 precision 0.66 vs C 0.53、B 0.57。
  - A 比 B 多出來的鼓抽樣幾乎都是真的（xiangyang 7/7；link-song 12/15，另 3 不確定）。
  - 在這兩首歌上，「fusion 讓 precision 下降」的現象沒有出現在鼓上。
- **hi-hat：有一部分幫倒忙。**
  - 在開鈸持續響的段落，fusion 會多出新的 HO/HH：xiangyang 抽樣 9/13 推測為假；hat 對 R 的 precision 是 A 0.72，低於 fusion 自己的輸入 Cp 0.75 和 C 0.76。
- **鈸：fusion 比 ADTOF 直跑好，但仍是全部類別裡最差的。**
  - A 的 cymbal F1 0.35，B 0.23（B 把大量 hat 當成鈸），C 0.12（C 在 Demucs 鼓軌上幾乎不輸出鈸，xiangyang 只有 7 顆）。

**2. 改成「ADTOF 直跑為主、fusion 只負責奏法」會怎樣？**
- **若以 B（混音）為主：**
  - 大鼓、小鼓差不多。
  - hat/鈸會大幅變差：兩首歌的 B 都把大量 hat 標成鈸，xiangyang hat 召回 0.30、cymbal precision 0.13。
  - 把 hat 和鈸合併成一類後，4 類 macro-F1 跟 A 幾乎一樣（B 0.80 vs A 0.81），所以問題出在分類，但等於還是需要 fusion 去分 hat 和鈸。
- **若以 C（鼓軌）為主：** 會失去大部分鈸（xiangyang 7 顆 vs R 59 顆），除非把鈸的門檻降到 0.10 左右。
- **預期（推測）：** 整體準度不會比現在好；只有 hat 的假音可能會變少。
- **這和外部研究「ADTOF 直跑最好」的結論不同，可能原因：**
  - 他們比的是 5 類偵測。
  - 這兩首歌的混音（破音吉他、持續的開鈸）讓 ADTOF 的 hat/鈸分類特別差。
  - 我們只有兩首歌、一份銀標。

**3. 門檻有沒有調整空間？**
- **有，但只有一份可信參考，不建議現在就改全域設定。** 看到的方向：
  - 鼓軌的小鼓門檻降到約 0.14：xiangyang F1 0.90→0.93，召回上升、precision 幾乎不變。
  - 鼓軌的鈸門檻降到約 0.10：F1 0.12→0.40，但仍然很差。
  - 混音的鈸門檻要提高到約 0.56–0.58，才能壓住 hat 被誤判成鈸。
  - 鼓軌上的大鼓、hat 已經接近最佳。混音上的 hat 門檻降到 0.10 會改善（F1 0.46→0.62），但那是因為混音的 hat 被分到鈸那一類，不是門檻本身的問題。
- 專案目前的門檻（.22/.22/.28/.21/.24）介於官方值和上述最佳值之間，大致合理。

**4. ADT_STR / MuScriptor 值不值得整合？**
- **ADT_STR：目前不值得。**
  - 在這兩首歌的 Demucs 鼓軌上：小鼓召回 0.37、桶鼓過多（link-song 389 顆 vs A 165 顆）、鈸幾乎沒有。
  - 跑混音更差：xiangyang 對 R 的 macro-F1 只有 0.36（第 3.3 節）。
  - 成本：每首比 ADTOF 慢約 8–35 倍（37–147 秒 vs 4–5 秒）、需要另一個 torch 2.8 環境、289MB 權重、CC BY-SA 授權。
  - 它在論文的純鼓組評測（MDB/ENST）表現不錯，但那是乾淨的錄音室鼓，不是從混音分出來的鼓軌。
- **MuScriptor：沒有測。**
  - 權重需要 HuggingFace 帳號申請，CC BY-NC 授權。
  - 外部研究的數字是 0.704，低於 ADTOF 直跑。
  - 依現有資訊不建議投入；如果要試，需要你先登入 HuggingFace 並同意授權條款。

### A.6. 建議的下一步（依效益排序）

1. **修 hi-hat：** 處理開鈸持續響時的再觸發（類似現有的「Crash 延音中的再敲擊」規則，要求 hh 分軌有新的起音），以及 HO/HH 的判定。這是目前最大的誤差來源。可以先在 xiangyang 用原始鼓軌當參考驗證。
2. **建立真正的 ground truth：** 每首歌人工校正 1–2 分鐘（或找可信的人工譜），才能算真正的 F1。目前唯一的參考 R 是 ADTOF 產生的，而且 fusion 有在這首歌上調過參數，所有結論都受這個限制。
3. **鈸偵測：** 鼓軌上的 ADTOF 鈸分數偏低。可以把鈸的候選門檻降到 0.10–0.14，再用現有的 Crash 規則過濾；先用 R 和人工譜驗證。
4. **小鼓救援門檻：** 用 0.14 試試（預期召回 +3–4pp），需要第二首有參考答案的歌確認。
5. **裝飾音記譜：** 原始鼓軌上的 55 組裝飾音或 flam 目前都被合併成一顆。要不要用倚音記號呈現，是記譜決策，不是偵測問題。
6. **不整合 ADT_STR / MuScriptor。**

### A.7. 歷次改版的準確度（xiangyang 混音版 vs R；`versions.py` → `out/versions.json`）

每次重新產生譜時，系統都會留下舊版備份（`data/projects|benchmarks/xiangyang-sen/backups/`）。這裡把每一版拿來和同一份 R 比，只看有鼓的小節。

| 版本（備份時間） | rev | 音數 | macro-F1(5類) | macro-F1(hat+鈸合併) | kick P/R | snare P/R | tom P/R | hat P/R | cymbal P/R |
|---|---|---:|---:|---:|---|---|---|---|---|
| 20261210-1413 | original | 1163 | 0.668 | 0.810 | 0.96/0.87 | 0.92/0.92 | 0.62/0.68 | 0.69/0.63 | 0.16/0.27 |
| 20261210-1416 | ba1c3ad52da7 | 1154 | 0.708 | 0.811 | 0.95/0.86 | 0.94/0.91 | 0.66/0.66 | 0.72/0.78 | 0.48/0.22 |
| 20261210-2023 | 2e86a2e9117c | 1155 | 0.707 | 0.810 | 0.95/0.86 | 0.94/0.91 | 0.66/0.66 | 0.72/0.77 | 0.48/0.22 |
| 20261211-0632 | c6239b121e87 | 1155 | 0.715 | 0.810 | 0.95/0.86 | 0.94/0.91 | 0.66/0.66 | 0.72/0.76 | 0.45/0.29 |
| 20261211-0636 | 45b2d0634bd4 | 1156 | 0.715 | 0.811 | 0.95/0.86 | 0.94/0.91 | 0.66/0.66 | 0.72/0.76 | 0.45/0.29 |
| 20261211-0658 | 3ef97de70280 | 1156 | 0.718 | 0.811 | 0.95/0.86 | 0.94/0.91 | 0.66/0.66 | 0.72/0.75 | 0.46/0.30 |
| 20261211-0701 | 39e7b2500552 | 1156 | 0.715 | 0.811 | 0.95/0.86 | 0.94/0.91 | 0.66/0.66 | 0.72/0.76 | 0.45/0.29 |
| 20261211-1559 | 6427683c4e18 | 1155 | 0.715 | 0.810 | 0.95/0.86 | 0.94/0.91 | 0.66/0.66 | 0.72/0.76 | 0.45/0.29 |
| current | 63135f6b8655 | 1155 | 0.715 | 0.810 | 0.95/0.86 | 0.94/0.91 | 0.66/0.66 | 0.72/0.76 | 0.45/0.29 |

（與前一列完全相同的版本省略；全部 17 個版本見 `out/versions.json`。）

- **12/10 改版有提升：**
  - macro-F1（5 類）從 0.668 升到 0.715。
  - 主要來自鈸的精確率（0.16→0.45）和 hat 的召回（0.63→0.76）；小鼓、桶鼓的精確率各 +2、+4pp；大鼓精確率 −1pp、召回 −1pp。
- **偵測本身沒有變：** hat 和鈸合併成一類後，macro-F1（4 類）一直是 0.81。也就是說，改善的是「把對的音分到對的類別」，不是多抓到或少抓錯。
- **12/11 之後的改動，對混音版幾乎沒有影響：** 那些改動針對的是原始鼓軌模式、雙踏（已撤回）、Crash 延音（只在原始鼓軌模式）、其他歌的 HH 型 Crash。
- **偏差：** R 是 ADTOF 跑原始鼓軌，而 12/10 改版的鈸門檻正好是用這首歌的原始鼓軌驗證的。所以鈸的進步幅度在這首歌上偏樂觀，換一首歌未必一樣大。
- **link-song：** 只能和 ADTOF 跑鼓軌（C）比一致度。從原始版到現在，macro 一致度從 0.701 到 0.809；那次改版把「哪一類鼓」交給 ADTOF 決定，一致度變高是必然的，**不能當成變準的證據**。

## 附錄：重跑方式

```bash
cd experiments/adt_benchmark
PYTORCH_ENABLE_MPS_FALLBACK=1 ../../backend/.venv/bin/python run_modes.py      # A/B/C/Cp/R（B 約 5 秒/首）
PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HOME=$PWD/hf_cache .venv-adtstr/bin/python run_adtstr.py   # D（需先建 .venv-adtstr 與下載權重到 vendor/）
PYTORCH_ENABLE_MPS_FALLBACK=1 ../../backend/.venv/bin/python analyze.py
PYTORCH_ENABLE_MPS_FALLBACK=1 ../../backend/.venv/bin/python versions.py
PYTORCH_ENABLE_MPS_FALLBACK=1 ../../backend/.venv/bin/python reference.py      # 對齊 Songsterr MIDI（reference_tabs/ 需先放好）
PYTORCH_ENABLE_MPS_FALLBACK=1 ../../backend/.venv/bin/python evaluate_ref.py
../../backend/.venv/bin/python sample_ref_sheets.py
PYTORCH_ENABLE_MPS_FALLBACK=1 ../../backend/.venv/bin/python render_ref_ab.py
../../backend/.venv/bin/python sample_sheets.py
PYTORCH_ENABLE_MPS_FALLBACK=1 ../../backend/.venv/bin/python render_ab.py
../../backend/.venv/bin/python make_report.py
```
注意：`analyze.py` 會覆寫抽樣表，目視判定欄（`visual_verdict`）要重新填，填法見本次執行紀錄的 `out/sample_visual_summary.json`。
