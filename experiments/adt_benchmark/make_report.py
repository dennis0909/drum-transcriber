"""Write REPORT.md: tables are generated from out/*.json / CSV so every number traces to a file."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "out/results.json").read_text(encoding="utf-8"))
META = json.loads((HERE / "out/modes_meta.json").read_text(encoding="utf-8"))
DMETA = json.loads((HERE / "out/adtstr_meta.json").read_text(encoding="utf-8"))
VIS = json.loads((HERE / "out/sample_visual_summary.json").read_text(encoding="utf-8"))
VER = json.loads((HERE / "out/versions.json").read_text(encoding="utf-8"))
C5 = ["kick", "snare", "tom", "hat", "cymbal"]
NAMES = {"A": "A fusion（現有）", "B": "B ADTOF×混音", "C": "C ADTOF×Demucs 鼓軌（官方門檻）",
         "Cp": "Cp ADTOF×鼓軌（專案門檻＋去重，fusion 的輸入）", "D_stem": "D ADT_STR τ0.8×鼓軌",
         "D_mix": "D' ADT_STR τ0.8×混音", "R": "R ADTOF×原始鼓軌（銀標）", "A_dt": "A' fusion×原始鼓軌"}
OFF = {"kick": .22, "snare": .24, "tom": .32, "hat": .22, "cymbal": .30}


def counts_table(song):
    rows = ["| 模式 | kick | snare | tom | hat | cymbal | 合計 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for m, c in R[song]["counts"].items():
        rows.append(f"| {NAMES[m]} | " + " | ".join(str(c[k]) for k in C5) + f" | {c['total']} |")
    return "\n".join(rows)


def agree_table(song, keys):
    rows = ["| 對照 | kick | snare | tom | hat | cymbal | hat+cymbal 合併 |", "|---|---|---|---|---|---|---|"]
    for k in keys:
        d = R[song]["agreement"].get(k)
        if d:
            rows.append(f"| {k} | " + " | ".join(f"{d[c]['common']} / {d[c]['a_only']} / {d[c]['b_only']}" for c in C5 + ["metal"]) + " |")
    return "\n".join(rows)


def ref_table(song, ref):
    rows = ["| 模式 | kick | snare | tom | hat | cymbal | hat+cymbal | macro-F1(5類) |", "|---|---|---|---|---|---|---|---:|"]
    for m, d in R[song]["vs_ref"][ref].items():
        f5 = np.mean([d[c][2] for c in C5])
        rows.append(f"| {NAMES[m]} | " + " | ".join(f"{d[c][0]:.2f}/{d[c][1]:.2f}/{d[c][2]:.2f}" for c in C5 + ["metal"]) + f" | {f5:.3f} |")
    return "\n".join(rows)


def version_table():
    rows = ["| 版本（備份時間） | rev | 音數 | macro-F1(5類) | macro-F1(hat+鈸合併) | kick P/R | snare P/R | tom P/R | hat P/R | cymbal P/R |",
            "|---|---|---:|---:|---:|---|---|---|---|---|"]
    keep = []
    for x in VER["xiangyang_vs_R"]:
        sig = (x["macro5"], x["kick"], x["snare"], x["tom"], x["hat"], x["cymbal"])
        if not keep or sig != keep[-1][1] or x["when"] == "current":
            keep.append((x, sig))
    for x, _ in keep:
        rows.append(f"| {x['when']} | {x['rev']} | {x['n']} | {x['macro5']:.3f} | {x['macro4_metal']:.3f} | " +
                    " | ".join(f"{x[c][0]:.2f}/{x[c][1]:.2f}" for c in ("kick", "snare", "tom", "hat", "cymbal")) + " |")
    rows.append("")
    rows.append("（與前一列完全相同的版本省略；全部 17 個版本見 `out/versions.json`。）")
    return "\n".join(rows)


def sweep_table(song):
    rows = ["| 來源 | 類別 | 參考 | 官方門檻 P/R/F (n) | 最佳門檻 | 最佳 P/R/F (n) |", "|---|---|---|---|---:|---|"]
    for src, d in R[song]["sweep"].items():
        for c, curve in d.items():
            ref = "R" if "R" in curve[0] else "D_stem"
            o = min(curve, key=lambda e: abs(e["thr"] - OFF[c])); b = max(curve, key=lambda e: e[ref][2])
            rows.append(f"| {src} | {c} | {ref} | {o[ref][0]:.2f}/{o[ref][1]:.2f}/{o[ref][2]:.2f} ({o['n']}) | {b['thr']:.2f} | {b[ref][0]:.2f}/{b[ref][1]:.2f}/{b[ref][2]:.2f} ({b['n']}) |")
    return "\n".join(rows)


def sample_table(song):
    rows = ["| # | 小節 | 秒 | 類別/奏法 | ADTOF 混音 | ADTOF 鼓軌 | ADTOF 原始鼓軌 | 起音上升 dB（對照 p80/p95） | 自動判定 | 目視判定 |",
            "|---:|---:|---:|---|---:|---:|---:|---|---|---|"]
    for i, r in enumerate(csv.DictReader((HERE / f"out/{song}/sample_A_only_vs_B.csv").open(encoding="utf-8")), 1):
        rows.append(f"| {i} | {r['bar']} | {r['time_sec']} | {r['class5']}/{r['voice']} | {r['adtof_mix']} | {r['adtof_stem']} | {r.get('adtof_drumtrack', '–')} | "
                    f"{r['rise_db']} ({r['ctrl_p80']}/{r['ctrl_p95']}) | {r['auto_verdict']} | {r['visual_verdict']} {r['visual_note']} |")
    return "\n".join(rows)


def art_table(song):
    a = R[song]["articulation"]
    rows = ["| 段落 | " + " | ".join(["HH", "HO", "HF", "RD", "CR", "RC", "SG", "SR"]) + " |", "|---|" + "---:|" * 8]
    for sec, d in a["by_section"].items():
        if d:
            rows.append(f"| {sec} | " + " | ".join(str(d.get(v, 0) + (d.get("CR2", 0) if v == "CR" else 0) + (d.get("RB", 0) if v == "RD" else 0)) for v in ["HH", "HO", "HF", "RD", "CR", "RC", "SG", "SR"]) + " |")
    return "\n".join(rows)


xy, ls = "xiangyang-sen", "link-song"
q = {s: R[s]["quantization"] for s in (xy, ls)}
sv = {s: R[s]["sample_A_only"] for s in (xy, ls)}
lab = {s: R[s]["metal_label_confusion"] for s in (xy, ls)}
art = {s: R[s]["articulation"] for s in (xy, ls)}

md = f"""# 鼓採譜 pipeline 實測比較：ADTOF 直跑 vs 現有 fusion vs ADT_STR

產生日期：2026-12-12。實驗程式：`experiments/adt_benchmark/`（`run_modes.py`、`run_adtstr.py`、`analyze.py`、`sample_sheets.py`、`render_ab.py`、`make_report.py`）。
本報告所有表格由 `make_report.py` 從 `out/results.json`、`out/modes_meta.json`、`out/adtstr_meta.json`、`out/<歌>/sample_A_only_vs_B.csv` 直接產生；hit list 在 `out/<歌>/hits_*.csv`（欄位 time_sec, class5, articulation13, velocity, confidence）。
沒有人工標註的 ground truth，因此除了 `R`（見下）以外都是 **agreement 分析，不是 F1**。標「推測」的是我的判斷。

## 0. 摘要

- **ADTOF 吃的不是混音，是 Demucs 鼓軌**（若有掛原始鼓軌則是原始鼓軌）；門檻也不是官方值。你給的現況描述在這兩點與程式不符。
- **大鼓、小鼓：** fusion 沒有降低 precision。對銀標 R，A 0.95/0.94 vs B 0.96/0.94；A 比 B 多出來的大鼓/小鼓/桶鼓，抽樣目視幾乎都是真的（xiangyang 7/7、link-song 12/15，另 3 不確定）。
- **最大的誤差在 hi-hat 和鈸，原因有兩種：**
  - ADTOF 直接跑混音時，會把大量 hat 判成鈸（xiangyang 有 233 顆 R 的 hat 被 B 標成鈸），所以 B 的 hat/cymbal F1 很差。
  - fusion 在開鈸持續響的段落會多出假 hat（xiangyang 抽 13 顆 A 獨有的 hat/鈸，目視 9 顆看不到起音，推測為假）。
- **hat 和鈸合併成一類看「有沒有抓到」時，三種做法幾乎一樣：** 對 R 的 F1 是 A {R[xy]['vs_ref']['R']['A']['metal'][2]:.2f}、B {R[xy]['vs_ref']['R']['B']['metal'][2]:.2f}、C {R[xy]['vs_ref']['R']['C']['metal'][2]:.2f}。差別在分類，不在偵測。
- **ADT_STR τ0.8 不值得整合：** 在這兩首歌的 Demucs 鼓軌上，小鼓漏掉約六成（對 R 召回 0.37），幾乎不輸出鈸，也比 ADTOF 慢約 8–35 倍。MuScriptor 因為權重需要 HuggingFace 登入申請，本機沒有登入，所以跳過。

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

## 2. 方法

| 模式 | 內容 | 產出 |
|---|---|---|
| A | 既有產出 `data/benchmarks/<歌>/score.json`（以混音分離的 Demucs 鼓軌採譜，pipeline rev {META[xy]['pipeline_rev']}），不重跑。時間用 fusion 對齊後的 `time_sec`；另存量化後版本 | `hits_A_fusion.csv`、`hits_A_fusion_grid.csv` |
| B | ADTOF-pytorch（同一份權重）直接跑 `source.mp3`，官方門檻 | `hits_B_adtof_mix.csv`、`act_B_mix.npy` |
| C | ADTOF 跑 Demucs 鼓軌，官方門檻（activation 直接讀 pipeline 現有快取，不重跑） | `hits_C_adtof_stem.csv` |
| Cp | 同 C，但用專案門檻＋最小間隔去重，等於 fusion 實際收到的輸入 | `hits_C_pipe_adtof_stem_projthr.csv` |
| D | ADT_STR τ=0.8（獨立 venv `.venv-adtstr`，torch 2.8，MPS），分別跑 Demucs 鼓軌和混音 | `hits_D_adtstr_stem.csv`、`hits_D_adtstr_mix.csv` |
| R | **銀標（只有 xiangyang）**：ADTOF 跑使用者提供的原始鼓軌（已對齊混音，時間差 {META[xy]['drum_track']['shift_sec']*1000:+.0f}ms），官方門檻 | `hits_R_adtof_drumtrack.csv` |

- **歌曲：**
  - xiangyang-sen《向陽 x 森》，{META[xy]['bpm']} BPM，{META[xy]['duration_sec']:.0f} 秒，搖滾。
  - link-song《{META[ls]['title']}》，{META[ls]['bpm']} BPM，{META[ls]['duration_sec']:.0f} 秒，hard rock / metal，密度高。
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

## 3. 結果

### 3.1 各模式 hit 數（有鼓的小節內）

**xiangyang-sen**（`out/results.json` → `xiangyang-sen.counts`）

{counts_table(xy)}

**link-song**

{counts_table(ls)}

執行時間：
- ADTOF 跑整首混音約 {META[xy]['adtof_mix_seconds']}s / {META[ls]['adtof_mix_seconds']}s（CPU）。
- ADT_STR 鼓軌 {DMETA[xy+'/stem']['seconds']}s / {DMETA[ls+'/stem']['seconds']}s，混音 {DMETA[xy+'/mix']['seconds']}s / {DMETA[ls+'/mix']['seconds']}s（MPS，`out/adtstr_meta.json`）。
- ADT_STR 另輸出鈴鼓（54）與響板（58），未列入：xiangyang 鼓軌 {DMETA[xy+'/stem']['unmapped_pitches']}，link-song 鼓軌 {DMETA[ls+'/stem']['unmapped_pitches']}。

### 3.2 逐類 agreement（±50ms；格式：共同 / 左方獨有 / 右方獨有）

**xiangyang-sen**

{agree_table(xy, ["A~B", "C~B", "A~C", "A~Cp", "D_stem~B", "D_stem~C"])}

**link-song**

{agree_table(ls, ["A~B", "C~B", "A~C", "A~Cp", "D_stem~B", "D_stem~C"])}

**hat / 鈸分類混淆**（兩邊都抓到、但標的類別不同；`metal_label_confusion`）：
- xiangyang：A~B {lab[xy]['A~B']}；B~R {lab[xy]['B~R']}；A~R {lab[xy]['A~R']}
- link-song：A~B {lab[ls]['A~B']}；C~B {lab[ls]['C~B']}

讀法：「A~Cp」是 fusion 相對於它實際收到的 ADTOF peak，加了多少（左方獨有）、刪了多少（右方獨有）：
- 大鼓：幾乎原樣通過。
- 小鼓：多半是補上的。
- 桶鼓：link-song 刪掉 {R[ls]['agreement']['A~Cp']['tom']['b_only']} 顆 ADTOF 桶鼓。
- hat：link-song 補了 {R[ls]['agreement']['A~Cp']['hat']['a_only']} 顆。

### 3.3 對銀標 R 的 P/R/F（只有 xiangyang；有偏差，見第 2 節）

{ref_table(xy, "R")}

對弱參考 D（ADT_STR 鼓軌）的結果放在 `results.json` → `vs_ref.D_stem`。D 的小鼓召回只有 0.37、幾乎沒有鈸，不適合當主要依據，所以不列表。

### 3.4 A 獨有 hit 抽樣檢查（相對 B，hat 與鈸合併成一類）

- **抽樣方式：** 依類別比例分層，隨機抽 20 個（seed 1234）。xiangyang 母體 {sv[xy]['population']}（{sv[xy]['by_class_population']}），link-song 母體 {sv[ls]['population']}（{sv[ls]['by_class_population']}）。
- **自動判定：**
  - xiangyang 用「原始鼓軌」的六軌分軌（與混音無關的獨立音訊）。看該類分軌的起音上升；對照組是隨機選、離任何 hit 都超過 120ms 的時間點。上升 ≥ 對照組 p95，或 R 在該處 ≥ 官方門檻，就判真。
  - link-song 只能用 Demucs→DrumSep 分軌，這正是 fusion 自己用的分軌，所以有循環，可信度較低。
- **目視判定：** 每個點畫出鼓軌 ±250ms 的頻譜和分軌波形（`out/<歌>/sample_sheet.png`），由我逐張判斷。屬於推測。

| 歌 | 鼓（大鼓/小鼓/桶鼓）目視 | hat/鈸 目視 | 自動判定合計 |
|---|---|---|---|
| xiangyang | {VIS[xy]['drums']} | {VIS[xy]['metal']} | {VIS[xy]['auto']} |
| link-song | {VIS[ls]['drums']} | {VIS[ls]['metal']} | {VIS[ls]['auto']} |

- 自動判定和目視不一致，主要在開鈸持續響的 hat：ADTOF 在原始鼓軌上對持續的開鈸也會給 0.2–0.4 的分數，自動規則把這些算成真的。目視只看有沒有新的起音，所以結論以目視為準，但標為推測。
- link-song 被自動判假的 4 顆桶鼓，在桶鼓分軌幾乎無聲，ADTOF 在鼓軌上卻判桶鼓 0.53–0.81。推測是 DrumSep 把桶鼓分進了小鼓軌（已知問題），fusion 再改道回桶鼓；頻譜上有起音，目視列為「真？」或「不確定」。

**xiangyang 明細**

{sample_table(xy)}

**link-song 明細**

{sample_table(ls)}

### 3.5 奏法擴展（A 模式）

**xiangyang 各段落**

{art_table(xy)}

**link-song 各段落**

{art_table(ls)}

- **Crash 位置：** xiangyang {art[xy]['crash_total']} 顆中，{art[xy]['crash_on_bar_downbeat']} 顆在小節第一拍、{art[xy]['crash_on_a_beat']} 顆在拍點上；link-song {art[ls]['crash_total']} 顆中，{art[ls]['crash_on_bar_downbeat']} 顆在小節第一拍、{art[ls]['crash_on_a_beat']} 顆在拍點上。分佈合理。
- **Ride：** link-song 的 Ride 主要在 I 段（B162–169，22 顆），J、N 段也有少量；這附近也是之前就知道 Ride/HH 容易混淆的地方。
- **開鈸 vs 閉鈸：** 兩首歌 HO 都遠多於 HH。ADT_STR 對同一批 hat 的看法很不同：
  - xiangyang：A 的 HO 被 ADT_STR 標成 HH {art[xy]['A_vs_ADTSTR_matched']['hat'].get('HO->HH', 0)} 次、HF {art[xy]['A_vs_ADTSTR_matched']['hat'].get('HO->HF', 0)} 次、HO 只有 {art[xy]['A_vs_ADTSTR_matched']['hat'].get('HO->HO', 0)} 次。
  - link-song：HO→HH {art[ls]['A_vs_ADTSTR_matched']['hat'].get('HO->HH', 0)}、HO→HF {art[ls]['A_vs_ADTSTR_matched']['hat'].get('HO->HF', 0)}、HO→HO {art[ls]['A_vs_ADTSTR_matched']['hat'].get('HO->HO', 0)}。
  - 推測：A 的開鈸判定偏多，特別是 link-song 這種金屬歌，閉鈸才是常態。但 ADT_STR 本身在這些鼓軌上也不可靠，**需要人耳確認**。
- **SG / SR：** xiangyang 的 SR 集中在 B 段（19 顆），SG 很少；無法驗證。

### 3.6 量化的影響（A：fusion 對齊後的時間 vs 量化後的時間）

| 歌 | 事件數 | 偏移絕對值 p50 / p90 (ms) | 超過 25ms | 超過半個 32 分音符 | 三連音/32分拍數 | 比 0.7×32 分音符還近的同類音對（會被量化吃掉）|
|---|---:|---|---:|---:|---|---|
| xiangyang | {q[xy]['n']} | {q[xy]['abs_offset_ms_p50']} / {q[xy]['abs_offset_ms_p90']} | {q[xy]['share_over_25ms']:.1%} | {q[xy]['share_over_half_32nd']:.1%} | {q[xy]['tuplet_beats_by_division']} | {q[xy]['same_class_pairs_closer_than_0.7x32nd']} |
| link-song | {q[ls]['n']} | {q[ls]['abs_offset_ms_p50']} / {q[ls]['abs_offset_ms_p90']} | {q[ls]['share_over_25ms']:.1%} | {q[ls]['share_over_half_32nd']:.1%} | {q[ls]['tuplet_beats_by_division']} | {q[ls]['same_class_pairs_closer_than_0.7x32nd']} |

- 量化本身的偏移很小，96% 以上的事件不超過 25ms。
- 但原始鼓軌上有 {q[xy]['same_class_pairs_closer_than_0.7x32nd'].get('R', 0)} 組「比 32 分音符還近」的同鼓音對（裝飾音或 flam），A 只留下 {q[xy]['same_class_pairs_closer_than_0.7x32nd']['A']} 組。這些都被合併成一顆。ADTOF 在混音或鼓軌上本來就抓不出這種音對（B {q[xy]['same_class_pairs_closer_than_0.7x32nd']['B']}、C {q[xy]['same_class_pairs_closer_than_0.7x32nd']['C']}），所以這是記譜上的取捨，不是 fusion 的錯誤。
- link-song 沒有三連音。xiangyang 有 2 拍三連音、24 拍 32 分音符。

### 3.7 門檻掃描（ADTOF activation，每 0.02 一格；`results.json` → `sweep`）

**xiangyang**（參考 R）

{sweep_table(xy)}

**link-song**（參考 D，弱參考，鈸那一欄沒有意義）

{sweep_table(ls)}

## 4. A/B 試聽檔

- **位置：** `experiments/adt_benchmark/exports/benchmark/<歌>/`。
- **檔案：** 每種模式兩個檔：
  - `*_synth.mp3`：採譜結果合成的鼓。
  - `*_LR_stem-vs-synth.mp3`：左聲道是 Demucs 鼓軌，右聲道是合成鼓。
- **合成方式：** 全部用 app 本身的合成器與鼓組（{'`black_pearl`'}），樣本、力度、悶音規則都相同。
  - B/C/D/R 只有 5 類，以 BD/SD/T2/HH/CR 代表。
  - A 有兩個版本：`A_fusion_grid` 是量化後、app 實際播的版本；`A_fusion_unquantized` 是量化前的時間。
- 合成鼓與鼓軌的對齊誤差 0–10ms。
- **建議先聽：**
  - xiangyang：`B_adtof_mix_LR` vs `A_fusion_grid_LR`，聽 hat 被當成鈸的差別；`R_adtof_drumtrack_synth` 是最接近真實的參考。
  - link-song：`C_adtof_stem_LR` vs `A_fusion_grid_LR`，聽桶鼓和 hat 的差別。

## 5. 結論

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

## 6. 建議的下一步（依效益排序）

1. **修 hi-hat：** 處理開鈸持續響時的再觸發（類似現有的「Crash 延音中的再敲擊」規則，要求 hh 分軌有新的起音），以及 HO/HH 的判定。這是目前最大的誤差來源。可以先在 xiangyang 用原始鼓軌當參考驗證。
2. **建立真正的 ground truth：** 每首歌人工校正 1–2 分鐘（或找可信的人工譜），才能算真正的 F1。目前唯一的參考 R 是 ADTOF 產生的，而且 fusion 有在這首歌上調過參數，所有結論都受這個限制。
3. **鈸偵測：** 鼓軌上的 ADTOF 鈸分數偏低。可以把鈸的候選門檻降到 0.10–0.14，再用現有的 Crash 規則過濾；先用 R 和人工譜驗證。
4. **小鼓救援門檻：** 用 0.14 試試（預期召回 +3–4pp），需要第二首有參考答案的歌確認。
5. **裝飾音記譜：** 原始鼓軌上的 55 組裝飾音或 flam 目前都被合併成一顆。要不要用倚音記號呈現，是記譜決策，不是偵測問題。
6. **不整合 ADT_STR / MuScriptor。**

## 7. 歷次改版的準確度（xiangyang 混音版 vs R；`versions.py` → `out/versions.json`）

每次重新產生譜時，系統都會留下舊版備份（`data/projects|benchmarks/xiangyang-sen/backups/`）。這裡把每一版拿來和同一份 R 比，只看有鼓的小節。

{version_table()}

- **12/10 改版有提升：**
  - macro-F1（5 類）從 {VER['xiangyang_vs_R'][0]['macro5']:.3f} 升到 {VER['xiangyang_vs_R'][-1]['macro5']:.3f}。
  - 主要來自鈸的精確率（0.16→0.45）和 hat 的召回（0.63→0.76）；小鼓、桶鼓的精確率各 +2、+4pp；大鼓精確率 −1pp、召回 −1pp。
- **偵測本身沒有變：** hat 和鈸合併成一類後，macro-F1（4 類）一直是 0.81。也就是說，改善的是「把對的音分到對的類別」，不是多抓到或少抓錯。
- **12/11 之後的改動，對混音版幾乎沒有影響：** 那些改動針對的是原始鼓軌模式、雙踏（已撤回）、Crash 延音（只在原始鼓軌模式）、其他歌的 HH 型 Crash。
- **偏差：** R 是 ADTOF 跑原始鼓軌，而 12/10 改版的鈸門檻正好是用這首歌的原始鼓軌驗證的。所以鈸的進步幅度在這首歌上偏樂觀，換一首歌未必一樣大。
- **link-song：** 只能和 ADTOF 跑鼓軌（C）比一致度。從原始版到現在，macro 一致度從 {VER['linksong_vs_C_agreement'][0]['macro5']:.3f} 到 {VER['linksong_vs_C_agreement'][-1]['macro5']:.3f}；那次改版把「哪一類鼓」交給 ADTOF 決定，一致度變高是必然的，**不能當成變準的證據**。

## 附錄：重跑方式

```bash
cd experiments/adt_benchmark
PYTORCH_ENABLE_MPS_FALLBACK=1 ../../backend/.venv/bin/python run_modes.py      # A/B/C/Cp/R（B 約 5 秒/首）
PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HOME=$PWD/hf_cache .venv-adtstr/bin/python run_adtstr.py   # D（需先建 .venv-adtstr 與下載權重到 vendor/）
PYTORCH_ENABLE_MPS_FALLBACK=1 ../../backend/.venv/bin/python analyze.py
PYTORCH_ENABLE_MPS_FALLBACK=1 ../../backend/.venv/bin/python versions.py
../../backend/.venv/bin/python sample_sheets.py
PYTORCH_ENABLE_MPS_FALLBACK=1 ../../backend/.venv/bin/python render_ab.py
../../backend/.venv/bin/python make_report.py
```
注意：`analyze.py` 會覆寫抽樣表，目視判定欄（`visual_verdict`）要重新填，填法見本次執行紀錄的 `out/sample_visual_summary.json`。
"""
(HERE / "REPORT.md").write_text(md, encoding="utf-8")
print("REPORT.md", len(md))
