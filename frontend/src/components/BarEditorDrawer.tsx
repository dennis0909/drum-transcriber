import { TempoEditor, tempoDraft } from "./Tempo";
import { DEMO_MODE } from "../api/client";
import { CorrectionHints } from "./CorrectionHints";
import {LocalEdits} from "./LocalEdits";
import { Audition } from "./Audition";
import { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, ClipboardPaste, Copy, Loader2, Repeat, RotateCcw, Save, X } from "lucide-react";
import { VOICE_CODES, VOICE_LABELS, type BarData, type ScoreDocument, type HitEvent, type TupletGroup, type VoiceCode } from "../types/score";

interface BarEditorDrawerProps {
  bar: BarData | null;
  saved: BarData;
  score: ScoreDocument;
  songId: string;
  kit: string;
  beatsPerBar: number;
  dirtyCount: number;
  saving: boolean;
  isMobile?: boolean;
  onChange: (updated: BarData) => void;
  onNavigate: (delta: -1 | 1) => void;
  onClose: () => void;
  onLoopThisBar: (bar: BarData) => void;
  onSaveAll: () => Promise<void>;
}

type Division = 4 | 3 | 6 | 8;

const DEFAULT_VEL: Partial<Record<VoiceCode, number>> = {
  CR2: 112,
  CR: 112,
  RC: 96,
  SR: 118,
  SD: 100,
  SG: 44,
  BD: 110,
  T1: 102,
  T2: 100,
  FT: 104,
  HF: 70,
};

const DIVISION_LABEL: Record<Division, string> = { 4: "16分", 3: "三連音", 6: "六連音", 8: "32分" };

let barClipboard: { grid_16: HitEvent[][]; tuplets: TupletGroup[] } | null = null;

function cloneBar(bar: BarData): BarData {
  return {
    ...bar,
    grid_16: bar.grid_16.map((s) => s.map((e) => ({ ...e }))),
    tuplets: bar.tuplets.map((tg) => ({ ...tg, hits: tg.hits.map((s) => s.map((e) => ({ ...e }))) })),
  };
}

function mergeSlot(target: HitEvent[], add: HitEvent[]): HitEvent[] {
  const out = [...target];
  for (const e of add) if (!out.some((x) => x.v === e.v)) out.push({ ...e });
  return out;
}

/** Re-grid one beat, moving each note to the nearest position of the new subdivision. */
function convertBeat(bar: BarData, beat: number, division: Division): BarData {
  const next = cloneBar(bar);
  const existing = next.tuplets.find((tg) => tg.beat === beat);
  const notes: { pos: number; events: HitEvent[] }[] = existing
    ? existing.hits.map((events, i) => ({ pos: i / existing.division, events }))
    : [0, 1, 2, 3].map((k) => ({ pos: k / 4, events: next.grid_16[beat * 4 + k] ?? [] }));

  next.tuplets = next.tuplets.filter((tg) => tg.beat !== beat);
  for (let k = 0; k < 4; k++) next.grid_16[beat * 4 + k] = [];

  if (division === 4) {
    for (const { pos, events } of notes) {
      const k = Math.min(3, Math.round(pos * 4));
      next.grid_16[beat * 4 + k] = mergeSlot(next.grid_16[beat * 4 + k], events);
    }
  } else {
    const hits: HitEvent[][] = Array.from({ length: division }, () => []);
    for (const { pos, events } of notes) {
      const k = Math.min(division - 1, Math.round(pos * division));
      hits[k] = mergeSlot(hits[k], events);
    }
    next.tuplets = [...next.tuplets, { beat, division, hits }].sort((a, b) => a.beat - b.beat);
  }
  return next;
}

export function BarEditorDrawer({
  bar, saved, score, songId, kit,
  beatsPerBar,
  dirtyCount,
  saving,
  isMobile = false,
  onChange,
  onNavigate,
  onClose,
  onLoopThisBar,
  onSaveAll,
}: BarEditorDrawerProps) {
  const [history, setHistory] = useState<BarData[]>([]);
  const [copied, setCopied] = useState(barClipboard !== null);
  const barNumRef = useRef<number | null>(null);

  useEffect(() => {
    if (bar && bar.bar !== barNumRef.current) {
      barNumRef.current = bar.bar;
      setHistory([]);
    }
  }, [bar]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!bar || e.isComposing || e.defaultPrevented || document.querySelector('[aria-modal="true"]')) return;
      const tag = (document.activeElement?.tagName || "").toUpperCase();
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        undo();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  });

  if (!bar) return null;
  const draft = bar;
  const factor=240/Number(score.meta.time_signature.split("/")[1]);
  const nSlots = beatsPerBar * 4;
  const tupletByBeat = new Map(draft.tuplets.map((tg) => [tg.beat, tg]));

  function commit(next: BarData) {
    setHistory((h) => [...h.slice(-49), draft]);
    onChange(next);
  }

  function undo() {
    if (!history.length) return;
    const prev = history[history.length - 1];
    setHistory(history.slice(0, -1));
    onChange(prev);
  }

  function toggleGridVoice(slotIdx: number, voice: VoiceCode) {
    const next = cloneBar(draft);
    const cur = next.grid_16[slotIdx] ?? [];
    next.grid_16[slotIdx] = cur.some((e) => e.v === voice)
      ? cur.filter((e) => e.v !== voice)
      : [...cur, { v: voice, vel: DEFAULT_VEL[voice] ?? 95, confidence: 1.0 }];
    next.is_tacet = false;
    if (next.feel === "tacet") next.feel = "standard";
    commit(next);
  }

  function toggleTupletVoice(beat: number, slotIdx: number, voice: VoiceCode) {
    const next = cloneBar(draft);
    const tg = next.tuplets.find((t) => t.beat === beat);
    if (!tg) return;
    const cur = tg.hits[slotIdx];
    tg.hits[slotIdx] = cur.some((e) => e.v === voice)
      ? cur.filter((e) => e.v !== voice)
      : [...cur, { v: voice, vel: DEFAULT_VEL[voice] ?? 95, confidence: 1.0 }];
    next.is_tacet = false;
    if (next.feel === "tacet") next.feel = "standard";
    commit(next);
  }

  function copyBar() {
    barClipboard = cloneBar(draft);
    setCopied(true);
  }

  function pasteBar() {
    if (!barClipboard) return;
    const src = cloneBar({ ...draft, grid_16: barClipboard.grid_16, tuplets: barClipboard.tuplets });
    commit({ ...src, is_tacet: false, feel: draft.feel === "tacet" ? "standard" : draft.feel });
  }

  const cellSize = isMobile ? "min-w-[34px] h-9" : "w-6 h-5";
  const activeTone = (voice: VoiceCode) =>
    voice === "RC"
      ? "bg-violet-500 shadow shadow-violet-500/40"
      : voice === "T1" || voice === "T2" || voice === "FT"
      ? "bg-teal-500 shadow shadow-teal-500/40"
      : voice === "SR"
      ? "bg-rose-500 shadow shadow-rose-500/40"
      : "bg-sky-500 shadow shadow-sky-500/40";

  const toolButton =
    "inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-200 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer";

  function convert(beat:number, d: Division){
    const next = convertBeat(draft, beat, d);
    const count = (b:BarData)=>b.grid_16.flat().length+b.tuplets.reduce((n,g)=>n+g.hits.flat().length,0);
    const lost=count(draft)-count(next);
    if(lost>0 && !window.confirm(`第 ${beat+1} 拍將合併 ${lost} 個同聲部鼓點。轉換後可復原，繼續嗎？`)) return;
    commit(next);
  }
  function gridKeys(e:React.KeyboardEvent<HTMLTableSectionElement>){
    const btn = e.target as HTMLButtonElement;
    const cell=btn.closest("td");
    const row=cell?.parentElement as HTMLTableRowElement | null;
    if(!cell || !row || !e.key.startsWith("Arrow") || e.nativeEvent.isComposing) return;
    e.preventDefault(); e.stopPropagation();
    const target=e.currentTarget.rows[row.sectionRowIndex+Number(e.key==="ArrowDown")-Number(e.key==="ArrowUp")]
      ?.cells[cell.cellIndex+Number(e.key==="ArrowRight")-Number(e.key==="ArrowLeft")]?.querySelector("button");
    if(target){btn.tabIndex=-1;target.tabIndex=0;target.focus()}
  }

  const panel = (
    <div className={`flex flex-col overflow-auto bg-[#0d1526] ${isMobile ? "h-[100dvh] pt-[env(safe-area-inset-top)] pb-[env(safe-area-inset-bottom)]" : "h-full"}`}>
      <div className="px-3.5 py-2.5 sm:px-5 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          <button type="button" onClick={() => onNavigate(-1)} className="p-1.5 rounded-lg hover:bg-slate-800 text-slate-300 cursor-pointer" title="上一小節">
            <ChevronLeft className="w-4 h-4" />
          </button>
          <h3 className="text-sm font-bold text-white">編輯第 {draft.bar} 小節</h3>
          <button type="button" onClick={() => onNavigate(1)} className="p-1.5 rounded-lg hover:bg-slate-800 text-slate-300 cursor-pointer" title="下一小節">
            <ChevronRight className="w-4 h-4" />
          </button>
          {draft.section_code && (
            <span className="px-2 py-0.5 rounded bg-slate-800 text-xs font-mono text-sky-300 border border-slate-700">段落 {draft.section_code}</span>
          )}
          <span className="text-[11px] font-mono text-slate-400">
            {draft.start_sec.toFixed(2)}s · {Math.round(draft.local_bpm)} BPM
          </span>
          {draft.needs_review && <span className="text-[11px] text-amber-300">覆核：{draft.review_reason}</span>}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button type="button" onClick={undo} disabled={!history.length} className={toolButton} title="復原 (⌘Z)">
            <RotateCcw className="w-3.5 h-3.5" />
            復原
          </button>
          <button type="button" onClick={copyBar} className={toolButton} title="複製此小節的鼓點">
            <Copy className="w-3.5 h-3.5" />
            複製
          </button>
          <button type="button" onClick={pasteBar} disabled={!copied} className={toolButton} title="把複製的鼓點貼到此小節">
            <ClipboardPaste className="w-3.5 h-3.5" />
            貼上
          </button>
          <button
            type="button"
            onClick={() => onLoopThisBar(draft)}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-sky-500/15 hover:bg-sky-500/25 text-sky-300 border border-sky-500/40 text-xs font-semibold cursor-pointer"
          >
            <Repeat className="w-3.5 h-3.5" />
            0.6x 循環
          </button>
          <button
            type="button"
            disabled={saving || dirtyCount === 0}
            onClick={() => void onSaveAll()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 disabled:opacity-40 text-slate-950 text-xs font-bold cursor-pointer disabled:cursor-not-allowed"
            title="儲存所有修改的小節，並只重新合成一次試聽、MIDI 與 PDF"
          >
            {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
            {saving ? "更新中..." : `儲存 ${dirtyCount} 個小節`}
          </button>
          <button type="button" onClick={onClose} className="p-1.5 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-white cursor-pointer" title="關閉 (Esc)">
            <X className="w-5 h-5" />
          </button>
        </div>
      </div>

      <Audition key={draft.bar} draft={tempoDraft(draft,factor)} saved={saved} songId={songId} kit={kit} />
      <div className="flex-1 min-h-36 overflow-y-auto p-3.5 sm:p-4 space-y-3">
        {!DEMO_MODE && <TempoEditor key={draft.bar+":"+JSON.stringify(draft.tempo_edit)} bar={draft} commit={commit} saving={saving} factor={factor}/>}
        <CorrectionHints key={songId+":"+draft.bar} songId={songId} score={score} draft={draft} saved={saved} commit={commit} saving={saving}/>
        <LocalEdits key={draft.bar} draft={draft} saved={saved} commit={commit} />
        <div className="flex flex-wrap items-end gap-3">
          <div>
            <label className="block text-[11px] text-slate-400 mb-1">節奏感受</label>
            <select
              value={draft.feel}
              onChange={(e) => {
                const f = e.target.value as BarData["feel"];
                commit({ ...cloneBar(draft), feel: f, is_tacet: f === "tacet" });
              }}
              className="rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-white"
            >
              <option value="standard">標準</option>
              <option value="half_time">Half-Time</option>
              <option value="tacet">Tacet (無鼓)</option>
            </select>
          </div>
          <div>
            <label className="block text-[11px] text-slate-400 mb-1">力度</label>
            <select
              value={draft.dynamics}
              onChange={(e) => commit({ ...cloneBar(draft), dynamics: e.target.value })}
              className="rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-white"
            >
              {["p", "mp", "mf", "f", "ff", "fff"].map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </div>
          <div className="flex-1 min-w-[180px]">
            <label className="block text-[11px] text-slate-400 mb-1">過門 / 演奏備註</label>
            <input
              type="text"
              value={draft.cue}
              onChange={(e) => onChange({ ...cloneBar(draft), cue: e.target.value })}
              placeholder="例如：六連音過門 / Crash Roll"
              className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-white"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] text-slate-400">每拍細分：</span>
          {Array.from({ length: beatsPerBar }, (_, beat) => {
            const cur: Division = (tupletByBeat.get(beat)?.division as Division | undefined) ?? 4;
            return (
              <div key={beat} className="inline-flex items-center rounded-lg border border-slate-700 overflow-hidden text-[11px]">
                <span className="px-1.5 py-1 bg-slate-900 text-sky-300 font-mono">{beat + 1}</span>
                {([4, 3, 6, 8] as Division[]).map((d) => (
                  <button
                    key={d}
                    type="button"
                    onClick={() => d !== cur && convert(beat, d)}
                    className={`px-1.5 py-1 cursor-pointer ${d === cur ? "bg-amber-400 text-slate-950 font-bold" : "bg-slate-950 text-slate-300 hover:bg-slate-800"}`}
                  >
                    {DIVISION_LABEL[d]}
                  </button>
                ))}
              </div>
            );
          })}
        </div>

        <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950">
          <table className="w-full border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-800 bg-slate-900/90">
                <th className="text-left px-2.5 py-1.5 text-slate-300 font-semibold w-28 sm:w-40 sticky left-0 bg-[#0d1526] z-10">聲部</th>
                {Array.from({ length: beatsPerBar }, (_, beat) => {
                  const tg = tupletByBeat.get(beat);
                  const n = tg ? tg.division : 4;
                  return Array.from({ length: n }, (_, k) => (
                    <th
                      key={`${beat}-${k}`}
                      className={`px-1 py-1 text-center font-mono text-[10px] ${k === 0 ? "border-l border-slate-700" : ""} ${
                        tg ? "text-amber-300" : k === 0 ? "text-sky-300" : "text-slate-500"
                      }`}
                    >
                      {k === 0 ? beat + 1 : tg ? `${k + 1}/${n}` : ["", "e", "&", "a"][k]}
                    </th>
                  ));
                })}
              </tr>
            </thead>
            <tbody onKeyDown={gridKeys}>
              {VOICE_CODES.map((voice) => {
                const info = VOICE_LABELS[voice];
                return (
                  <tr key={voice} className="border-b border-slate-900 hover:bg-slate-900/40">
                    <td className="px-2 py-0.5 sticky left-0 bg-[#0d1526] z-10 border-r border-slate-800/80 whitespace-nowrap">
                      <span className={`inline-block text-[10px] font-semibold px-1.5 py-0.5 rounded border ${info.badgeClass}`}>{voice}</span>
                      <span className="ml-1.5 text-[11px] text-slate-300 hidden sm:inline">{info.name}</span>
                    </td>
                    {Array.from({ length: beatsPerBar }, (_, beat) => {
                      const tg = tupletByBeat.get(beat);
                      if (tg) {
                        return tg.hits.map((slotHits, k) => {
                          const active = slotHits.some((e) => e.v === voice);
                          return (
                            <td key={`${beat}-${k}`} className={`p-0.5 text-center bg-amber-950/20 ${k === 0 ? "border-l border-slate-800/90" : ""}`}>
                              <button
                                type="button"
                                aria-label={`${info.name} 第 ${beat+1} 拍 第 ${k+1}/${tg.division} 格`}
                              aria-pressed={active}
                              tabIndex={voice===VOICE_CODES[0] && beat===0 && k===0 ? 0 : -1}
                              onClick={() => toggleTupletVoice(beat, k, voice)}
                                className={`rounded transition cursor-pointer ${cellSize} ${active ? "bg-amber-400" : "bg-slate-900 hover:bg-slate-800"}`}
                              />
                            </td>
                          );
                        });
                      }
                      return [0, 1, 2, 3].map((k) => {
                        const slot = beat * 4 + k;
                        const active = (draft.grid_16[slot] ?? []).some((e) => e.v === voice);
                        return (
                          <td key={`${beat}-${k}`} className={`p-0.5 text-center ${k === 0 ? "border-l border-slate-800/90" : ""}`}>
                            <button
                              type="button"
                              aria-label={`${info.name} 第 ${beat+1} 拍 第 ${k+1}/${4} 格`}
                              aria-pressed={active}
                              tabIndex={voice===VOICE_CODES[0] && beat===0 && k===0 ? 0 : -1}
                              onClick={() => toggleGridVoice(slot, voice)}
                              className={`rounded transition cursor-pointer ${cellSize} ${active ? activeTone(voice) : "bg-slate-900 hover:bg-slate-800"}`}
                            />
                          </td>
                        );
                      });
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="text-[11px] text-slate-500">
          共 {nSlots} 個 16 分格。修改會先暫存（鼓譜上以紫框標示），按「儲存」才一次重新合成試聽、MIDI 與 PDF。
        </p>
      </div>
    </div>
  );

  if (isMobile) {
    return <div className="fixed inset-0 z-50">{panel}</div>;
  }
  return panel;
}
