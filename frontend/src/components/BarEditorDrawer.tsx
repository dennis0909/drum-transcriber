import { useEffect, useState } from "react";
import { Loader2, Repeat, Save, Trash2, X } from "lucide-react";
import { VOICE_CODES, VOICE_LABELS, type BarData, type HitEvent, type VoiceCode } from "../types/score";

interface BarEditorDrawerProps {
  bar: BarData | null;
  beatsPerBar: number;
  saving: boolean;
  isMobile?: boolean;
  onClose: () => void;
  onLoopThisBar: (bar: BarData) => void;
  onSaveBar: (updatedBar: BarData) => Promise<void>;
}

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
};

export function BarEditorDrawer({
  bar,
  beatsPerBar,
  saving,
  isMobile = false,
  onClose,
  onLoopThisBar,
  onSaveBar,
}: BarEditorDrawerProps) {
  const [draft, setDraft] = useState<BarData | null>(null);

  useEffect(() => {
    if (!bar) {
      setDraft(null);
      return;
    }
    const nSlots = beatsPerBar * 4;
    const grid =
      bar.grid_16.length === nSlots
        ? bar.grid_16.map((s) => s.map((e) => ({ ...e })))
        : Array.from({ length: nSlots }, (_, i) => (bar.grid_16[i] ?? []).map((e) => ({ ...e })));
    setDraft({
      ...bar,
      grid_16: grid,
      tuplets: bar.tuplets.map((tg) => ({
        ...tg,
        hits: tg.hits.map((s) => s.map((e) => ({ ...e }))),
      })),
    });
  }, [bar, beatsPerBar]);

  if (!draft) return null;

  const nSlots = beatsPerBar * 4;
  const tupletBeatSet = new Set(draft.tuplets.map((t) => t.beat));

  function toggleGridVoice(slotIdx: number, voice: VoiceCode) {
    setDraft((prev) => {
      if (!prev) return prev;
      const nextGrid = prev.grid_16.map((s) => [...s]);
      const cur = nextGrid[slotIdx] ?? [];
      const exists = cur.some((e) => e.v === voice);
      nextGrid[slotIdx] = exists
        ? cur.filter((e) => e.v !== voice)
        : [...cur, { v: voice, vel: DEFAULT_VEL[voice] ?? 95, confidence: 1.0 }];
      return { ...prev, is_tacet: false, grid_16: nextGrid };
    });
  }

  function toggleTupletVoice(tupletIdx: number, slotIdx: number, voice: VoiceCode) {
    setDraft((prev) => {
      if (!prev) return prev;
      const nextTuplets = prev.tuplets.map((tg, idx) => {
        if (idx !== tupletIdx) return tg;
        const nextHits = tg.hits.map((s, si) => {
          if (si !== slotIdx) return s;
          const exists = s.some((e) => e.v === voice);
          return exists
            ? s.filter((e) => e.v !== voice)
            : [...s, { v: voice, vel: DEFAULT_VEL[voice] ?? 95, confidence: 1.0 }];
        });
        return { ...tg, hits: nextHits };
      });
      return { ...prev, tuplets: nextTuplets };
    });
  }

  function removeTupletBeat(beat: number) {
    setDraft((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        tuplets: prev.tuplets.filter((t) => t.beat !== beat),
      };
    });
  }

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-xs">
      <div className="w-full max-w-4xl bg-[#0d1526] border-l border-slate-700 h-[100dvh] flex flex-col shadow-2xl pt-[env(safe-area-inset-top)] pb-[env(safe-area-inset-bottom)]">
        {/* Header */}
        <div className="px-3.5 py-3 sm:px-5 sm:py-4 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2.5">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-sm sm:text-base font-bold text-white">編輯第 {draft.bar} 小節鼓點</h3>
              {draft.section_code && (
                <span className="px-2 py-0.5 rounded bg-slate-800 text-xs font-mono text-sky-300 border border-slate-700">
                  段落 {draft.section_code}
                </span>
              )}
              <span className="text-[11px] sm:text-xs font-mono text-slate-400">
                {draft.start_sec.toFixed(2)}s – {draft.end_sec.toFixed(2)}s ({draft.local_bpm.toFixed(1)} BPM)
              </span>
            </div>
            {draft.needs_review && (
              <div className="text-[11px] text-amber-300 mt-0.5">覆核提醒：{draft.review_reason}</div>
            )}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => onLoopThisBar(draft)}
              className="inline-flex items-center gap-1.5 px-3 py-2 sm:py-1.5 rounded-lg bg-sky-500/15 hover:bg-sky-500/25 text-sky-300 border border-sky-500/40 text-xs font-semibold cursor-pointer"
            >
              <Repeat className="w-3.5 h-3.5" />
              0.6x 循環
            </button>
            <button
              type="button"
              onClick={onClose}
              className="p-2 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-white cursor-pointer"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-3.5 sm:p-5 space-y-4 sm:space-y-5">
          {/* Bar Metadata */}
          <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 bg-slate-900/70 p-3.5 rounded-xl border border-slate-800">
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">節奏感受 (Feel)</label>
              <select
                value={draft.feel}
                onChange={(e) => {
                  const f = e.target.value as "standard" | "half_time" | "tacet";
                  setDraft({ ...draft, feel: f, is_tacet: f === "tacet" });
                }}
                className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-white"
              >
                <option value="standard">標準 2/4 拍</option>
                <option value="half_time">Half-Time 半拍感</option>
                <option value="tacet">Tacet (無鼓休止)</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">力度標記</label>
              <select
                value={draft.dynamics}
                onChange={(e) => setDraft({ ...draft, dynamics: e.target.value })}
                className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-white"
              >
                {["p", "mp", "mf", "f", "ff", "fff"].map((d) => (
                  <option key={d} value={d}>
                    {d}
                  </option>
                ))}
              </select>
            </div>
            <div className="sm:col-span-2">
              <label className="block text-[11px] text-slate-400 mb-1">小節過門 / 演奏備註 (Cue)</label>
              <input
                type="text"
                value={draft.cue}
                onChange={(e) => setDraft({ ...draft, cue: e.target.value })}
                placeholder="例如：招牌六連音過門 / Crash Roll"
                className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-white"
              />
            </div>
          </div>

          {/* 16th-Note Step Grid */}
          <div>
            <div className="flex items-center justify-between mb-2">
              <h4 className="text-xs font-bold text-slate-200 uppercase tracking-wider">
                16 分音符步進網格 ({nSlots} 格)
              </h4>
              {draft.tuplets.length > 0 && (
                <span className="text-[11px] text-amber-300">
                  註：反白拍為三/六連音或 32 分音符拍（請於下方細分區編輯，或轉回 16 分音符）
                </span>
              )}
            </div>

            <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950">
              <table className="w-full border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-800 bg-slate-900/90">
                    <th className="text-left px-2.5 sm:px-3 py-2 text-slate-300 font-semibold w-28 sm:w-40 sticky left-0 bg-[#0d1526] z-10">
                      鼓組聲部
                    </th>
                    {Array.from({ length: nSlots }, (_, slot) => {
                      const beat = Math.floor(slot / 4) + 1;
                      const sub = ["1", "e", "&", "a"][slot % 4];
                      const isBeatStart = slot % 4 === 0;
                      const isTupletBeat = tupletBeatSet.has(beat - 1);
                      return (
                        <th
                          key={slot}
                          className={`px-1 py-1.5 text-center font-mono text-[10px] ${
                            isTupletBeat
                              ? "bg-amber-950/30 text-amber-400"
                              : isBeatStart
                              ? "text-sky-300 border-l border-slate-700"
                              : "text-slate-500"
                          }`}
                        >
                          {isBeatStart ? `${beat}` : sub}
                        </th>
                      );
                    })}
                  </tr>
                </thead>
                <tbody>
                  {VOICE_CODES.map((voice) => {
                    const info = VOICE_LABELS[voice];
                    return (
                      <tr key={voice} className="border-b border-slate-900 hover:bg-slate-900/40">
                        <td className="px-2 sm:px-3 py-1 sticky left-0 bg-[#0d1526] z-10 border-r border-slate-800/80 whitespace-nowrap">
                          <span className={`inline-block text-[10px] font-semibold px-1.5 py-0.5 rounded border ${info.badgeClass}`}>
                            {voice}
                          </span>
                          <span className="ml-1.5 text-[11px] text-slate-300 hidden sm:inline">{info.name}</span>
                        </td>
                        {Array.from({ length: nSlots }, (_, slot) => {
                          const beatIdx = Math.floor(slot / 4);
                          const isTupletBeat = tupletBeatSet.has(beatIdx);
                          const hits: HitEvent[] = draft.grid_16[slot] ?? [];
                          const active = hits.some((e) => e.v === voice);
                          return (
                            <td
                              key={slot}
                              className={`p-0.5 text-center ${
                                slot % 4 === 0 ? "border-l border-slate-800/90" : ""
                              } ${isTupletBeat ? "opacity-30" : ""}`}
                            >
                              <button
                                type="button"
                                disabled={isTupletBeat}
                                onClick={() => toggleGridVoice(slot, voice)}
                                className={`rounded transition cursor-pointer disabled:cursor-not-allowed ${
                                  isMobile ? "min-w-[34px] h-9" : "w-6 h-5"
                                } ${
                                  active
                                    ? voice === "RC"
                                      ? "bg-violet-500 shadow shadow-violet-500/40"
                                      : voice === "T1" || voice === "T2" || voice === "FT"
                                      ? "bg-teal-500 shadow shadow-teal-500/40"
                                      : voice === "SR"
                                      ? "bg-rose-500 shadow shadow-rose-500/40"
                                      : "bg-sky-500 shadow shadow-sky-500/40"
                                    : "bg-slate-900 hover:bg-slate-800"
                                }`}
                              />
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Tuplet Beat Editors (if any) */}
          {draft.tuplets.map((tg, tIdx) => (
            <div key={`${tg.beat}-${tg.division}`} className="rounded-xl border border-amber-500/30 bg-slate-900/70 p-4 space-y-3">
              <div className="flex items-center justify-between">
                <div className="text-xs font-bold text-amber-300">
                  第 {tg.beat + 1} 拍 —{" "}
                  {tg.division === 8 ? "32 分音符 (8 格)" : tg.division === 6 ? "六連音 (6)" : "三連音 (3)"} 編輯
                </div>
                <button
                  type="button"
                  onClick={() => removeTupletBeat(tg.beat)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-slate-800 hover:bg-rose-950/60 text-xs text-slate-300 hover:text-rose-300 border border-slate-700 cursor-pointer"
                >
                  <Trash2 className="w-3 h-3" />
                  轉回 16 分音符
                </button>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-slate-800">
                      <th className="text-left py-1 px-2 text-slate-400 w-36">聲部</th>
                      {tg.hits.map((_, si) => (
                        <th key={si} className="text-center py-1 px-2 font-mono text-amber-200">
                          {tg.division === 8
                            ? ["1", "·", "e", "·", "&", "·", "a", "·"][si] ?? `${si + 1}/8`
                            : `${si + 1}/${tg.division}`}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {(["CR", "RC", "HO", "HH", "RD", "T1", "T2", "FT", "SR", "SD", "BD"] as VoiceCode[]).map((v) => (
                      <tr key={v} className="border-b border-slate-800/50">
                        <td className="py-1 px-2 text-slate-300 font-mono text-[11px]">
                          {v} · {VOICE_LABELS[v].name}
                        </td>
                        {tg.hits.map((slotHits, si) => {
                          const active = slotHits.some((e) => e.v === v);
                          return (
                            <td key={si} className="p-1 text-center">
                              <button
                                type="button"
                                onClick={() => toggleTupletVoice(tIdx, si, v)}
                                className={`rounded transition cursor-pointer ${
                                  isMobile ? "min-w-[38px] h-9" : "w-8 h-5"
                                } ${
                                  active ? "bg-amber-400 text-slate-950" : "bg-slate-950 hover:bg-slate-800"
                                }`}
                              />
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ))}
        </div>

        {/* Footer */}
        <div className="px-3.5 py-3 sm:px-5 sm:py-3.5 border-t border-slate-800 bg-slate-950 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 sm:gap-3">
          <div className="text-[11px] sm:text-xs text-slate-400">
            儲存後將自動重新合成採譜音軌、更新 MIDI 與重新輸出向量 PDF。
          </div>
          <div className="flex items-center gap-2.5 justify-end">
            <button
              type="button"
              onClick={onClose}
              className="px-4 py-2.5 sm:py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-200 cursor-pointer"
            >
              取消
            </button>
            <button
              type="button"
              disabled={saving}
              onClick={() => void onSaveBar({ ...draft, needs_review: false, review_reason: "" })}
              className="flex-1 sm:flex-none inline-flex items-center justify-center gap-2 px-5 py-2.5 sm:py-2 rounded-lg bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 text-xs font-bold shadow-lg shadow-sky-500/20 cursor-pointer"
            >
              {saving ? <Loader2 className="w-4 h-4 animate-spin" /> : <Save className="w-4 h-4" />}
              {saving ? "正在合成與更新..." : "儲存並更新試聽/PDF"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
