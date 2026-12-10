import { useEffect, useRef, useState } from "react";
import { ChevronDown, ChevronRight, Edit3, Eye, Play, Repeat, ZoomIn, ZoomOut } from "lucide-react";
import type { BarData, LoopRange, RenderSystemsPayload, ScoreDocument } from "../types/score";

interface DrumScoreViewProps {
  score: ScoreDocument;
  systemsPayload: RenderSystemsPayload | null;
  currentTime: number;
  loopRange: LoopRange | null;
  selectedBar: number | null;
  isMobile?: boolean;
  onSeek: (sec: number) => void;
  onLoopBar: (bar: BarData) => void;
  onEditBar: (barNum: number) => void;
}

export function DrumScoreView({
  score,
  systemsPayload,
  currentTime,
  loopRange,
  selectedBar,
  isMobile = false,
  onSeek,
  onLoopBar,
  onEditBar,
}: DrumScoreViewProps) {
  const [showLegend, setShowLegend] = useState(false);
  const [autoScroll, setAutoScroll] = useState(true);
  const [scoreZoomed, setScoreZoomed] = useState(true);
  const [tappedBarNum, setTappedBarNum] = useState<number | null>(null);
  const systemRefs = useRef<Record<number, HTMLDivElement | null>>({});

  const barMap = new Map(score.bars.map((b) => [b.bar, b]));

  const activeSystemIndex =
    systemsPayload?.systems.find((sys) =>
      sys.bars.some((b) => currentTime >= b.start_sec && currentTime < b.end_sec)
    )?.index ?? -1;

  useEffect(() => {
    setTappedBarNum(null);
  }, [score.meta.title, score.meta.total_bars]);

  useEffect(() => {
    if (!autoScroll || activeSystemIndex < 0) return;
    const el = systemRefs.current[activeSystemIndex];
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [activeSystemIndex, autoScroll]);

  if (!systemsPayload) {
    return (
      <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-10 text-center text-sm text-slate-400">
        正在載入向量五線鼓譜...
      </div>
    );
  }

  const activePlayingBar =
    score.bars.find((b) => currentTime >= b.start_sec && currentTime < b.end_sec) ??
    score.bars.find((b) => !b.is_tacet) ??
    score.bars[0];
  const focusedBarNum = selectedBar ?? tappedBarNum ?? activePlayingBar?.bar ?? null;
  const focusedBar = focusedBarNum !== null ? barMap.get(focusedBarNum) ?? null : null;

  return (
    <div className="space-y-3 min-w-0 w-full">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="text-sm font-bold text-white">互動式標準五線爵士鼓譜</h2>
          <button
            type="button"
            onClick={() => setShowLegend((v) => !v)}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-200 transition cursor-pointer"
          >
            {showLegend ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
            記譜圖例 (Crash Roll ///)
          </button>
          {isMobile && (
            <button
              type="button"
              onClick={() => setScoreZoomed((z) => !z)}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-800 border border-slate-700 text-xs font-semibold text-sky-300 cursor-pointer"
            >
              {scoreZoomed ? <ZoomOut className="w-3.5 h-3.5" /> : <ZoomIn className="w-3.5 h-3.5" />}
              {scoreZoomed ? "整頁縮放" : "放大捲動"}
            </button>
          )}
        </div>

        <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer select-none">
          <input
            type="checkbox"
            checked={autoScroll}
            onChange={(e) => setAutoScroll(e.target.checked)}
            className="accent-sky-400 rounded cursor-pointer"
          />
          <Eye className="w-3.5 h-3.5 text-sky-400" />
          跟隨播放捲動
        </label>
      </div>

      {/* Collapsible Legend */}
      {showLegend && (
        <div className="bg-white text-slate-900 rounded-xl p-3 border border-slate-300 shadow overflow-x-auto">
          <div
            className={isMobile && scoreZoomed ? "min-w-[640px]" : ""}
            dangerouslySetInnerHTML={{ __html: systemsPayload.legend_svg }}
          />
        </div>
      )}

      {/* Touch-Friendly Selected Bar Action Strip on Mobile */}
      {isMobile && focusedBar && (
        <div className="bg-slate-900/90 border border-slate-700/80 rounded-xl px-2.5 py-2 flex items-center justify-between gap-2 min-w-0">
          <div className="min-w-0 flex-1">
            <div className="text-xs font-bold text-white truncate">
              第 {focusedBar.bar} 小節
              {focusedBar.section_code ? ` · 段落 ${focusedBar.section_code}` : ""}
            </div>
            <div className="text-[10px] text-slate-400 font-mono truncate">
              {focusedBar.start_sec.toFixed(1)}s · 點譜選小節
            </div>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={() => onSeek(focusedBar.start_sec)}
              className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg bg-slate-800 active:bg-slate-700 border border-slate-700 text-[11px] font-semibold text-sky-300 cursor-pointer"
            >
              <Play className="w-3 h-3" />
              播放
            </button>
            <button
              type="button"
              onClick={() => onLoopBar(focusedBar)}
              className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg bg-slate-800 active:bg-slate-700 border border-slate-700 text-[11px] font-semibold text-cyan-300 cursor-pointer"
            >
              <Repeat className="w-3 h-3" />
              0.6x
            </button>
            {!focusedBar.is_tacet && (
              <button
                type="button"
                onClick={() => onEditBar(focusedBar.bar)}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-sky-500 active:bg-sky-400 text-slate-950 text-[11px] font-bold cursor-pointer"
              >
                <Edit3 className="w-3 h-3" />
                編輯
              </button>
            )}
          </div>
        </div>
      )}

      {/* White Sheet Music Paper */}
      <div className="w-full max-w-full bg-white text-slate-900 rounded-2xl p-3 sm:p-6 shadow-2xl border border-slate-200 overflow-x-auto">
        <div className={`space-y-3 ${isMobile && scoreZoomed ? "min-w-[680px]" : "w-full"}`}>
          {systemsPayload.systems.map((sys) => (
            <div
              key={sys.index}
              ref={(el) => {
                systemRefs.current[sys.index] = el;
              }}
              className="relative w-full"
            >
              <div dangerouslySetInnerHTML={{ __html: sys.svg }} />

              {/* Bar Interactive Hitboxes + Playhead Overlay */}
              <div className="absolute inset-0 pointer-events-none">
                {sys.bars.map((box) => {
                  const leftPct = (box.x / sys.viewbox_w) * 100;
                  const widthPct = (box.w / sys.viewbox_w) * 100;
                  const isPlayingHere = currentTime >= box.start_sec && currentTime < box.end_sec;
                  const inLoop =
                    loopRange !== null &&
                    box.bar_end >= loopRange.startBar &&
                    box.bar <= loopRange.endBar;
                  const isSelected =
                    focusedBarNum !== null && focusedBarNum >= box.bar && focusedBarNum <= box.bar_end;
                  const barObj = barMap.get(box.bar);

                  const playheadFrac = isPlayingHere
                    ? Math.min(1, Math.max(0, (currentTime - box.start_sec) / Math.max(0.1, box.end_sec - box.start_sec)))
                    : 0;

                  return (
                    <div
                      key={`${sys.index}-${box.bar}`}
                      style={{ left: `${leftPct}%`, width: `${widthPct}%`, top: "14%", bottom: "8%" }}
                      onClick={() => {
                        setTappedBarNum(box.bar);
                        onSeek(box.start_sec);
                      }}
                      onDoubleClick={() => {
                        if (!box.is_tacet) onEditBar(box.bar);
                      }}
                      className={`group absolute pointer-events-auto cursor-pointer rounded transition ${
                        isSelected
                          ? "ring-2 ring-sky-500 bg-sky-500/8"
                          : inLoop
                          ? "bg-sky-400/12 ring-1 ring-sky-400/50"
                          : "hover:bg-slate-900/5"
                      }`}
                      title={`Bar ${box.bar}${box.bar_end > box.bar ? `–${box.bar_end}` : ""} (${box.start_sec.toFixed(1)}s) · 點擊播放 / 雙擊編輯`}
                    >
                      {/* Live Red Playhead */}
                      {isPlayingHere && (
                        <div
                          style={{ left: `${playheadFrac * 100}%` }}
                          className="absolute inset-y-0 w-0.5 bg-rose-500/90 shadow-[0_0_6px_rgba(244,63,94,0.8)] pointer-events-none"
                        />
                      )}

                      {/* Desktop Quick Hover Actions */}
                      {!isMobile && (
                        <div className="opacity-0 group-hover:opacity-100 transition flex items-center gap-0.5 absolute -top-2 right-1 bg-slate-900/90 text-white rounded-md px-1 py-0.5 shadow-md text-[10px]">
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onSeek(box.start_sec);
                            }}
                            className="p-0.5 hover:text-sky-300 cursor-pointer"
                            title="從此小節播放"
                          >
                            <Play className="w-3 h-3" />
                          </button>
                          {barObj && (
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                onLoopBar(barObj);
                              }}
                              className="p-0.5 hover:text-cyan-300 cursor-pointer"
                              title="0.6x 慢速循環此小節"
                            >
                              <Repeat className="w-3 h-3" />
                            </button>
                          )}
                          {!box.is_tacet && (
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                onEditBar(box.bar);
                              }}
                              className="p-0.5 hover:text-amber-300 cursor-pointer"
                              title="編輯此小節鼓點"
                            >
                              <Edit3 className="w-3 h-3" />
                            </button>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
