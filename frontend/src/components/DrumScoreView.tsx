import {offline} from "../offline/storage";
import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { ChevronDown, ChevronRight, Edit3, Eye, Gauge, Play, Repeat, ZoomIn, ZoomOut } from "lucide-react";
import { findBarIndexAt, playbackClock, usePlaybackSelector } from "../hooks/playbackClock";
import type { ScoreLayout } from "../api/client";
import type { BarData, LoopRange, RenderBarBox, RenderSystemItem, RenderSystemsPayload, ScoreDocument } from "../types/score";

interface DrumScoreViewProps {
  score: ScoreDocument;
  systemsPayload: RenderSystemsPayload | null;
  layout: ScoreLayout;
  onLayoutChange: (layout: ScoreLayout) => void;
  loopRange: LoopRange | null;
  focusedBar: number | null;
  dirtyBars: Set<number>;
  isMobile?: boolean;
  scrollRequest: { bar: number; seq: number } | null;
  onSelectBar: (barNum: number, extendLoop: boolean) => void;
  onSeek: (sec: number, play?: boolean) => void;
  onLoopBar: (bar: BarData, slow: boolean) => void;
  onEditBar: (barNum: number) => void;
}

function playheadX(box: RenderBarBox, sec: number): number {
  const bt = box.beat_times;
  const bx = box.beat_x;
  if (bt && bx && bt.length === bx.length && bt.length >= 2) {
    for (let k = 0; k < bt.length - 1; k++) {
      if (sec < bt[k + 1] || k === bt.length - 2) {
        const frac = Math.min(1, Math.max(0, (sec - bt[k]) / Math.max(1e-3, bt[k + 1] - bt[k])));
        return bx[k] + frac * (bx[k + 1] - bx[k]);
      }
    }
  }
  const frac = Math.min(1, Math.max(0, (sec - box.start_sec) / Math.max(0.1, box.end_sec - box.start_sec)));
  return box.x + frac * box.w;
}

/** Red playhead for the active system, moved per frame without React renders. */
function SystemPlayhead({ system }: { system: RenderSystemItem }) {
  const ref = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    const update = () => {
      const el = ref.current;
      if (!el) return;
      const sec = playbackClock.get();
      const box = system.bars.find((b) => sec >= b.start_sec && sec < b.end_sec);
      if (!box) {
        el.style.display = "none";
        return;
      }
      el.style.display = "block";
      el.style.left = `${(playheadX(box, sec) / system.viewbox_w) * 100}%`;
    };
    update();
    return playbackClock.subscribe(update);
  }, [system]);
  return (
    <div
      ref={ref}
      style={{ top: "22%", bottom: "14%" }}
      className="absolute w-0.5 -ml-px bg-rose-500/90 shadow-[0_0_6px_rgba(244,63,94,0.8)] pointer-events-none rounded-full"
    />
  );
}

interface SystemOverlayProps {
  system: RenderSystemItem;
  barMap: Map<number, BarData>;
  loopRange: LoopRange | null;
  focusedBar: number | null;
  activeBar: number | null;
  dirtyBars: Set<number>;
  showConfidence: boolean;
  isMobile: boolean;
  onSelectBar: (barNum: number, extendLoop: boolean) => void;
  onSeek: (sec: number, play?: boolean) => void;
  onLoopBar: (bar: BarData, slow: boolean) => void;
  onEditBar: (barNum: number) => void;
}

const SystemOverlay = memo(function SystemOverlay({
  system,
  barMap,
  loopRange,
  focusedBar,
  activeBar,
  dirtyBars,
  showConfidence,
  isMobile,
  onSelectBar,
  onSeek,
  onLoopBar,
  onEditBar,
}: SystemOverlayProps) {
  return (
    <div className="absolute inset-0 pointer-events-none">
      {system.bars.map((box) => {
        const leftPct = (box.x / system.viewbox_w) * 100;
        const widthPct = (box.w / system.viewbox_w) * 100;
        const inLoop = loopRange !== null && box.bar_end >= loopRange.startBar && box.bar <= loopRange.endBar;
        const isSelected = focusedBar !== null && focusedBar >= box.bar && focusedBar <= box.bar_end;
        const isActive = activeBar !== null && activeBar >= box.bar && activeBar <= box.bar_end;
        const barObj = barMap.get(box.bar);
        const conf = box.confidence ?? 1;
        const confTint =
          showConfidence && !box.is_tacet
            ? conf < 0.6
              ? "bg-rose-500/15"
              : conf < 0.72 || box.needs_review
              ? "bg-amber-400/15"
              : ""
            : "";
        const reason = box.review_reason ? ` · ${box.review_reason}` : "";
        const dirty = dirtyBars.has(box.bar) ? "outline-2 outline-dashed outline-violet-500 outline-offset-1" : "";

        return (
          <div
            key={`${system.index}-${box.bar}-${box.start_sec}`}
            style={{ left: `${leftPct}%`, width: `${widthPct}%`, top: "14%", bottom: "8%" }}
            onClick={(e) => {
              onSelectBar(box.bar, e.shiftKey);
              if (!e.shiftKey) onSeek(box.start_sec);
            }}
            onDoubleClick={() => {
              onEditBar(box.bar);
            }}
            className={`group absolute pointer-events-auto cursor-pointer rounded transition-colors ${confTint} ${dirty} ${
              isSelected
                ? "ring-2 ring-sky-500 bg-sky-500/10"
                : inLoop
                ? "bg-sky-400/12 ring-1 ring-sky-400/50"
                : isActive
                ? "bg-sky-300/10"
                : showConfidence && box.needs_review
                ? "ring-1 ring-amber-400/70"
                : "hover:bg-slate-900/5"
            }`}
            title={`Bar ${box.bar}${box.bar_end > box.bar ? `–${box.bar_end}` : ""} (${box.start_sec.toFixed(1)}s)${reason} · 點擊定位 / Shift+點擊延伸循環 / 雙擊編輯`}
          >
            {!isMobile && (
              <div className="opacity-0 group-hover:opacity-100 transition flex items-center gap-0.5 absolute -top-2 right-1 bg-slate-900/90 text-white rounded-md px-1 py-0.5 shadow-md text-[10px]">
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelectBar(box.bar, false);
                    onSeek(box.start_sec, true);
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
                      onLoopBar(barObj, true);
                    }}
                    className="p-0.5 hover:text-cyan-300 cursor-pointer"
                    title="0.6x 慢速循環此小節"
                  >
                    <Repeat className="w-3 h-3" />
                  </button>
                )}
                {!offline && barObj && (
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onEditBar(box.bar);
                    }}
                    className="p-0.5 hover:text-amber-300 cursor-pointer"
                    title="編輯此小節鼓點 (E)"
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
  );
});

export function DrumScoreView({
  score,
  systemsPayload,
  layout,
  onLayoutChange,
  loopRange,
  focusedBar,
  dirtyBars,
  isMobile = false,
  scrollRequest,
  onSelectBar,
  onSeek,
  onLoopBar,
  onEditBar,
}: DrumScoreViewProps) {
  const [showLegend, setShowLegend] = useState(false);
  const [autoScroll, setAutoScroll] = useState(true);
  const [showConfidence, setShowConfidence] = useState(false);
  const [scoreZoomed, setScoreZoomed] = useState(false);
  const systemRefs = useRef<Record<number, HTMLDivElement | null>>({});

  const bars = score.bars;
  const barMap = useMemo(() => new Map(bars.map((b) => [b.bar, b])), [bars]);
  const systemByBar = useMemo(() => {
    const m = new Map<number, number>();
    for (const sys of systemsPayload?.systems ?? []) {
      for (const box of sys.bars) {
        for (let n = box.bar; n <= box.bar_end; n++) if (!m.has(n)) m.set(n, sys.index);
      }
    }
    return m;
  }, [systemsPayload]);

  const activeBar = usePlaybackSelector((sec) => {
    const idx = findBarIndexAt(bars, sec);
    return idx >= 0 ? bars[idx].bar : null;
  });
  // By time, not bar: in the 2-beat layout one bar spans two rows.
  const systemStarts = useMemo(
    () => (systemsPayload?.systems ?? []).map((sys) => ({ index: sys.index, start: sys.bars[0]?.start_sec ?? 0, end: sys.bars[sys.bars.length - 1]?.end_sec ?? 0 })),
    [systemsPayload]
  );
  const activeSystemIndex = usePlaybackSelector((sec) => systemStarts.find((s) => sec >= s.start && sec < s.end)?.index ?? -1);

  useLayoutEffect(() => {
    if (!autoScroll || activeSystemIndex < 0) return;
    systemRefs.current[activeSystemIndex]?.scrollIntoView({ behavior: "instant", block: "center" });
  }, [activeSystemIndex, autoScroll]);

  useEffect(() => {
    if (!scrollRequest) return;
    const idx = systemByBar.get(scrollRequest.bar);
    if (idx !== undefined) systemRefs.current[idx]?.scrollIntoView({ behavior: "instant", block: "center" });
  }, [scrollRequest, systemByBar]);

  if (!systemsPayload) {
    return (
      <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-10 text-center text-sm text-slate-400">
        正在載入向量五線鼓譜...
      </div>
    );
  }

  const stripBarNum = focusedBar ?? activeBar ?? bars.find((b) => !b.is_tacet)?.bar ?? null;
  const stripBar = stripBarNum !== null ? barMap.get(stripBarNum) ?? null : null;

  return (
    <div className="space-y-3 min-w-0 w-full score-area" onWheel={()=>setAutoScroll(false)} onTouchMove={()=>setAutoScroll(false)}>
      {!autoScroll && <button className="tool sticky top-0 z-20" onClick={()=>setAutoScroll(true)}>回到播放位置</button>}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="text-sm font-bold text-white">鼓譜</h2>
          <button
            type="button"
            onClick={() => setShowLegend((v) => !v)}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-200 transition cursor-pointer"
          >
            {showLegend ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
            記譜圖例
          </button>
          <button
            type="button"
            onClick={() => setShowConfidence((v) => !v)}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border text-xs transition cursor-pointer ${
              showConfidence
                ? "bg-amber-400/20 border-amber-400/60 text-amber-200"
                : "bg-slate-800 hover:bg-slate-700 border-slate-700 text-slate-200"
            }`}
            title="以底色標示 AI 信心偏低與待覆核的小節"
          >
            <Gauge className="w-3.5 h-3.5" />
            信心度
          </button>
          <div className="inline-flex rounded-lg border border-slate-700 overflow-hidden text-xs" title="鼓譜每一行的長度">
            {(
              [
                ["bars", "4 小節"],
                ["two", "2 小節"],
                ["bar", `${score.meta.beats_per_bar || 4} 拍`],
                ["half", "2 拍"],
              ] as [ScoreLayout, string][]
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => onLayoutChange(key)}
                aria-pressed={layout === key}
                className={`px-2.5 py-1 font-semibold transition cursor-pointer ${
                  layout === key ? "bg-sky-500 text-slate-950" : "bg-slate-800 text-slate-300 hover:text-white"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          {isMobile && layout === "bars" && (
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

      {showLegend && (
        <div className="bg-white text-slate-900 rounded-xl p-3 border border-slate-300 shadow overflow-x-auto">
          <div
            className={isMobile && scoreZoomed ? "min-w-[640px]" : ""}
            dangerouslySetInnerHTML={{ __html: systemsPayload.legend_svg }}
          />
        </div>
      )}

      {isMobile && stripBar && (
        <div className="bg-slate-900/90 border border-slate-700/80 rounded-xl px-2.5 py-2 flex items-center justify-between gap-2 min-w-0">
          <div className="min-w-0 flex-1">
            <div className="text-xs font-bold text-white truncate">
              第 {stripBar.bar} 小節{stripBar.section_code ? ` · 段落 ${stripBar.section_code}` : ""}
            </div>
            <div className="text-[10px] text-slate-400 font-mono truncate">
              {stripBar.start_sec.toFixed(1)}s{stripBar.needs_review ? ` · ${stripBar.review_reason}` : " · 點譜選小節"}
            </div>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={() => onSeek(stripBar.start_sec,true)}
              className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg bg-slate-800 active:bg-slate-700 border border-slate-700 text-[11px] font-semibold text-sky-300 cursor-pointer"
            >
              <Play className="w-3 h-3" />
              播放
            </button>
            <button
              type="button"
              onClick={() => onLoopBar(stripBar, true)}
              className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg bg-slate-800 active:bg-slate-700 border border-slate-700 text-[11px] font-semibold text-cyan-300 cursor-pointer"
            >
              <Repeat className="w-3 h-3" />
              0.6x
            </button>
            {!offline && stripBar && (
              <button
                type="button"
                onClick={() => onEditBar(stripBar.bar)}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-sky-500 active:bg-sky-400 text-slate-950 text-[11px] font-bold cursor-pointer"
              >
                <Edit3 className="w-3 h-3" />
                編輯
              </button>
            )}
          </div>
        </div>
      )}

      <div className="w-full max-w-full bg-white text-slate-900 rounded-2xl p-3 sm:p-6 shadow-2xl border border-slate-200 overflow-x-auto">
        <div className={`space-y-3 ${isMobile && scoreZoomed && layout === "bars" ? "min-w-[680px]" : "w-full"}`}>
          {systemsPayload.systems.map((sys) => (
            <div
              key={sys.index}
              ref={(el) => {
                systemRefs.current[sys.index] = el;
              }}
              className="relative w-full scroll-my-24 mx-auto"
              style={layout === "bars" ? undefined : { maxWidth: `${Math.round(sys.viewbox_w * 1.8)}px` }}
            >
              <div dangerouslySetInnerHTML={{ __html: sys.svg }} />
              <SystemOverlay
                system={sys}
                barMap={barMap}
                loopRange={loopRange}
                focusedBar={focusedBar}
                activeBar={sys.index === activeSystemIndex ? activeBar : null}
                dirtyBars={dirtyBars}
                showConfidence={showConfidence}
                isMobile={isMobile}
                onSelectBar={onSelectBar}
                onSeek={onSeek}
                onLoopBar={onLoopBar}
                onEditBar={onEditBar}
              />
              {sys.index === activeSystemIndex && <SystemPlayhead system={sys} />}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
