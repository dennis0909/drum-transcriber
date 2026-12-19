import { displayTempos } from "./Tempo";
import { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, ChevronDown, ChevronLeft, ChevronRight, ChevronUp, Repeat } from "lucide-react";
import { playbackClock, usePlaybackSelector } from "../hooks/playbackClock";
import type { LoopRange, ScoreDocument, SectionInfo, WaveformData } from "../types/score";

interface ReviewNav {
  bars: ScoreDocument["bars"];
  position: number;
  total: number;
  onPrev: () => void;
  onNext: () => void;
}

interface StructureTimelineProps {
  score: ScoreDocument;
  waveform: WaveformData | null;
  loopRange: LoopRange | null;
  bpmMultiplier: 1 | 2;
  isMobile?: boolean;
  review: ReviewNav;
  onSeek: (sec: number) => void;
}

const SECTION_COLORS = [
  "rgba(56, 189, 248, 0.16)",
  "rgba(16, 185, 129, 0.16)",
  "rgba(245, 158, 11, 0.16)",
  "rgba(168, 85, 247, 0.18)",
  "rgba(236, 72, 153, 0.15)",
  "rgba(14, 165, 233, 0.18)",
];

function sectionTheme(sec: SectionInfo, fallbackIdx: number): { band: string; pill: string; shortLabel: string } {
  const numMatch = sec.code.match(/\s+(\d+[A-Z]?|[A-Z])$/);
  const suffix = numMatch ? ` ${numMatch[1]}` : "";
  const isTacet = sec.feel === "tacet";

  if (sec.code.startsWith("Chorus")) {
    return {
      band: "rgba(245, 158, 11, 0.24)",
      pill: "bg-amber-500/20 text-amber-200 border-amber-500/45 hover:border-amber-400",
      shortLabel: `副歌${suffix}`,
    };
  }
  if (sec.code.startsWith("Pre-Chorus")) {
    return {
      band: "rgba(16, 185, 129, 0.20)",
      pill: "bg-emerald-500/15 text-emerald-200 border-emerald-500/40 hover:border-emerald-400",
      shortLabel: `導歌${suffix}`,
    };
  }
  if (sec.code.startsWith("Verse")) {
    return {
      band: "rgba(56, 189, 248, 0.16)",
      pill: "bg-sky-500/15 text-sky-200 border-sky-500/35 hover:border-sky-400",
      shortLabel: `主歌${suffix}`,
    };
  }
  if (sec.code.startsWith("Bridge")) {
    return {
      band: "rgba(168, 85, 247, 0.22)",
      pill: "bg-violet-500/20 text-violet-200 border-violet-500/45 hover:border-violet-400",
      shortLabel: `橋段${suffix}`,
    };
  }
  if (sec.code.startsWith("Interlude")) {
    return {
      band: "rgba(99, 102, 241, 0.18)",
      pill: "bg-indigo-500/15 text-indigo-200 border-indigo-500/40 hover:border-indigo-400",
      shortLabel: `間奏${suffix}`,
    };
  }
  if (sec.code === "Intro") {
    return {
      band: isTacet ? "rgba(30, 41, 59, 0.35)" : "rgba(100, 116, 139, 0.18)",
      pill: isTacet
        ? "bg-slate-900 text-slate-400 border-slate-800 hover:border-slate-600"
        : "bg-slate-800/80 text-slate-200 border-slate-700 hover:border-slate-500",
      shortLabel: isTacet ? "前奏(休)" : "前奏",
    };
  }
  if (sec.code === "Break") {
    return {
      band: "rgba(30, 41, 59, 0.35)",
      pill: "bg-slate-900 text-slate-400 border-slate-800 hover:border-slate-600",
      shortLabel: "休止",
    };
  }
  if (sec.code === "Outro") {
    return {
      band: isTacet ? "rgba(30, 41, 59, 0.35)" : "rgba(100, 116, 139, 0.18)",
      pill: isTacet
        ? "bg-slate-900 text-slate-400 border-slate-800 hover:border-slate-600"
        : "bg-slate-800/80 text-slate-200 border-slate-700 hover:border-slate-500",
      shortLabel: isTacet ? "尾奏(休)" : "尾奏",
    };
  }
  return {
    band: isTacet
      ? "rgba(30, 41, 59, 0.35)"
      : sec.feel === "half_time"
      ? "rgba(139, 92, 246, 0.22)"
      : SECTION_COLORS[fallbackIdx % SECTION_COLORS.length],
    pill:
      sec.feel === "half_time"
        ? "bg-violet-950/60 text-violet-200 border-violet-500/40 hover:border-violet-400"
        : isTacet
        ? "bg-slate-900 text-slate-400 border-slate-800 hover:border-slate-600"
        : "bg-slate-800/80 text-slate-200 border-slate-700 hover:border-sky-500/60",
    shortLabel: sec.code,
  };
}

function fmtTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

function TimeReadout({ duration }: { duration: number }) {
  const tenths = usePlaybackSelector((sec) => Math.floor(sec * 10));
  return (
    <span className="font-mono text-[11px] text-slate-400 tabular-nums">
      {fmtTime(tenths / 10)} / {fmtTime(duration)}
    </span>
  );
}

export function StructureTimeline({
  score,
  waveform,
  loopRange,
  bpmMultiplier,
  isMobile = false,
  review,
  onSeek,
}: StructureTimelineProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const playedRef = useRef<HTMLDivElement | null>(null);
  const headRef = useRef<HTMLDivElement | null>(null);
  const [showWave, setShowWave] = useState(!isMobile);
  const duration = Math.max(score.meta.duration_sec, 0.1);
  const sections = score.sections;

  const activeSection = usePlaybackSelector((sec) => {
    const idx = sections.findIndex((s) => sec >= s.start_sec && sec < s.end_sec);
    return idx;
  });

  const bpmPoints = useMemo(() => {
    const bars = score.bars;
    if (!bars.length) return "";
    const bpms = displayTempos(bars, score.meta.primary_bpm).map(t => t.bpm * bpmMultiplier);
    // Do not let an incomplete last measure flatten the curve.
    if (bpms.length > 2 && Math.abs(bpms.at(-1)! / bpms.at(-2)! - 1) > .09 && !bars.at(-1)?.tempo_mark)
      bpms.pop();
    const minB = Math.min(...bpms) - 2;
    const maxB = Math.max(...bpms) + 2;
    const span = Math.max(maxB - minB, 4);
    return bars.slice(0,bpms.length)
      .map((b, i) => {
        const cx = (((b.start_sec + b.end_sec) * 0.5) / duration) * 1000;
        const cy = 60 - ((bpms[i] - minB) / span) * 48;
        return `${cx.toFixed(1)},${cy.toFixed(1)}`;
      })
      .join(" ");
  }, [score.bars, score.meta.primary_bpm, bpmMultiplier, duration]);

  const reviewBars = review.bars;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !showWave) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    sections.forEach((sec, idx) => {
      const x0 = (sec.start_sec / duration) * W;
      const x1 = (sec.end_sec / duration) * W;
      const theme = sectionTheme(sec, idx);
      ctx.fillStyle = sec.feel === "half_time" && !sec.code.startsWith("Chorus") && !sec.code.startsWith("Verse")
        ? "rgba(139, 92, 246, 0.22)"
        : theme.band;
      ctx.fillRect(x0, 0, Math.max(1, x1 - x0), H);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
      ctx.beginPath();
      ctx.moveTo(x0, 0);
      ctx.lineTo(x0, H);
      ctx.stroke();
    });

    const peaks = waveform?.peaks ?? [];
    if (peaks.length > 0) {
      const midY = H * 0.55;
      const barW = W / peaks.length;
      ctx.fillStyle = "rgba(148, 163, 184, 0.55)";
      for (let i = 0; i < peaks.length; i++) {
        const amp = Math.max(0.03, peaks[i]) * (H * 0.42);
        ctx.fillRect(i * barW, midY - amp, Math.max(1, barW - 0.35), amp * 2);
      }
    }
  }, [waveform, sections, duration, showWave]);

  useEffect(() => {
    if (!showWave) return;
    const update = () => {
      const pct = `${Math.min(100, (playbackClock.get() / duration) * 100)}%`;
      if (playedRef.current) playedRef.current.style.width = pct;
      if (headRef.current) headRef.current.style.left = pct;
    };
    update();
    return playbackClock.subscribe(update);
  }, [duration, showWave]);

  return (
    <div className="bg-slate-900/75 border border-slate-800 rounded-2xl px-3 py-2.5 sm:px-4 space-y-2 min-w-0 w-full">
      <div className="flex flex-wrap items-center justify-between gap-2 min-w-0">
        <div
          className={`flex items-center gap-1.5 min-w-0 ${
            isMobile ? "flex-nowrap overflow-x-auto pb-0.5 w-full" : "flex-wrap"
          }`}
        >
          {sections.map((sec, idx) => {
            const theme = sectionTheme(sec, idx);
            return (
              <button
                key={sec.id}
                type="button"
                onClick={() => onSeek(sec.start_sec)}
                title={`${sec.code} · ${sec.name} · Bar ${sec.start_bar}–${sec.end_bar} · ${Math.round(sec.avg_bpm * bpmMultiplier)} BPM · ${sec.primary_cymbal}`}
                className={`shrink-0 px-2 py-1 rounded-md text-xs font-semibold border transition cursor-pointer ${
                  idx === activeSection ? "bg-sky-500 text-slate-950 border-sky-400 shadow" : theme.pill
                }`}
              >
                {theme.shortLabel}
                <span className="ml-1 text-[10px] opacity-75 font-mono">
                  {sec.start_bar}-{sec.end_bar}
                </span>
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {loopRange && (
            <span className="inline-flex items-center gap-1 text-[11px] font-semibold px-2 py-1 rounded-full bg-sky-500/15 text-sky-300 border border-sky-500/30">
              <Repeat className="w-3 h-3" />
              Bar {loopRange.startBar}
              {loopRange.endBar !== loopRange.startBar ? `–${loopRange.endBar}` : ""}
            </span>
          )}
          {review.total > 0 && (
            <div
              className="inline-flex items-center rounded-lg bg-amber-500/15 border border-amber-500/40 text-amber-200 text-xs font-semibold"
              title="待覆核小節：AI 信心偏低、過門或連音（快捷鍵 J / K）"
            >
              <button type="button" onClick={review.onPrev} className="px-1.5 py-1 hover:text-white cursor-pointer" aria-label="上一個待覆核小節">
                <ChevronLeft className="w-3.5 h-3.5" />
              </button>
              <span className="inline-flex items-center gap-1 px-1 tabular-nums">
                <AlertTriangle className="w-3.5 h-3.5" />
                待覆核 {review.position > 0 ? `${review.position}/` : ""}
                {review.total}
              </span>
              <button type="button" onClick={review.onNext} className="px-1.5 py-1 hover:text-white cursor-pointer" aria-label="下一個待覆核小節">
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
          <button
            type="button"
            onClick={() => setShowWave((v) => !v)}
            className="p-1 rounded-md text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
            title={showWave ? "收合波形" : "展開波形"}
          >
            {showWave ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
          </button>
        </div>
      </div>

      {showWave && (
        <>
          <div
            className="relative h-14 rounded-lg overflow-hidden bg-slate-950 border border-slate-800 cursor-pointer select-none touch-manipulation"
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              onSeek(Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width)) * duration);
            }}
          >
            <canvas ref={canvasRef} width={1000} height={64} className="w-full h-full block" />
            <div ref={playedRef} className="absolute inset-y-0 left-0 bg-sky-400/20 pointer-events-none" />

            <div className="absolute inset-x-0 top-0.5 pointer-events-none">
              {sections.map((sec, idx) => {
                const leftPct = (sec.start_sec / duration) * 100;
                const widthPct = ((sec.end_sec - sec.start_sec) / duration) * 100;
                if (widthPct < 3.2) return null;
                const theme = sectionTheme(sec, idx);
                return (
                  <div
                    key={sec.id}
                    style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                    className="absolute px-1.5 text-[10px] font-bold text-slate-200/85 truncate"
                  >
                    {theme.shortLabel}
                    {sec.feel === "half_time" ? " · Half" : ""}
                  </div>
                );
              })}
            </div>

            {score.bars.map(b=>{
              const m=b.tempo_mark;
              if (!m || m.kind==="start") return null;
              const t=b.beat_times[m.beat-1];
              return <span key={"tempo-"+b.bar} className="absolute top-0 text-xs pointer-events-none"
                style={{left:(100*t/duration)+"%",color:m.source==="review"?"#fbbf24":"#67e8f9"}}
                aria-label={"第 "+b.bar+" 小節 "+Math.round(m.bpm)+" BPM"}>▼</span>;
            })}
            {bpmPoints && (
              <svg viewBox="0 0 1000 64" preserveAspectRatio="none" className="absolute inset-0 w-full h-full pointer-events-none">
                <polyline fill="none" stroke="rgba(250, 204, 21, 0.6)" strokeWidth="1.4" points={bpmPoints} />
              </svg>
            )}

            {reviewBars.map((b) => (
              <div
                key={b.bar}
                style={{ left: `${(b.start_sec / duration) * 100}%` }}
                title={`Bar ${b.bar}: ${b.review_reason}`}
                className="absolute bottom-0 w-1 h-2 bg-amber-400/90 pointer-events-none"
              />
            ))}

            {loopRange && (
              <div
                style={{
                  left: `${(loopRange.startSec / duration) * 100}%`,
                  width: `${((loopRange.endSec - loopRange.startSec) / duration) * 100}%`,
                }}
                className="absolute inset-y-0 bg-sky-400/18 border-x-2 border-sky-400/80 pointer-events-none"
              />
            )}

            <div ref={headRef} className="absolute inset-y-0 w-0.5 bg-rose-500 shadow-[0_0_8px_rgba(244,63,94,0.9)] pointer-events-none" />
          </div>
          <div className="flex items-center justify-between text-[11px] text-slate-500">
            <span>點擊波形跳轉 · 黃線為確認的段落 BPM</span>
            <TimeReadout duration={duration} />
          </div>
        </>
      )}
    </div>
  );
}
