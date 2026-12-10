import { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, Repeat } from "lucide-react";
import type { BarData, LoopRange, ScoreDocument, WaveformData } from "../types/score";

interface StructureTimelineProps {
  score: ScoreDocument;
  waveform: WaveformData | null;
  currentTime: number;
  loopRange: LoopRange | null;
  bpmMultiplier: 1 | 2;
  isMobile?: boolean;
  onSeek: (sec: number) => void;
  onLoopBar: (bar: BarData) => void;
}

const SECTION_COLORS = [
  "rgba(56, 189, 248, 0.16)",
  "rgba(16, 185, 129, 0.16)",
  "rgba(245, 158, 11, 0.16)",
  "rgba(168, 85, 247, 0.18)",
  "rgba(236, 72, 153, 0.15)",
  "rgba(14, 165, 233, 0.18)",
];

function fmtTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

export function StructureTimeline({
  score,
  waveform,
  currentTime,
  loopRange,
  bpmMultiplier,
  isMobile = false,
  onSeek,
  onLoopBar,
}: StructureTimelineProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [reviewIdx, setReviewIdx] = useState(0);

  const reviewBars = useMemo(() => score.bars.filter((b) => b.needs_review), [score.bars]);
  const duration = Math.max(score.meta.duration_sec, 0.1);

  const bpmPoints = useMemo(() => {
    const bars = score.bars;
    if (!bars.length) return "";
    const bpms = bars.map((b) => b.local_bpm * bpmMultiplier);
    const minB = Math.min(...bpms) - 2;
    const maxB = Math.max(...bpms) + 2;
    const span = Math.max(maxB - minB, 4);
    return bars
      .map((b) => {
        const cx = ((b.start_sec + b.end_sec) * 0.5 / duration) * 1000;
        const cy = 92 - ((b.local_bpm * bpmMultiplier - minB) / span) * 74;
        return `${cx.toFixed(1)},${cy.toFixed(1)}`;
      })
      .join(" ");
  }, [score.bars, bpmMultiplier, duration]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    // Draw section background bands
    score.sections.forEach((sec, idx) => {
      const x0 = (sec.start_sec / duration) * W;
      const x1 = (sec.end_sec / duration) * W;
      if (sec.feel === "tacet") {
        ctx.fillStyle = "rgba(30, 41, 59, 0.35)";
      } else if (sec.feel === "half_time") {
        ctx.fillStyle = "rgba(139, 92, 246, 0.22)";
      } else {
        ctx.fillStyle = SECTION_COLORS[idx % SECTION_COLORS.length];
      }
      ctx.fillRect(x0, 0, Math.max(1, x1 - x0), H);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
      ctx.beginPath();
      ctx.moveTo(x0, 0);
      ctx.lineTo(x0, H);
      ctx.stroke();
    });

    // Draw waveform bars
    const peaks = waveform?.peaks ?? [];
    if (peaks.length > 0) {
      const midY = H * 0.56;
      const barW = W / peaks.length;
      for (let i = 0; i < peaks.length; i++) {
        const tAt = (i / peaks.length) * duration;
        const played = tAt <= currentTime;
        const amp = Math.max(0.03, peaks[i]) * (H * 0.42);
        ctx.fillStyle = played ? "rgba(56, 189, 248, 0.85)" : "rgba(148, 163, 184, 0.42)";
        ctx.fillRect(i * barW, midY - amp, Math.max(1, barW - 0.35), amp * 2);
      }
    }
  }, [waveform, score.sections, duration, currentTime]);

  function handleCycleReview() {
    if (!reviewBars.length) return;
    const bar = reviewBars[reviewIdx % reviewBars.length];
    onLoopBar(bar);
    setReviewIdx((prev) => prev + 1);
  }

  return (
    <div className="bg-slate-900/75 border border-slate-800 rounded-2xl p-3 sm:p-4 space-y-2.5 sm:space-y-3 min-w-0 w-full">
      <div className="flex flex-col sm:flex-row sm:flex-wrap sm:items-center justify-between gap-2 min-w-0">
        <div
          className={
            isMobile
              ? "flex flex-nowrap items-center gap-1.5 overflow-x-auto pb-1 w-full min-w-0"
              : "flex flex-wrap items-center gap-1.5"
          }
        >
          {score.sections.map((sec) => {
            const isActive = currentTime >= sec.start_sec && currentTime < sec.end_sec;
            return (
              <button
                key={sec.id}
                type="button"
                onClick={() => onSeek(sec.start_sec)}
                title={`${sec.name} (Bar ${sec.start_bar}–${sec.end_bar}, ${(sec.avg_bpm * bpmMultiplier).toFixed(1)} BPM)`}
                className={`shrink-0 px-2.5 py-1.5 sm:py-1 rounded-md text-xs font-semibold border transition cursor-pointer ${
                  isActive
                    ? "bg-sky-500 text-slate-950 border-sky-400 shadow"
                    : sec.feel === "half_time"
                    ? "bg-violet-950/60 text-violet-200 border-violet-500/40 hover:border-violet-400"
                    : sec.feel === "tacet"
                    ? "bg-slate-900 text-slate-400 border-slate-800 hover:border-slate-600"
                    : "bg-slate-800/80 text-slate-200 border-slate-700 hover:border-sky-500/60"
                }`}
              >
                {sec.code}
                <span className="ml-1 text-[10px] opacity-75 font-mono">
                  {sec.start_bar}-{sec.end_bar}
                </span>
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {loopRange && (
            <span className="inline-flex items-center gap-1 text-[11px] font-semibold px-2.5 py-1 rounded-full bg-sky-500/15 text-sky-300 border border-sky-500/30">
              <Repeat className="w-3 h-3" />
              循環 Bar {loopRange.startBar}–{loopRange.endBar}
            </span>
          )}
          {reviewBars.length > 0 && (
            <button
              type="button"
              onClick={handleCycleReview}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 sm:py-1 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 text-amber-300 border border-amber-500/40 text-xs font-semibold transition cursor-pointer"
            >
              <AlertTriangle className="w-3.5 h-3.5" />
              跳至待覆核過門 ({reviewBars.length})
            </button>
          )}
        </div>
      </div>

      {/* Interactive Waveform + Section Labels + BPM Polyline */}
      <div
        className="relative h-20 sm:h-24 rounded-xl overflow-hidden bg-slate-950 border border-slate-800 cursor-pointer select-none touch-manipulation"
        onClick={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
          onSeek(frac * duration);
        }}
      >
        <canvas ref={canvasRef} width={1000} height={96} className="w-full h-full block" />

        {/* Section top labels */}
        <div className="absolute inset-x-0 top-1 pointer-events-none">
          {score.sections.map((sec) => {
            const leftPct = (sec.start_sec / duration) * 100;
            const widthPct = ((sec.end_sec - sec.start_sec) / duration) * 100;
            if (widthPct < 3.2) return null;
            return (
              <div
                key={sec.id}
                style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                className="absolute px-1.5 text-[10px] font-bold text-slate-200/85 truncate"
              >
                {sec.code} {sec.feel === "half_time" ? "· Half" : ""}
              </div>
            );
          })}
        </div>

        {/* Overlaid BPM Curve */}
        {bpmPoints && (
          <svg
            viewBox="0 0 1000 96"
            preserveAspectRatio="none"
            className="absolute inset-0 w-full h-full pointer-events-none"
          >
            <polyline
              fill="none"
              stroke="rgba(250, 204, 21, 0.72)"
              strokeWidth="1.6"
              points={bpmPoints}
            />
          </svg>
        )}

        {/* Review bar ticks */}
        {reviewBars.map((b) => (
          <div
            key={b.bar}
            style={{ left: `${(b.start_sec / duration) * 100}%` }}
            title={`Bar ${b.bar}: ${b.review_reason}`}
            className="absolute bottom-0 w-1 h-2 bg-amber-400/90 pointer-events-none"
          />
        ))}

        {/* Loop Highlight */}
        {loopRange && (
          <div
            style={{
              left: `${(loopRange.startSec / duration) * 100}%`,
              width: `${((loopRange.endSec - loopRange.startSec) / duration) * 100}%`,
            }}
            className="absolute inset-y-0 bg-sky-400/18 border-x-2 border-sky-400/80 pointer-events-none"
          />
        )}

        {/* Playhead */}
        <div
          style={{ left: `${Math.min(100, (currentTime / duration) * 100)}%` }}
          className="absolute inset-y-0 w-0.5 bg-rose-500 shadow-[0_0_8px_rgba(244,63,94,0.9)] pointer-events-none"
        />
      </div>

      <div className="flex items-center justify-between text-[11px] text-slate-400 font-mono">
        <span>點擊波形任意處可直接跳轉試聽 · 黃線為微加速 BPM 曲線</span>
        <span>
          {fmtTime(currentTime)} / {fmtTime(duration)}
        </span>
      </div>
    </div>
  );
}
