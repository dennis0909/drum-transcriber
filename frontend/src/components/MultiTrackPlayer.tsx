import {offline,pinned,watchConnection} from "../offline/storage";
import { useBackgroundPlayback } from "../hooks/useBackgroundPlayback";
import { createClickBus } from "./clickBus";
import { CROSSFADE_SEC, HANDOFF_LEAD_SEC, playClockTrack } from "./clockTrack";
import { DecodeCache } from "./DecodeCache";
import { ClickQueue, trainerRate, TRAINER_STEP } from "./clickSchedule";
import { bpmRateBounds, bpmToRate, isStretchedRate, rateToBpm, stepBpmRate } from "./playbackRate";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  Bell,
  ChevronUp,
  Disc3,
  Loader2,
  Minus,
  Pause,
  Play,
  Plus,
  Repeat,
  SlidersHorizontal,
  Square,
  Timer,
  TrendingUp,
  Volume2,
  X,
} from "lucide-react";
import { customMixUrl, INSTRUMENT_TRACKS, mediaUrl, type InstrumentTrack, type MediaTrack, type MixEntry } from "../api/client";
import { TempoCue, beatBpm, displayTempos } from "./Tempo";
import { findBarIndexAt, playbackClock, usePlaybackSelector } from "../hooks/playbackClock";
import type { DrumKitOption, LoopRange, ScoreDocument } from "../types/score";

const MOBILE_SPEED_CYCLE = [1.0, 0.8, 0.6, 0.5, 0.25];
// Bound the amount of queued audio when changing tempo or stopping.
// A UI frame can be delayed independently of the audio clock. Queue enough
// audio to cover a brief main-thread stall, cancelling on transport changes.
const METRO_LOOKAHEAD_SEC = 0.26;
const TRANSPORT_POLL_MS = 15;

const MIX_RELOAD_DEBOUNCE_MS = 600;

type TrackKey = "original" | "drums" | "no_drums" | "synth" | InstrumentTrack;
type MixerChannelKey = TrackKey | "metronome";
type PresetMode = "lr_split" | "drums_ab" | "backing_synth" | "original_only" | "synth_only";
type PlayMode = PresetMode | "custom";

interface ChannelConfig {
  key: MixerChannelKey;
  label: string;
  volume: number;
  pan: number;
  muted: boolean;
  solo: boolean;
  accent: string;
}

interface MultiTrackPlayerProps {
  songId: string;
  score: ScoreDocument;
  synthRev: number;
  drumKits?: DrumKitOption[];
  activeDrumKit?: string;
  switchingKit?: boolean;
  onSwitchDrumKit?: (kitId: string) => void;
  loopRange: LoopRange | null;
  loopPendingStart: number | null;
  playbackRate: number;
  bpmMultiplier?: 1 | 2;
  isMobile?: boolean;
  onPlaybackRateChange: (rate: number) => void;
  onSetLoopPoint: (point: "A" | "B", barNum: number) => void;
  onClearLoop: () => void;
  seekRequest: { sec: number; seq: number } | null;
  playRequestSeq: number;
  instrumentsReady: boolean;
  instrumentsProgress: number | null;
  onSeparateInstruments: () => void;
}

const PRESET_SPECS: Record<
  PresetMode,
  {
    label: string;
    short: string;
    track: MediaTrack;
    usesSynth: boolean;
    channels: Partial<Record<TrackKey, { volume: number; pan: number }>>;
  }
> = {
  lr_split: {
    label: "左原曲 / 右採譜",
    short: "左右對照",
    track: "compare_mix",
    usesSynth: true,
    channels: {
      original: { volume: 0.78, pan: -0.85 },
      synth: { volume: 0.95, pan: 0.85 },
    },
  },
  drums_ab: {
    label: "純鼓 vs 採譜 A/B",
    short: "純鼓 A/B",
    track: "drums_ab",
    usesSynth: true,
    channels: {
      drums: { volume: 0.85, pan: -0.7 },
      synth: { volume: 0.95, pan: 0.7 },
    },
  },
  backing_synth: {
    label: "無鼓伴奏 + 採譜鼓",
    short: "伴奏+採譜",
    track: "backing_plus_drums",
    usesSynth: true,
    channels: {
      no_drums: { volume: 0.82, pan: 0.0 },
      synth: { volume: 0.95, pan: 0.0 },
    },
  },
  original_only: {
    label: "僅原曲",
    short: "原曲",
    track: "original",
    usesSynth: false,
    channels: {
      original: { volume: 0.95, pan: 0.0 },
    },
  },
  synth_only: {
    label: "僅採譜鼓",
    short: "採譜鼓",
    track: "synth",
    usesSynth: true,
    channels: {
      synth: { volume: 0.95, pan: 0.0 },
    },
  },
};

const PRESET_ORDER: PresetMode[] = ["lr_split", "drums_ab", "backing_synth", "original_only", "synth_only"];
const AUDIO_TRACKS: TrackKey[] = ["original", "drums", "no_drums", "synth", ...INSTRUMENT_TRACKS];
const INSTRUMENT_SET = new Set<string>(INSTRUMENT_TRACKS);

const DEFAULT_METRO_VOLUME = 0.9;
const MAX_METRO_VOLUME = 2.0;

const BASE_CHANNELS: ChannelConfig[] = [
  { key: "original", label: "原曲混音", volume: 0.78, pan: -0.85, muted: false, solo: false, accent: "text-slate-200" },
  { key: "drums", label: "純鼓軌 (AI)", volume: 0.85, pan: 0.0, muted: true, solo: false, accent: "text-amber-300" },
  { key: "no_drums", label: "無鼓伴奏", volume: 0.82, pan: 0.0, muted: true, solo: false, accent: "text-emerald-300" },
  { key: "synth", label: "採譜鼓組", volume: 0.95, pan: 0.85, muted: false, solo: false, accent: "text-sky-300" },
  { key: "guitar", label: "吉他", volume: 0.85, pan: 0.0, muted: true, solo: false, accent: "text-orange-300" },
  { key: "bass", label: "貝斯", volume: 0.85, pan: 0.0, muted: true, solo: false, accent: "text-lime-300" },
  { key: "vocals", label: "人聲", volume: 0.85, pan: 0.0, muted: true, solo: false, accent: "text-pink-300" },
  { key: "piano", label: "鋼琴 / 鍵盤", volume: 0.85, pan: 0.0, muted: true, solo: false, accent: "text-cyan-300" },
  { key: "other", label: "其他", volume: 0.85, pan: 0.0, muted: true, solo: false, accent: "text-slate-300" },
  { key: "metronome", label: "節拍器", volume: DEFAULT_METRO_VOLUME, pan: 0.0, muted: true, solo: false, accent: "text-violet-300" },
];

function channelsForPreset(preset: PresetMode, current?: ChannelConfig[]): ChannelConfig[] {
  const spec = PRESET_SPECS[preset];
  const src = current ?? BASE_CHANNELS;
  return src.map((ch) => {
    if (ch.key === "metronome") return ch;
    const cfg = spec.channels[ch.key];
    if (cfg) {
      return { ...ch, volume: cfg.volume, pan: cfg.pan, muted: false, solo: false };
    }
    return { ...ch, muted: true, solo: false };
  });
}

function isTrackAudible(chs: ChannelConfig[], key: TrackKey): boolean {
  const hasSolo = chs.some((c) => c.key !== "metronome" && c.solo);
  const ch = chs.find((c) => c.key === key);
  if (!ch) return false;
  return (hasSolo ? ch.solo : !ch.muted) && ch.volume > 0;
}

function isMetronomeAudible(chs: ChannelConfig[]): boolean {
  const metro = chs.find((c) => c.key === "metronome");
  if (!metro) return false;
  return !metro.muted && metro.volume > 0;
}

function fmtClock(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

type ClickGrid = 4 | 8 | 16;
/** 0 = beat 1 (accent), 1 = other beats, 2 = 8th "&", 3 = 16th "e"/"a". */
type ClickLevel = 0 | 1 | 2 | 3;
type ClickTimbreId = "digital" | "woodblock" | "cowbell" | "stick" | "bell";
type BeatLedStyle = "numbers" | "traffic";
interface MetroClick {
  t: number;
  level: ClickLevel;
}
interface CountInLedState {
  beat: number;
  bar: number;
  totalBars: number;
}
const CLICK_GRIDS: ClickGrid[] = [4, 8, 16];
const COUNT_IN_BARS_OPTIONS = [0, 1, 2, 4] as const;
type CountInBars = (typeof COUNT_IN_BARS_OPTIONS)[number];
const MIN_CLICK_OFFSET_MS = -100;
const MAX_CLICK_OFFSET_MS = 100;
const METRO_PREFS_KEY = "drumforge_metro_prefs_v2";

const CLICK_TIMBRES: { id: ClickTimbreId; label: string; hint: string }[] = [
  { id: "digital", label: "電子方波", hint: "尖銳穿透" },
  { id: "woodblock", label: "木魚", hint: "經典節拍器" },
  { id: "cowbell", label: "牛鈴", hint: "搖滾穿透" },
  { id: "stick", label: "鼓棒", hint: "鼓棒敲擊" },
  { id: "bell", label: "高音叮", hint: "清亮不刺耳" },
];

interface MetroPrefs {
  timbre: ClickTimbreId;
  volume: number;
  offsetMs: number;
  bypassOffset: boolean;
  grids: ClickGrid[];
  countInBars: CountInBars;
  ledVisible: boolean;
  ledStyle: BeatLedStyle;
}

const DEFAULT_METRO_PREFS: MetroPrefs = {
  timbre: "digital",
  volume: DEFAULT_METRO_VOLUME,
  offsetMs: 0,
  bypassOffset: false,
  grids: [4],
  countInBars: 0,
  ledVisible: true,
  ledStyle: "numbers",
};

function loadMetroPrefs(): MetroPrefs {
  try {
    // Legacy compensation was calibrated against two different clocks.
    // Leave v1 intact for rollback, and migrate everything except that offset.
    const saved = window.localStorage.getItem(METRO_PREFS_KEY);
    const raw = saved ?? window.localStorage.getItem("drumforge_metro_prefs_v1");
    if (!raw) return DEFAULT_METRO_PREFS;
    const parsed = JSON.parse(raw) as Partial<MetroPrefs>;
    const timbre = CLICK_TIMBRES.some((t) => t.id === parsed.timbre) ? (parsed.timbre as ClickTimbreId) : DEFAULT_METRO_PREFS.timbre;
    const volume =
      typeof parsed.volume === "number" && Number.isFinite(parsed.volume)
        ? Math.max(0, Math.min(MAX_METRO_VOLUME, parsed.volume))
        : DEFAULT_METRO_VOLUME;
    const offsetMs =
      saved && typeof parsed.offsetMs === "number" && Number.isFinite(parsed.offsetMs)
        ? Math.max(MIN_CLICK_OFFSET_MS, Math.min(MAX_CLICK_OFFSET_MS, Math.round(parsed.offsetMs / 5) * 5))
        : 0;
    const grids = Array.isArray(parsed.grids)
      ? parsed.grids.filter((g): g is ClickGrid => CLICK_GRIDS.includes(g as ClickGrid))
      : DEFAULT_METRO_PREFS.grids;
    const countInBars = COUNT_IN_BARS_OPTIONS.includes(parsed.countInBars as CountInBars)
      ? (parsed.countInBars as CountInBars)
      : DEFAULT_METRO_PREFS.countInBars;
    const ledVisible = typeof parsed.ledVisible === "boolean" ? parsed.ledVisible : DEFAULT_METRO_PREFS.ledVisible;
    const ledStyle: BeatLedStyle = parsed.ledStyle === "traffic" ? "traffic" : DEFAULT_METRO_PREFS.ledStyle;
    return { timbre, volume, offsetMs, bypassOffset: parsed.bypassOffset === true, grids, countInBars, ledVisible, ledStyle };
  } catch {
    return DEFAULT_METRO_PREFS;
  }
}

function saveMetroPrefs(prefs: MetroPrefs): void {
  try {
    window.localStorage.setItem(METRO_PREFS_KEY, JSON.stringify(prefs));
  } catch {
    // ignore storage failures (private browsing / quota)
  }
}

const CLICK_SOUND: Record<ClickLevel, { hz: number; gain: number; dur: number }> = {
  0: { hz: 1600, gain: 1.4, dur: 0.06 },
  1: { hz: 1100, gain: 1.05, dur: 0.052 },
  2: { hz: 880, gain: 0.65, dur: 0.038 },
  3: { hz: 700, gain: 0.45, dur: 0.03 },
};

const WOODBLOCK_SOUND: Record<ClickLevel, { f1: number; f2: number; noiseHz: number; gain: number; dur: number }> = {
  0: { f1: 1480, f2: 2480, noiseHz: 2400, gain: 1.45, dur: 0.055 },
  1: { f1: 980, f2: 1640, noiseHz: 1700, gain: 1.05, dur: 0.048 },
  2: { f1: 800, f2: 1340, noiseHz: 1700, gain: 0.68, dur: 0.042 },
  3: { f1: 660, f2: 1100, noiseHz: 1700, gain: 0.46, dur: 0.035 },
};

const COWBELL_SOUND: Record<ClickLevel, { f1: number; f2: number; gain: number; dur: number }> = {
  0: { f1: 845, f2: 1255, gain: 1.45, dur: 0.085 },
  1: { f1: 560, f2: 845, gain: 1.05, dur: 0.075 },
  2: { f1: 680, f2: 1010, gain: 0.65, dur: 0.065 },
  3: { f1: 510, f2: 755, gain: 0.44, dur: 0.05 },
};

const STICK_SOUND: Record<ClickLevel, { hz: number; gain: number; dur: number }> = {
  0: { hz: 2900, gain: 1.55, dur: 0.032 },
  1: { hz: 2150, gain: 1.15, dur: 0.028 },
  2: { hz: 1750, gain: 0.72, dur: 0.024 },
  3: { hz: 1450, gain: 0.5, dur: 0.02 },
};

const BELL_SOUND: Record<ClickLevel, { hz: number; gain: number; dur: number }> = {
  0: { hz: 2200, gain: 1.35, dur: 0.075 },
  1: { hz: 1480, gain: 0.98, dur: 0.065 },
  2: { hz: 1180, gain: 0.62, dur: 0.055 },
  3: { hz: 980, gain: 0.42, dur: 0.045 },
};

/** Click times on the AI beat grid; 8ths and 16ths split each beat evenly, so they follow tempo drift. */
function buildClickTrack(beats: ScoreDocument["beats"], grids: ReadonlySet<ClickGrid>, end: number): MetroClick[] {
  const out: MetroClick[] = [];
  if (grids.size === 0) return out;
  const eighths = grids.has(8) || grids.has(16);
  for (let i = 0; i < beats.length; i++) {
    const t0 = beats[i].time_sec;
    const span = i + 1 < beats.length ? beats[i + 1].time_sec - t0 : end - t0;
    out.push({ t: t0, level: beats[i].is_downbeat ? 0 : 1 });
    if (!(span > 0 && span < 2)) continue;
    if (grids.has(16)) out.push({ t: t0 + span / 4, level: 3 });
    if (eighths) out.push({ t: t0 + span / 2, level: 2 });
    if (grids.has(16)) out.push({ t: t0 + (3 * span) / 4, level: 3 });
  }
  return out;
}

/** Beat-indicator LED strip synced to playback & count-in; re-renders only on integer beat changes. */
function BeatIndicator({
  score,
  isPlaying,
  countInLed,
  compact = false,
  metronomeOn,
  ledStyle,
  onCycleLedStyle,
  onToggleMetronome,
}: {
  score: ScoreDocument;
  isPlaying: boolean;
  countInLed: CountInLedState | null;
  compact?: boolean;
  metronomeOn: boolean;
  ledStyle: BeatLedStyle;
  onCycleLedStyle?: () => void;
  onToggleMetronome?: () => void;
}) {
  const beatsPerBar = Math.max(2, Math.min(8, score.meta.beats_per_bar || 4));
  const liveBeat = usePlaybackSelector((sec) => {
    const idx = findBarIndexAt(score.bars, sec);
    if (idx < 0) return 0;
    const bar = score.bars[idx];
    if (sec + 0.015 < bar.start_sec) return 0;
    let beat = 1;
    bar.beat_times.forEach((t, k) => {
      if (sec + 0.015 >= t) beat = k + 1;
    });
    return beat;
  });

  const activeBeat = countInLed ? countInLed.beat : isPlaying ? liveBeat : 0;

  const lamps = Array.from({ length: beatsPerBar }, (_, idx) => {
    const beatNum = idx + 1;
    const lit = activeBeat === beatNum;
    if (ledStyle === "traffic") {
      let cls = beatNum === 1 ? "bg-rose-950/60 border-rose-800/70" : "bg-emerald-950/55 border-emerald-800/70";
      if (lit) {
        cls =
          beatNum === 1
            ? "bg-rose-500 border-rose-200 shadow-[0_0_20px_rgba(244,63,94,0.95)] scale-[1.03]"
            : "bg-emerald-400 border-emerald-200 shadow-[0_0_18px_rgba(52,211,153,0.95)] scale-[1.03]";
      }
      return (
        <span
          key={beatNum}
          className={`flex-1 rounded-lg border-2 transition-all duration-75 ${compact ? "h-6" : "h-8"} ${cls}`}
        />
      );
    }

    let cls = "bg-slate-900/90 text-slate-500 border-slate-700/80";
    if (lit) {
      if (beatNum === 1) {
        cls = "bg-amber-400 text-slate-950 border-amber-200 shadow-[0_0_20px_rgba(251,191,36,0.95)] scale-[1.03]";
      } else if (countInLed) {
        cls = "bg-violet-400 text-slate-950 border-violet-200 shadow-[0_0_18px_rgba(167,139,250,0.95)] scale-[1.03]";
      } else {
        cls = "bg-sky-400 text-slate-950 border-sky-200 shadow-[0_0_18px_rgba(56,189,248,0.95)] scale-[1.03]";
      }
    }
    return (
      <span
        key={beatNum}
        className={`flex-1 inline-flex items-center justify-center rounded-lg border-2 font-mono font-extrabold transition-all duration-75 ${
          compact ? "h-6 text-sm" : "h-8 text-base"
        } ${cls}`}
      >
        {beatNum}
      </span>
    );
  });

  const lampsGap = compact ? "gap-1.5" : "gap-2.5";

  return (
    <div
      className={`flex w-full items-center ${lampsGap} rounded-xl bg-slate-950 border transition ${
        metronomeOn ? "border-violet-500/45" : "border-slate-800"
      } ${compact ? "px-2 py-1" : "px-3 py-1.5"}`}
      aria-label="節拍燈號"
    >
      {countInLed && (
        <span
          className={`shrink-0 font-mono font-bold rounded bg-violet-500/20 text-violet-200 border border-violet-400/50 mr-0.5 whitespace-nowrap ${
            compact ? "px-1.5 py-0.5 text-[10px]" : "px-1.5 py-0.5 text-[11px]"
          }`}
        >
          預備 {countInLed.bar}/{countInLed.totalBars}
        </span>
      )}
      {onCycleLedStyle ? (
        <button
          type="button"
          onClick={onCycleLedStyle}
          title="點擊切換 1234 / 紅綠綠綠"
          aria-label="切換節拍燈號樣式"
          className={`flex-1 flex items-center ${lampsGap} min-w-0 cursor-pointer`}
        >
          {lamps}
        </button>
      ) : (
        <div className={`flex-1 flex items-center ${lampsGap} min-w-0`}>{lamps}</div>
      )}
      {onToggleMetronome && (
        <button
          type="button"
          onClick={onToggleMetronome}
          className={`shrink-0 ml-0.5 w-2.5 h-2.5 rounded-full transition cursor-pointer ${
            metronomeOn ? "bg-violet-400 shadow-[0_0_6px_rgba(167,139,250,0.9)]" : "bg-slate-700 hover:bg-slate-500"
          }`}
          title={metronomeOn ? "點擊關閉 Click 聲音" : "點擊開啟 Click 聲音"}
          aria-label={metronomeOn ? "關閉 Click 聲音" : "開啟 Click 聲音"}
        />
      )}
    </div>
  );
}

/** Clock + bar/beat readout; re-renders ~10x per second instead of every frame. */
function TransportReadout({ score, compact, busy }: { score: ScoreDocument; compact: boolean; busy: boolean }) {
  const tenths = usePlaybackSelector((sec) => Math.floor(sec * 10));
  const barBeat = usePlaybackSelector((sec) => {
    const idx = findBarIndexAt(score.bars, sec);
    if (idx < 0) return "";
    const bar = score.bars[idx];
    let beat = 1;
    bar.beat_times.forEach((t, k) => {
      if (sec + 0.02 >= t) beat = k + 1;
    });
    return `${bar.bar}·${beat}`;
  });
  const [barNum, beatNum] = barBeat ? barBeat.split("·") : ["1", "1"];
  if (compact) {
    return (
      <div className="min-w-0 pl-0.5">
        <div className="text-[11px] font-mono font-bold text-white leading-tight tabular-nums">{fmtClock(tenths / 10)}</div>
        <div className="text-[10px] font-mono text-sky-300 truncate">{busy ? "準備音軌中…" : `Bar ${barNum}·B${beatNum}`}</div>
      </div>
    );
  }
  return (
    <div className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-800 font-mono text-xs flex items-center gap-3 tabular-nums">
      <span className="text-white font-bold">{fmtClock(tenths / 10)}</span>
      <span className="text-slate-600">|</span>
      <span className="text-sky-300 font-semibold">{busy ? "準備音軌中…" : `Bar ${barNum} · Beat ${beatNum}`}</span>
    </div>
  );
}

export function MultiTrackPlayer({
  songId,
  score,
  synthRev,
  drumKits = [],
  activeDrumKit = "black_pearl",
  switchingKit = false,
  onSwitchDrumKit,
  loopRange,
  loopPendingStart,
  playbackRate,
  bpmMultiplier = 1,
  isMobile = false,
  onPlaybackRateChange,
  onSetLoopPoint,
  onClearLoop,
  seekRequest,
  playRequestSeq,
  instrumentsReady,
  instrumentsProgress,
  onSeparateInstruments,
}: MultiTrackPlayerProps) {
  const [initialMetroPrefs] = useState<MetroPrefs>(() => loadMetroPrefs());
  const [playMode, setPlayMode] = useState<PlayMode>("lr_split");
  const [channels, setChannels] = useState<ChannelConfig[]>(() =>
    channelsForPreset("lr_split").map((c) => (c.key === "metronome" ? { ...c, volume: initialMetroPrefs.volume } : c)),
  );
  const [isPlaying, setIsPlaying] = useState(false);
  const [playError, setPlayError] = useState("");
  const [starting, setStarting] = useState(false);
  const intent = useRef(false);
  const preRollOrigin = useRef(0);
  const [loadingCustom, setLoadingCustom] = useState(false);
  const [mixerOpen, setMixerOpen] = useState(false);
  const [countInBars, setCountInBars] = useState<CountInBars>(initialMetroPrefs.countInBars);
  const [countingIn, setCountingIn] = useState(false);
  const [countInLed, setCountInLed] = useState<CountInLedState | null>(null);
  const [trainer, setTrainer] = useState(false);
  const [clickGrids, setClickGrids] = useState<ReadonlySet<ClickGrid>>(() => new Set<ClickGrid>(initialMetroPrefs.grids));
  const [clickTimbre, setClickTimbre] = useState<ClickTimbreId>(initialMetroPrefs.timbre);
  const [practiceOffsetMs, setPracticeOffsetMs] = useState(initialMetroPrefs.offsetMs);
  const [bypassOffset, setBypassOffset] = useState(initialMetroPrefs.bypassOffset);
  const clickOffsetMs = bypassOffset ? 0 : practiceOffsetMs;
  const [ledVisible, setLedVisible] = useState<boolean>(initialMetroPrefs.ledVisible);
  const [ledStyle, setLedStyle] = useState<BeatLedStyle>(initialMetroPrefs.ledStyle);
  const toggleLedStyle = () => setLedStyle((prev) => (prev === "numbers" ? "traffic" : "numbers"));
  const [metroPanelOpen, setMetroPanelOpen] = useState(false);
  const metroAnchorRef = useRef<HTMLDivElement | null>(null);

  const singleAudioRef = useRef<HTMLAudioElement | null>(null);
  const mediaListeners = useRef<AbortController | null>(null);
  const loadedSrcRef = useRef<string>("");
  const pendingPresetSeekRef = useRef<number | null>(null);
  const prevSongIdRef = useRef<string | null>(null);
  const prevSynthRevRef = useRef<number>(synthRev);

  const audioCtxRef = useRef<AudioContext | null>(null);
  const buffersRef = useRef(new DecodeCache());
  const activeSourcesRef = useRef<Partial<Record<TrackKey, ReturnType<typeof playClockTrack>>>>({});
  const gainNodesRef = useRef<Partial<Record<TrackKey, GainNode>>>({});
  const panNodesRef = useRef<Partial<Record<TrackKey, StereoPannerNode>>>({});
  const presetSourceRef = useRef<ReturnType<typeof playClockTrack> | null>(null);
  const presetGainRef = useRef<GainNode | null>(null);
  const customAnchorRef = useRef<{ ctxTime: number; offsetSec: number; rate: number }>({
    ctxTime: 0,
    offsetSec: 0,
    rate: 1.0,
  });
  const pendingAnchorRef = useRef<{ ctxTime: number; offsetSec: number; rate: number } | null>(null);
  const playSessionRef = useRef<number>(0);
  // The media element is only a streaming option when Click is silent.
  const webAudioRef = useRef(false);
  const mixReloadTimerRef = useRef<number | null>(null);
  const prevRateRef = useRef(playbackRate);

  const queue = useRef(new ClickQueue());
  const lap = useRef(0);
  const trainerTarget = useRef<number | null>(null);
  const clickTrackRef = useRef<MetroClick[]>([]);
  const countInTimerRef = useRef<number | null>(null);
  const countInSourcesRef = useRef<AudioScheduledSourceNode[]>([]);
  const countInSessionRef = useRef<number>(0);
  const countInActiveRef = useRef<boolean>(false);
  const clickBusRef = useRef<{ ctx: AudioContext; input: GainNode } | null>(null);
  const noiseBufferRef = useRef<{ ctx: AudioContext; buffer: AudioBuffer } | null>(null);

  const channelsRef = useRef(channels);
  channelsRef.current = channels;
  const loopRef = useRef(loopRange);
  loopRef.current = loopRange;
  const playModeRef = useRef(playMode);
  playModeRef.current = playMode;
  const isPlayingRef = useRef(isPlaying);
  isPlayingRef.current = isPlaying;
  const playbackRateRef = useRef(playbackRate);
  playbackRateRef.current = playbackRate;
  const durationRef = useRef(score.meta.duration_sec);
  durationRef.current = score.meta.duration_sec;
  const scoreRef = useRef(score);
  scoreRef.current = score;
  const songIdRef = useRef(songId);
  songIdRef.current = songId;
  const synthRevRef = useRef(synthRev);
  synthRevRef.current = synthRev;
  const countInBarsRef = useRef(countInBars);
  countInBarsRef.current = countInBars;
  const clickTimbreRef = useRef(clickTimbre);
  clickTimbreRef.current = clickTimbre;
  const clickOffsetMsRef = useRef(clickOffsetMs);
  clickOffsetMsRef.current = clickOffsetMs;

  const metroVolumeVal = channels.find((c) => c.key === "metronome")?.volume ?? DEFAULT_METRO_VOLUME;
  useEffect(() => {
    saveMetroPrefs({
      timbre: clickTimbre,
      volume: metroVolumeVal,
      offsetMs: practiceOffsetMs,
      bypassOffset,
      grids: CLICK_GRIDS.filter((g) => clickGrids.has(g)),
      countInBars,
      ledVisible,
      ledStyle,
    });
  }, [clickTimbre, metroVolumeVal, practiceOffsetMs, bypassOffset, clickGrids, countInBars, ledVisible, ledStyle]);

  const cycleCountInBars = () =>
    setCountInBars((prev) => COUNT_IN_BARS_OPTIONS[(COUNT_IN_BARS_OPTIONS.indexOf(prev) + 1) % COUNT_IN_BARS_OPTIONS.length]);
  const trainerRef = useRef(trainer);
  trainerRef.current = trainer;
  const onRateChangeRef = useRef(onPlaybackRateChange);
  onRateChangeRef.current = onPlaybackRateChange;
  const onSetLoopPointRef = useRef(onSetLoopPoint);
  onSetLoopPointRef.current = onSetLoopPoint;

  const clickTrack = useMemo(() => buildClickTrack(score.beats, clickGrids, score.bars.at(-1)?.end_sec ?? score.meta.duration_sec), [score, clickGrids]);
  useLayoutEffect(() => {
    clickTrackRef.current = clickTrack;
    if (countInActiveRef.current) cancelCountIn();
    queue.current.cancel("grid or timbre changed");
    // Offset changes apply to the next unscheduled beat. Retain queued keys
    // so the lookback window cannot replay a beat that has already sounded.
  }, [clickTrack, clickTimbre]);

  useEffect(() => {
    if (!metroPanelOpen) return;
    const onDown = (e: PointerEvent) => {
      if (!metroAnchorRef.current?.contains(e.target as Node)) setMetroPanelOpen(false);
    };
    document.addEventListener("pointerdown", onDown);
    return () => document.removeEventListener("pointerdown", onDown);
  }, [metroPanelOpen]);

  const background = useBackgroundPlayback({
    title: score.meta.title, duration: score.meta.duration_sec, rate: playbackRate,
    playing: isPlaying || countingIn, busy: starting || countingIn,
    position: getCurrentClockSec, seek: seekAll, pause: pausePlayback, stop: stopPlayback,
    play: () => {
      if (!intent.current && !countInActiveRef.current && !isPlayingRef.current) startPlayback();
    },
  });

  function ensureAudioContext(): AudioContext {
    if (!audioCtxRef.current) {
      const Ctx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = audioCtxRef.current = new Ctx();
      ctx.onstatechange = () => {
        // A system interruption can stop Web Audio without a media pause event.
        if (ctx !== audioCtxRef.current || ctx.state === "running" || ctx.state === "closed") return;
        if ((webAudioRef.current && isPlayingRef.current) || countInActiveRef.current) pausePlayback();
      };
    }
    return audioCtxRef.current;
  }

  function ensureClickBus(ctx: AudioContext): AudioNode {
    if (clickBusRef.current?.ctx === ctx) return clickBusRef.current.input;
    const input = createClickBus(ctx);
    clickBusRef.current = { ctx, input };
    return input;
  }

  function ensureNoiseBuffer(ctx: AudioContext): AudioBuffer {
    if (noiseBufferRef.current?.ctx === ctx) return noiseBufferRef.current.buffer;
    const len = Math.max(1, Math.round(ctx.sampleRate * 0.06));
    const buffer = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < len; i++) {
      data[i] = Math.random() * 2 - 1;
    }
    noiseBufferRef.current = { ctx, buffer };
    return buffer;
  }

  function stopCustomSources() {
    pendingAnchorRef.current = null;
    presetSourceRef.current?.stop();
    presetSourceRef.current = null;
    presetGainRef.current?.disconnect();
    presetGainRef.current = null;
    for (const key of AUDIO_TRACKS) {
      activeSourcesRef.current[key]?.stop();
      gainNodesRef.current[key]?.disconnect();
      panNodesRef.current[key]?.disconnect();
    }
    activeSourcesRef.current = {};
    gainNodesRef.current = {};
    panNodesRef.current = {};
  }

  function promotePendingAnchor(now: number) {
    const pending = pendingAnchorRef.current;
    if (pending && now >= pending.ctxTime) {
      customAnchorRef.current = pending;
      pendingAnchorRef.current = null;
    }
  }

  function getCustomClockSec(): number {
    const ctx = audioCtxRef.current;
    if (isPlayingRef.current && ctx) promotePendingAnchor(ctx.currentTime);
    const { ctxTime, offsetSec, rate } = customAnchorRef.current;
    if (!isPlayingRef.current || !ctx || ctxTime <= 0) {
      return Math.max(0, Math.min(offsetSec, durationRef.current));
    }
    const elapsed = Math.max(0, ctx.currentTime - ctxTime);
    return Math.max(0, Math.min(offsetSec + elapsed * rate, durationRef.current));
  }

  function getCurrentClockSec(): number {
    if (webAudioRef.current) {
      return getCustomClockSec();
    }
    const el = singleAudioRef.current;
    if (pendingPresetSeekRef.current !== null && (!el || el.readyState < 1)) {
      return pendingPresetSeekRef.current;
    }
    if (el) {
      return Math.max(0, Math.min(el.currentTime || 0, durationRef.current));
    }
    return 0;
  }

  function applyCustomRouting(chs: ChannelConfig[]) {
    const hasSolo = chs.some((c) => c.key !== "metronome" && c.solo);
    for (const ch of chs) {
      if (ch.key === "metronome") continue;
      const gNode = gainNodesRef.current[ch.key];
      const pNode = panNodesRef.current[ch.key];
      const audible = hasSolo ? ch.solo : !ch.muted;
      if (gNode) gNode.gain.value = audible ? ch.volume : 0;
      if (pNode) pNode.pan.value = ch.pan;
    }
  }

  function presetTrackUrl(mode: PresetMode, targetSongId = songId, targetRev = synthRev): string {
    const spec = PRESET_SPECS[mode];
    return mediaUrl(targetSongId, spec.track, spec.usesSynth ? targetRev : 0);
  }

  function customMixUrlFor(chs: ChannelConfig[]): string {
    const entries: MixEntry[] = AUDIO_TRACKS.filter((k) => isTrackAudible(chs, k)).map((k) => {
      const ch = chs.find((c) => c.key === k);
      return { track: k, gain: ch?.volume ?? 0, pan: ch?.pan ?? 0 };
    });
    return customMixUrl(songIdRef.current, entries.length ? entries : [{ track: "original", gain: 0, pan: 0 }], synthRevRef.current);
  }

  function scheduleMixReload() {
    if (mixReloadTimerRef.current !== null) window.clearTimeout(mixReloadTimerRef.current);
    mixReloadTimerRef.current = window.setTimeout(() => {
      mixReloadTimerRef.current = null;
      if (playModeRef.current !== "custom" || webAudioRef.current) return;
      const url = customMixUrlFor(channelsRef.current);
      if (url !== loadedSrcRef.current) loadSingleAudioUrl(url, getCurrentClockSec(), isPlayingRef.current);
    }, MIX_RELOAD_DEBOUNCE_MS);
  }

  function cancelMixReload() {
    if (mixReloadTimerRef.current !== null) {
      window.clearTimeout(mixReloadTimerRef.current);
      mixReloadTimerRef.current = null;
    }
  }

  function failedPlayback() {
    pausePlayback();
    setLoadingCustom(false);
    setPlayError("無法播放。請確認音源與播放權限，再按播放重試。");
  }

  function playMedia(el: HTMLAudioElement, restart = true) {
    const token = ++playSessionRef.current;
    intent.current = true;
    setStarting(true);
    const from = pendingPresetSeekRef.current ?? el.currentTime;
    const timeout = window.setTimeout(() => {
      if (token === playSessionRef.current) failedPlayback();
    }, 15000);
    void el.play().then(() => {
      if (token !== playSessionRef.current || !intent.current) return;
      if (el.paused) return failedPlayback();
      if (restart) resetClickCursor();
      if (restart && el.currentTime - from > 0.05) playbackClock.set(el.currentTime);
      setStarting(false);
      isPlayingRef.current = true;
      setIsPlaying(true);
    }).catch(() => {
      if (token === playSessionRef.current) failedPlayback();
    }).finally(() => window.clearTimeout(timeout));
  }

  function loadSingleAudioUrl(url: string, targetTime: number, shouldPlay: boolean) {
    const el = singleAudioRef.current;
    if (!el) return;
    const clamped = Math.max(0, Math.min(targetTime, durationRef.current));

    if (loadedSrcRef.current === url) {
      if (el.readyState >= 1) {
        if (Math.abs(el.currentTime - clamped) > 0.03) {
          el.currentTime = clamped;
        }
        el.playbackRate = playbackRateRef.current;
        el.preservesPitch = true;
        (el as unknown as { webkitPreservesPitch?: boolean }).webkitPreservesPitch = true;
        if (shouldPlay) playMedia(el);
      } else {
        pendingPresetSeekRef.current = clamped;
      }
      return;
    }

    ++playSessionRef.current;
    intent.current = shouldPlay;
    setStarting(shouldPlay);
    isPlayingRef.current = false;
    setIsPlaying(false);
    queue.current.cancel("source replaced");
    loadedSrcRef.current = url;
    pendingPresetSeekRef.current = clamped;
    setLoadingCustom(true);
    mediaListeners.current?.abort();
    const { signal } = mediaListeners.current = new AbortController();
    const onError = () => {
      if (loadedSrcRef.current !== url) return;
      pendingPresetSeekRef.current = null;
      setLoadingCustom(false);
      failedPlayback();
    };
    const onLoaded = () => {

      // A source replaced (or handed back to Web Audio) before its metadata arrived must not seek or start.
      if (loadedSrcRef.current !== url) return;
      setLoadingCustom(false);
      const target = pendingPresetSeekRef.current ?? clamped;
      pendingPresetSeekRef.current = null;
      if (Math.abs(el.currentTime - target) > 0.03) {
        el.currentTime = target;
      }
      el.playbackRate = playbackRateRef.current;
      el.preservesPitch = true;
      (el as unknown as { webkitPreservesPitch?: boolean }).webkitPreservesPitch = true;
      if (shouldPlay && intent.current && !isPlayingRef.current && !countInActiveRef.current) playMedia(el);
    };
    el.addEventListener("loadedmetadata", onLoaded, { signal });
    el.addEventListener("error", onError, { signal });
    el.src = url;
    el.load();
  }

  async function ensureDecodedBuffer(key: TrackKey, ctx: AudioContext): Promise<AudioBuffer> {
    const rev = key === "synth" ? synthRevRef.current : 0;
    const curSong = songIdRef.current;
    const cacheKey = `${curSong}:${key}:${rev}`;
    return buffersRef.current.load(cacheKey,mediaUrl(curSong,key,rev),ctx);
  }

  async function ensureDecodedPresetBuffer(mode: PresetMode, ctx: AudioContext): Promise<AudioBuffer> {
    const spec = PRESET_SPECS[mode];
    const rev = spec.usesSynth ? synthRevRef.current : 0;
    const curSong = songIdRef.current;
    const cacheKey = `${curSong}:preset:${mode}:${rev}`;
    return buffersRef.current.load(cacheKey,presetTrackUrl(mode,curSong,rev),ctx,true);
  }

  function warmPreset(ctx: AudioContext) {
    const mode = playModeRef.current;
    if (mode === "custom" || webAudioRef.current) return;
    // User-selected only. A foreground play will share this promise or retry.
    void ensureDecodedPresetBuffer(mode, ctx).catch(() => {});
  }

  function prepareClock(offsetSec: number) {
    cancelMixReload();
    mediaListeners.current?.abort();
    singleAudioRef.current?.pause();
    loadedSrcRef.current = "";
    pendingPresetSeekRef.current = null;
    stopCustomSources();
    resetClickCursor();
    webAudioRef.current = true;
    isPlayingRef.current = false;
    setIsPlaying(false);
    pendingAnchorRef.current = null;
    customAnchorRef.current = { ctxTime: 0, offsetSec, rate: playbackRateRef.current };
    playbackClock.set(offsetSec);
  }

  function scheduleClicks(cur: number, at: number, rate: number, minAt?: number) {
    const chs = channelsRef.current;
    const metro = chs.find(c => c.key === "metronome");
    if (!metro || !isMetronomeAudible(chs) || audioCtxRef.current?.state !== "running") return;
    queue.current.schedule(clickTrackRef.current, {
      cur, at, rate, nextRate: trainerRate(rate, trainerRef.current), lap: lap.current,
      offset: clickOffsetMsRef.current / 1000, ahead: document.hidden ? 2.5 : METRO_LOOKAHEAD_SEC, loop: loopRef.current, minAt,
    }, e => triggerMetronomeClick(e.level, metro.volume, metro.pan, e.at));
  }

  function leadTime(nativePreset = false) {
    // Stretched audio and multi-track mixes need more setup time.
    return (nativePreset ? 0.02 : 0.06) + Math.max(0, -clickOffsetMsRef.current / 1000);
  }

  function scheduleCustomTracksAt(
    ctx: AudioContext,
    decodedPairs: ReadonlyArray<readonly [TrackKey, AudioBuffer]>,
    startAt: number,
    offsetSec: number,
    rate: number,
    chs: ChannelConfig[],
  ) {
    stopCustomSources();
    const hasSolo = chs.some((c) => c.key !== "metronome" && c.solo);
    for (const [key, buf] of decodedPairs) {
      if (offsetSec >= buf.duration) continue;

      const gain = ctx.createGain();
      const panner = ctx.createStereoPanner();
      const ch = chs.find((c) => c.key === key);
      const audible = ch ? (hasSolo ? ch.solo : !ch.muted) : false;
      gain.gain.value = ch && audible ? ch.volume : 0;
      panner.pan.value = ch ? ch.pan : 0;

      gain.connect(panner).connect(ctx.destination);
      activeSourcesRef.current[key] = playClockTrack(ctx, buf, gain, startAt, offsetSec, rate, loopRef.current, trainerRef.current);
      gainNodesRef.current[key] = gain;
      panNodesRef.current[key] = panner;
    }
    pendingAnchorRef.current = null;
    customAnchorRef.current = { ctxTime: startAt, offsetSec, rate };
  }

  function schedulePresetTrackAt(
    ctx: AudioContext,
    buf: AudioBuffer,
    startAt: number,
    offsetSec: number,
    rate: number,
  ) {
    stopCustomSources();
    if (offsetSec < buf.duration) {
      const gain = ctx.createGain();
      gain.gain.value = 1;
      gain.connect(ctx.destination);
      presetSourceRef.current = playClockTrack(ctx, buf, gain, startAt, offsetSec, rate, loopRef.current, trainerRef.current);
      presetGainRef.current = gain;
    }
    pendingAnchorRef.current = null;
    customAnchorRef.current = { ctxTime: startAt, offsetSec, rate };
  }

  async function startCustomWebAudio(offsetSec: number, chs: ChannelConfig[]) {
    singleAudioRef.current?.pause();
    const session = ++playSessionRef.current;
    const clamped = Math.max(0, Math.min(offsetSec, Math.max(0, durationRef.current - 0.02)));

    const ctx = ensureAudioContext();
    if (ctx.state !== "running") {
      await ctx.resume();
    }
    if (session !== playSessionRef.current) return;

    let audibleKeys = AUDIO_TRACKS.filter((k) => isTrackAudible(chs, k));
    if (audibleKeys.length === 0) {
      audibleKeys = ["original"];
    }

    const rev = synthRevRef.current;
    const allCached = audibleKeys.every((k) =>
      buffersRef.current.has(`${songIdRef.current}:${k}:${k === "synth" ? rev : 0}`),
    );
    if (!allCached) {
      setLoadingCustom(true);
    }

    try {
      const decodedPairs = await Promise.all(
        audibleKeys.map(async (k) => [k, await ensureDecodedBuffer(k, ctx)] as const),
      );
      if (playSessionRef.current !== session) return;

      if (ctx.state !== "running") return failedPlayback();
      const startAt = ctx.currentTime + leadTime();
      scheduleCustomTracksAt(ctx, decodedPairs, startAt, clamped, playbackRateRef.current, chs);
      scheduleClicks(clamped, startAt, playbackRateRef.current);
      isPlayingRef.current = true;
      setIsPlaying(true);
    } finally {
      if (playSessionRef.current === session) {
        setLoadingCustom(false);
      }
    }
  }

  async function startPresetWebAudio(offsetSec: number, followStream: boolean) {
    if (playModeRef.current === "custom") return;
    const mode = playModeRef.current;
    const session = ++playSessionRef.current;

    const ctx = ensureAudioContext();
    if (ctx.state !== "running") {
      await ctx.resume();
    }
    if (session !== playSessionRef.current) return;

    const rev = PRESET_SPECS[mode].usesSynth ? synthRevRef.current : 0;
    const cached = buffersRef.current.has(`${songIdRef.current}:preset:${mode}:${rev}`);
    if (!cached && !followStream) {
      setLoadingCustom(true);
    }

    try {
      const buf = await ensureDecodedPresetBuffer(mode, ctx);
      if (playSessionRef.current !== session) return;

      if (ctx.state !== "running") throw new Error("AudioContext unavailable");
      if (followStream) {
        // While decoding, let the original stream advance without Click.
        // Only take over at its latest position if the request is still live.
        if (!isMetronomeAudible(channelsRef.current) || !isPlayingRef.current || webAudioRef.current) return;
        offsetSec = getCurrentClockSec();
        prepareClock(offsetSec);
      }
      const clamped = Math.max(0, Math.min(offsetSec, Math.max(0, durationRef.current - 0.02)));
      const startAt = ctx.currentTime + leadTime(!isStretchedRate(playbackRateRef.current));
      schedulePresetTrackAt(ctx, buf, startAt, clamped, playbackRateRef.current);
      scheduleClicks(clamped, startAt, playbackRateRef.current);
      isPlayingRef.current = true;
      setIsPlaying(true);
    } finally {
      if (playSessionRef.current === session) {
        setLoadingCustom(false);
      }
    }
  }

  function startWebAudioAt(offsetSec: number, chs: ChannelConfig[], followStream = false) {
    if (!followStream) prepareClock(offsetSec);
    intent.current = true;
    setStarting(true);
    const operation = playModeRef.current === "custom"
      ? startCustomWebAudio(offsetSec, chs)
      : startPresetWebAudio(offsetSec, followStream);
    const token = playSessionRef.current;
    return operation.catch(() => {
      if (token !== playSessionRef.current) return;
      if (followStream && !webAudioRef.current && isPlayingRef.current) {
        if (!isMetronomeAudible(channelsRef.current)) return;
        const muted = channelsRef.current.map(c => c.key === "metronome" ? { ...c, muted: true } : c);
        channelsRef.current = muted;
        setChannels(muted);
        setPlayError("Click 載入失敗，原曲繼續播放。請再開啟一次 Click。");
        return;
      }
      failedPlayback();
    }).finally(() => {
      if (token === playSessionRef.current) setStarting(false);
    });
  }

  function cancelCountIn() {
    const wasActive = countInActiveRef.current;
    countInSessionRef.current++;
    if (countInTimerRef.current !== null) {
      window.clearTimeout(countInTimerRef.current);
      countInTimerRef.current = null;
    }
    for (const node of countInSourcesRef.current) {
      try {
        node.stop();
      } catch {
        // Ignore already-stopped nodes
      }
      try {
        node.disconnect();
      } catch {
        // Ignore disconnected nodes
      }
    }
    countInSourcesRef.current = [];
    if (wasActive) queue.current.cancel("cancel count-in");
    if (wasActive && !isPlayingRef.current) {
      playSessionRef.current++;
      stopCustomSources();
      if (singleAudioRef.current) {
        singleAudioRef.current.pause();
        singleAudioRef.current.muted = false;
      }
      const pos = preRollOrigin.current;
      customAnchorRef.current = { ctxTime: 0, offsetSec: pos, rate: playbackRateRef.current };
      const el = singleAudioRef.current;
      if (!webAudioRef.current && el) {
        if (el.readyState >= 1) el.currentTime = pos;
        else pendingPresetSeekRef.current = pos;
      }
      playbackClock.set(pos);
      setLoadingCustom(false);
    }
    countInActiveRef.current = false;
    setCountingIn(false);
    setCountInLed(null);
  }

  useLayoutEffect(() => {
    const el = singleAudioRef.current;
    return () => {
      intent.current = false;
      buffersRef.current.clear();
      queue.current.cancel("unmount");
      mediaListeners.current?.abort();
      el?.pause();
      loadedSrcRef.current = "";
      prevSongIdRef.current = null;
      isPlayingRef.current = false;
      playSessionRef.current++;
      stopCustomSources();
      cancelCountIn();
      clickBusRef.current = null;
      noiseBufferRef.current = null;
      if (mixReloadTimerRef.current !== null) window.clearTimeout(mixReloadTimerRef.current);
      audioCtxRef.current?.close().catch(() => {});
      audioCtxRef.current = null;
    };
  }, []);

  // Reset playback state cleanly when switching songs
  useEffect(() => {
    if (prevSongIdRef.current === songId) return;
    prevSongIdRef.current = songId;

    playSessionRef.current++;
    stopCustomSources();
    webAudioRef.current = false;
    cancelMixReload();
    cancelCountIn();
    buffersRef.current.clear();
    loadedSrcRef.current = "";
    pendingPresetSeekRef.current = 0;

    singleAudioRef.current?.pause();

    pendingAnchorRef.current = null;
    customAnchorRef.current = { ctxTime: 0, offsetSec: 0, rate: playbackRateRef.current };
    resetClickCursor();
    isPlayingRef.current = false;
    setIsPlaying(false);
    setLoadingCustom(false);
    playbackClock.set(0);

    const resetChs = channelsForPreset("lr_split", channelsRef.current);
    setPlayMode("lr_split");
    playModeRef.current = "lr_split";
    setChannels(resetChs);
    channelsRef.current = resetChs;

    loadSingleAudioUrl(presetTrackUrl("lr_split", songId, synthRev), 0, false);
  }, [songId]);

  useEffect(()=>{
    function syncLocal(){
      if(!pinned(songId) || webAudioRef.current || countInActiveRef.current) return;
      const mode=playModeRef.current;
      const time=getCurrentClockSec();
      const resume=isPlayingRef.current || intent.current;
      if(mode==="custom"){
        cancelMixReload();
        if(resume) void startWebAudioAt(time,channelsRef.current);
        else prepareClock(time);
        return;
      }
      const url=presetTrackUrl(mode,songId,synthRevRef.current);
      if(url!==loadedSrcRef.current) loadSingleAudioUrl(url,time,resume);
    }
    const unsubscribe=watchConnection(syncLocal);
    window.addEventListener("df-media-ready",syncLocal);
    return ()=>{unsubscribe();window.removeEventListener("df-media-ready",syncLocal)};
  },[songId]);

  // Sync single-stream source & custom synth buffer when playMode or synthRev changes
  useEffect(() => {
    const revChanged = prevSynthRevRef.current !== synthRev;
    prevSynthRevRef.current = synthRev;

    if (revChanged) {
      for (const cacheKey of Array.from(buffersRef.current.keys())) {
        if (cacheKey.startsWith(`${songId}:synth:`) || cacheKey.startsWith(`${songId}:preset:`)) {
          buffersRef.current.delete(cacheKey);
        }
      }
      if (countInActiveRef.current) cancelCountIn();
      if (webAudioRef.current && (isPlayingRef.current || intent.current)) {
        void startWebAudioAt(getCustomClockSec(), channelsRef.current);
      }
    }

    if (webAudioRef.current) return;
    if (playMode === "custom") {
      scheduleMixReload();
      return;
    }
    const nextUrl = presetTrackUrl(playMode, songId, synthRev);
    if (loadedSrcRef.current !== nextUrl) {
      loadSingleAudioUrl(nextUrl, getCurrentClockSec(), isPlayingRef.current);
    }
  }, [songId, playMode, synthRev]);

  function handoffWebAudioRate(nextRate: number): boolean {
    const ctx = audioCtxRef.current;
    if (!isPlayingRef.current || !ctx || ctx.state !== "running") return false;
    const handles = playModeRef.current === "custom"
      ? Object.values(activeSourcesRef.current).filter((h): h is ReturnType<typeof playClockTrack> => !!h)
      : (presetSourceRef.current ? [presetSourceRef.current] : []);
    if (handles.length === 0) return false;

    const now = ctx.currentTime;
    promotePendingAnchor(now);
    let handoffAt: number;
    let handoffOffset: number;
    if (pendingAnchorRef.current && pendingAnchorRef.current.ctxTime >= now + 0.010) {
      handoffAt = pendingAnchorRef.current.ctxTime;
      handoffOffset = pendingAnchorRef.current.offsetSec;
    } else {
      if (pendingAnchorRef.current) {
        customAnchorRef.current = pendingAnchorRef.current;
        pendingAnchorRef.current = null;
      }
      const baseAnchor = customAnchorRef.current;
      handoffAt = Math.max(now + HANDOFF_LEAD_SEC, baseAnchor.ctxTime + CROSSFADE_SEC + 0.008);
      handoffOffset = baseAnchor.offsetSec + Math.max(0, handoffAt - baseAnchor.ctxTime) * baseAnchor.rate;
      const lr = loopRef.current;
      if (lr && lr.endSec > lr.startSec && handoffOffset >= lr.endSec) {
        const span = lr.endSec - lr.startSec;
        const wraps = Math.floor((handoffOffset - lr.startSec) / span);
        handoffOffset = lr.startSec + ((handoffOffset - lr.startSec) % span);
        lap.current += wraps;
      }
      if (handoffOffset >= durationRef.current - 0.01) return false;
    }

    for (const handle of handles) {
      handle.setRate(nextRate, handoffAt, handoffOffset);
    }
    pendingAnchorRef.current = { ctxTime: handoffAt, offsetSec: handoffOffset, rate: nextRate };
    queue.current.cancelFrom(handoffAt, "rate handoff");
    scheduleClicks(handoffOffset, handoffAt, nextRate, handoffAt);
    return true;
  }

  // Automatic trainer changes are already scheduled at B by the audio engine.
  // Manual changes crossfade in place on WebAudio to avoid stopping playback.
  useLayoutEffect(() => {
    const prevRate = prevRateRef.current;
    prevRateRef.current = playbackRate;
    const automatic = playbackRate === trainerTarget.current;
    trainerTarget.current = null;
    const el = singleAudioRef.current;
    if (el) {
      el.playbackRate = playbackRate;
      el.preservesPitch = true;
      (el as unknown as { webkitPreservesPitch?: boolean }).webkitPreservesPitch = true;
    }
    if (prevRate === playbackRate || automatic) return;
    if (countInActiveRef.current) cancelCountIn();
    if (webAudioRef.current) {
      if (isPlayingRef.current) {
        if (!handoffWebAudioRate(playbackRate)) {
          void startWebAudioAt(getCurrentClockSec(), channelsRef.current);
        }
      } else if (intent.current) {
        void startWebAudioAt(getCurrentClockSec(), channelsRef.current);
      } else {
        customAnchorRef.current = { ...customAnchorRef.current, rate: playbackRate };
        pendingAnchorRef.current = null;
      }
    }
  }, [playbackRate]);

  function triggerMetronomeClick(
    level: ClickLevel,
    gainVol: number,
    panVal: number,
    when?: number,
    timbreOverride?: ClickTimbreId,
  ): AudioScheduledSourceNode[] {
    const ctx = audioCtxRef.current;
    if (!ctx || ctx.state !== "running" || gainVol <= 0) return [];
    const at = Math.max(ctx.currentTime, when ?? ctx.currentTime);
    const timbre = timbreOverride ?? clickTimbreRef.current;
    const bus = ensureClickBus(ctx);

    const pan = ctx.createStereoPanner();
    pan.pan.value = panVal;
    pan.connect(bus);

    if (timbre === "woodblock") {
      const snd = WOODBLOCK_SOUND[level];
      const peak = Math.max(0.0011, gainVol * snd.gain);
      const o1 = ctx.createOscillator();
      const g1 = ctx.createGain();
      o1.type = "sine";
      o1.frequency.setValueAtTime(snd.f1, at);
      g1.gain.setValueAtTime(peak, at);
      g1.gain.exponentialRampToValueAtTime(0.001, at + snd.dur);
      o1.connect(g1).connect(pan);
      o1.start(at);
      o1.stop(at + snd.dur + 0.005);

      const o2 = ctx.createOscillator();
      const g2 = ctx.createGain();
      o2.type = "sine";
      o2.frequency.setValueAtTime(snd.f2, at);
      g2.gain.setValueAtTime(Math.max(0.0011, peak * 0.58), at);
      g2.gain.exponentialRampToValueAtTime(0.001, at + snd.dur * 0.68);
      o2.connect(g2).connect(pan);
      o2.start(at);
      o2.stop(at + snd.dur * 0.68 + 0.005);

      const noise = ctx.createBufferSource();
      noise.buffer = ensureNoiseBuffer(ctx);
      const bp = ctx.createBiquadFilter();
      bp.type = "bandpass";
      bp.frequency.setValueAtTime(snd.noiseHz, at);
      bp.Q.setValueAtTime(3.0, at);
      const gn = ctx.createGain();
      gn.gain.setValueAtTime(Math.max(0.0011, peak * 0.55), at);
      gn.gain.exponentialRampToValueAtTime(0.001, at + 0.006);
      noise.connect(bp).connect(gn).connect(pan);
      noise.start(at);
      noise.stop(at + 0.008);

      return [o1, o2, noise];
    }

    if (timbre === "cowbell") {
      const snd = COWBELL_SOUND[level];
      const peak = Math.max(0.0011, gainVol * snd.gain);
      const bp = ctx.createBiquadFilter();
      bp.type = "bandpass";
      bp.frequency.setValueAtTime(snd.f1 * 1.25, at);
      bp.Q.setValueAtTime(2.0, at);
      const env = ctx.createGain();
      env.gain.setValueAtTime(peak, at);
      env.gain.setValueAtTime(peak * 0.85, Math.min(at + 0.01, at + snd.dur * 0.35));
      env.gain.exponentialRampToValueAtTime(0.001, at + snd.dur);
      bp.connect(env).connect(pan);

      const o1 = ctx.createOscillator();
      o1.type = "square";
      o1.frequency.setValueAtTime(snd.f1, at);
      o1.connect(bp);
      o1.start(at);
      o1.stop(at + snd.dur + 0.005);

      const o2 = ctx.createOscillator();
      o2.type = "square";
      o2.frequency.setValueAtTime(snd.f2, at);
      o2.connect(bp);
      o2.start(at);
      o2.stop(at + snd.dur + 0.005);

      return [o1, o2];
    }

    if (timbre === "stick") {
      const snd = STICK_SOUND[level];
      const peak = Math.max(0.0011, gainVol * snd.gain);
      const noise = ctx.createBufferSource();
      noise.buffer = ensureNoiseBuffer(ctx);
      const bp = ctx.createBiquadFilter();
      bp.type = "bandpass";
      bp.frequency.setValueAtTime(snd.hz, at);
      bp.Q.setValueAtTime(3.5, at);
      const gn = ctx.createGain();
      gn.gain.setValueAtTime(Math.max(0.0011, peak * 1.25), at);
      gn.gain.exponentialRampToValueAtTime(0.001, at + snd.dur);
      noise.connect(bp).connect(gn).connect(pan);
      noise.start(at);
      noise.stop(at + snd.dur + 0.005);

      const body = ctx.createOscillator();
      const gb = ctx.createGain();
      body.type = "triangle";
      body.frequency.setValueAtTime(snd.hz * 0.8, at);
      body.frequency.exponentialRampToValueAtTime(Math.max(120, snd.hz * 0.42), at + 0.012);
      gb.gain.setValueAtTime(Math.max(0.0011, peak * 0.9), at);
      gb.gain.exponentialRampToValueAtTime(0.001, at + 0.016);
      body.connect(gb).connect(pan);
      body.start(at);
      body.stop(at + 0.018);

      return [noise, body];
    }

    if (timbre === "bell") {
      const snd = BELL_SOUND[level];
      const peak = Math.max(0.0011, gainVol * snd.gain);
      const o1 = ctx.createOscillator();
      const g1 = ctx.createGain();
      o1.type = "sine";
      o1.frequency.setValueAtTime(snd.hz, at);
      g1.gain.setValueAtTime(peak, at);
      g1.gain.exponentialRampToValueAtTime(0.001, at + snd.dur);
      o1.connect(g1).connect(pan);
      o1.start(at);
      o1.stop(at + snd.dur + 0.005);

      const o2 = ctx.createOscillator();
      const g2 = ctx.createGain();
      o2.type = "sine";
      o2.frequency.setValueAtTime(snd.hz * 2.76, at);
      g2.gain.setValueAtTime(Math.max(0.0011, peak * 0.32), at);
      g2.gain.exponentialRampToValueAtTime(0.001, at + snd.dur * 0.55);
      o2.connect(g2).connect(pan);
      o2.start(at);
      o2.stop(at + snd.dur * 0.55 + 0.005);

      return [o1, o2];
    }

    // Default: punchy digital square + transient
    const snd = CLICK_SOUND[level];
    const peak = Math.max(0.0011, gainVol * snd.gain);
    const holdUntil = Math.min(at + 0.008, at + snd.dur * 0.4);
    const transientDur = Math.min(0.014, snd.dur * 0.5);

    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = "square";
    osc.frequency.setValueAtTime(snd.hz, at);
    g.gain.setValueAtTime(peak, at);
    g.gain.setValueAtTime(peak, holdUntil);
    g.gain.exponentialRampToValueAtTime(0.001, at + snd.dur);
    osc.connect(g).connect(pan);
    osc.start(at);
    osc.stop(at + snd.dur + 0.005);

    const osc2 = ctx.createOscillator();
    const g2 = ctx.createGain();
    osc2.type = "sine";
    osc2.frequency.setValueAtTime(snd.hz * 2.35, at);
    g2.gain.setValueAtTime(Math.max(0.0011, peak * 0.45), at);
    g2.gain.exponentialRampToValueAtTime(0.001, at + transientDur);
    osc2.connect(g2).connect(pan);
    osc2.start(at);
    osc2.stop(at + transientDur + 0.005);

    return [osc, osc2];
  }

  function previewClickTimbre(timbre: ClickTimbreId) {
    setClickTimbre(timbre);
    clickTimbreRef.current = timbre;
    if (isPlayingRef.current || countInActiveRef.current) return;
    const ctx = ensureAudioContext();
    const metro = channelsRef.current.find((c) => c.key === "metronome");
    const vol = metro && !metro.muted && clickTrackRef.current.length ? metro.volume : 0;
    const pan = metro?.pan ?? 0;
    if (ctx.state !== "running") {
      void ctx.resume().then(() => {
        if (isMetronomeAudible(channelsRef.current) && clickTrackRef.current.length) triggerMetronomeClick(0, vol, pan, undefined, timbre);
      });
    } else {
      triggerMetronomeClick(0, vol, pan, undefined, timbre);
    }
  }

  function resetClickCursor() {
    queue.current.cancel("seek or restart");
    lap.current = 0;
  }

  function seekAll(sec: number) {
    if (countInActiveRef.current) cancelCountIn();
    if (webAudioRef.current && intent.current && !isPlayingRef.current) pausePlayback();
    const range = loopRef.current;
    const clamped = range && sec >= range.endSec && isPlayingRef.current
      ? range.startSec : Math.max(0, Math.min(sec, durationRef.current));
    resetClickCursor();
    playbackClock.set(clamped);

    if (webAudioRef.current) {
      if (isPlayingRef.current) {
        void startWebAudioAt(clamped, channelsRef.current);
      } else {
        customAnchorRef.current = { ctxTime: 0, offsetSec: clamped, rate: playbackRateRef.current };
      }
      return;
    }

    const el = singleAudioRef.current;
    if (!el) return;
    if (el.readyState >= 1) {
      el.currentTime = clamped;
      pendingPresetSeekRef.current = null;
    } else {
      pendingPresetSeekRef.current = clamped;
    }
  }

  function startPlaybackNow() {
    if (webAudioRef.current || isMetronomeAudible(channelsRef.current)) {
      if (isPlayingRef.current) return;
      void startWebAudioAt(getCurrentClockSec(), channelsRef.current);
      return;
    }

    const el = singleAudioRef.current;
    if (!el) return;
    el.muted = false;
    el.playbackRate = playbackRateRef.current;
    el.preservesPitch = true;
    (el as unknown as { webkitPreservesPitch?: boolean }).webkitPreservesPitch = true;

    if (el.error) { pendingPresetSeekRef.current = playbackClock.get(); el.load(); }
    playMedia(el);

    if (loopRef.current) {
      const ctx = ensureAudioContext();
      if (ctx.state !== "running") void ctx.resume().catch(() => setPlayError("無法啟動節拍器，請檢查音訊權限。"));
    }
  }

  function localBeatDuration(sec: number): number {
    const sc = scoreRef.current;
    const idx = findBarIndexAt(sc.bars, sec);
    if (idx >= 0) {
      const bar = sc.bars[idx];
      return 60 / beatBpm(bar,sec);
    }
    return 60 / Math.max(30, sc.meta.primary_bpm);
  }

  async function startWithCountIn() {
    cancelCountIn();
    const bars = countInBarsRef.current;
    if (bars <= 0) {
      startPlaybackNow();
      return;
    }
    const session = ++countInSessionRef.current;
    countInActiveRef.current = true;
    setCountingIn(true);

    const ctx = ensureAudioContext();
    const resumePromise = ctx.state !== "running" ? ctx.resume() : Promise.resolve();

    const startSec = getCurrentClockSec();
    preRollOrigin.current = startSec;
    const rate = playbackRateRef.current;
    const beatsPerBar = Math.max(2, scoreRef.current.meta.beats_per_bar || 4);
    const totalBeats = bars * beatsPerBar;
    const firstBarStart = scoreRef.current.bars[0]?.start_sec ?? 0;
    const atSongOrigin = startSec < 0.05 && firstBarStart > 0.04;
    const refSec = atSongOrigin ? firstBarStart : startSec;
    const beatDur = localBeatDuration(refSec) / rate;
    const countInSongSec = totalBeats * beatDur * rate;

    let targetSec = startSec;
    let audioStartSec = startSec;
    let audioLeadBeforeTargetSec = 0;
    if (atSongOrigin) {
      targetSec = firstBarStart;
      if (firstBarStart >= countInSongSec + 0.18) {
        audioStartSec = firstBarStart;
        audioLeadBeforeTargetSec = 0;
      } else {
        // Pickup anacrusis before Bar 1: start audio near the end of count-in so Bar 1 Beat 1 lands on time.
        audioStartSec = 0;
        audioLeadBeforeTargetSec = firstBarStart / rate;
      }
    }

    const metro = channelsRef.current.find((c) => c.key === "metronome");
    const metroVol = metro && !metro.muted && clickTrackRef.current.length ? metro.volume : 0;
    const metroPan = metro?.pan ?? 0;
    const offsetSec = clickOffsetMsRef.current / 1000;

    const useWebAudio =
      document.hidden || webAudioRef.current || isMetronomeAudible(channelsRef.current) ||
      (playModeRef.current !== "custom" && !isStretchedRate(rate) && targetSec < countInSongSec + 0.18);

    const updateLedFromTimes = (beatStarts: number[], now: number, prevKey: string): string => {
      let activeIdx = -1;
      for (let k = 0; k < beatStarts.length; k++) {
        if (now + 0.015 >= beatStarts[k]) activeIdx = k;
      }
      if (activeIdx < 0) return prevKey;
      const bar = Math.floor(activeIdx / beatsPerBar) + 1;
      const beat = (activeIdx % beatsPerBar) + 1;
      const key = `${bar}:${beat}`;
      if (key !== prevKey) setCountInLed({ beat, bar, totalBars: bars });
      return key;
    };

    // Path A: Sample-accurate WebAudio scheduling (decoded BufferSource starts on the exact ctx sample clock)
    if (useWebAudio) {
      prepareClock(startSec);

      let customPairs: ReadonlyArray<readonly [TrackKey, AudioBuffer]> | null = null;
      let presetBuf: AudioBuffer | null = null;

      try {
        if (playModeRef.current === "custom") {
          const chs = channelsRef.current;
          let audibleKeys = AUDIO_TRACKS.filter((k) => isTrackAudible(chs, k));
          if (audibleKeys.length === 0) audibleKeys = ["original"];
          const rev = synthRevRef.current;
          const allCached = audibleKeys.every((k) =>
            buffersRef.current.has(`${songIdRef.current}:${k}:${k === "synth" ? rev : 0}`),
          );
          if (!allCached) setLoadingCustom(true);
          const [, pairs] = await Promise.all([
            resumePromise,
            Promise.all(audibleKeys.map(async (k) => [k, await ensureDecodedBuffer(k, ctx)] as const)),
          ]);
          customPairs = pairs;
        } else {
          const mode = playModeRef.current;
          const rev = PRESET_SPECS[mode].usesSynth ? synthRevRef.current : 0;
          if (!buffersRef.current.has(`${songIdRef.current}:preset:${mode}:${rev}`)) {
            setLoadingCustom(true);
          }
          const [, buf] = await Promise.all([resumePromise, ensureDecodedPresetBuffer(mode, ctx)]);
          presetBuf = buf;
        }
      } catch {
        if (countInSessionRef.current === session) failedPlayback();
        return;
      }

      if (countInSessionRef.current !== session) return;
      if (ctx.state !== "running") return failedPlayback();
      setLoadingCustom(false);

      const minStart = ctx.currentTime + leadTime();
      const t0 = Math.max(minStart, minStart + audioLeadBeforeTargetSec - totalBeats * beatDur);
      const tTarget = t0 + totalBeats * beatDur;
      const tAudioStart = tTarget - audioLeadBeforeTargetSec;

      const scheduled: AudioScheduledSourceNode[] = [];
      const beatStarts: number[] = [];
      for (let k = 0; k < totalBeats; k++) {
        const bt = t0 + k * beatDur;
        beatStarts.push(bt);
        scheduled.push(...triggerMetronomeClick(k % beatsPerBar === 0 ? 0 : 1, metroVol, metroPan, bt + offsetSec));
      }
      countInSourcesRef.current = scheduled;

      if (customPairs) {
        scheduleCustomTracksAt(ctx, customPairs, tAudioStart, audioStartSec, rate, channelsRef.current);
      } else if (presetBuf) {
        schedulePresetTrackAt(ctx, presetBuf, tAudioStart, audioStartSec, rate);
      }

      // Prime the downbeat before the final count, including negative offsets.
      scheduleClicks(targetSec, tTarget, rate);
      let lastLedKey = "";
      const tickCountIn = () => {
        if (countInSessionRef.current !== session) return;
        const now = ctx.currentTime;
        lastLedKey = updateLedFromTimes(beatStarts, now, lastLedKey);
        if (now >= tTarget - 0.012) {
          countInTimerRef.current = null;
          countInSourcesRef.current = [];
          countInActiveRef.current = false;
          setCountingIn(false);
          setCountInLed(null);
          playbackClock.set(targetSec);
          isPlayingRef.current = true;
          setIsPlaying(true);
          return;
        }
        countInTimerRef.current = window.setTimeout(tickCountIn, TRANSPORT_POLL_MS);
      };
      countInTimerRef.current = window.setTimeout(tickCountIn, TRANSPORT_POLL_MS);
      return;
    }

    const el = singleAudioRef.current;
    if (!el) {
      cancelCountIn();
      return;
    }

    // Animation frames stop in hidden tabs. Poll both media fallbacks via the transport timer.
    // Path B: Muted <audio> pre-roll (any speed) when enough song precedes targetSec
    if (targetSec >= countInSongSec + 0.18) {
      const preRollLeadSec = Math.max(0.25, 0.35 * rate);
      const preRollSec = Math.max(0, targetSec - (totalBeats * beatDur + preRollLeadSec) * rate);
      el.playbackRate = rate;
      el.preservesPitch = true;
      (el as unknown as { webkitPreservesPitch?: boolean }).webkitPreservesPitch = true;
      el.muted = true;
      if (el.readyState >= 1) {
        el.currentTime = preRollSec;
      } else {
        pendingPresetSeekRef.current = preRollSec;
      }
      await Promise.all([el.play(), resumePromise]);
      if (countInSessionRef.current !== session) return;

      const waitStartedAt = performance.now();
      let clicksScheduled = false;
      let tTarget = 0;
      let beatStarts: number[] = [];
      let lastLedKey = "";

      const tickPreRoll = () => {
        if (countInSessionRef.current !== session) return;
        const now = ctx.currentTime;
        if (!clicksScheduled) {
          if (!el.paused && el.readyState >= 3 && el.currentTime > preRollSec + 0.015) {
            const cur = el.currentTime;
            tTarget = now + (targetSec - cur) / rate;
            const t0 = tTarget - totalBeats * beatDur;
            const scheduled: AudioScheduledSourceNode[] = [];
            beatStarts = [];
            for (let k = 0; k < totalBeats; k++) {
              const bt = t0 + k * beatDur;
              beatStarts.push(bt);
              if (bt >= now - 0.015) {
                scheduled.push(
                  ...triggerMetronomeClick(k % beatsPerBar === 0 ? 0 : 1, metroVol, metroPan, bt + offsetSec),
                );
              }
            }
            countInSourcesRef.current = scheduled;
            clicksScheduled = true;
            lastLedKey = updateLedFromTimes(beatStarts, now, lastLedKey);
          } else if (performance.now() - waitStartedAt > 2500) {
            failedPlayback();
            return;
          }
          countInTimerRef.current = window.setTimeout(tickPreRoll, TRANSPORT_POLL_MS);
          return;
        }

        lastLedKey = updateLedFromTimes(beatStarts, now, lastLedKey);
        if (el.paused || now > tTarget + 0.5) return failedPlayback();
        if (el.currentTime >= targetSec - 0.012) {
          el.muted = false;
          countInTimerRef.current = null;
          countInSourcesRef.current = [];
          countInActiveRef.current = false;
          setCountingIn(false);
          setCountInLed(null);
          resetClickCursor();
          playbackClock.set(el.currentTime || targetSec);
          isPlayingRef.current = true;
          setIsPlaying(true);
          return;
        }
        countInTimerRef.current = window.setTimeout(tickPreRoll, TRANSPORT_POLL_MS);
      };
      countInTimerRef.current = window.setTimeout(tickPreRoll, TRANSPORT_POLL_MS);
      return;
    }

    // Path C: Warm-start <audio> fallback (slowed < 1x near start of song)
    el.playbackRate = rate;
    el.preservesPitch = true;
    (el as unknown as { webkitPreservesPitch?: boolean }).webkitPreservesPitch = true;
    el.muted = true;
    if (el.readyState >= 1) {
      el.currentTime = audioStartSec;
    } else {
      pendingPresetSeekRef.current = audioStartSec;
    }
    await Promise.all([el.play(), resumePromise]);
    if (countInSessionRef.current !== session) return;

    const warmStartDeadline = performance.now() + 300;
    let warmed = false;
    let t0 = 0;
    let tTarget = 0;
    let tAudioStart = 0;
    let beatStarts: number[] = [];
    let playFired = false;
    let started = false;
    let lastLedKey = "";

    const tickWarm = () => {
      if (countInSessionRef.current !== session) return;
      if (!warmed) {
        if (el.currentTime > audioStartSec + 0.005 || performance.now() >= warmStartDeadline) {
          el.pause();
          if (el.readyState >= 1) el.currentTime = audioStartSec;
          el.muted = false;
          warmed = true;

          const minStart = ctx.currentTime + 0.08;
          t0 = Math.max(minStart, minStart + audioLeadBeforeTargetSec - totalBeats * beatDur);
          tTarget = t0 + totalBeats * beatDur;
          tAudioStart = tTarget - audioLeadBeforeTargetSec;

          const scheduled: AudioScheduledSourceNode[] = [];
          beatStarts = [];
          for (let k = 0; k < totalBeats; k++) {
            const bt = t0 + k * beatDur;
            beatStarts.push(bt);
            scheduled.push(
              ...triggerMetronomeClick(k % beatsPerBar === 0 ? 0 : 1, metroVol, metroPan, bt + offsetSec),
            );
          }
          countInSourcesRef.current = scheduled;
          lastLedKey = updateLedFromTimes(beatStarts, ctx.currentTime, lastLedKey);
        }
        countInTimerRef.current = window.setTimeout(tickWarm, TRANSPORT_POLL_MS);
        return;
      }

      const now = ctx.currentTime;
      lastLedKey = updateLedFromTimes(beatStarts, now, lastLedKey);
      if (!playFired && now >= tAudioStart - 0.03) {
        playFired = true;
        void el.play().then(() => { started = true; }).catch(() => {
          if (countInSessionRef.current === session) failedPlayback();
        });
      }
      if (!started && now > tTarget + 0.5) return failedPlayback();
      if (started && now >= tTarget - 0.01) {
        countInTimerRef.current = null;
        countInSourcesRef.current = [];
        countInActiveRef.current = false;
        setCountingIn(false);
        setCountInLed(null);
        resetClickCursor();
        playbackClock.set(el.currentTime || targetSec);
        isPlayingRef.current = true;
        setIsPlaying(true);
        return;
      }
      countInTimerRef.current = window.setTimeout(tickWarm, TRANSPORT_POLL_MS);
    };
    countInTimerRef.current = window.setTimeout(tickWarm, TRANSPORT_POLL_MS);
  }

  function startPlayback() {
    window.dispatchEvent(new Event("drum:transport"));
    setPlayError("");
    if (isPlayingRef.current) return;
    background.activate();
    if (getCurrentClockSec() >= durationRef.current - 0.001) seekAll(loopRef.current?.startSec ?? 0);
    if (countInBarsRef.current > 0) {
      const request = startWithCountIn();
      const token = countInSessionRef.current;
      void request.catch(() => {
        if (token === countInSessionRef.current) failedPlayback();
      });
      return;
    }
    startPlaybackNow();
  }

  function pausePlayback() {
    if (isPlayingRef.current) playbackClock.set(getCurrentClockSec());
    intent.current = false;
    playSessionRef.current++;
    setStarting(false);
    queue.current.cancel("pause");
    cancelCountIn();
    if (webAudioRef.current) {
      const cur = getCustomClockSec();
      playSessionRef.current++;
      stopCustomSources();
      pendingAnchorRef.current = null;
      customAnchorRef.current = { ctxTime: 0, offsetSec: cur, rate: playbackRateRef.current };
      setLoadingCustom(false);
    } else {
      singleAudioRef.current?.pause();
    }
    isPlayingRef.current = false;
    setIsPlaying(false);
  }

  function stopPlayback() {
    pausePlayback();
    seekAll(loopRef.current ? loopRef.current.startSec : 0);
    background.position();
  }

  function togglePlay() {
    if (
      intent.current || isPlayingRef.current ||
      countInActiveRef.current ||
      countInTimerRef.current !== null
    ) {
      pausePlayback();
    } else {
      startPlayback();
    }
  }

  // Parent keys the player by song + session. Never replay a command
  // inherited during mount (including a change of responsive layout).
  const consumedSeek = useRef(seekRequest?.seq ?? 0);
  const consumedPlay = useRef(playRequestSeq);
  useEffect(() => {
    if (!seekRequest || consumedSeek.current === seekRequest.seq) return;
    consumedSeek.current = seekRequest.seq;
    seekAll(seekRequest.sec);
    background.position();
  }, [seekRequest]);

  useEffect(() => {
    if (playRequestSeq > consumedPlay.current) {
      consumedPlay.current = playRequestSeq;
      startPlayback();
    }
  }, [playRequestSeq]);

  const dialogRef=useRef<HTMLDivElement>(null);
  useEffect(()=>{
    const pause=()=>pausePlayback();
    window.addEventListener("drum:pause",pause);
    return ()=>window.removeEventListener("drum:pause",pause);
  },[]);
  useEffect(()=>{
    if(!mixerOpen) return;
    const trigger=document.activeElement as HTMLElement;
    const root=dialogRef.current;
    root?.querySelector("button")?.focus();
    const trap=(e:KeyboardEvent)=>{
      if(e.isComposing) return;
      if(e.key==="Escape"){e.preventDefault();e.stopImmediatePropagation();setMixerOpen(false)}
      if(e.key==="Tab" && root){
        const targets=Array.from(root.querySelectorAll<HTMLElement>("button:enabled,input:enabled"));
        const first=targets[0],last=targets.at(-1);
        if(e.shiftKey && document.activeElement===first){e.preventDefault();last?.focus()}
        else if(!e.shiftKey && document.activeElement===last){e.preventDefault();first?.focus()}
      }
    };
    window.addEventListener("keydown",trap,true);
    return ()=>{window.removeEventListener("keydown",trap,true);trigger?.focus()};
  },[mixerOpen]);

  // A pointer click can leave focus on a preset or speed button. Space
  // should still run the transport, but Tab users retain native activation.
  useEffect(() => {
    let pointerButton: Element | null = null;
    function onPointerDown(e: PointerEvent) {
      pointerButton = e.target instanceof Element
        ? e.target.closest("[data-transport] button, [data-viewport] button") : null;
    }
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Tab") pointerButton = null;
      const space = e.code === "Space" || e.key === " ";
      if (!space && e.code !== "KeyA" && e.code !== "KeyB") return;
      if (e.defaultPrevented || e.isComposing || e.metaKey || e.ctrlKey || e.altKey ||
          document.querySelector('dialog[open], [aria-modal="true"]')) return;
      const focus = document.activeElement;
      if (focus?.matches("input, textarea, select, summary, [role=textbox]") ||
          (focus instanceof HTMLElement && focus.isContentEditable)) return;
      if (focus?.matches("button") && !focus.matches("[data-play]") &&
          (!space || focus !== pointerButton || focus.closest("table"))) return;
      e.preventDefault();
      if (e.repeat) return;
      if (space) togglePlay();
      else setLoopPoint(e.code === "KeyA" ? "A" : "B");
    }
    window.addEventListener("pointerdown", onPointerDown, true);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("pointerdown", onPointerDown, true);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, []);

  /** A/B snap to barlines; while playing, a tap a little after (or, for A, just before) a barline means that barline. */
  function setLoopPoint(point: "A" | "B") {
    const bars = scoreRef.current.bars;
    if (!bars.length) return;
    const sec = getCurrentClockSec();
    let idx = findBarIndexAt(bars, sec);
    if (idx < 0) idx = sec < bars[0].start_sec ? 0 : bars.length - 1;
    const bar = bars[idx];
    const frac = (sec - bar.start_sec) / Math.max(1e-6, bar.end_sec - bar.start_sec);
    if (isPlayingRef.current) {
      if (point === "A" && frac > 0.75 && idx + 1 < bars.length) idx += 1;
      if (point === "B" && frac < 0.25 && idx > 0) idx -= 1;
    }
    onSetLoopPointRef.current(point, bars[idx].bar);
  }

  // A loop shortcut sets A/B, seeks and requests playback in one render.
  // Invalidate the old schedule before consuming that render's play request.
  useLayoutEffect(() => {
    queue.current.cancel("loop changed");
    pendingAnchorRef.current = null;
    lap.current = 0;
    if (countInActiveRef.current) cancelCountIn();
    if (webAudioRef.current && isPlayingRef.current) {
      const cur = getCustomClockSec();
      void startWebAudioAt(loopRange && cur >= loopRange.endSec ? loopRange.startSec : cur, channelsRef.current);
      return;
    }
    if (!loopRange || isPlayingRef.current) return;
    const cur = getCurrentClockSec();
    if (cur < loopRange.startSec - 0.01 || cur >= loopRange.endSec) seekAll(loopRange.startSec);
  }, [loopRange?.startSec, loopRange?.endSec, trainer]);

  function onLoopWrapped() {
    ++lap.current;
    const next = trainerRate(playbackRateRef.current, trainerRef.current);
    if (webAudioRef.current) customAnchorRef.current.rate = next;
    if (next > playbackRateRef.current) {
      trainerTarget.current = next;
      onRateChangeRef.current(next);
    }
  }

  // Silent Click only: optimize the streaming path after its first lap at 1x.
  const loopBuffer = useRef<{ mode: PresetMode; rev: number; buffer: AudioBuffer } | null>(null);
  useEffect(() => {
    loopBuffer.current = null;
    if (!isPlaying || !loopRange || webAudioRef.current || playMode === "custom" || playbackRate !== 1) return;
    const ctx = ensureAudioContext();
    let stale = false;
    void ensureDecodedPresetBuffer(playMode, ctx).then(buffer => {
      if (!stale && buffer.duration >= loopRange.endSec - 0.001) {
        loopBuffer.current = { mode: playMode, rev: synthRev, buffer };
      }
    }).catch(() => { /* The active stream remains playable if full decoding is unavailable. */ });
    return () => { stale = true; loopBuffer.current = null; };
  }, [isPlaying, loopRange, playMode, playbackRate, synthRev]);

  // Schedule against media / AudioContext time, even if rendering is throttled.
  // Keep loop transitions and ClickQueue in a single transport callback.
  useEffect(() => {
    if (!isPlaying) return;

    const tick = () => {
      if (!isPlayingRef.current) return;
      const lr = loopRef.current;
      let cur = 0;

      if (webAudioRef.current) {
        const ctx = audioCtxRef.current;
        if (ctx) promotePendingAnchor(ctx.currentTime);
        cur = getCustomClockSec();
        if (lr && cur >= lr.endSec && lr.endSec > lr.startSec) {
          // Native buffer looping runs independently of requestAnimationFrame.
          const anchor = customAnchorRef.current;
          anchor.ctxTime += (lr.endSec - anchor.offsetSec) / anchor.rate;
          anchor.offsetSec = lr.startSec;
          onLoopWrapped();
          cur = getCustomClockSec();
        } else if (cur >= durationRef.current) {
          pausePlayback();
          playbackClock.set(durationRef.current);
          return;
        }
      } else {
        const el = singleAudioRef.current;
        if (!el) return;
        if (pendingPresetSeekRef.current !== null && el.readyState < 1) {
          return;
        }
        cur = el.currentTime || 0;
        if (lr && (cur >= lr.endSec || el.ended) && lr.endSec > lr.startSec) {
          const ended = el.ended;
          cur = lr.startSec + Math.max(0, cur - lr.endSec) % (lr.endSec - lr.startSec);
          const cached = loopBuffer.current;
          const ctx = audioCtxRef.current;
          if (!isMetronomeAudible(channelsRef.current) && cached && cached.mode === playModeRef.current && cached.rev === synthRevRef.current &&
              ctx?.state === "running" && playbackRateRef.current === 1) {
            el.pause();
            mediaListeners.current?.abort();
            loadedSrcRef.current = "";
            webAudioRef.current = true;
            cur = lr.startSec;
            schedulePresetTrackAt(ctx, cached.buffer, ctx.currentTime, cur, 1);
          } else {
            el.currentTime = cur;
            if (ended) playMedia(el, false);
          }
          onLoopWrapped();
        } else if (el.ended) {
          pausePlayback();
          return;
        }
      }

      if (webAudioRef.current) {
        const ctx = audioCtxRef.current;
        if (ctx) promotePendingAnchor(ctx.currentTime);
        const pending = pendingAnchorRef.current;
        if (pending && ctx && ctx.currentTime < pending.ctxTime) {
          scheduleClicks(pending.offsetSec, pending.ctxTime, pending.rate, pending.ctxTime);
        } else {
          const anchor = customAnchorRef.current;
          scheduleClicks(cur, anchor.ctxTime + (cur - anchor.offsetSec) / anchor.rate, anchor.rate);
        }
      }
    };

    tick();
    const sync = () => {
      tick();
      if (isPlayingRef.current) {
        playbackClock.set(getCurrentClockSec());
        background.position();
      }
    };
    document.addEventListener("visibilitychange", sync);
    const timer = window.setInterval(tick, TRANSPORT_POLL_MS);
    // The system extrapolates between updates. Correct drift, stalls and laps
    // without writing position on every animation frame.
    const progress = window.setInterval(background.position, 1000);
    let frame: number;
    const draw = () => {
      if (isPlayingRef.current) playbackClock.set(getCurrentClockSec());
      frame = requestAnimationFrame(draw);
    };
    frame = requestAnimationFrame(draw);
    return () => {
      document.removeEventListener("visibilitychange", sync);
      window.clearInterval(progress);
      window.clearInterval(timer);
      cancelAnimationFrame(frame);
    };
  }, [isPlaying]);

  function applyPreset(preset: PresetMode) {
    cancelCountIn();
    const savedTime = getCurrentClockSec();
    const wasPlaying = isPlayingRef.current || intent.current;

    cancelMixReload();
    if (webAudioRef.current) {
      playSessionRef.current++;
      stopCustomSources();
      setLoadingCustom(false);
      webAudioRef.current = false;
    }

    const nextChannels = channelsForPreset(preset, channelsRef.current);
    playModeRef.current = preset;
    channelsRef.current = nextChannels;
    setPlayMode(preset);
    setChannels(nextChannels);

    if (wasPlaying && isMetronomeAudible(nextChannels)) {
      void startWebAudioAt(savedTime, nextChannels);
    } else {
      loadSingleAudioUrl(presetTrackUrl(preset, songId, synthRev), savedTime, wasPlaying);
      if (isMetronomeAudible(nextChannels)) warmPreset(ensureAudioContext());
    }
  }

  function updateChannel(key: MixerChannelKey, patch: Partial<ChannelConfig>) {
    if (countInActiveRef.current) cancelCountIn();
    const nextChannels = channelsRef.current.map((c) => (c.key === key ? { ...c, ...patch } : c));
    channelsRef.current = nextChannels;
    setChannels(nextChannels);

    if (key === "metronome") {
      if (!isMetronomeAudible(nextChannels)) queue.current.cancel("mute");
      if (isMetronomeAudible(nextChannels)) {
        if (!webAudioRef.current && (isPlayingRef.current || intent.current)) {
          setPlayError("");
          const follow = isPlayingRef.current && playModeRef.current !== "custom";
          void startWebAudioAt(getCurrentClockSec(), nextChannels, follow);
          return;
        }
        const ctx = ensureAudioContext();
        warmPreset(ctx);
        if (ctx.state !== "running") void ctx.resume().catch(() => setPlayError("無法啟動節拍器，請檢查音訊權限。"));
      }
      return;
    }

    const wasPlaying = isPlayingRef.current || intent.current;
    const savedTime = getCurrentClockSec();

    if (playModeRef.current !== "custom") {
      playModeRef.current = "custom";
      setPlayMode("custom");
      // Stretched streaming without Click uses the rendered mix.
      if (!offline && !pinned(songId) && !webAudioRef.current && isStretchedRate(playbackRateRef.current)) return;
      singleAudioRef.current?.pause();
      loadedSrcRef.current = "";
      webAudioRef.current = true;
      customAnchorRef.current = { ctxTime: 0, offsetSec: savedTime, rate: playbackRateRef.current };
      if (wasPlaying) {
        void startWebAudioAt(savedTime, nextChannels);
      }
      return;
    }

    if (!webAudioRef.current) {
      scheduleMixReload();
      return;
    }

    applyCustomRouting(nextChannels);
    const needsNewTrack = AUDIO_TRACKS.some((k) => isTrackAudible(nextChannels, k) && !activeSourcesRef.current[k]);
    if (wasPlaying && needsNewTrack) {
      void startWebAudioAt(savedTime, nextChannels);
    }
  }

  function cycleSpeed() {
    onPlaybackRateChange(MOBILE_SPEED_CYCLE.find(r=>r<playbackRate-.005) ?? 1);
  }

  function cycleLoopAB() {
    if (loopRange) onClearLoop();
    else setLoopPoint(loopPendingStart !== null ? "B" : "A");
  }

  const loopLabel = loopRange
    ? `${loopRange.startBar}${loopRange.endBar !== loopRange.startBar ? `–${loopRange.endBar}` : ""}`
    : loopPendingStart !== null
      ? `${loopPendingStart}–?`
      : null;
  const baseBpm = score.meta.primary_bpm * bpmMultiplier;
  const { minBpm, maxBpm } = bpmRateBounds(baseBpm);
  const targetBpm = rateToBpm(playbackRate, baseBpm);
  const tempos = useMemo(() => displayTempos(score.bars, score.meta.primary_bpm),
    [score.bars, score.meta.primary_bpm]);
  const actualBpm=usePlaybackSelector(sec=>{
    const i=findBarIndexAt(score.bars,sec);
    const tempo=tempos[i<0 ? (sec < score.bars[0]?.start_sec ? 0 : tempos.length-1) : i];
    const bpm=tempo ? (sec < tempo.at && i > 0 ? tempo.before : tempo.bpm) : score.meta.primary_bpm;
    return Math.round(bpm * bpmMultiplier * playbackRate);
  });
  const rateLabel = `${Number(playbackRate.toFixed(2))}x`;
  const trainerLabel = trainer
    ? (playbackRate < 0.9995 ? `· 下圈 ${trainerRate(playbackRate, true)}× · 上限 1×` : "· 已達原速")
    : "";
  const speedToneClass =
    playbackRate < 0.9995 ? "text-violet-300" : playbackRate > 1.0005 ? "text-amber-300" : "text-slate-300";

  const metroChannel = channels.find((c) => c.key === "metronome");
  const metronomeOn = isMetronomeAudible(channels) && clickTrack.length > 0;
  const metroReason = !clickGrids.size ? "未選細分" : !metroChannel?.volume ? "音量為零" : "關";
  const toggleMetro = () => {
    if (!clickGrids.size) setClickGrids(new Set<ClickGrid>([4]));
    updateChannel("metronome", { muted: metronomeOn, volume: metroChannel?.volume || DEFAULT_METRO_VOLUME });
  };
  const playLabel = countingIn ? "取消預備拍" : starting ? "取消播放" : isPlaying ? "暫停" : "播放";
  const busy = loadingCustom || starting;
  const playIcon = busy || countingIn ? (
    <Loader2 className="w-5 h-5 animate-spin" />
  ) : isPlaying ? (
    <Pause className="w-5 h-5" />
  ) : (
    <Play className="w-5 h-5 ml-0.5" />
  );

  const singleAudioEl = (
    <>
    {playError && <div role="alert" className="fixed top-12 left-1/2 -translate-x-1/2 z-[100] rounded-lg bg-rose-950 text-white p-3 text-sm">{playError}</div>}
    <audio
      ref={singleAudioRef}
      playsInline
      preload="auto"
      onPause={({ currentTarget: el }) => {
        // Native transport controls can pause the element directly, including
        // on browsers without MediaSession. Ignore internal Web Audio handoffs.
        if (el.paused && !el.ended && !webAudioRef.current && isPlayingRef.current) pausePlayback();
      }}
      onPlay={({ currentTarget: el }) => {
        if (!el.paused && !el.muted && !webAudioRef.current && !intent.current &&
            !countInActiveRef.current && !isPlayingRef.current) {
          background.activate();
          intent.current = true;
          isPlayingRef.current = true;
          setIsPlaying(true);
        }
      }}
      onEnded={() => {
        if (!webAudioRef.current && !loopRef.current) {
          pausePlayback();
        }
      }}
    />
    </>
  );

  const toggleClass = (on: boolean) =>
    `inline-flex items-center gap-1 px-2 py-1.5 rounded-lg border text-[11px] font-semibold transition cursor-pointer ${
      on ? "bg-violet-500/20 text-violet-200 border-violet-400/60" : "bg-slate-900 text-slate-400 border-slate-700 hover:text-white"
    }`;

  const toggleClickGrid = (g: ClickGrid) =>
    setClickGrids((prev) => {
      const next = new Set(prev);
      if (next.has(g)) next.delete(g);
      else next.add(g);
      return next;
    });
  const gridLabel = CLICK_GRIDS.filter((g) => clickGrids.has(g)).join("/");

  const metronomeSettings = (
    <div className="space-y-2.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-bold text-white flex items-center gap-1.5">
          <Bell className="w-3.5 h-3.5 text-violet-300" />
          節拍器
        </span>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            role="switch"
            aria-checked={metronomeOn}
            onClick={toggleMetro}
            className={`px-2.5 py-1 rounded-full text-[11px] font-bold border transition cursor-pointer ${
              metronomeOn ? "bg-violet-500 text-white border-violet-400" : "bg-slate-800 text-slate-300 border-slate-600 hover:text-white"
            }`}
          >
            聲音 {metronomeOn ? "開" : metroReason}
          </button>
          <button
            type="button"
            role="switch"
            aria-checked={ledVisible}
            onClick={() => setLedVisible((v) => !v)}
            className={`px-2.5 py-1 rounded-full text-[11px] font-bold border transition cursor-pointer ${
              ledVisible ? "bg-emerald-500/80 text-slate-950 border-emerald-400" : "bg-slate-800 text-slate-300 border-slate-600 hover:text-white"
            }`}
          >
            燈號 {ledVisible ? "開" : "關"}
          </button>
        </div>
      </div>
      <div className="grid grid-cols-3 gap-1">
        {CLICK_GRIDS.map((g) => (
          <button
            key={g}
            type="button"
            aria-pressed={clickGrids.has(g)}
            onClick={() => toggleClickGrid(g)}
            className={`py-1.5 rounded-lg border text-[11px] font-semibold transition cursor-pointer ${
              clickGrids.has(g) ? "bg-sky-500/20 text-sky-200 border-sky-400/60" : "bg-slate-900 text-slate-400 border-slate-700 hover:text-white"
            }`}
          >
            {g} 分音符
          </button>
        ))}
      </div>
      <p className="text-[11px] text-slate-400 leading-snug">
        一小節 {score.meta.beats_per_bar || 4} 拍（{score.meta.time_signature}），第 1 拍重音；可複選，播放中隨時開關。
      </p>
      <label className="flex items-center gap-2 text-[11px] text-slate-400">
        <span className="shrink-0">音量</span>
        <input
          type="range"
          min={0}
          max={MAX_METRO_VOLUME}
          step={0.05}
          value={metroChannel?.volume ?? DEFAULT_METRO_VOLUME}
          onChange={(e) => updateChannel("metronome", { volume: parseFloat(e.target.value) })}
          className="w-full accent-violet-400 cursor-pointer h-1.5"
        />
        <span className="font-mono text-[10px] text-slate-300 w-9 text-right shrink-0">
          {Math.round((metroChannel?.volume ?? DEFAULT_METRO_VOLUME) * 100)}%
        </span>
      </label>
      <div className="space-y-1.5 pt-2 border-t border-slate-800/80">
        <div className="flex items-center justify-between text-[11px] text-slate-400">
          <span className="font-semibold text-slate-300">Click 音色</span>
          <span className="text-[10px] text-slate-500">點擊切換並試聽</span>
        </div>
        <div className="grid grid-cols-3 gap-1">
          {CLICK_TIMBRES.map((t) => {
            const active = clickTimbre === t.id;
            return (
              <button
                key={t.id}
                type="button"
                aria-pressed={active}
                title={t.hint}
                onClick={() => previewClickTimbre(t.id)}
                className={`py-1 px-1.5 rounded-lg border text-[11px] font-semibold transition cursor-pointer ${
                  active
                    ? "bg-amber-500/20 text-amber-200 border-amber-400/60"
                    : "bg-slate-900 text-slate-400 border-slate-700 hover:text-white"
                }`}
              >
                {t.label}
              </button>
            );
          })}
        </div>
      </div>
      <fieldset disabled={countingIn} className="space-y-1 text-[11px] text-slate-400 disabled:opacity-60">
        <legend className="sr-only">Click 同步微調</legend>
        <div className="grid grid-cols-2 gap-1">
          <button type="button" aria-pressed={bypassOffset}
            className={toggleClass(bypassOffset) + " justify-center min-h-9"}
            onClick={() => setBypassOffset(true)}>原拍 0 ms</button>
          <button type="button" aria-pressed={!bypassOffset}
            className={toggleClass(!bypassOffset) + " justify-center min-h-9"}
            onClick={() => setBypassOffset(false)}>
            跟打 {practiceOffsetMs > 0 ? "+" : ""}{practiceOffsetMs} ms
          </button>
        </div>
        <div className="flex items-center gap-2">
          <span className="shrink-0">提早</span>
          <input
            type="range"
            min={MIN_CLICK_OFFSET_MS}
            max={MAX_CLICK_OFFSET_MS}
            step={5}
            value={clickOffsetMs}
            onChange={(e) => {
              setPracticeOffsetMs(Number(e.target.value));
              setBypassOffset(false);
            }}
            className="w-full min-w-0 accent-sky-400 cursor-pointer h-8"
            aria-label="Click 同步微調"
            aria-valuetext={clickOffsetMs + " ms"}
          />
          <span className="shrink-0">延後</span>
          <button type="button" onClick={() => setPracticeOffsetMs(0)}
            disabled={bypassOffset || practiceOffsetMs === 0}
            aria-label="重設跟打為 0 ms"
            className="shrink-0 h-8 text-sky-300 disabled:text-slate-500 cursor-pointer">歸零</button>
        </div>
        <p>{countingIn ? "預備拍結束後可調整" : "滑桿只移動 Click。切回原拍會保留跟打設定。"}</p>
      </fieldset>
      <div className="space-y-1.5 pt-2 border-t border-slate-800/80">
        <div className="flex items-center justify-between text-[11px] text-slate-400">
          <span className="font-semibold text-slate-300">節拍燈號樣式</span>
          <span className="text-[10px] text-slate-500">可與聲音分開開關</span>
        </div>
        <div className="grid grid-cols-2 gap-1">
          <button
            type="button"
            aria-pressed={ledVisible && ledStyle === "numbers"}
            onClick={() => {
              setLedStyle("numbers");
              setLedVisible(true);
            }}
            className={`py-1.5 px-2 rounded-lg border text-[11px] font-semibold transition cursor-pointer flex items-center justify-center gap-1.5 ${
              ledVisible && ledStyle === "numbers"
                ? "bg-sky-500/20 text-sky-200 border-sky-400/60"
                : "bg-slate-900 text-slate-400 border-slate-700 hover:text-white"
            }`}
          >
            <span className="font-mono">1 2 3 4</span>
          </button>
          <button
            type="button"
            aria-pressed={ledVisible && ledStyle === "traffic"}
            onClick={() => {
              setLedStyle("traffic");
              setLedVisible(true);
            }}
            className={`py-1.5 px-2 rounded-lg border text-[11px] font-semibold transition cursor-pointer flex items-center justify-center gap-1.5 ${
              ledVisible && ledStyle === "traffic"
                ? "bg-emerald-500/20 text-emerald-200 border-emerald-400/60"
                : "bg-slate-900 text-slate-400 border-slate-700 hover:text-white"
            }`}
          >
            <span className="inline-flex items-center gap-0.5" aria-hidden="true">
              <span className="w-2 h-2 rounded-full bg-rose-500" />
              <span className="w-2 h-2 rounded-full bg-emerald-400" />
              <span className="w-2 h-2 rounded-full bg-emerald-400" />
              <span className="w-2 h-2 rounded-full bg-emerald-400" />
            </span>
            <span>紅綠綠綠</span>
          </button>
        </div>
      </div>
      <div className="space-y-1.5 pt-2 border-t border-slate-800/80">
        <div className="flex items-center justify-between text-[11px] text-slate-400">
          <span className="flex items-center gap-1 font-semibold text-slate-300">
            <Timer className="w-3.5 h-3.5 text-violet-300" />
            預備拍長度
          </span>
          <span className="font-mono text-[10px] text-slate-400">
            {countInBars > 0 ? `${countInBars} 小節 (${countInBars * (score.meta.beats_per_bar || 4)} 拍)` : "關閉"}
          </span>
        </div>
        <div className="grid grid-cols-4 gap-1">
          {COUNT_IN_BARS_OPTIONS.map((bars) => (
            <button
              key={bars}
              type="button"
              aria-pressed={countInBars === bars}
              onClick={() => setCountInBars(bars)}
              className={`py-1 rounded-lg border text-[11px] font-semibold transition cursor-pointer ${
                countInBars === bars
                  ? "bg-violet-500/20 text-violet-200 border-violet-400/60"
                  : "bg-slate-900 text-slate-400 border-slate-700 hover:text-white"
              }`}
            >
              {bars === 0 ? "關" : `${bars} 小節`}
            </button>
          ))}
        </div>
      </div>
    </div>
  );

  const practiceToggles = (
    <div className="flex items-center gap-1.5">
      <div className="relative" ref={metroAnchorRef}>
        <div
          className={`flex items-stretch rounded-lg border overflow-hidden text-[11px] font-semibold ${
            metronomeOn ? "border-violet-400/60" : "border-slate-700"
          }`}
        >
          <button
            type="button"
            onClick={toggleMetro}
            className={`inline-flex items-center gap-1 px-2 py-1.5 transition cursor-pointer ${
              metronomeOn ? "bg-violet-500/20 text-violet-200" : "bg-slate-900 text-slate-400 hover:text-white"
            }`}
            title="節拍器開/關（播放中可切換）"
          >
            <Bell className="w-3.5 h-3.5" />
            節拍器
            {!metronomeOn && <span>{metroReason}</span>}
            {metronomeOn && gridLabel && <span className="font-mono text-[10px] text-violet-300/90">{gridLabel}</span>}
          </button>
          {!isMobile && (
            <button
              type="button"
              onClick={() => setMetroPanelOpen((v) => !v)}
              aria-expanded={metroPanelOpen}
              aria-label="節拍器設定"
              title="節拍器設定：分音符、音量、音色與燈號"
              className={`px-1.5 border-l transition cursor-pointer ${
                metronomeOn
                  ? "border-violet-400/40 bg-violet-500/10 text-violet-200"
                  : "border-slate-700 bg-slate-900 text-slate-400 hover:text-white"
              }`}
            >
              <ChevronUp className={`w-3.5 h-3.5 transition ${metroPanelOpen ? "rotate-180" : ""}`} />
            </button>
          )}
        </div>
        {metroPanelOpen && !isMobile && (
          <div className="absolute bottom-full left-0 mb-2 w-80 max-h-[65dvh] overflow-y-auto z-50 rounded-xl border border-slate-700 bg-[#0d1526] shadow-2xl p-3">
            {metronomeSettings}
          </div>
        )}
      </div>
      <button
        type="button"
        onClick={cycleCountInBars}
        className={toggleClass(countInBars > 0)}
        title={
          countInBars > 0
            ? `播放前先打 ${countInBars} 小節預備拍（點擊切換 1 / 2 / 4 小節或關閉）`
            : "開啟預備拍（點擊切換 1 / 2 / 4 小節）"
        }
      >
        <Timer className="w-3.5 h-3.5" />
        預備拍
        {countInBars > 0 && <span className="font-mono text-[10px] text-violet-300/90">{countInBars}小節</span>}
      </button>
      <button
        type="button"
        onClick={() => setTrainer((v) => !v)}
        className={toggleClass(trainer)}
        title={`循環播放時每圈加速 ${Math.round(TRAINER_STEP * 100)}%，直到原速`}
      >
        <TrendingUp className="w-3.5 h-3.5" />
        漸進加速
      </button>
    </div>
  );

  const stepBtn = "p-1 rounded text-slate-400 hover:text-white disabled:opacity-30 disabled:cursor-not-allowed cursor-pointer";
  const speedControl = (
    <div
      className="flex items-center gap-1 bg-slate-950 border border-slate-800 rounded-lg px-1.5 py-1"
      title={`播放速度 ${minBpm}–${maxBpm} BPM（方向鍵 ← / → ±1 BPM，保持音高）`}
    >
      <button
        type="button"
        onClick={() => onPlaybackRateChange(stepBpmRate(playbackRate, -1, baseBpm))}
        disabled={targetBpm <= minBpm}
        className={stepBtn}
        aria-label="減速" aria-keyshortcuts="ArrowLeft"
      >
        <Minus className="w-3.5 h-3.5" />
      </button>
      <input
        type="range"
        min={minBpm}
        max={maxBpm}
        step={1}
        value={targetBpm}
        onChange={(e) => onPlaybackRateChange(bpmToRate(Number(e.target.value), baseBpm))}
        className={`${isMobile ? "flex-1 h-2" : "w-24 h-1.5"} accent-sky-400 cursor-pointer`}
        aria-label="播放速度"
        aria-valuetext={`${targetBpm} BPM (${Math.round(playbackRate * 100)}%)`}
      />
      <button
        type="button"
        onClick={() => onPlaybackRateChange(stepBpmRate(playbackRate, 1, baseBpm))}
        disabled={targetBpm >= maxBpm}
        className={stepBtn}
        aria-label="加速" aria-keyshortcuts="ArrowRight"
      >
        <Plus className="w-3.5 h-3.5" />
      </button>
      <button
        type="button"
        onClick={() => onPlaybackRateChange(1)}
        className={`min-w-[4.4rem] px-1.5 text-center rounded py-0.5 text-[11px] font-mono font-bold tabular-nums cursor-pointer ${
          playbackRate < 0.9995
            ? "text-violet-300 hover:text-white"
            : playbackRate > 1.0005
              ? "text-amber-300 hover:text-white"
              : "text-slate-300"
        }`}
        title={`回到原速 (${Math.round(baseBpm)} BPM · 目前 ${rateLabel})`}
      >
        {targetBpm} BPM
      </button>
    </div>
  );

  const abBtn = (active: boolean) =>
    `px-2.5 py-1.5 font-bold transition cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed ${
      active ? "bg-sky-500/25 text-sky-200" : "bg-slate-900 text-slate-300 hover:text-white hover:bg-slate-800"
    }`;
  const abControls = (
    <div
      className="flex items-center rounded-lg border border-slate-700 overflow-hidden text-xs"
      title="A-B 循環：按 A 設起點、按 B 設終點（對齊小節線；快捷鍵 A / B）"
    >
      <button type="button" onClick={() => setLoopPoint("A")} className={abBtn(loopLabel !== null)}>
        A
      </button>
      <button
        type="button"
        onClick={() => setLoopPoint("B")}
        disabled={!loopRange && loopPendingStart === null}
        className={`${abBtn(loopRange !== null)} border-l border-slate-700`}
      >
        B
      </button>
      {loopLabel && (
        <button
          type="button"
          onClick={onClearLoop}
          className="inline-flex items-center gap-1 px-2.5 py-1.5 border-l border-slate-700 bg-sky-500/15 text-sky-300 font-semibold hover:bg-sky-500/25 transition cursor-pointer"
          title="取消循環 (Esc)"
        >
          <Repeat className="w-3.5 h-3.5" />
          Bar {loopLabel}
          <X className="w-3.5 h-3.5" />
        </button>
      )}
    </div>
  );

  const backingButton = <button className="tool" aria-label="自己打，保留伴奏與個人節拍器"
    onClick={()=>{
      const next=channelsRef.current.map(c=>c.key==="metronome"?c:{...c,muted:c.key!=="no_drums",solo:false,pan:0,volume:c.key==="no_drums"?.9:c.volume});
      channelsRef.current=next;
      updateChannel("no_drums",{muted:false});
    }}>自己打</button>;
  const presetsStrip = (
    <div className="flex flex-wrap items-center gap-1.5">
      <span className="text-[11px] text-slate-400 mr-1 flex items-center gap-1.5">
        <Volume2 className="w-3.5 h-3.5 text-sky-400" />
        試聽預設
        <span
          className={`px-1.5 py-0.5 rounded text-[10px] font-semibold border ${
            playMode === "custom"
              ? "bg-amber-500/15 text-amber-300 border-amber-500/40"
              : "bg-emerald-500/15 text-emerald-300 border-emerald-500/35"
          }`}
        >
          {busy ? "準備音軌中…" : playMode === "custom" ? "自訂多軌" : "同步混音"}
        </span>
      </span>
      {PRESET_ORDER.map((presetKey) => {
        const spec = PRESET_SPECS[presetKey];
        const active = playMode === presetKey;
        return (
          <button
            key={presetKey}
            type="button"
            onClick={() => applyPreset(presetKey)}
            className={`px-2.5 py-1.5 rounded-lg border text-xs font-medium transition cursor-pointer ${
              active ? "bg-sky-500 text-slate-950 border-sky-400 font-bold shadow" : "bg-slate-800 hover:bg-slate-700 border-slate-700 text-slate-200"
            }`}
          >
            {spec.label}
          </button>
        );
      })}
    </div>
  );

  const kitSelectorStrip =
    drumKits.length > 0 && onSwitchDrumKit ? (
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="text-[11px] text-slate-400 mr-1 flex items-center gap-1.5">
          {switchingKit ? <Loader2 className="w-3.5 h-3.5 text-amber-400 animate-spin" /> : <Disc3 className="w-3.5 h-3.5 text-amber-400" />}
          鼓組音色
        </span>
        {drumKits.map((kit) => {
          const active = activeDrumKit === kit.id;
          return (
            <button
              key={kit.id}
              type="button"
              disabled={switchingKit}
              title={kit.subtitle}
              onClick={() => onSwitchDrumKit(kit.id)}
              className={`px-2.5 py-1.5 rounded-lg border text-xs font-medium transition cursor-pointer disabled:opacity-60 disabled:cursor-wait ${
                active ? "bg-amber-400 text-slate-950 border-amber-300 font-bold shadow" : "bg-slate-800 hover:bg-slate-700 border-slate-700 text-slate-200"
              }`}
            >
              {kit.name}
            </button>
          );
        })}
      </div>
    ) : null;

  const instrumentsBanner = !offline && !instrumentsReady ? (
    <div className="flex items-center justify-between gap-2 rounded-xl border border-dashed border-slate-700 bg-slate-950/60 p-2.5">
      <span className="text-[11px] text-slate-400 leading-snug">吉他、貝斯、人聲、鋼琴還沒分離（每首約 40 秒，分一次就好）。</span>
      <button
        type="button"
        onClick={onSeparateInstruments}
        disabled={instrumentsProgress !== null}
        className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-violet-500 hover:bg-violet-400 text-white text-[11px] font-bold cursor-pointer disabled:opacity-70 disabled:cursor-wait"
      >
        {instrumentsProgress !== null ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null}
        {instrumentsProgress !== null ? `分離中 ${Math.round(instrumentsProgress * 100)}%` : "分離樂器"}
      </button>
    </div>
  ) : null;

  const channelStrips = (
    <div className="grid gap-2.5 grid-cols-1 sm:grid-cols-2">
      {channels.filter((ch) => instrumentsReady || !INSTRUMENT_SET.has(ch.key)).map((ch) => (
        <div
          key={ch.key}
          className={`rounded-xl p-2.5 border transition ${
            ch.muted && !ch.solo ? "bg-slate-950/40 border-slate-800/70 opacity-70" : "bg-slate-950/90 border-slate-700/80"
          }`}
        >
          <div className="flex items-center justify-between gap-1 mb-2">
            <span className={`text-xs font-bold truncate ${ch.accent}`}>{ch.label}</span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => updateChannel(ch.key, { muted: !ch.muted })}
                className={`w-7 h-7 sm:w-6 sm:h-6 rounded text-[11px] font-bold transition cursor-pointer ${
                  ch.muted ? "bg-rose-600 text-white" : "bg-slate-800 text-slate-400 hover:text-white"
                }`}
                title="靜音"
              >
                M
              </button>
              {ch.key !== "metronome" && <button
                type="button"
                onClick={() => updateChannel(ch.key, { solo: !ch.solo })}
                className={`w-7 h-7 sm:w-6 sm:h-6 rounded text-[11px] font-bold transition cursor-pointer ${
                  ch.solo ? "bg-amber-500 text-slate-950" : "bg-slate-800 text-slate-400 hover:text-white"
                }`}
                title="獨奏"
              >
                S
              </button>}
            </div>
          </div>

          <div className="space-y-2 sm:space-y-1.5">
            <div className="flex items-center gap-2 text-[11px] text-slate-400">
              <span className="w-7">音量</span>
              <input
                type="range"
                min={0}
                max={ch.key === "metronome" ? MAX_METRO_VOLUME : 1}
                step={ch.key === "metronome" ? 0.05 : 0.02}
                value={ch.volume}
                onChange={(e) => updateChannel(ch.key, { volume: parseFloat(e.target.value), muted: false })}
                className="w-full accent-sky-400 cursor-pointer h-2 sm:h-1.5"
              />
            </div>
            <div className="flex items-center gap-2 text-[11px] text-slate-400">
              <span className="w-7">聲像</span>
              <input
                type="range"
                min={-1}
                max={1}
                step={0.05}
                value={ch.pan}
                onChange={(e) => updateChannel(ch.key, { pan: parseFloat(e.target.value) })}
                className="w-full accent-cyan-400 cursor-pointer h-2 sm:h-1.5"
              />
            </div>
          </div>
        </div>
      ))}
    </div>
  );

  const mixerPanel = mixerOpen ? (
    <div className={`fixed inset-0 z-50 flex ${isMobile ? "flex-col justify-end" : "justify-end"}`}>
      <div className="flex-1 bg-black/50" onClick={() => setMixerOpen(false)} aria-hidden="true" />
      <div ref={dialogRef} role="dialog" aria-modal="true" aria-label="多軌混音"
        className={`bg-[#0d1526] border-slate-700 shadow-2xl overflow-y-auto space-y-4 p-4 ${
          isMobile
            ? "border-t rounded-t-2xl max-h-[82dvh] pb-[max(1.25rem,env(safe-area-inset-bottom))]"
            : "border-l w-[460px] max-w-full h-full"
        }`}
      >
        <div className="flex items-center justify-between gap-2 pb-2 border-b border-slate-800">
          <div className="flex items-center gap-2">
            <SlidersHorizontal className="w-4 h-4 text-sky-400" />
            <h3 className="text-sm font-bold text-white">混音、試聽預設與鼓組音色</h3>
          </div>
          <button type="button" onClick={() => setMixerOpen(false)} className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer">
            <X className="w-5 h-5" />
          </button>
        </div>
        {isMobile && (
          <div className="space-y-2">
            <div className="text-[11px] font-semibold text-slate-400">倍速與練習</div>
            {speedControl}
            {practiceToggles}
            <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-2.5">{metronomeSettings}</div>
          </div>
        )}
        <div className="flex items-center gap-2">{backingButton}<span className="text-xs">{actualBpm} BPM {trainerLabel}</span></div>
        {presetsStrip}
        {kitSelectorStrip}
        {instrumentsBanner}
        {channelStrips}
      </div>
    </div>
  ) : null;

  if (isMobile) {
    return (
      <>
        {singleAudioEl}
        <div data-transport className="relative shrink-0 z-40 bg-[#0d1526]/95 backdrop-blur-lg border-t border-slate-700/80 px-2.5 pt-1.5 pb-[max(0.6rem,env(safe-area-inset-bottom))] shadow-[0_-8px_30px_rgba(0,0,0,0.65)]">
          <TempoCue score={score} rate={playbackRate} loop={loopRange}/>
          <div className="flex items-center justify-between gap-2 pb-1.5 mb-1.5 border-b border-slate-800/80">
            {ledVisible ? (
              <div className="flex-1 min-w-[52%]">
                <BeatIndicator
                  score={score}
                  isPlaying={isPlaying}
                  countInLed={countInLed}
                  compact
                  metronomeOn={metronomeOn}
                  ledStyle={ledStyle}
                  onCycleLedStyle={toggleLedStyle}
                  onToggleMetronome={toggleMetro}
                />
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setLedVisible(true)}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md border border-slate-700 bg-slate-900 text-[10px] font-semibold text-slate-400 hover:text-white cursor-pointer"
                aria-label="開啟節拍燈號"
              >
                <span>燈號 關</span>
              </button>
            )}
            <div className="flex items-center gap-1 shrink-0">
              <button
                type="button"
                onClick={toggleMetro}
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md border text-[10px] font-semibold cursor-pointer ${
                  metronomeOn
                    ? "bg-violet-500/20 text-violet-200 border-violet-400/60"
                    : "bg-slate-900 text-slate-400 border-slate-700"
                }`}
                aria-label="Click 聲音開關"
              >
                <Bell className="w-3 h-3" />
                <span>聲音 {metronomeOn ? "開" : metroReason}</span>
              </button>
              <button
                type="button"
                onClick={cycleCountInBars}
                className={`inline-flex items-center gap-0.5 px-2 py-0.5 rounded-md border text-[10px] font-semibold cursor-pointer ${
                  countInBars > 0
                    ? "bg-violet-500/20 text-violet-200 border-violet-400/60"
                    : "bg-slate-900 text-slate-400 border-slate-700"
                }`}
                aria-label="切換預備拍小節數"
              >
                <Timer className="w-3 h-3" />
                <span>{countInBars > 0 ? `預備${countInBars}` : "預備拍"}</span>
              </button>
            </div>
          </div>
          <div className="flex items-center justify-between gap-1.5 min-w-0">
            <div className="flex items-center gap-1.5 min-w-0">
              <button
                type="button"
                data-play aria-keyshortcuts="Space" onClick={togglePlay}
                className="w-10 h-10 rounded-full bg-sky-500 active:bg-sky-400 text-slate-950 flex items-center justify-center shadow-lg shadow-sky-500/25 shrink-0 cursor-pointer"
                aria-label={playLabel}
              >
                {playIcon}
              </button>
              <button
                type="button"
                onClick={stopPlayback}
                className="w-8 h-8 rounded-lg bg-slate-800 active:bg-slate-700 text-slate-200 flex items-center justify-center border border-slate-700 shrink-0 cursor-pointer"
                aria-label="停止並回到起點"
              >
                <Square className="w-3.5 h-3.5" />
              </button>
              <div><TransportReadout score={score} compact busy={busy} />
                <div className="text-[10px] text-sky-100 tabular-nums">{actualBpm} BPM</div>
              </div>
            </div>

            <div className="flex items-center gap-1 shrink-0">
              <button
                type="button"
                onClick={cycleLoopAB}
                className={`inline-flex items-center gap-0.5 px-1.5 py-1.5 rounded-lg border text-[10px] font-semibold cursor-pointer ${
                  loopLabel ? "bg-sky-500/20 text-sky-300 border-sky-500/40" : "bg-slate-900 text-slate-300 border-slate-700"
                }`}
                aria-label={loopRange ? "取消循環" : loopPendingStart !== null ? "設定循環終點 B" : "設定循環起點 A"}
              >
                <Repeat className="w-3 h-3" />
                <span>{loopRange ? loopLabel : loopPendingStart !== null ? `${loopPendingStart}→B` : "A-B"}</span>
                {loopRange && <X className="w-3 h-3" />}
              </button>
              <button
                type="button"
                onClick={cycleSpeed}
                className={`px-2 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-[11px] font-mono font-bold min-w-[2.6rem] text-center cursor-pointer ${
                  playbackRate < 0.9995 ? "text-violet-300" : playbackRate > 1.0005 ? "text-amber-300" : "text-slate-100"
                }`}
                aria-label="切換播放速度（混音面板可細調 0.25–1.5x）"
              >
                {rateLabel}
              </button>
              <button
                type="button"
                onClick={() => setMixerOpen(true)}
                className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border text-[11px] font-semibold cursor-pointer ${
                  mixerOpen ? "bg-sky-500 text-slate-950 border-sky-400" : "bg-slate-800 text-slate-200 border-slate-700"
                }`}
              >
                <SlidersHorizontal className="w-3.5 h-3.5" />
                <span>混音</span>
              </button>
            </div>
          </div>
        </div>
        {mixerPanel}
      </>
    );
  }

  return (
    <>
      {singleAudioEl}
      <div data-transport className="border-t border-slate-800 bg-[#0d1526]/95 backdrop-blur">
        <TempoCue score={score} rate={playbackRate} loop={loopRange}/>
        {ledVisible && (
          <div className="px-4 pt-2 pb-1.5 border-b border-slate-800/70 flex items-center justify-center">
            <div className="w-1/2 min-w-[320px] max-w-[760px]">
              <BeatIndicator
                score={score}
                isPlaying={isPlaying}
                countInLed={countInLed}
                metronomeOn={metronomeOn}
                ledStyle={ledStyle}
                onCycleLedStyle={toggleLedStyle}
                onToggleMetronome={toggleMetro}
              />
            </div>
          </div>
        )}
        <div className="px-4 py-2.5 flex flex-wrap items-center gap-x-3 gap-y-2">
          <div className="flex items-center gap-2">
            <button
              type="button"
              data-play aria-keyshortcuts="Space" onClick={togglePlay}
              className="w-10 h-10 rounded-full bg-sky-500 hover:bg-sky-400 text-slate-950 flex items-center justify-center shadow-lg shadow-sky-500/25 transition cursor-pointer"
              aria-label={playLabel}
              title="播放 / 暫停 (Space)"
            >
              {playIcon}
            </button>
            <button
              type="button"
              onClick={stopPlayback}
              className="w-9 h-9 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 flex items-center justify-center border border-slate-700 transition cursor-pointer"
              title="停止並回到起點"
            >
              <Square className="w-4 h-4" />
            </button>
            <TransportReadout score={score} compact={false} busy={busy} />
          </div>

          {speedControl}

          {abControls}

          {practiceToggles}

          <div className="flex items-center gap-1 ml-auto">
            {backingButton}
            <span className={`text-xs ${speedToneClass === "text-slate-300" ? "text-sky-200" : speedToneClass}`}>{actualBpm} BPM {trainerLabel}</span>
            <div className="flex items-center rounded-lg border border-slate-700 overflow-hidden" title="試聽預設（A/B 對照）">
              {PRESET_ORDER.map((presetKey) => (
                <button
                  key={presetKey}
                  type="button"
                  onClick={() => applyPreset(presetKey)}
                  title={PRESET_SPECS[presetKey].label}
                  className={`px-2 py-1.5 text-[11px] font-semibold transition cursor-pointer ${
                    playMode === presetKey ? "bg-sky-500 text-slate-950" : "bg-slate-900 text-slate-300 hover:text-white hover:bg-slate-800"
                  }`}
                >
                  {PRESET_SPECS[presetKey].short}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => setMixerOpen(true)}
              className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border text-xs font-semibold cursor-pointer ${
                playMode === "custom" ? "bg-amber-500/15 text-amber-200 border-amber-500/40" : "bg-slate-800 text-slate-200 border-slate-700 hover:bg-slate-700"
              }`}
              title="多軌混音、鼓組音色"
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              混音
            </button>
          </div>
        </div>
      </div>
      {mixerPanel}
    </>
  );
}
