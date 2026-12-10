import { useEffect, useRef, useState } from "react";
import { Disc3, Loader2, Pause, Play, Repeat, SlidersHorizontal, Square, Volume2, X } from "lucide-react";
import { mediaUrl, type MediaTrack } from "../api/client";
import type { DrumKitOption, LoopRange, ScoreDocument } from "../types/score";

const SPEED_OPTIONS = [0.5, 0.6, 0.75, 1.0];

type TrackKey = "original" | "drums" | "no_drums" | "synth";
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
  playbackRate: number;
  isMobile?: boolean;
  onPlaybackRateChange: (rate: number) => void;
  onTimeUpdate: (sec: number) => void;
  onClearLoop: () => void;
  seekRequest: { sec: number; seq: number } | null;
  playRequestSeq: number;
}

const PRESET_SPECS: Record<
  PresetMode,
  {
    label: string;
    track: MediaTrack;
    usesSynth: boolean;
    buttonTone: string;
    channels: Partial<Record<TrackKey, { volume: number; pan: number }>>;
  }
> = {
  lr_split: {
    label: "左原曲 / 右採譜",
    track: "compare_mix",
    usesSynth: true,
    buttonTone: "text-slate-200",
    channels: {
      original: { volume: 0.78, pan: -0.85 },
      synth: { volume: 0.95, pan: 0.85 },
    },
  },
  drums_ab: {
    label: "純鼓 vs 採譜 A/B",
    track: "drums_ab",
    usesSynth: true,
    buttonTone: "text-amber-200",
    channels: {
      drums: { volume: 0.85, pan: -0.7 },
      synth: { volume: 0.95, pan: 0.7 },
    },
  },
  backing_synth: {
    label: "無鼓伴奏 + 採譜鼓",
    track: "backing_plus_drums",
    usesSynth: true,
    buttonTone: "text-emerald-200",
    channels: {
      no_drums: { volume: 0.82, pan: 0.0 },
      synth: { volume: 0.95, pan: 0.0 },
    },
  },
  original_only: {
    label: "僅原曲",
    track: "original",
    usesSynth: false,
    buttonTone: "text-slate-200",
    channels: {
      original: { volume: 0.95, pan: 0.0 },
    },
  },
  synth_only: {
    label: "僅採譜鼓",
    track: "synth",
    usesSynth: true,
    buttonTone: "text-sky-200",
    channels: {
      synth: { volume: 0.95, pan: 0.0 },
    },
  },
};

const PRESET_ORDER: PresetMode[] = ["lr_split", "drums_ab", "backing_synth", "original_only", "synth_only"];
const AUDIO_TRACKS: TrackKey[] = ["original", "drums", "no_drums", "synth"];

const BASE_CHANNELS: ChannelConfig[] = [
  { key: "original", label: "原曲混音", volume: 0.78, pan: -0.85, muted: false, solo: false, accent: "text-slate-200" },
  { key: "drums", label: "純鼓軌 (AI)", volume: 0.85, pan: 0.0, muted: true, solo: false, accent: "text-amber-300" },
  { key: "no_drums", label: "無鼓伴奏", volume: 0.82, pan: 0.0, muted: true, solo: false, accent: "text-emerald-300" },
  { key: "synth", label: "採譜鼓組", volume: 0.95, pan: 0.85, muted: false, solo: false, accent: "text-sky-300" },
  { key: "metronome", label: "節拍器", volume: 0.45, pan: 0.0, muted: true, solo: false, accent: "text-violet-300" },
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
  const hasSolo = chs.some((c) => c.solo);
  const ch = chs.find((c) => c.key === key);
  if (!ch) return false;
  return (hasSolo ? ch.solo : !ch.muted) && ch.volume > 0;
}

function isMetronomeAudible(chs: ChannelConfig[]): boolean {
  const hasSolo = chs.some((c) => c.solo);
  const metro = chs.find((c) => c.key === "metronome");
  if (!metro) return false;
  return (hasSolo ? metro.solo : !metro.muted) && metro.volume > 0;
}

function fmtClock(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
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
  playbackRate,
  isMobile = false,
  onPlaybackRateChange,
  onTimeUpdate,
  onClearLoop,
  seekRequest,
  playRequestSeq,
}: MultiTrackPlayerProps) {
  const [playMode, setPlayMode] = useState<PlayMode>("lr_split");
  const [channels, setChannels] = useState<ChannelConfig[]>(() => channelsForPreset("lr_split"));
  const [isPlaying, setIsPlaying] = useState(false);
  const [loadingCustom, setLoadingCustom] = useState(false);
  const [displayTime, setDisplayTime] = useState(0);
  const [mixerSheetOpen, setMixerSheetOpen] = useState(false);

  const singleAudioRef = useRef<HTMLAudioElement | null>(null);
  const loadedSrcRef = useRef<string>("");
  const pendingPresetSeekRef = useRef<number | null>(null);
  const prevSongIdRef = useRef<string | null>(null);
  const prevSynthRevRef = useRef<number>(synthRev);

  const audioCtxRef = useRef<AudioContext | null>(null);
  const buffersRef = useRef<Map<string, AudioBuffer>>(new Map());
  const activeSourcesRef = useRef<Partial<Record<TrackKey, AudioBufferSourceNode>>>({});
  const gainNodesRef = useRef<Partial<Record<TrackKey, GainNode>>>({});
  const panNodesRef = useRef<Partial<Record<TrackKey, StereoPannerNode>>>({});
  const customAnchorRef = useRef<{ ctxTime: number; offsetSec: number; rate: number }>({
    ctxTime: 0,
    offsetSec: 0,
    rate: 1.0,
  });
  const playSessionRef = useRef<number>(0);

  const rafRef = useRef<number | null>(null);
  const lastBeatIdxRef = useRef<number>(-1);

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
  const scoreBeatsRef = useRef(score.beats);
  scoreBeatsRef.current = score.beats;
  const onTimeUpdateRef = useRef(onTimeUpdate);
  onTimeUpdateRef.current = onTimeUpdate;
  const songIdRef = useRef(songId);
  songIdRef.current = songId;
  const synthRevRef = useRef(synthRev);
  synthRevRef.current = synthRev;

  function ensureAudioContext(): AudioContext {
    if (!audioCtxRef.current) {
      const Ctx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      audioCtxRef.current = new Ctx();
    }
    return audioCtxRef.current;
  }

  function stopCustomSources() {
    for (const key of AUDIO_TRACKS) {
      const src = activeSourcesRef.current[key];
      if (src) {
        try {
          src.stop();
        } catch {
          // already stopped
        }
        try {
          src.disconnect();
        } catch {
          // ignore
        }
        delete activeSourcesRef.current[key];
      }
      const g = gainNodesRef.current[key];
      if (g) {
        try {
          g.disconnect();
        } catch {
          // ignore
        }
        delete gainNodesRef.current[key];
      }
      const p = panNodesRef.current[key];
      if (p) {
        try {
          p.disconnect();
        } catch {
          // ignore
        }
        delete panNodesRef.current[key];
      }
    }
  }

  function getCustomClockSec(): number {
    const { ctxTime, offsetSec, rate } = customAnchorRef.current;
    const ctx = audioCtxRef.current;
    if (!isPlayingRef.current || !ctx || ctxTime <= 0) {
      return Math.max(0, Math.min(offsetSec, durationRef.current));
    }
    const elapsed = Math.max(0, ctx.currentTime - ctxTime);
    return Math.max(0, Math.min(offsetSec + elapsed * rate, durationRef.current));
  }

  function getCurrentClockSec(): number {
    if (playModeRef.current === "custom") {
      return getCustomClockSec();
    }
    const el = singleAudioRef.current;
    if (el) {
      return Math.max(0, Math.min(el.currentTime || 0, durationRef.current));
    }
    return 0;
  }

  function applyCustomRouting(chs: ChannelConfig[]) {
    const hasSolo = chs.some((c) => c.solo);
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
        if (shouldPlay) void el.play().catch(() => {});
      } else {
        pendingPresetSeekRef.current = clamped;
      }
      return;
    }

    loadedSrcRef.current = url;
    pendingPresetSeekRef.current = clamped;
    const onLoaded = () => {
      const target = pendingPresetSeekRef.current ?? clamped;
      pendingPresetSeekRef.current = null;
      if (Math.abs(el.currentTime - target) > 0.03) {
        el.currentTime = target;
      }
      el.playbackRate = playbackRateRef.current;
      el.preservesPitch = true;
      (el as unknown as { webkitPreservesPitch?: boolean }).webkitPreservesPitch = true;
      if (shouldPlay || isPlayingRef.current) {
        void el.play().catch(() => {});
      }
    };
    el.addEventListener("loadedmetadata", onLoaded, { once: true });
    el.src = url;
    el.load();
  }

  async function ensureDecodedBuffer(key: TrackKey, ctx: AudioContext): Promise<AudioBuffer> {
    const rev = key === "synth" ? synthRevRef.current : 0;
    const curSong = songIdRef.current;
    const cacheKey = `${curSong}:${key}:${rev}`;
    const existing = buffersRef.current.get(cacheKey);
    if (existing) return existing;

    const url = mediaUrl(curSong, key, rev);
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`載入音軌 ${key} 失敗 (${res.status})`);
    }
    const arr = await res.arrayBuffer();
    const decoded = await ctx.decodeAudioData(arr);
    buffersRef.current.set(cacheKey, decoded);
    return decoded;
  }

  async function startCustomWebAudio(offsetSec: number, chs: ChannelConfig[]) {
    singleAudioRef.current?.pause();
    const session = ++playSessionRef.current;
    const clamped = Math.max(0, Math.min(offsetSec, Math.max(0, durationRef.current - 0.02)));

    const ctx = ensureAudioContext();
    if (ctx.state === "suspended") {
      await ctx.resume();
    }

    let audibleKeys = AUDIO_TRACKS.filter((k) => isTrackAudible(chs, k));
    if (audibleKeys.length === 0) {
      audibleKeys = ["original"];
    }

    const rev = synthRevRef.current;
    const allCached = audibleKeys.every((k) =>
      buffersRef.current.has(`${songIdRef.current}:${k}:${k === "synth" ? rev : 0}`)
    );
    if (!allCached) {
      setLoadingCustom(true);
    }

    try {
      const decodedPairs = await Promise.all(
        audibleKeys.map(async (k) => [k, await ensureDecodedBuffer(k, ctx)] as const)
      );
      if (playSessionRef.current !== session) return;

      stopCustomSources();
      const startAt = ctx.currentTime + 0.04;
      const rate = playbackRateRef.current;
      const hasSolo = chs.some((c) => c.solo);

      for (const [key, buf] of decodedPairs) {
        if (clamped >= buf.duration) continue;
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.playbackRate.value = rate;

        const gain = ctx.createGain();
        const panner = ctx.createStereoPanner();
        const ch = chs.find((c) => c.key === key);
        const audible = ch ? (hasSolo ? ch.solo : !ch.muted) : false;
        gain.gain.value = ch && audible ? ch.volume : 0;
        panner.pan.value = ch ? ch.pan : 0;

        src.connect(gain).connect(panner).connect(ctx.destination);
        src.start(startAt, clamped);

        activeSourcesRef.current[key] = src;
        gainNodesRef.current[key] = gain;
        panNodesRef.current[key] = panner;
      }

      customAnchorRef.current = { ctxTime: startAt, offsetSec: clamped, rate };
      lastBeatIdxRef.current = scoreBeatsRef.current.findIndex((b) => b.time_sec >= clamped) - 1;
      isPlayingRef.current = true;
      setIsPlaying(true);
    } finally {
      if (playSessionRef.current === session) {
        setLoadingCustom(false);
      }
    }
  }

  // Cleanup Web Audio on unmount
  useEffect(() => {
    return () => {
      playSessionRef.current++;
      stopCustomSources();
      audioCtxRef.current?.close().catch(() => {});
    };
  }, []);

  // Reset playback state cleanly when switching songs
  useEffect(() => {
    if (prevSongIdRef.current === songId) return;
    prevSongIdRef.current = songId;

    playSessionRef.current++;
    stopCustomSources();
    buffersRef.current.clear();
    loadedSrcRef.current = "";
    pendingPresetSeekRef.current = 0;

    const el = singleAudioRef.current;
    if (el) {
      el.pause();
    }

    customAnchorRef.current = { ctxTime: 0, offsetSec: 0, rate: playbackRateRef.current };
    lastBeatIdxRef.current = -1;
    isPlayingRef.current = false;
    setIsPlaying(false);
    setLoadingCustom(false);
    setDisplayTime(0);
    onTimeUpdateRef.current(0);

    const resetChs = channelsForPreset("lr_split");
    setPlayMode("lr_split");
    playModeRef.current = "lr_split";
    setChannels(resetChs);
    channelsRef.current = resetChs;

    loadSingleAudioUrl(presetTrackUrl("lr_split", songId, synthRev), 0, false);
  }, [songId]);

  // Sync single-stream source & custom synth buffer when playMode or synthRev changes
  useEffect(() => {
    const revChanged = prevSynthRevRef.current !== synthRev;
    prevSynthRevRef.current = synthRev;

    if (revChanged) {
      for (const cacheKey of Array.from(buffersRef.current.keys())) {
        if (cacheKey.startsWith(`${songId}:synth:`)) {
          buffersRef.current.delete(cacheKey);
        }
      }
      if (playMode === "custom" && isPlayingRef.current) {
        void startCustomWebAudio(getCustomClockSec(), channelsRef.current);
      }
    }

    if (playMode !== "custom") {
      const nextUrl = presetTrackUrl(playMode, songId, synthRev);
      if (loadedSrcRef.current !== nextUrl) {
        const curTime = getCurrentClockSec();
        const shouldPlay = isPlayingRef.current;
        loadSingleAudioUrl(nextUrl, curTime, shouldPlay);
      }
    }
  }, [songId, playMode, synthRev]);

  // Update playback rate dynamically on both modes
  useEffect(() => {
    if (playModeRef.current === "custom") {
      if (isPlayingRef.current && audioCtxRef.current) {
        const now = audioCtxRef.current.currentTime;
        const curSec = getCustomClockSec();
        customAnchorRef.current = { ctxTime: now, offsetSec: curSec, rate: playbackRate };
        for (const key of AUDIO_TRACKS) {
          const src = activeSourcesRef.current[key];
          if (src) src.playbackRate.value = playbackRate;
        }
      } else {
        customAnchorRef.current.rate = playbackRate;
      }
    }
    const el = singleAudioRef.current;
    if (el) {
      el.playbackRate = playbackRate;
      el.preservesPitch = true;
      (el as unknown as { webkitPreservesPitch?: boolean }).webkitPreservesPitch = true;
    }
  }, [playbackRate]);

  function triggerMetronomeClick(isDownbeat: boolean, gainVol: number, panVal: number) {
    const ctx = audioCtxRef.current;
    if (!ctx || ctx.state !== "running") return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    const pan = ctx.createStereoPanner();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(isDownbeat ? 1180 : 820, now);
    g.gain.setValueAtTime(gainVol * (isDownbeat ? 0.45 : 0.28), now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.045);
    pan.pan.value = panVal;
    osc.connect(g).connect(pan).connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.05);
  }

  function seekAll(sec: number) {
    const clamped = Math.max(0, Math.min(sec, durationRef.current));
    lastBeatIdxRef.current = scoreBeatsRef.current.findIndex((b) => b.time_sec >= clamped) - 1;
    setDisplayTime(clamped);
    onTimeUpdateRef.current(clamped);

    if (playModeRef.current === "custom") {
      if (isPlayingRef.current) {
        void startCustomWebAudio(clamped, channelsRef.current);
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

  function startPlayback() {
    if (playModeRef.current === "custom") {
      if (isPlayingRef.current) return;
      void startCustomWebAudio(customAnchorRef.current.offsetSec, channelsRef.current);
      return;
    }

    const el = singleAudioRef.current;
    if (!el) return;
    el.playbackRate = playbackRateRef.current;
    el.preservesPitch = true;
    (el as unknown as { webkitPreservesPitch?: boolean }).webkitPreservesPitch = true;

    // Invoke el.play() synchronously inside user gesture for reliable mobile Safari playback
    void el.play().catch(() => undefined);
    isPlayingRef.current = true;
    setIsPlaying(true);

    if (isMetronomeAudible(channelsRef.current)) {
      const ctx = ensureAudioContext();
      if (ctx.state === "suspended") void ctx.resume();
    }
  }

  function pausePlayback() {
    if (playModeRef.current === "custom") {
      const cur = getCustomClockSec();
      playSessionRef.current++;
      stopCustomSources();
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
  }

  // Handle external seek & play requests
  useEffect(() => {
    if (!seekRequest) return;
    seekAll(seekRequest.sec);
  }, [seekRequest]);

  useEffect(() => {
    if (playRequestSeq > 0) {
      startPlayback();
    }
  }, [playRequestSeq]);

  // Spacebar play/pause shortcut
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code !== "Space") return;
      const tag = (document.activeElement?.tagName || "").toUpperCase();
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || tag === "BUTTON") return;
      e.preventDefault();
      if (isPlayingRef.current) pausePlayback();
      else startPlayback();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  // Animation loop: playhead tracking, A-B loop & metronome (0-drift single-clock)
  useEffect(() => {
    if (!isPlaying) {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      return;
    }

    const tick = () => {
      const lr = loopRef.current;
      const mode = playModeRef.current;
      let cur = 0;

      if (mode === "custom") {
        cur = getCustomClockSec();
        if (lr && cur >= lr.endSec - 0.02) {
          cur = lr.startSec;
          const nowCtx = audioCtxRef.current?.currentTime ?? 0;
          customAnchorRef.current = { ctxTime: nowCtx + 0.04, offsetSec: lr.startSec, rate: playbackRateRef.current };
          void startCustomWebAudio(lr.startSec, channelsRef.current);
        } else if (cur >= durationRef.current) {
          pausePlayback();
          setDisplayTime(durationRef.current);
          onTimeUpdateRef.current(durationRef.current);
          return;
        }
      } else {
        const el = singleAudioRef.current;
        if (!el) return;
        cur = el.currentTime || 0;
        if (lr && cur >= lr.endSec - 0.02) {
          cur = lr.startSec;
          el.currentTime = cur;
          lastBeatIdxRef.current = scoreBeatsRef.current.findIndex((b) => b.time_sec >= cur) - 1;
        }
        if (el.ended) {
          pausePlayback();
          return;
        }
      }

      // Dynamic Metronome trigger
      const chs = channelsRef.current;
      const metro = chs.find((c) => c.key === "metronome");
      const metroAudible = isMetronomeAudible(chs);
      const beats = scoreBeatsRef.current;
      let idx = Math.max(0, lastBeatIdxRef.current + 1);
      while (idx < beats.length && beats[idx].time_sec <= cur) {
        if (cur - beats[idx].time_sec < 0.08 && metroAudible && metro) {
          triggerMetronomeClick(beats[idx].is_downbeat, metro.volume, metro.pan);
        }
        lastBeatIdxRef.current = idx;
        idx++;
      }

      setDisplayTime(cur);
      onTimeUpdateRef.current(cur);
      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, [isPlaying]);

  function applyPreset(preset: PresetMode) {
    const savedTime = getCurrentClockSec();
    const wasPlaying = isPlayingRef.current;

    if (playModeRef.current === "custom") {
      playSessionRef.current++;
      stopCustomSources();
      setLoadingCustom(false);
    }

    const nextChannels = channelsForPreset(preset, channelsRef.current);
    playModeRef.current = preset;
    channelsRef.current = nextChannels;
    setPlayMode(preset);
    setChannels(nextChannels);

    const url = presetTrackUrl(preset, songId, synthRev);
    loadSingleAudioUrl(url, savedTime, wasPlaying);
  }

  function updateChannel(key: MixerChannelKey, patch: Partial<ChannelConfig>) {
    const nextChannels = channelsRef.current.map((c) => (c.key === key ? { ...c, ...patch } : c));
    channelsRef.current = nextChannels;
    setChannels(nextChannels);

    if (key === "metronome") {
      if (isMetronomeAudible(nextChannels)) {
        const ctx = ensureAudioContext();
        if (ctx.state === "suspended") void ctx.resume();
      }
      return;
    }

    const wasPlaying = isPlayingRef.current;
    const savedTime = getCurrentClockSec();

    if (playModeRef.current !== "custom") {
      singleAudioRef.current?.pause();
      loadedSrcRef.current = "";
      playModeRef.current = "custom";
      setPlayMode("custom");
      customAnchorRef.current = { ctxTime: 0, offsetSec: savedTime, rate: playbackRateRef.current };
      if (wasPlaying) {
        void startCustomWebAudio(savedTime, nextChannels);
      }
      return;
    }

    applyCustomRouting(nextChannels);
    const needsNewTrack = AUDIO_TRACKS.some(
      (k) => isTrackAudible(nextChannels, k) && !activeSourcesRef.current[k]
    );
    if (wasPlaying && needsNewTrack) {
      void startCustomWebAudio(savedTime, nextChannels);
    }
  }

  function cycleSpeed() {
    const desc = [1.0, 0.75, 0.6, 0.5];
    const curIdx = desc.findIndex((r) => Math.abs(playbackRate - r) < 0.02);
    const next = desc[(curIdx + 1) % desc.length];
    onPlaybackRateChange(next);
  }

  const activeBar =
    score.bars.find((b) => displayTime >= b.start_sec && displayTime < b.end_sec) ?? score.bars[0];
  let activeBeat = score.beats[0];
  for (let i = score.beats.length - 1; i >= 0; i--) {
    if (score.beats[i].time_sec <= displayTime + 0.02) {
      activeBeat = score.beats[i];
      break;
    }
  }

  const singleAudioEl = (
    <audio
      ref={singleAudioRef}
      playsInline
      preload="metadata"
      onEnded={() => {
        if (playModeRef.current !== "custom") {
          pausePlayback();
        }
      }}
    />
  );

  const presetsStrip = (
    <div className="flex flex-wrap items-center gap-1.5">
      <span className="text-[11px] text-slate-400 mr-1 flex items-center gap-1.5">
        <Volume2 className="w-3.5 h-3.5 text-sky-400" />
        試聽預設：
        <span
          className={`px-1.5 py-0.5 rounded text-[10px] font-semibold border ${
            playMode === "custom"
              ? "bg-amber-500/15 text-amber-300 border-amber-500/40"
              : "bg-emerald-500/15 text-emerald-300 border-emerald-500/35"
          }`}
        >
          {loadingCustom ? "同步載入中..." : playMode === "custom" ? "自訂多軌模式" : "同步混音模式"}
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
              active
                ? "bg-sky-500 text-slate-950 border-sky-400 font-bold shadow"
                : `bg-slate-800 hover:bg-slate-700 border-slate-700 ${spec.buttonTone}`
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
          {switchingKit ? (
            <Loader2 className="w-3.5 h-3.5 text-amber-400 animate-spin" />
          ) : (
            <Disc3 className="w-3.5 h-3.5 text-amber-400" />
          )}
          鼓組音色：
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
                active
                  ? "bg-amber-400 text-slate-950 border-amber-300 font-bold shadow"
                  : "bg-slate-800 hover:bg-slate-700 border-slate-700 text-slate-200"
              }`}
            >
              {kit.name}
            </button>
          );
        })}
      </div>
    ) : null;

  const channelStrips = (
    <div className={`grid gap-2.5 ${isMobile ? "grid-cols-1 sm:grid-cols-2" : "grid-cols-2 sm:grid-cols-5"}`}>
      {channels.map((ch) => (
        <div
          key={ch.key}
          className={`rounded-xl p-2.5 border transition ${
            ch.muted && !ch.solo
              ? "bg-slate-950/40 border-slate-800/70 opacity-70"
              : "bg-slate-950/90 border-slate-700/80"
          }`}
        >
          <div className="flex items-center justify-between gap-1 mb-2">
            <span className={`text-xs font-bold truncate ${ch.accent}`}>{ch.label}</span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => updateChannel(ch.key, { muted: !ch.muted })}
                className={`w-7 h-7 sm:w-5 sm:h-5 rounded text-[11px] sm:text-[10px] font-bold transition cursor-pointer ${
                  ch.muted ? "bg-rose-600 text-white" : "bg-slate-800 text-slate-400 hover:text-white"
                }`}
                title="靜音 (M)"
              >
                M
              </button>
              <button
                type="button"
                onClick={() => updateChannel(ch.key, { solo: !ch.solo })}
                className={`w-7 h-7 sm:w-5 sm:h-5 rounded text-[11px] sm:text-[10px] font-bold transition cursor-pointer ${
                  ch.solo ? "bg-amber-500 text-slate-950" : "bg-slate-800 text-slate-400 hover:text-white"
                }`}
                title="獨奏 (S)"
              >
                S
              </button>
            </div>
          </div>

          <div className="space-y-2 sm:space-y-1.5">
            <div className="flex items-center gap-2 text-[11px] sm:text-[10px] text-slate-400">
              <span className="w-7 sm:w-6">音量</span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.02}
                value={ch.volume}
                onChange={(e) => updateChannel(ch.key, { volume: parseFloat(e.target.value), muted: false })}
                className="w-full accent-sky-400 cursor-pointer h-2 sm:h-1.5"
              />
            </div>
            <div className="flex items-center gap-2 text-[11px] sm:text-[10px] text-slate-400">
              <span className="w-7 sm:w-6">聲像</span>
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

  const mobileMiniPlayer = isMobile ? (
    <>
      {/* Sticky Thumb-Friendly Mobile Bottom Mini-Player */}
      <div className="fixed bottom-0 inset-x-0 z-40 bg-[#0d1526]/95 backdrop-blur-lg border-t border-slate-700/80 px-2.5 pt-2 pb-[max(0.6rem,env(safe-area-inset-bottom))] shadow-[0_-8px_30px_rgba(0,0,0,0.65)]">
        <div className="flex items-center justify-between gap-1.5 min-w-0">
          <div className="flex items-center gap-1.5 min-w-0">
            <button
              type="button"
              onClick={() => (isPlaying ? pausePlayback() : startPlayback())}
              className="w-10 h-10 rounded-full bg-sky-500 active:bg-sky-400 text-slate-950 flex items-center justify-center shadow-lg shadow-sky-500/25 shrink-0 cursor-pointer"
              aria-label={isPlaying ? "暫停" : "播放"}
            >
              {loadingCustom ? (
                <Loader2 className="w-5 h-5 animate-spin" />
              ) : isPlaying ? (
                <Pause className="w-5 h-5" />
              ) : (
                <Play className="w-5 h-5 ml-0.5" />
              )}
            </button>
            <button
              type="button"
              onClick={stopPlayback}
              className="w-8 h-8 rounded-lg bg-slate-800 active:bg-slate-700 text-slate-200 flex items-center justify-center border border-slate-700 shrink-0 cursor-pointer"
              aria-label="停止並回到起點"
            >
              <Square className="w-3.5 h-3.5" />
            </button>

            <div className="min-w-0 pl-0.5">
              <div className="text-[11px] font-mono font-bold text-white leading-tight">
                {fmtClock(displayTime)}
              </div>
              <div className="text-[10px] font-mono text-sky-300 truncate">
                {loadingCustom ? "同步載入中..." : `Bar ${activeBar?.bar ?? 1}·B${activeBeat?.beat ?? 1}`}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-1 shrink-0">
            {loopRange && (
              <button
                type="button"
                onClick={onClearLoop}
                className="inline-flex items-center gap-0.5 px-1.5 py-1.5 rounded-lg bg-sky-500/20 text-sky-300 border border-sky-500/40 text-[10px] font-semibold cursor-pointer"
                title="取消小節循環"
              >
                <Repeat className="w-3 h-3" />
                <span>B{loopRange.startBar}</span>
                <X className="w-3 h-3" />
              </button>
            )}
            <button
              type="button"
              onClick={cycleSpeed}
              className="px-2 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-[11px] font-mono font-bold text-slate-100 min-w-[2.6rem] text-center cursor-pointer"
            >
              {playbackRate}x
            </button>
            <button
              type="button"
              onClick={() => setMixerSheetOpen(true)}
              className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border text-[11px] font-semibold cursor-pointer ${
                mixerSheetOpen
                  ? "bg-sky-500 text-slate-950 border-sky-400"
                  : "bg-slate-800 text-slate-200 border-slate-700"
              }`}
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              <span>混音</span>
            </button>
          </div>
        </div>
      </div>

      {/* Mobile Bottom-Sheet Mixer & A/B Presets */}
      {mixerSheetOpen && (
        <div className="fixed inset-0 z-50 flex flex-col justify-end">
          <div
            className="flex-1 bg-black/60 backdrop-blur-xs"
            onClick={() => setMixerSheetOpen(false)}
            aria-hidden="true"
          />
          <div className="bg-[#0d1526] border-t border-slate-700 rounded-t-2xl p-4 pb-[max(1.25rem,env(safe-area-inset-bottom))] max-h-[82dvh] overflow-y-auto shadow-2xl space-y-4">
            <div className="flex items-center justify-between gap-2 pb-2 border-b border-slate-800">
              <div className="flex items-center gap-2">
                <SlidersHorizontal className="w-4 h-4 text-sky-400" />
                <h3 className="text-sm font-bold text-white">多軌混音器與試聽預設</h3>
              </div>
              <button
                type="button"
                onClick={() => setMixerSheetOpen(false)}
                className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="space-y-1.5">
              <div className="text-[11px] font-semibold text-slate-400">倍速調整</div>
              <div className="grid grid-cols-4 gap-1.5 bg-slate-950 border border-slate-800 rounded-xl p-1">
                {SPEED_OPTIONS.map((r) => (
                  <button
                    key={r}
                    type="button"
                    onClick={() => onPlaybackRateChange(r)}
                    className={`py-2 rounded-lg text-xs font-mono font-bold transition cursor-pointer ${
                      Math.abs(playbackRate - r) < 0.01
                        ? "bg-sky-500 text-slate-950"
                        : "text-slate-400 hover:text-white"
                    }`}
                  >
                    {r}x
                  </button>
                ))}
              </div>
            </div>

            {presetsStrip}
            {kitSelectorStrip}
            {channelStrips}
          </div>
        </div>
      )}
    </>
  ) : null;

  const desktopPlayer = !isMobile ? (
    <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-4 space-y-4">
      {/* Transport & Presets Row */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={() => (isPlaying ? pausePlayback() : startPlayback())}
            className="w-10 h-10 rounded-full bg-sky-500 hover:bg-sky-400 text-slate-950 flex items-center justify-center shadow-lg shadow-sky-500/25 transition cursor-pointer"
            title="播放 / 暫停 (Space)"
          >
            {loadingCustom ? (
              <Loader2 className="w-5 h-5 animate-spin" />
            ) : isPlaying ? (
              <Pause className="w-5 h-5" />
            ) : (
              <Play className="w-5 h-5 ml-0.5" />
            )}
          </button>
          <button
            type="button"
            onClick={stopPlayback}
            className="w-9 h-9 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 flex items-center justify-center border border-slate-700 transition cursor-pointer"
            title="停止並回到起點"
          >
            <Square className="w-4 h-4" />
          </button>

          <div className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-800 font-mono text-xs flex items-center gap-3">
            <span className="text-white font-bold">{fmtClock(displayTime)}</span>
            <span className="text-slate-600">|</span>
            <span className="text-sky-300 font-semibold">
              {loadingCustom ? "同步載入中..." : `Bar ${activeBar?.bar ?? 1} · Beat ${activeBeat?.beat ?? 1}`}
            </span>
          </div>

          {/* Speed selector */}
          <div className="flex items-center gap-1 bg-slate-950 border border-slate-800 rounded-lg p-1">
            {SPEED_OPTIONS.map((r) => (
              <button
                key={r}
                type="button"
                onClick={() => onPlaybackRateChange(r)}
                className={`px-2 py-1 rounded text-[11px] font-mono font-bold transition cursor-pointer ${
                  Math.abs(playbackRate - r) < 0.01
                    ? "bg-sky-500 text-slate-950"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                {r}x
              </button>
            ))}
          </div>

          {loopRange && (
            <button
              type="button"
              onClick={onClearLoop}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-sky-500/15 text-sky-300 border border-sky-500/40 text-xs font-semibold hover:bg-sky-500/25 transition cursor-pointer"
            >
              <Repeat className="w-3.5 h-3.5" />
              取消循環
            </button>
          )}
        </div>

        {presetsStrip}
      </div>

      {kitSelectorStrip}
      {channelStrips}
    </div>
  ) : null;

  return (
    <>
      {singleAudioEl}
      {mobileMiniPlayer}
      {desktopPlayer}
    </>
  );
}
