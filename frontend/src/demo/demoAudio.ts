import type { MediaTrack, MixEntry } from "../api/client";
import type { BarData, ScoreDocument, VoiceCode } from "../types/score";

const SR = 22050;

interface KitFlavor {
  kickHz: number;
  kickDecay: number;
  snareToneHz: number;
  snareSnap: number;
  cymBright: number;
}

const KIT_FLAVORS: Record<string, KitFlavor> = {
  black_pearl: { kickHz: 112, kickDecay: 0.22, snareToneHz: 188, snareSnap: 1.0, cymBright: 1.0 },
  red_zeppelin: { kickHz: 96, kickDecay: 0.27, snareToneHz: 162, snareSnap: 0.88, cymBright: 0.86 },
  pop_bright: { kickHz: 124, kickDecay: 0.17, snareToneHz: 214, snareSnap: 1.22, cymBright: 1.18 },
};

interface PreparedSongAudio {
  rev: number;
  length: number;
  stems: Record<"drums" | "synth" | "guitar" | "bass" | "piano" | "vocals" | "other", Float32Array>;
  blobUrls: Map<string, string>;
}

const songCache = new Map<string, PreparedSongAudio>();
const latestCustomBlobBySong = new Map<string, string>();

// Deterministic fast PRNG for clean cymbal/snare noise bursts
function makeRng(seed: number) {
  let state = seed >>> 0 || 1;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return (state / 0xffffffff) * 2 - 1;
  };
}

function addSample(buf: Float32Array, idx: number, val: number) {
  if (idx >= 0 && idx < buf.length) {
    buf[idx] += val;
  }
}

function hitTimeSec(bar: BarData, slot: number): number {
  const bts = bar.beat_times;
  const bi = Math.floor(slot / 4);
  const frac = (slot % 4) / 4;
  if (bi < bts.length) {
    const t0 = bts[bi];
    const t1 = bi + 1 < bts.length ? bts[bi + 1] : bar.end_sec;
    return t0 + frac * Math.max(0.05, t1 - t0);
  }
  return bar.start_sec + (slot / 16) * (bar.end_sec - bar.start_sec);
}

function synthDrumVoice(
  buf: Float32Array,
  tSec: number,
  voice: VoiceCode,
  vel: number,
  flavor: KitFlavor,
  rng: () => number,
  maxDurSec?: number,
) {
  const start = Math.round(tSec * SR);
  if (start >= buf.length) return;
  const amp = Math.max(0.08, Math.min(1.0, vel / 127));

  if (voice === "BD") {
    const n = Math.min(buf.length - start, Math.round(flavor.kickDecay * SR));
    let phase = 0;
    for (let i = 0; i < n; i++) {
      const t = i / SR;
      const freq = 46 + (flavor.kickHz - 46) * Math.exp(-t / 0.032);
      phase += (2 * Math.PI * freq) / SR;
      const click = i < 90 ? Math.sin((i / 90) * Math.PI) * 0.45 * rng() : 0;
      const env = Math.exp(-t / (flavor.kickDecay * 0.42));
      addSample(buf, start + i, amp * 0.85 * (Math.sin(phase) * env + click));
    }
    return;
  }

  if (voice === "SD" || voice === "SR" || voice === "SG") {
    const scale = voice === "SR" ? 1.15 : voice === "SG" ? 0.38 : 0.92;
    const dur = voice === "SG" ? 0.11 : 0.19;
    const n = Math.min(buf.length - start, Math.round(dur * SR));
    let phase = 0;
    let prevN = 0;
    for (let i = 0; i < n; i++) {
      const t = i / SR;
      const freq = flavor.snareToneHz * (1 + 0.32 * Math.exp(-t / 0.014));
      phase += (2 * Math.PI * freq) / SR;
      const body = Math.sin(phase) * Math.exp(-t / 0.048) * 0.48;
      const white = rng();
      const hp = white - 0.65 * prevN;
      prevN = white;
      const wires = hp * Math.exp(-t / 0.072) * 0.56 * flavor.snareSnap;
      addSample(buf, start + i, amp * scale * 0.72 * (body + wires));
    }
    return;
  }

  if (voice === "T1" || voice === "T2" || voice === "FT") {
    const f0 = voice === "T1" ? 195 : voice === "T2" ? 148 : 104;
    const dur = voice === "FT" ? 0.34 : 0.27;
    const n = Math.min(buf.length - start, Math.round(dur * SR));
    let phase = 0;
    for (let i = 0; i < n; i++) {
      const t = i / SR;
      const freq = f0 * (0.68 + 0.42 * Math.exp(-t / 0.03));
      phase += (2 * Math.PI * freq) / SR;
      const env = Math.exp(-t / (dur * 0.4));
      const stick = t < 0.008 ? rng() * 0.24 * (1 - t / 0.008) : 0;
      addSample(buf, start + i, amp * 0.76 * (Math.sin(phase) * env + stick));
    }
    return;
  }

  if (voice === "HH" || voice === "HF") {
    const dur = voice === "HF" ? 0.055 : 0.068;
    const n = Math.min(buf.length - start, Math.round(dur * SR));
    let p1 = 0;
    let p2 = 0;
    for (let i = 0; i < n; i++) {
      const t = i / SR;
      const raw = rng();
      const hp = raw - 1.2 * p1 + 0.45 * p2;
      p2 = p1;
      p1 = raw;
      const env = Math.exp(-t / (dur * 0.32));
      addSample(buf, start + i, amp * (voice === "HF" ? 0.34 : 0.44) * flavor.cymBright * hp * env);
    }
    return;
  }

  if (voice === "HO" || voice === "HS") {
    const dur = Math.min(voice === "HS" ? 0.22 : 0.45, maxDurSec ?? 0.45);
    const n = Math.min(buf.length - start, Math.round(dur * SR));
    let p1 = 0;
    let p2 = 0;
    for (let i = 0; i < n; i++) {
      const t = i / SR;
      const raw = rng();
      const hp = raw - 1.1 * p1 + 0.38 * p2;
      p2 = p1;
      p1 = raw;
      const shimmer = 0.22 * Math.sin(2 * Math.PI * 5200 * t) + 0.18 * Math.sin(2 * Math.PI * 7850 * t);
      const decay = Math.exp(-t / 0.22);
      const choke = dur < 0.44 && i > n - 300 ? (n - i) / 300 : 1;
      addSample(buf, start + i, amp * 0.42 * flavor.cymBright * (hp * 0.72 + shimmer) * decay * choke);
    }
    return;
  }

  if (voice === "RC") {
    const rollDur = maxDurSec ?? 0.9;
    const n = Math.min(buf.length - start, Math.round(rollDur * SR));
    let p1 = 0;
    for (let i = 0; i < n; i++) {
      const t = i / SR;
      const raw = rng();
      const bp = raw - 0.7 * p1;
      p1 = raw;
      const swell = Math.pow(i / Math.max(1, n), 1.4);
      const shimmer = 0.3 * Math.sin(2 * Math.PI * 1920 * t) + 0.2 * Math.sin(2 * Math.PI * 3310 * t);
      addSample(buf, start + i, amp * 0.42 * swell * (bp * 0.8 + shimmer));
    }
    return;
  }

  // Ride / Ride Bell / Crash 1 / Crash 2
  const isBell = voice === "RB";
  const isRide = voice === "RD";
  const dur = isBell ? 0.45 : isRide ? 0.55 : 1.05;
  const n = Math.min(buf.length - start, Math.round(dur * SR));
  let p1 = 0;
  const fPing = isBell ? 2150 : isRide ? 1540 : voice === "CR2" ? 1120 : 1340;
  for (let i = 0; i < n; i++) {
    const t = i / SR;
    const raw = rng();
    const bp = raw - 0.8 * p1;
    p1 = raw;
    const ping =
      (Math.sin(2 * Math.PI * fPing * t) + 0.55 * Math.sin(2 * Math.PI * fPing * 1.49 * t)) *
      Math.exp(-t / (isBell ? 0.16 : 0.08));
    const wash = bp * Math.exp(-t / (isRide ? 0.18 : 0.42));
    const mix = isBell ? ping * 0.72 + wash * 0.22 : isRide ? ping * 0.44 + wash * 0.45 : ping * 0.22 + wash * 0.78;
    addSample(buf, start + i, amp * 0.48 * flavor.cymBright * mix);
  }
}

function midiToHz(midi: number): number {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

function synthBackingStems(score: ScoreDocument, length: number) {
  const guitar = new Float32Array(length);
  const bass = new Float32Array(length);
  const piano = new Float32Array(length);
  const vocals = new Float32Array(length);
  const other = new Float32Array(length);

  const isFunk = score.meta.primary_bpm < 115;
  // Original progressions (no copyrighted melody)
  const rockChords = [57, 53, 48, 55]; // Am -> F -> C -> G (bass roots MIDI 45, 41, 48, 43)
  const rockRoots = [45, 41, 48, 43];
  const funkChords = [52, 57, 52, 57]; // Em7 -> A7
  const funkRoots = [40, 45, 40, 45];

  score.bars.forEach((bar, barIdx) => {
    const chordIdx = barIdx % 4;
    const rootMidi = isFunk ? funkRoots[chordIdx] : rockRoots[chordIdx];
    const chordBase = isFunk ? funkChords[chordIdx] : rockChords[chordIdx];
    const triad = [chordBase, chordBase + (chordIdx === 0 || (isFunk && chordIdx === 2) ? 3 : 4), chordBase + 7];
    const dynScale = bar.dynamics === "fff" ? 0.95 : bar.dynamics === "ff" ? 0.85 : bar.dynamics === "f" ? 0.72 : 0.55;
    const btList = bar.beat_times;
    const beatDur = (bar.end_sec - bar.start_sec) / Math.max(1, btList.length || 4);

    // 1. Clean electric guitar / chord strum
    const strumSlots = isFunk ? [0, 2, 6, 10, 12] : [0, 4, 8, 12];
    for (const s of strumSlots) {
      const t0 = hitTimeSec(bar, s);
      const start = Math.round(t0 * SR);
      const noteDur = bar.is_tacet ? beatDur * 0.95 : beatDur * (isFunk ? 0.35 : 0.85);
      const n = Math.min(length - start, Math.round(noteDur * SR));
      const f0 = midiToHz(triad[0] + 12);
      const f1 = midiToHz(triad[1] + 12);
      const f2 = midiToHz(triad[2] + 12);
      for (let i = 0; i < n; i++) {
        const t = i / SR;
        const env = Math.min(1, t / 0.008) * Math.exp(-t / (noteDur * 0.48));
        const sig = Math.tanh(
          1.4 * (Math.sin(2 * Math.PI * f0 * t) + 0.8 * Math.sin(2 * Math.PI * f1 * t) + 0.7 * Math.sin(2 * Math.PI * f2 * t)),
        );
        addSample(guitar, start + i, 0.12 * dynScale * sig * env);
      }
    }

    // 2. Bass guitar locked to kick pattern
    const bassSlots = bar.is_tacet ? [0] : isFunk ? [0, 6, 10, 14] : [0, 8, 10, 14];
    for (const s of bassSlots) {
      const t0 = hitTimeSec(bar, s);
      const start = Math.round(t0 * SR);
      const dur = beatDur * 0.7;
      const n = Math.min(length - start, Math.round(dur * SR));
      const freq = midiToHz(rootMidi + (s === 14 ? 2 : 0) - 12);
      for (let i = 0; i < n; i++) {
        const t = i / SR;
        const env = Math.min(1, t / 0.006) * Math.exp(-t / (dur * 0.55));
        const sig = Math.sin(2 * Math.PI * freq * t) + 0.32 * Math.sin(4 * Math.PI * freq * t);
        addSample(bass, start + i, (bar.is_tacet ? 0.12 : 0.24 * dynScale) * sig * env);
      }
    }

    // 3. Electric piano sustained pad chord per bar
    const pStart = Math.round(bar.start_sec * SR);
    const pLen = Math.min(length - pStart, Math.round((bar.end_sec - bar.start_sec) * SR));
    for (let i = 0; i < pLen; i++) {
      const t = i / SR;
      const env = Math.min(1, t / 0.025) * Math.exp(-t / 1.4);
      const sig =
        Math.sin(2 * Math.PI * midiToHz(triad[0]) * t) +
        0.7 * Math.sin(2 * Math.PI * midiToHz(triad[1]) * t) +
        0.6 * Math.sin(2 * Math.PI * midiToHz(triad[2]) * t);
      addSample(piano, pStart + i, 0.085 * dynScale * sig * env);
    }

    // 4. Synth lead / vocal-register cue melody during Verse/Chorus
    if (bar.section_code && !bar.is_tacet && (bar.section_code.startsWith("Verse") || bar.section_code.startsWith("Chorus"))) {
      for (let b = 0; b < 2; b++) {
        const mStart = Math.round(hitTimeSec(bar, b * 8) * SR);
        const mDur = beatDur * 1.4;
        const n = Math.min(length - mStart, Math.round(mDur * SR));
        const noteHz = midiToHz(triad[(barIdx + b) % 3] + 12);
        for (let i = 0; i < n; i++) {
          const t = i / SR;
          const vibrato = 1 + 0.004 * Math.sin(2 * Math.PI * 5.2 * t);
          const env = Math.min(1, t / 0.035) * Math.exp(-t / (mDur * 0.65));
          addSample(vocals, mStart + i, 0.095 * dynScale * Math.sin(2 * Math.PI * noteHz * vibrato * t) * env);
        }
      }
    }

    // 5. Subtle airy shimmer layer in Chorus/Outro
    if (bar.section_code && (bar.section_code.startsWith("Chorus") || bar.section_code.startsWith("Outro"))) {
      const oStart = Math.round(bar.start_sec * SR);
      const oLen = Math.min(length - oStart, Math.round((bar.end_sec - bar.start_sec) * SR));
      const fPad = midiToHz(triad[2] + 12);
      for (let i = 0; i < oLen; i++) {
        const t = i / SR;
        const env = Math.min(1, t / 0.08) * Math.exp(-t / 1.8);
        addSample(other, oStart + i, 0.05 * Math.sin(2 * Math.PI * fPad * t) * env);
      }
    }
  });

  return { guitar, bass, piano, vocals, other };
}

function encodeStereoWavBlob(left: Float32Array, right: Float32Array): string {
  const n = Math.min(left.length, right.length);
  const buffer = new ArrayBuffer(44 + n * 4);
  const view = new DataView(buffer);
  const writeStr = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + n * 4, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 2, true); // stereo
  view.setUint32(24, SR, true);
  view.setUint32(28, SR * 4, true);
  view.setUint16(32, 4, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, n * 4, true);

  let pos = 44;
  for (let i = 0; i < n; i++) {
    const l = Math.tanh(left[i]);
    const r = Math.tanh(right[i]);
    view.setInt16(pos, Math.round(l * 32767), true);
    view.setInt16(pos + 2, Math.round(r * 32767), true);
    pos += 4;
  }
  return URL.createObjectURL(new Blob([buffer], { type: "audio/wav" }));
}

function stereoPanGains(pan: number): [number, number] {
  const p = Math.max(-1, Math.min(1, pan));
  const angle = ((p + 1) * Math.PI) / 4;
  return [Math.cos(angle), Math.sin(angle)];
}

export function prepareDemoSongAudio(score: ScoreDocument, rev: number): void {
  const songId = score.meta.title.includes("Funk") ? "demo-funk-pocket" : "demo-rock-anthem";
  prepareDemoSongAudioById(songId, score, rev);
}

export function prepareDemoSongAudioById(songId: string, score: ScoreDocument, rev: number): void {
  const existing = songCache.get(songId);
  if (existing && existing.rev === rev) return;
  if (existing) {
    // Delay revocation slightly so any <audio> element actively swapping does not fail mid-transition
    const oldUrls = Array.from(existing.blobUrls.values());
    window.setTimeout(() => {
      for (const u of oldUrls) URL.revokeObjectURL(u);
    }, 3000);
  }

  const length = Math.max(SR, Math.ceil(score.meta.duration_sec * SR));
  const synth = new Float32Array(length);
  const drums = new Float32Array(length);
  const flavor = KIT_FLAVORS[score.meta.drum_kit ?? "black_pearl"] ?? KIT_FLAVORS.black_pearl;
  const rngSynth = makeRng(1337 + rev * 31);
  const rngLive = makeRng(9001);

  // Collect ordered hits so HO chokes when subsequent HH/HF/HO arrives
  const scheduledHits: { t: number; v: VoiceCode; vel: number }[] = [];
  for (const bar of score.bars) {
    if (bar.is_tacet) continue;
    for (let slot = 0; slot < 16; slot++) {
      for (const hit of bar.grid_16[slot] ?? []) {
        const t = hitTimeSec(bar, slot);
        scheduledHits.push({ t, v: hit.v, vel: hit.vel });
      }
    }
    for (const tup of bar.tuplets ?? []) {
      const bts = bar.beat_times;
      const b0 = bts[tup.beat] ?? bar.start_sec;
      const b1 = tup.beat + 1 < bts.length ? bts[tup.beat + 1] : bar.end_sec;
      const nSub = Math.max(1, tup.hits.length);
      for (let sub = 0; sub < nSub; sub++) {
        for (const hit of tup.hits[sub] ?? []) {
          scheduledHits.push({ t: b0 + (sub / nSub) * (b1 - b0), v: hit.v, vel: hit.vel });
        }
      }
    }
  }
  scheduledHits.sort((a, b) => a.t - b.t);

  for (let i = 0; i < scheduledHits.length; i++) {
    const h = scheduledHits[i];
    let maxDur: number | undefined;
    if (h.v === "HO" || h.v === "HS" || h.v === "RC") {
      for (let j = i + 1; j < scheduledHits.length; j++) {
        const nxt = scheduledHits[j];
        if (nxt.t > h.t + 0.03 && (nxt.v === "HH" || nxt.v === "HF" || nxt.v === "HS" || (h.v === "RC" && (nxt.v === "CR" || nxt.v === "CR2" || nxt.v === "SD")))) {
          maxDur = nxt.t - h.t;
          break;
        }
      }
    }
    synthDrumVoice(synth, h.t, h.v, h.vel, flavor, rngSynth, maxDur);
    // Slightly rounder "live stem" flavor for A/B comparison
    synthDrumVoice(drums, h.t, h.v, Math.round(h.vel * 0.96), KIT_FLAVORS.red_zeppelin, rngLive, maxDur);
  }

  const backing = synthBackingStems(score, length);
  songCache.set(songId, {
    rev,
    length,
    stems: {
      drums,
      synth,
      ...backing,
    },
    blobUrls: new Map(),
  });
}

function buildTrackChannels(entry: PreparedSongAudio, track: MediaTrack): [Float32Array, Float32Array] {
  const { length, stems } = entry;
  const L = new Float32Array(length);
  const R = new Float32Array(length);
  const noDrumsAt = (i: number) =>
    stems.guitar[i] + stems.bass[i] + stems.piano[i] + stems.vocals[i] + stems.other[i];

  if (track === "compare_mix") {
    for (let i = 0; i < length; i++) {
      L[i] = 0.78 * (0.85 * stems.drums[i] + noDrumsAt(i));
      R[i] = 0.95 * stems.synth[i] + 0.15 * noDrumsAt(i);
    }
    return [L, R];
  }
  if (track === "drums_ab") {
    for (let i = 0; i < length; i++) {
      L[i] = 0.88 * stems.drums[i];
      R[i] = 0.92 * stems.synth[i];
    }
    return [L, R];
  }
  if (track === "backing_plus_drums") {
    for (let i = 0; i < length; i++) {
      const m = 0.85 * noDrumsAt(i) + 0.95 * stems.synth[i];
      L[i] = m;
      R[i] = m;
    }
    return [L, R];
  }
  if (track === "original") {
    for (let i = 0; i < length; i++) {
      const m = 0.88 * stems.drums[i] + noDrumsAt(i);
      L[i] = m;
      R[i] = m;
    }
    return [L, R];
  }
  if (track === "no_drums") {
    for (let i = 0; i < length; i++) {
      const m = noDrumsAt(i);
      L[i] = m;
      R[i] = m;
    }
    return [L, R];
  }
  const src = stems[track];
  L.set(src);
  R.set(src);
  return [L, R];
}

export function getDemoMediaUrl(songId: string, track: MediaTrack, _rev = 0): string {
  const entry = songCache.get(songId);
  if (!entry) return "";
  const existing = entry.blobUrls.get(track);
  if (existing) return existing;
  const [L, R] = buildTrackChannels(entry, track);
  const url = encodeStereoWavBlob(L, R);
  entry.blobUrls.set(track, url);
  return url;
}

export function getDemoCustomMixUrl(songId: string, entries: MixEntry[], _rev = 0): string {
  const entry = songCache.get(songId);
  if (!entry) return "";
  const { length, stems } = entry;
  const L = new Float32Array(length);
  const R = new Float32Array(length);
  const noDrumsAt = (i: number) =>
    stems.guitar[i] + stems.bass[i] + stems.piano[i] + stems.vocals[i] + stems.other[i];

  for (const item of entries) {
    if (item.gain <= 0) continue;
    const [gl, gr] = stereoPanGains(item.pan);
    const glGain = item.gain * gl;
    const grGain = item.gain * gr;
    if (item.track === "original") {
      for (let i = 0; i < length; i++) {
        const s = 0.88 * stems.drums[i] + noDrumsAt(i);
        L[i] += s * glGain;
        R[i] += s * grGain;
      }
    } else if (item.track === "no_drums") {
      for (let i = 0; i < length; i++) {
        const s = noDrumsAt(i);
        L[i] += s * glGain;
        R[i] += s * grGain;
      }
    } else {
      const buf = stems[item.track];
      for (let i = 0; i < length; i++) {
        const s = buf[i];
        L[i] += s * glGain;
        R[i] += s * grGain;
      }
    }
  }

  const prev = latestCustomBlobBySong.get(songId);
  if (prev) {
    window.setTimeout(() => URL.revokeObjectURL(prev), 3000);
  }
  const url = encodeStereoWavBlob(L, R);
  latestCustomBlobBySong.set(songId, url);
  return url;
}

/** Quick mono editor audition. Does not change the cached full-song mix. */
export function auditionBuffer(ctx: AudioContext, bar: BarData, kit: string) {
  const buf = ctx.createBuffer(1, Math.max(1, Math.round((bar.end_sec-bar.start_sec)*SR)), SR);
  const samples = buf.getChannelData(0);
  const random = makeRng(513);
  const flavor = KIT_FLAVORS[kit] ?? KIT_FLAVORS.black_pearl;
  if (!bar.is_tacet) bar.beat_times.forEach((start, beat) => {
    const end = bar.beat_times[beat+1] ?? bar.end_sec;
    const slots = bar.tuplets.find(t => t.beat === beat)?.hits ?? bar.grid_16.slice(beat*4, beat*4+4);
    slots.forEach((slot, i) => slot.forEach(hit =>
      synthDrumVoice(samples, start - bar.start_sec + (end-start)*i/slots.length, hit.v, hit.vel, flavor, random)));
  });
  for (let i=0;i<samples.length;i++) samples[i] = Math.tanh(samples[i])*.55;
  return buf;
}
