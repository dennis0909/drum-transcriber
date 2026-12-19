import { trainerRate } from "./clickSchedule.ts";
import { isStretchedRate } from "./playbackRate.ts";

export const CROSSFADE_SEC = 0.012;
export const HANDOFF_LEAD_SEC = 0.025;

type Range = { startSec: number; endSec: number } | null;

// Find abrupt rises in high-frequency energy. Keep each attack on a single
// output frame instead of repeating it across overlapping grains at 0.25x.
// Align analysis windows to the input so adjacent blocks agree at the seam.
function attacks(input: Float32Array[], sr: number, first: number, limit: number, begin: number, end: number) {
  const step = Math.round(sr / 1000);
  const start = Math.max(first, first + (Math.floor((begin - first) / step) - 64) * step);
  const peaks: number[] = [];
  const result = [first];
  for (let i = start; i < Math.min(limit, end + 32 * step); i += step) {
    let peak = 0, index = i;
    for (const channel of input) {
      for (let j = i; j < Math.min(limit, channel.length, i + step); ++j) {
        const d = Math.abs(channel[j] - (j === first ? 0 : channel[j - 1]));
        if (d > peak) { peak = d; index = j; }
      }
    }
    if (peak > 0.0001 && peak > 4 * Math.max(0, ...peaks) && index - result.at(-1)! > 28 * step) {
      result.push(index);
    }
    peaks.push(peak);
    if (peaks.length > 10) peaks.shift();
  }
  result.push(limit);
  return result;
}

// Waveform-similarity overlap-add. Read at the original sample frequency,
// but advance the target position by hop * rate. The search is relative to
// the absolute target, never the previous match (no cumulative tempo drift).
export function stretchBlock(
  input: Float32Array[], output: Float32Array[], sampleRate: number,
  first: number, limit: number, frame: number, rate: number, previous: number,
) {
  const hop = Math.round(sampleRate * 0.016);
  const radius = Math.round(sampleRate * 0.006);
  const overlap = Math.round(sampleRate * 0.010);
  const edges = attacks(input, sampleRate, first, limit, first + frame * rate,
    first + (frame + output[0].length) * rate);
  const outputFrame = (i: number) => Math.round((edges[i] - first) / rate);
  let region = 0;
  for (let base = 0; base < output[0].length;) {
    const now = frame + base;
    while (region + 2 < edges.length && outputFrame(region + 1) <= now) region++;
    const begin = edges[region], end = edges[region + 1];
    const left = Math.max(1, outputFrame(region + 1) - now);
    const size = Math.min(hop, left, output[0].length - base);
    const sample = (c: number, i: number) => i < end ? input[c][i] || 0 : 0;
    const atAttack = now === outputFrame(region);
    if (atAttack) previous = -1;
    const lo = atAttack ? begin : begin + 1;
    const hi = end - Math.min(hop + overlap, left);
    const center = (hop + overlap) / 2;
    const target = Math.max(lo, Math.min(hi, first + Math.round((now + center) * rate - center)));
    let match = atAttack ? begin : target;
    if (previous >= 0 && left > hop + overlap) {
      // Use the stronger channel for matching, then one shift for all channels.
      let ch = 0, power = 0;
      for (let c = 0; c < input.length; c++) {
        let energy = 0;
        for (let i = 0; i < overlap; i += 4) energy += sample(c, previous + i) ** 2;
        if (energy > power) { ch = c; power = energy; }
      }
      let best = -Infinity;
      if (power > 1e-9) {
        const score = (p: number, stride: number) => {
          let dot = 0, energy = 0;
          for (let i = 0; i < overlap; i += stride) {
            const x = sample(ch, p + i);
            energy += x * x;
            dot += x * sample(ch, previous + i);
          }
          return dot / Math.sqrt(energy + 1e-9) - Math.sqrt(power) * 0.04 * Math.abs(p - target) / radius;
        };
        const search = (center: number, width: number, step: number) => {
          best = -Infinity;
          for (let p = center - width; p <= center + width; p += step) {
            if (p < lo || p > hi || Math.abs(p - target) > radius) continue;
            const value = score(p, step === 1 ? 2 : 8);
            if (value > best) { best = value; match = p; }
          }
        };
        search(target, radius, 4);
        search(match, 4, 1);
      }
    }

    for (let c = 0; c < output.length; c++) {
      for (let j = 0; j < size; j++) {
        const x = sample(c, match + j);
        const fade = previous >= 0 && j < overlap && previous + j < end;
        output[c][base + j] = fade ? x + (sample(c, previous + j) - x) * (1 - j / overlap) : x;
      }
    }
    previous = match + size;
    base += size;
  }
  return previous;
}

// All starts, including the next lap, use absolute AudioContext times.
// At 1x let the native source loop indefinitely. At slow speeds keep only
// a short window of stretched PCM, even for a long song at quarter speed.
export function playClockTrack(
  ctx: AudioContext, buffer: AudioBuffer, destination: AudioNode,
  initialStartAt: number, initialOffset: number, initialRate: number, loop: Range, trainer: boolean,
) {
  const sr = buffer.sampleRate;
  const blockSize = 10 * Math.round(sr * 0.016);
  const input = Array.from({ length: buffer.numberOfChannels }, (_, i) => buffer.getChannelData(i));

  type Branch = {
    startAt: number;
    cancelNow: () => void;
    fadeOutAt: (fadeStart: number, fadeDur: number) => void;
  };

  const fadingBranches = new Set<Branch>();

  function createBranch(
    branchStartAt: number,
    branchOffset: number,
    branchRate: number,
    fadeInSec: number,
  ): Branch {
    const branchGain = ctx.createGain();
    branchGain.connect(destination);
    if (fadeInSec > 0) {
      branchGain.gain.setValueAtTime(0, branchStartAt);
      branchGain.gain.linearRampToValueAtTime(1, branchStartAt + fadeInSec);
    }

    const nodes = new Map<AudioBufferSourceNode, number>();
    let timer: number | undefined;
    let stopped = false;
    let fading = false;
    let startAt = branchStartAt;
    let offset = branchOffset;
    let curRate = branchRate;
    let frame = 0;
    let previous = -1;

    const cleanupGain = () => {
      try { branchGain.disconnect(); } catch { /* already disconnected */ }
      fadingBranches.delete(branch);
    };

    function enqueue(buf: AudioBuffer, at: number, pos: number, native: boolean) {
      const node = ctx.createBufferSource();
      node.buffer = buf;
      if (native && loop) {
        node.loopStart = loop.startSec;
        node.loopEnd = loop.endSec;
        node.loop = true;
      }
      node.connect(branchGain);
      nodes.set(node, at);
      node.onended = () => {
        nodes.delete(node);
        try { node.disconnect(); } catch { /* already disconnected */ }
        if ((stopped || fading) && nodes.size === 0) cleanupGain();
      };
      const late = Math.max(0, ctx.currentTime - at);
      node.start(at + late, pos + late);
    }

    function pump() {
      if (stopped || fading) return;
      // Background tabs often batch timer callbacks at one-second intervals.
      // Keep the same sample clock and extend only the queued stretch window.
      const horizon = ctx.currentTime + (document.hidden ? 2.5 : 0.40);
      while (startAt + frame / sr < horizon || !isStretchedRate(curRate)) {
        if (!isStretchedRate(curRate)) {
          enqueue(buffer, startAt, offset, true);
          return;
        }
        const end = loop?.endSec ?? buffer.duration;
        const seconds = (end - offset) / curRate;
        const remaining = Math.round(seconds * sr) - frame;
        if (remaining <= 0) {
          if (!loop || (loop.endSec - loop.startSec) * sr < 1) return;
          startAt += Math.max(0, seconds);
          offset = loop.startSec;
          frame = 0;
          previous = -1;
          curRate = trainerRate(curRate, trainer);
          continue;
        }
        const length = Math.min(remaining, blockSize);
        const at = startAt + frame / sr;
        if (at + length / sr > ctx.currentTime) {
          const chunk = ctx.createBuffer(input.length, length, sr);
          const output = input.map((_, i) => chunk.getChannelData(i));
          previous = stretchBlock(input, output, sr, Math.round(offset * sr),
            Math.round(end * sr), frame, curRate, previous);
          enqueue(chunk, at, 0, false);
        } else previous = -1;
        frame += length;
      }
      timer = window.setTimeout(pump, 45);
    }

    function primeHidden() {
      if (!document.hidden || timer === undefined) return;
      window.clearTimeout(timer);
      timer = undefined;
      pump();
    }

    function cancelNow() {
      if (stopped) return;
      stopped = true;
      document.removeEventListener("visibilitychange", primeHidden);
      if (timer !== undefined) {
        window.clearTimeout(timer);
        timer = undefined;
      }
      for (const node of Array.from(nodes.keys())) {
        try { node.stop(); } catch { /* already ended */ }
        try { node.disconnect(); } catch { /* already disconnected */ }
      }
      nodes.clear();
      cleanupGain();
    }

    function fadeOutAt(fadeStart: number, fadeDur: number) {
      if (stopped || fading) return;
      document.removeEventListener("visibilitychange", primeHidden);
      if (timer !== undefined) {
        window.clearTimeout(timer);
        timer = undefined;
      }
      fading = true;
      if (fadeStart <= branchStartAt + 0.0005) {
        cancelNow();
        return;
      }
      const startGain = fadeInSec > 0 && fadeStart < branchStartAt + fadeInSec
        ? Math.max(0, Math.min(1, (fadeStart - branchStartAt) / fadeInSec))
        : 1;
      const endTime = fadeStart + fadeDur;
      branchGain.gain.cancelScheduledValues(fadeStart);
      branchGain.gain.setValueAtTime(startGain, fadeStart);
      branchGain.gain.linearRampToValueAtTime(0, endTime);
      for (const [node, nodeAt] of Array.from(nodes.entries())) {
        if (nodeAt >= endTime - 0.0005) {
          nodes.delete(node);
          try { node.stop(); } catch { /* already ended */ }
          try { node.disconnect(); } catch { /* already disconnected */ }
        } else {
          try { node.stop(endTime + 0.005); } catch { /* already ended */ }
        }
      }
      if (nodes.size === 0) cleanupGain();
    }

    const branch: Branch = { startAt: branchStartAt, cancelNow, fadeOutAt };
    pump();
    if (timer !== undefined) document.addEventListener("visibilitychange", primeHidden);
    return branch;
  }

  let activeBranch = createBranch(initialStartAt, initialOffset, initialRate, 0);
  let pendingBranch: Branch | null = null;

  return {
    stop() {
      activeBranch.cancelNow();
      pendingBranch?.cancelNow();
      pendingBranch = null;
      for (const branch of Array.from(fadingBranches)) branch.cancelNow();
      fadingBranches.clear();
    },
    setRate(nextRate: number, handoffAt: number, handoffOffset: number) {
      if (pendingBranch && ctx.currentTime >= pendingBranch.startAt) {
        activeBranch = pendingBranch;
        pendingBranch = null;
      }
      if (pendingBranch) {
        if (Math.abs(pendingBranch.startAt - handoffAt) < 0.002) {
          pendingBranch.cancelNow();
          pendingBranch = createBranch(handoffAt, handoffOffset, nextRate, CROSSFADE_SEC);
          return;
        }
        activeBranch = pendingBranch;
        pendingBranch = null;
      }
      fadingBranches.add(activeBranch);
      activeBranch.fadeOutAt(handoffAt, CROSSFADE_SEC);
      const next = createBranch(handoffAt, handoffOffset, nextRate, CROSSFADE_SEC);
      if (handoffAt > ctx.currentTime) pendingBranch = next;
      else activeBranch = next;
    },
  };
}
