import { useSyncExternalStore } from "react";

type Listener = () => void;

let currentSec = 0;
const listeners = new Set<Listener>();

/** Song position shared outside React state so per-frame updates don't re-render the whole app. */
export const playbackClock = {
  get(): number {
    return currentSec;
  },
  set(sec: number): void {
    if (sec === currentSec) return;
    currentSec = sec;
    listeners.forEach((listener) => listener());
  },
  subscribe(listener: Listener): () => void {
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  },
};

/** Re-render only when the selected primitive changes (active bar, 0.1 s readout), not every frame. */
export function usePlaybackSelector<T extends string | number | boolean | null>(select: (sec: number) => T): T {
  return useSyncExternalStore(playbackClock.subscribe, () => select(currentSec));
}

export function findBarIndexAt<T extends { start_sec: number; end_sec: number }>(bars: T[], sec: number): number {
  let lo = 0;
  let hi = bars.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (sec < bars[mid].start_sec) hi = mid - 1;
    else if (sec >= bars[mid].end_sec) lo = mid + 1;
    else return mid;
  }
  return -1;
}
