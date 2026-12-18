// Music time is in song seconds. Offsets, lookahead and "at" are in context seconds.
type Loop = { startSec: number; endSec: number };
type Point = { t: number; level: 0 | 1 | 2 | 3 };
type Window = {
  cur: number; at: number; rate: number; nextRate: number;
  offset: number; ahead: number; lap: number; loop: Loop | null;
};
type Event = Point & { at: number; lap: number; key: string };
type Source = Pick<AudioScheduledSourceNode, "stop" | "disconnect">;

function lowerBound(track: Point[], t: number) {
  let lo = 0, hi = track.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (track[mid].t < t - 0.000001) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export const TRAINER_STEP = 0.05;
export function trainerRate(rate: number, enabled: boolean) {
  return enabled ? Math.min(1, Math.round((rate + TRAINER_STEP) * 100) / 100) : rate;
}

export class ClickQueue {
  private pending = new Map<string, { event: Event; nodes: Source[] }>();
  private generation = 0;

  cancel(reason: string, report?: (event: Event, reason: string) => void) {
    for (const { event, nodes } of this.pending.values()) {
      report?.(event, reason);
      for (const node of nodes) {
        try { node.stop(); node.disconnect(); } catch { /* already ended */ }
      }
    }
    this.pending.clear();
    this.generation++;
  }

  schedule(track: Point[], w: Window, fire: (event: Event) => Source[]) {
    const { cur, at, loop, offset, rate, nextRate, lap, ahead } = w;
    for (const [key, item] of this.pending) {
      if (item.event.at < at - 0.5) this.pending.delete(key);
    }
    const visit = (start: number, clock: number, speed: number, turn: number) => {
      const from = Math.max(loop?.startSec ?? 0, start - (0.05 + Math.max(0, offset)) * speed);
      for (let i = lowerBound(track, from); i < track.length; ++i) {
        const point = track[i];
        // Exclude B *before* applying the output offset. Project A into
        // the previous frame window, with the next lap's own tempo.
        if (loop && point.t >= loop.endSec - 0.000001) break;
        const when = clock + (point.t - start) / speed + offset;
        if (when > at + ahead) break;
        if (when < at - 0.05 && point.t < start - 0.04) continue;
        const key = [this.generation, turn, point.t].join("/");
        if (this.pending.has(key)) continue;
        const event = { ...point, lap: turn, key, at: when };
        this.pending.set(key, { event, nodes: fire(event) });
      }
    };
    visit(cur, at, rate, lap);
    if (loop && loop.endSec > loop.startSec && (loop.endSec - cur) / rate + offset <= ahead)
      visit(loop.startSec, at + (loop.endSec - cur) / rate, nextRate, lap + 1);
  }
}
