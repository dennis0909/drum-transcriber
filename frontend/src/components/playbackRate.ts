export const MIN_RATE = 0.25;
export const MAX_RATE = 1.5;

export function isStretchedRate(rate: number): boolean {
  return Math.abs(rate - 1) > 0.0005;
}

export function bpmRateBounds(baseBpm: number): { base: number; minBpm: number; maxBpm: number } {
  const base = Number.isFinite(baseBpm) && baseBpm > 0 ? baseBpm : 120;
  const minBpm = Math.max(1, Math.ceil(base * MIN_RATE - 1e-9));
  const maxBpm = Math.max(minBpm, Math.floor(base * MAX_RATE + 1e-9));
  return { base, minBpm, maxBpm };
}

export function rateToBpm(rate: number, baseBpm: number): number {
  const { base, minBpm, maxBpm } = bpmRateBounds(baseBpm);
  return Math.max(minBpm, Math.min(maxBpm, Math.round(rate * base)));
}

export function bpmToRate(targetBpm: number, baseBpm: number): number {
  const { base, minBpm, maxBpm } = bpmRateBounds(baseBpm);
  const clamped = Math.max(minBpm, Math.min(maxBpm, Math.round(targetBpm)));
  if (clamped === Math.round(base)) return 1;
  return Math.max(MIN_RATE, Math.min(MAX_RATE, clamped / base));
}

export function stepBpmRate(rate: number, deltaBpm: number, baseBpm: number): number {
  return bpmToRate(rateToBpm(rate, baseBpm) + deltaBpm, baseBpm);
}
