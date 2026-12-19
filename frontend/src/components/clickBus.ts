/** Soft-limiter waveshaper curve capping loud click transients smoothly below 0 dBFS. */
function createClickLimiterCurve() {
  const n = 2048;
  const curve = new Float32Array(new ArrayBuffer(n * 4));
  const norm = Math.tanh(2.6);
  for (let i = 0; i < n; i++) {
    const x = (2 * i) / (n - 1) - 1;
    curve[i] = (Math.tanh(2.6 * x) / norm) * 0.96;
  }
  return curve;
}

/** Keep the click and backing paths on the same sample, including after limiting.
 * WaveShaper oversampling inserts a resampling filter on the click path alone.
 */
export function createClickBus(ctx: BaseAudioContext, output: AudioNode = ctx.destination) {
  const input = ctx.createGain();
  input.gain.value = 0.5;
  const limiter = ctx.createWaveShaper();
  limiter.curve = createClickLimiterCurve();
  limiter.oversample = "none";
  input.connect(limiter).connect(output);
  return input;
}
