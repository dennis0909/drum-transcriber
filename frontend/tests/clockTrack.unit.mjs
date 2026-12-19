import { test } from 'node:test'
import assert from 'node:assert/strict'
import { stretchBlock } from '../src/components/clockTrack.ts'
import { bpmRateBounds, bpmToRate, isStretchedRate, MAX_RATE, MIN_RATE, rateToBpm, stepBpmRate } from '../src/components/playbackRate.ts'

const sr = 48000
function render(signal, rate) {
  const out = new Float32Array(Math.round(signal.length / rate))
  let previous = -1
  for (let frame = 0; frame < out.length; frame += 7680) {
    previous = stretchBlock([signal], [out.subarray(frame, frame + 7680)], sr,
      0, signal.length, frame, rate, previous)
  }
  return out
}
for (const rate of [.25, .6, .8, .95, 1.1, 1.25, 1.5]) {
  test('retain each drum attack once across block boundaries at ' + rate, () => {
    const signal = new Float32Array(sr * 2)
    const boundary = .16 * rate
    const attacks = [boundary, ...[0, .238, .484, .711, .947, 1.003, 1.115, 1.944].filter(t => Math.abs(t - boundary) > .04)]
      .sort((a, b) => a - b)
      .map(t => Math.round(t * sr))
    for (const i of attacks) signal[i] = 1
    const hits = []
    render(signal, rate).forEach((x, i) => { if (x > .01) hits.push(i) })
    assert.deepEqual(hits, attacks.map(i => Math.round(i / rate)))
  })
  test('preserve pitch and output length at ' + rate, () => {
    const signal = Float32Array.from({length:sr}, (_,i) => Math.sin(2 * Math.PI * 440 * i / sr))
    const output = render(signal, rate)
    const cycles = output.reduce((n,x,i) => n + Number(x > 0 && output[i-1] <= 0), 0)
    assert.ok(Math.abs(cycles * sr / output.length - 440) < 2)
    assert.ok(output.every(Number.isFinite))
  })
}

test('playbackRate BPM helpers step by 1 BPM, snap back to 1, and clamp to bounds', () => {
  assert.equal(MIN_RATE, 0.25)
  assert.equal(MAX_RATE, 1.5)
  assert.equal(isStretchedRate(1), false)
  assert.equal(isStretchedRate(1.0002), false)
  assert.equal(isStretchedRate(125 / 124), true)
  assert.equal(isStretchedRate(123 / 124), true)

  const down = stepBpmRate(1, -1, 124)
  assert.equal(down, 123 / 124)
  assert.equal(rateToBpm(down, 124), 123)
  assert.equal(stepBpmRate(down, 1, 124), 1)
  const up = stepBpmRate(1, 1, 124)
  assert.equal(up, 125 / 124)
  assert.equal(rateToBpm(up, 124), 125)
  assert.equal(stepBpmRate(up, -1, 124), 1)

  const fracDown = stepBpmRate(1, -1, 123.6)
  assert.equal(rateToBpm(fracDown, 123.6), 123)
  assert.equal(stepBpmRate(fracDown, 1, 123.6), 1)
  assert.equal(bpmToRate(124, 123.6), 1)

  const { minBpm, maxBpm } = bpmRateBounds(124)
  assert.equal(minBpm, 31)
  assert.equal(maxBpm, 186)
  assert.equal(bpmToRate(1, 124), 0.25)
  assert.equal(bpmToRate(400, 124), 1.5)
  assert.equal(stepBpmRate(0.25, -5, 124), 0.25)
  assert.equal(stepBpmRate(1.5, 5, 124), 1.5)
})
