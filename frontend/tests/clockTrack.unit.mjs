import { test } from 'node:test'
import assert from 'node:assert/strict'
import { stretchBlock } from '../src/components/clockTrack.ts'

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
for (const rate of [.25, .6, .8, .95]) {
  test('retain each drum attack once across block boundaries at ' + rate, () => {
    const signal = new Float32Array(sr * 2)
    const attacks = [0, .16 * rate, .238, .484, .711, .947, 1.003, 1.115, 1.944].map(t => Math.round(t * sr))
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
