// Keep the real Web Audio clock running while rendering misses a beat or a wrap.
import {test, before, after} from 'node:test'
import assert from 'node:assert/strict'
import {launch, fixture} from './fixtures.mjs'
let browser
before(async () => { browser = await launch() })
after(async () => browser?.close())

for (const [bar, delayAt] of [[24, 340], [5, 340], [24, 1780]]) {
  test('H6: bar '+bar+' with a 210 ms frame gap at '+delayAt+' ms', async t => {
    const p = await fixture(browser, t)
    await p.evaluate(() => {
      // Only retain edge times from the digital click bus.
      window.edges = []
      const connect = AudioNode.prototype.connect
      WaveShaperNode.prototype.connect = function (dest, ...args) {
        if (dest === this.context.destination) {
          const tap = this.context.createScriptProcessor(1024, 1, 1)
          let last = -1
          tap.onaudioprocess = e => {
            const samples = e.inputBuffer.getChannelData(0)
            for (let i = 0; i < samples.length; i++) {
              if (Math.abs(samples[i]) <= .01) continue
              const now = e.playbackTime + i / e.inputBuffer.sampleRate
              if (now - last > .20) window.edges.push(now)
              last = now
            }
          }
          window.tap = tap
          connect.call(this, tap)
          connect.call(tap, dest)
        }
        return connect.call(this, dest, ...args)
      }
    })
    await p.locator('button[title^="節拍器開/關"]').first().click()
    await p.locator('.overflow-x-auto div[title^="Bar '+bar+' "]').first().click()
    await p.evaluate(start => {
      const raf = window.requestAnimationFrame.bind(window)
      const audio = document.querySelector('audio')
      const initial = audio.currentTime
      window.held = 0
      let until = null
      window.requestAnimationFrame = fn => raf(function deliver(ts) {
        if (until === null && window.starts.length && (audio.currentTime-initial)*1000 >= start)
          until = ts + 210
        if (until !== null && ts < until) {
          window.held++
          raf(deliver)
        } else fn(ts)
      })
    }, delayAt)
    await p.keyboard.press('l')
    await p.waitForFunction(() => window.edges.length >= 9, null, {timeout: 8000})
    await p.locator('button[title^="停止並回到"]').first().click()
    await p.waitForTimeout(400)
    const {scheduled, edges, held} = await p.evaluate(() => ({
      scheduled: [...new Set(window.starts)], edges: window.edges, held: window.held
    }))
    assert.ok(held > 0, "did not induce a frame stall")
    const beat = 60 / 124
    for (const times of [scheduled, edges]) {
      assert.equal(times.length, 9, JSON.stringify(times))
      assert.ok(times.slice(1).every((time,i) => Math.abs(time-times[i]-beat) < .09), JSON.stringify(times))
      assert.ok(Math.abs(times[8]-times[0]-8*beat) < .09)
    }
  })
}
