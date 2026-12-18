import {test, before, after} from 'node:test'
import assert from 'node:assert/strict'
import {launch, fixture, score} from './fixtures.mjs'

let browser
before(async () => { browser = await launch() })
after(async () => browser?.close())
const button = (p, title) => p.locator('button[title^="' + title + '"]').first()
const fifth = p => p.locator('.overflow-x-auto div[title^="Bar 5 "]').first()
const play = p => p.locator('[aria-label="播放"]')
const click = p => button(p, '節拍器開/關').click()
const start = score('demo-rock-anthem').bars[4].start_sec
async function setup(t) {
  const p = await fixture(browser, t)
  await p.evaluate(() => {
    window.buses = new Set()
    window.tracks = []
    window.clicks = []
    const audio = AudioBufferSourceNode.prototype.start
    AudioBufferSourceNode.prototype.start = function(at, offset, ...args) {
      window.buses.add(this.context)
      window.tracks.push({at, offset, loop:this.loop, rate:this.playbackRate.value})
      return audio.call(this, at, offset, ...args)
    }
    const oscillator = OscillatorNode.prototype.start
    OscillatorNode.prototype.start = function(at, ...args) {
      window.buses.add(this.context)
      if (window.clicks.at(-1) !== at) window.clicks.push(at)
      return oscillator.call(this, at, ...args)
    }
  })
  await button(p, '僅原曲').click()
  await p.waitForFunction(() => document.querySelector('audio').readyState >= 2)
  await fifth(p).click()
  return p
}

for (const [count, speed, offset] of [[0,1,0],[1,1,-100],[1,.8,100]]) {
  test('original and Click share a clock, count='+count+' rate='+speed+' offset='+offset, async t => {
    const p = await setup(t)
    if (speed < 1) for (let i = 0; i < 2; i++) await p.locator('[aria-label="減速"]').click()
    await click(p)
    if (count) {
      const panel = p.locator('[aria-label="節拍器設定"]')
      await panel.click()
      await p.getByText('1 小節',{exact:true}).last().click()
      await p.locator('[aria-label="Click 同步微調"]').press(offset < 0 ? 'Home' : 'End')
      await panel.click()
    }
    await play(p).click()
    await p.waitForFunction(n => window.tracks.length && window.clicks.length >= n, 4*count+3, {timeout:7500})
    const [buses, tracks, clicks, paused] = await p.evaluate(() =>
      [window.buses.size, window.tracks, window.clicks, document.querySelector('audio').paused])
    assert.equal(buses, 1)
    assert.ok(paused)
    if (speed === 1) assert.ok(Math.abs(tracks[0].offset - start) < .001)
    for (let i = 0; i < clicks.length; i++) {
      const expected = tracks[0].at + (i - count*4) * 60/124/speed + offset/1000
      assert.ok(Math.abs(clicks[i] - expected) < .002, JSON.stringify({clicks,expected,i}))
    }
  })
}
test('enabling Click during streaming, switching preset, slowing and resuming never runs two transports', async t => {
  const p = await setup(t)
  await play(p).click()
  await p.waitForFunction(pos => document.querySelector('audio').currentTime > pos + .1, start)
  await click(p)
  await p.waitForFunction(() => window.clicks.length && window.tracks.length)
  const initial = await p.evaluate(() => window.tracks[0].offset)
  assert.ok(initial > start)
  await p.locator('[title^="試聽預設（"] button').first().click()
  await p.waitForFunction(() => window.tracks.length >= 2)
  await p.locator('[aria-label="減速"]').click()
  await p.waitForFunction(() => window.tracks.length >= 5)
  await p.locator('[aria-label="加速"]').click()
  await p.waitForFunction(() => window.tracks.at(-1).offset > 0)
  await p.locator('[aria-label="暫停"]').click()
  const n = await p.evaluate(() => window.tracks.length)
  await p.waitForTimeout(500)
  assert.equal(await p.evaluate(() => window.tracks.length), n)
  await play(p).click()
  await p.waitForFunction(n => window.tracks.length > n, n)
  assert.deepEqual(await p.evaluate(() => [window.buses.size,document.querySelector('audio').paused]),[1,true])
})
test('preserve old preferences but retire legacy compensation once', async t => {
  const p = await fixture(browser,t)
  await p.evaluate(() => {
    localStorage.removeItem('drumforge_metro_prefs_v2')
    localStorage.setItem('drumforge_metro_prefs_v1',JSON.stringify({offsetMs:-100,timbre:'bell',countInBars:2}))
  })
  await p.reload()
  await p.waitForFunction(() => localStorage.getItem('drumforge_metro_prefs_v2'))
  const prefs = () => p.evaluate(() => JSON.parse(localStorage.getItem('drumforge_metro_prefs_v2')))
  const v = await prefs()
  assert.deepEqual([v.timbre,v.offsetMs,v.countInBars],['bell',0,2])
  await p.locator('[aria-label="節拍器設定"]').click()
  await p.locator('[aria-label="Click 同步微調"]').press('End')
  await p.reload()
  await play(p).waitFor()
  assert.equal((await prefs()).offsetMs,100)
})
test('one loop shortcut starts the requested count-in and cancellation silences its queued downbeat', async t => {
  const p = await setup(t)
  await click(p)
  const panel = p.locator('[aria-label="節拍器設定"]')
  await panel.click()
  await p.getByText('1 小節',{exact:true}).last().click()
  await panel.click()
  await p.evaluate(() => {
    const stop = AudioScheduledSourceNode.prototype.stop
    window.cancelled = new Set()
    AudioScheduledSourceNode.prototype.stop = function(when) {
      if (!when) window.cancelled.add(this)
      return stop.call(this, when)
    }
  })
  await p.keyboard.press('l')
  await p.waitForFunction(() => window.tracks[0]?.loop && window.clicks.length === 5)
  await p.locator('[aria-label="取消預備拍"]').click()
  await play(p).waitFor()
  await p.waitForTimeout(2300)
  assert.deepEqual(await p.evaluate(() => [
    window.tracks.length, window.clicks.length,
    [...window.cancelled].some(n => n instanceof AudioBufferSourceNode),
    [...window.cancelled].filter(n => n instanceof OscillatorNode).length >= 5,
  ]), [1,5,true,true])
})
