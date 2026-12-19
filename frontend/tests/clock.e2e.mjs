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

async function setBpm(p, bpm) {
  await p.getByRole('slider', { name: '播放速度' }).fill(String(bpm))
}

for (const [count, speed, offset] of [[0,1,0],[1,1,-100],[1,99/124,100],[0,155/124,0]]) {
  test('original and Click share a clock, count='+count+' rate='+speed+' offset='+offset, async t => {
    const p = await setup(t)
    if (Math.abs(speed - 1) > 1e-4) await setBpm(p, Math.round(speed * 124))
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

for (const cancel of [false,true]) test('stream advances while Click decodes, cancel=' + cancel, async t => {
  const p = await setup(t)
  await p.evaluate(() => {
    const decode = AudioContext.prototype.decodeAudioData
    AudioContext.prototype.decodeAudioData = async function(bytes) {
      await new Promise(resolve => { window.allowDecode = resolve })
      return decode.call(this, bytes)
    }
  })
  await play(p).click()
  await p.waitForFunction(pos => document.querySelector('audio').currentTime > pos + .1, start)
  await click(p)
  await p.waitForFunction(() => window.allowDecode !== undefined)
  const pos = await p.locator('audio').evaluate(a => a.currentTime)
  await p.waitForFunction(t => document.querySelector('audio').currentTime > t + .25, pos)
  assert.equal(await p.evaluate(() => window.clicks.length), 0)
  if (cancel) await click(p)
  await p.evaluate(() => window.allowDecode())
  if (cancel) {
    await p.waitForTimeout(450)
    assert.deepEqual(await p.evaluate(() => [window.clicks.length,window.tracks.length,document.querySelector('audio').paused]),[0,0,false])
  } else {
    await p.waitForFunction(() => window.tracks.length && window.clicks.length)
    assert.ok(await p.evaluate(t => document.querySelector('audio').paused && window.tracks[0].offset >= t + .25, pos))
  }
})

test('play shares the preset decode started on enabling Click', async t => {
  const p = await setup(t)
  await p.evaluate(() => {
    const decode = AudioContext.prototype.decodeAudioData
    window.decodeCount = 0
    AudioContext.prototype.decodeAudioData = async function(bytes) {
      window.decodeCount++
      return decode.call(this, bytes)
    }
  })
  await click(p)
  await p.waitForFunction(() => window.decodeCount === 1)
  await play(p).click()
  await p.waitForFunction(() => window.clicks.length)
  assert.equal(await p.evaluate(() => window.decodeCount), 1)
})

test('decoding failure when enabling Click leaves original stream running and allows retry', async t => {
  const p = await setup(t)
  await play(p).click()
  await p.waitForFunction(pos => document.querySelector('audio').currentTime > pos + .1, start)
  await p.evaluate(() => {
    const decode = AudioContext.prototype.decodeAudioData
    AudioContext.prototype.decodeAudioData = async function() {
      AudioContext.prototype.decodeAudioData = decode
      throw new Error('decode rejected')
    }
  })
  await click(p)
  await p.getByRole('alert').waitFor()
  assert.equal(await p.locator('audio').evaluate(a => a.paused), false)
  await click(p)
  await p.waitForFunction(() => window.clicks.length && window.tracks.length)
  assert.equal(await p.getByRole('alert').count(), 0)
})

test('click limiter and backing render impulses on the same sample at both device rates', async t => {
  const p = await fixture(browser, t)
  const {readFileSync} = await import('node:fs')
  const {stripTypeScriptTypes} = await import('node:module')
  const source = readFileSync(new URL('../src/components/clickBus.ts', import.meta.url), 'utf8')
  const results = await p.evaluate(async code => {
    const url = URL.createObjectURL(new Blob([code], {type:'text/javascript'}))
    const {createClickBus} = await import(url)
    URL.revokeObjectURL(url)
    return Promise.all([44100,48000].map(async rate => {
      const ctx = new OfflineAudioContext(2,4096,rate)
      const merge = ctx.createChannelMerger(2)
      merge.connect(ctx.destination)
      const backing = ctx.createGain(), output = ctx.createGain()
      backing.connect(merge,0,0)
      output.connect(merge,0,1)
      const pulse = ctx.createBufferSource()
      pulse.buffer = ctx.createBuffer(1,1,rate)
      pulse.buffer.getChannelData(0)[0] = 4
      pulse.connect(backing)
      pulse.connect(createClickBus(ctx,output))
      pulse.start(1000/rate)
      const rendered = await ctx.startRendering()
      const peak = channel => rendered.getChannelData(channel).findIndex(x => x > .5)
      return [peak(0),peak(1),Math.max(...rendered.getChannelData(1))]
    }))
  }, stripTypeScriptTypes(source))
  for (const [music, hit, peak] of results) {
    assert.equal(music,1000)
    assert.equal(hit,music)
    assert.ok(peak > .95 && peak <= .961)
  }
})

test('bypassing practice lead keeps scheduled beats, music and saved lead intact', async t => {
  const p = await setup(t)
  await click(p)
  const settings = p.locator('[aria-label="節拍器設定"]')
  await settings.click()
  const slider = p.locator('[aria-label="Click 同步微調"]')
  for (let i=0; i<6; i++) await slider.press('ArrowLeft')
  await settings.click()
  await play(p).click()
  await settings.click()
  await p.waitForFunction(() => window.clicks.length >= 2)
  await p.getByRole('button',{name:'原拍 0 ms'}).click()
  assert.equal(await slider.inputValue(),'0')
  await p.waitForFunction(() => window.clicks.length >= 5)
  const {tracks,clicks} = await p.evaluate(() => ({tracks:window.tracks,clicks:window.clicks}))
  assert.equal(tracks.length,1)
  const delta = clicks.map((at,i) => 1000*(at - tracks[0].at - i*60/124))
  assert.ok(delta.slice(0,2).every(d => Math.abs(d+30)<2),JSON.stringify(delta))
  assert.ok(Math.abs(delta.at(-1))<2,JSON.stringify(delta))
  await p.reload()
  await settings.click()
  assert.equal(await slider.inputValue(),'0')
  await p.getByRole('button',{name:'跟打 -30 ms'}).click()
  assert.equal(await slider.inputValue(),'-30')
})

test('gapless WebAudio rate handoff crosses 1x without stopping playback or breaking Click timing', async t => {
  const p = await setup(t)
  await p.evaluate(() => {
    window.stopCalls = []
    const origStop = AudioBufferSourceNode.prototype.stop
    AudioBufferSourceNode.prototype.stop = function(when, ...args) {
      window.stopCalls.push({ hasWhen: when !== undefined, when: when ?? null, now: this.context.currentTime })
      return origStop.call(this, when, ...args)
    }
    const origOscStart = OscillatorNode.prototype.start
    window.activeClickTimes = new Map()
    OscillatorNode.prototype.start = function(at, ...args) {
      window.activeClickTimes.set(this, at)
      return origOscStart.call(this, at, ...args)
    }
    const origOscStop = OscillatorNode.prototype.stop
    OscillatorNode.prototype.stop = function(when, ...args) {
      if (when === undefined) window.activeClickTimes.delete(this)
      return origOscStop.call(this, when, ...args)
    }
  })
  await click(p)
  await play(p).click()
  await p.waitForFunction(() => window.tracks.length >= 1 && window.clicks.length >= 1)
  for (let i = 0; i < 3; i++) await p.keyboard.press('ArrowLeft')
  for (let i = 0; i < 5; i++) await p.keyboard.press('ArrowRight')
  await p.waitForFunction(() => document.querySelector('[aria-label="暫停"]') !== null)
  await p.waitForFunction(() => {
    const scheduled = window.stopCalls.filter(c => c.hasWhen).map(c => c.when)
    if (!scheduled.length) return false
    const cutoff = Math.max(...scheduled)
    const after = [...new Set([...window.activeClickTimes.values()])].filter(t => t > cutoff)
    return after.length >= 3
  }, { timeout: 5000 })
  const result = await p.evaluate(() => {
    const times = [...new Set([...window.activeClickTimes.values()])].sort((a, b) => a - b)
    return {
      pausedBtnVisible: document.querySelector('[aria-label="播放"]') !== null,
      audioPaused: document.querySelector('audio').paused,
      buses: window.buses.size,
      stopCalls: window.stopCalls,
      times,
    }
  })
  assert.equal(result.pausedBtnVisible, false)
  assert.equal(result.audioPaused, true)
  assert.equal(result.buses, 1)
  const cutoff = Math.max(...result.stopCalls.filter(c => c.hasWhen).map(c => c.when))
  assert.ok(result.stopCalls.some(c => c.hasWhen && c.when > c.now), JSON.stringify(result.stopCalls))
  const after = result.times.filter(t => t > cutoff)
  assert.ok(after.length >= 3, JSON.stringify({ cutoff, times: result.times }))
  const expectedInterval = 60 / 126
  for (let i = 1; i < after.length; i++) {
    assert.ok(Math.abs((after[i] - after[i - 1]) - expectedInterval) < 0.003, JSON.stringify({ after, expectedInterval }))
  }
})
