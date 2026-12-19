import { readFileSync } from 'node:fs'
import { chromium } from 'playwright-core'

const read = name => readFileSync(new URL('../dist/' + name, import.meta.url))
const json = name => JSON.parse(read('demo/' + name + '.json'))
export const index = () => json('index')
export const score = id => json(id + '/score')

// Synthetic mono PCM with distinct downbeat markers. Serve only through Playwright.
export function wave(id) {
  const sr = 8000
  const doc = score(id)
  const n = Math.ceil(doc.meta.duration_sec * sr)
  const b = Buffer.alloc(44 + 2 * n)
  b.write('RIFF'); b.writeUInt32LE(b.length - 8, 4); b.write('WAVEfmt ', 8)
  b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22)
  b.writeUInt32LE(sr, 24); b.writeUInt32LE(2 * sr, 28); b.writeUInt16LE(2, 32)
  b.writeUInt16LE(16, 34); b.write('data', 36); b.writeUInt32LE(2 * n, 40)
  for (const beat of doc.beats) {
    const pos = Math.round(beat.time_sec * sr)
    if (pos >= 0 && pos < n) b.writeInt16LE(beat.is_downbeat ? 320 : 160, 44 + 2 * pos)
  }
  return b
}
export async function launch() {
  return chromium.launch({executablePath: process.env.CHROME_BIN, args: ['--mute-audio']})
}
export async function fixture(browser, t, hook = () => false, width = 1440, height=900, hasTouch=false) {
  const page = await browser.newPage({viewport: {width, height}, hasTouch, serviceWorkers:'block'})
  const errors = []
  page.on('pageerror', err => errors.push(err.message))
  page.setDefaultTimeout(4000)
  t.after(async () => {
    await page.context().close()
    if (errors.length) throw Error(errors.join(', '))
  })
  const origin = 'http://drumforge.test'
  await page.route('**/*', async r => {
    const u = new URL(r.request().url())
    if (u.origin !== origin) return r.abort()
    const path = u.pathname
    if (await hook(r, path)) return
    if (r.request().method() !== 'GET') return r.abort()
    if (path === '/') return r.fulfill({body:read('index.html'), contentType:'text/html'})
    if (path.startsWith('/assets/')) return r.fulfill({body:read(path.slice(1)),contentType:path.endsWith('.js')?'application/javascript':'text/css'})
    if (path === '/api/songs') return r.fulfill({json:index().songs})
    if (path === '/api/library') return r.fulfill({json:index().library})
    if (path === '/api/songs/drum-kits') return r.fulfill({json:[]})
    const [,,,id,sub] = path.split('/')
    if (!index().songs.some(s => s.id === id)) return r.abort()
    if (!sub) return r.fulfill({json:score(id), headers:{etag:'"'+id+'"'}})
    if (sub === 'instruments') return r.fulfill({json:{available:false}})
    if (sub === 'render-systems') return r.fulfill({json:json(id+'/systems_'+u.searchParams.get('layout'))})
    if (sub === 'waveform') return r.fulfill({json:json(id+'/waveform')})
    if (sub === 'media') {
      const b = wave(id)
      const start = Number(r.request().headers().range?.match(/bytes=(\d+)/)?.[1] || 0)
      return r.fulfill({status:206,contentType:'audio/wav',headers:{'accept-ranges':'bytes','content-range':'bytes '+start+'-'+(b.length-1)+'/'+b.length},body:b.subarray(start)})
    }
    return r.abort()
  })
  await page.addInitScript(() => {
    window.starts = []
    const start = OscillatorNode.prototype.start
    OscillatorNode.prototype.start = function(when,...args) {
      window.starts.push(when)
      return start.call(this, when,...args)
    }
  })
  await page.goto(origin)
  await page.waitForFunction(() => document.querySelector('audio')?.readyState >= 2)
  return page
}
