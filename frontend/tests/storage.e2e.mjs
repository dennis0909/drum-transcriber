import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { launch } from './fixtures.mjs'

test('offline storage is not displayed as an empty song library', async t => {
  const browser = await launch()
  t.after(() => browser.close())
  const p = await browser.newPage({ viewport: { width:390, height:844 }, serviceWorkers:'block' })
  let attempts = 0
  const errors = []
  p.on('pageerror', e => errors.push(e.message))
  await p.route('**/*', r => {
    const { pathname, origin } = new URL(r.request().url())
    if (origin !== 'http://drumforge.test') return r.abort()
    if (pathname.startsWith('/api/')) {
      if (pathname === '/api/songs') attempts++
      if (attempts >= 2) return r.fulfill({ json: pathname === '/api/library' ? { playlists:[], song_order:[] } : [] })
      return r.fulfill({ status:503, json:{ detail:'請接回原硬碟並重新整理。' } })
    }
    const file = pathname === '/' ? 'index.html' : pathname.slice(1)
    if (!/^(index\.html|assets\/index-[\w-]+\.(css|js))$/.test(file)) return r.abort()
    return r.fulfill({ body:readFileSync(new URL('../dist/'+file, import.meta.url)),
      contentType:file.endsWith('html')?'text/html':file.endsWith('js')?'application/javascript':'text/css' })
  })
  await p.goto('http://drumforge.test')
  await p.getByText('請接回原硬碟並重新整理。').waitFor({ timeout:5000 })
  await p.getByRole('button',{ name:'重新連線' }).click()
  await p.waitForLoadState('networkidle')
  assert.equal(attempts,2)
  assert.equal(await p.getByText('暫時無法讀取曲庫').count(),0)
  assert.deepEqual(errors,[])
})
