import {test} from 'node:test'
import assert from 'node:assert/strict'
import {launch,fixture,score} from './fixtures.mjs'

test('Two-bar warning, tempo draft, bounds and undo without a score write',async t=>{
  const browser=await launch()
  t.after(async()=>browser.close())
  let writes=0
  const p=await fixture(browser,t,async(r,path)=>{
    if(r.request().method()!=='GET'){writes++;return r.abort()}
    if(path==='/api/songs/demo-rock-anthem'){
      const doc=score('demo-rock-anthem')
      doc.bars[2].tempo_mark={kind:'rit',source:'auto',beat:1,bpm:99.5}
      await r.fulfill({json:doc,headers:{etag:'"v1"'}})
      return true
    }
    return false
  })
  const cue=p.locator('[data-tempo-cue]').first()
  await cue.waitFor()
  assert.match(await cue.innerText(),/2 小節後.*#3.*漸慢.*100 BPM/)
  await p.locator('.overflow-x-auto div[title^="Bar 5 "]').first().click()
  await p.keyboard.press('e')
  await p.locator('summary').filter({hasText:'變速標記'}).click()
  await p.getByLabel('變速類型').selectOption('rit')
  const apply=p.getByRole('button',{name:'套用變速至草稿'})
  const bpm=p.getByLabel('目標 BPM')
  await bpm.fill('200')
  assert.equal(await apply.isDisabled(),true)
  await bpm.fill('104.7')
  assert.equal(await bpm.inputValue(),'105')
  await apply.click()
  const changes=p.getByText(/儲存 \d+ 個修改/)
  await changes.first().waitFor()
  await p.keyboard.press('Control+z')
  await changes.first().waitFor({state:'detached'})
  assert.equal(writes,0)
})
