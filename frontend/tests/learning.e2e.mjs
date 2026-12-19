import {test} from 'node:test'
import assert from 'node:assert/strict'
import {launch,fixture,score} from './fixtures.mjs'

test('Learning suggestions are versioned, reversible drafts and can be hidden',async t=>{
  const browser=await launch()
  t.after(async()=>browser.close())
  let count=0, writes=0
  const p=await fixture(browser,t,async(r,path)=>{
    if(r.request().method()!=='GET'){ writes++; return r.abort() }
    if(path==='/api/songs/demo-rock-anthem'){
      const doc=score('demo-rock-anthem')
      doc.bars[4].grid_16[1]=[]
      doc.bars[4].tuplets=[]
      await r.fulfill({json:doc,headers:{etag:'"v1"','X-Local-Learning':'1'}})
      return true
    }
    if(path==='/api/songs/demo-rock-anthem/corrections/5'){
      assert.equal(r.request().headers()['if-match'],'"v1"')
      count++
      await r.fulfill({json:[{beat:0,division:4,slot:1,add:['SG'],remove:[],examples:[1,3]}]})
      return true
    }
    return false
  })
  await p.locator('.overflow-x-auto div[title^="Bar 5 "]').first().click()
  await p.keyboard.press('e')
  const choice=p.getByRole('button',{name:/套用至草稿/})
  await choice.waitFor()
  assert.match(await choice.innerText(),/小鼓弱音.*依據第 1、3 小節/s)
  assert.equal(count,1)
  const modified=p.getByText(/儲存 \d+ 個修改/)
  assert.equal(await modified.count(),0)
  await choice.click()
  await modified.first().waitFor()
  await p.keyboard.press('Control+z')
  await choice.waitFor()
  assert.equal(await modified.count(),0)
  await p.getByRole('button',{name:'隱藏學習建議'}).click()
  assert.equal(await choice.count(),0)
  assert.equal(writes,0)
})
