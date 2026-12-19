import {test,before,after} from 'node:test'
import assert from 'node:assert/strict'
import {launch,fixture,score} from './fixtures.mjs'
let browser
before(async()=>{browser=await launch()})
after(async()=>browser.close())
const bar=(p,n)=>p.locator('.overflow-x-auto div[title^="Bar '+n+' "]').first()
const btn=(p,name)=>p.getByRole("button",{name,exact:true}).first()
const wait=ms=>new Promise(r=>setTimeout(r,ms))

test('D02 local decision is independent of saving, survives reload, invalidates on hit edit',async t=>{
 let changed=false
 const p=await fixture(browser,t,async(r,path)=>{
   if(path!=='/api/songs/demo-rock-anthem')return false
   const doc=score('demo-rock-anthem')
   const b=doc.bars[4]
   b.review_reason='合成測試'
   b.needs_review=true
   if(changed)b.grid_16[0]=[{v:'SG',vel:23}]
   await r.fulfill({json:doc,headers:{etag:'"v1"'}})
   return true
 })
 await bar(p,5).click()
 await btn(p,'採納').click()
 await p.reload()
 await bar(p,5).click()
 await btn(p,'重新覆核').waitFor()
 changed=true
 await p.reload()
 await bar(p,5).click()
 await btn(p,'採納').waitFor()
})
test('U04 modal escape, arrows, local suggestion never auto-applied, undo',async t=>{
 const p=await fixture(browser,t)
 await bar(p,5).click()
 await p.keyboard.press('l')
 await p.locator('[title^="多軌混音"]').first().click()
 await p.keyboard.press('Escape')
 await p.locator('[title^="取消循環"]').first().waitFor()
 assert.match(await p.evaluate(()=>document.activeElement.title),/多軌混音/)
 await p.locator('button[title^="停止並回到"]').click()
 await p.keyboard.press('e')
 const cells=p.locator("td button")
 await cells.first().focus()
 await p.keyboard.press('ArrowRight')
 assert.equal(await cells.nth(1).evaluate(el=>el===document.activeElement),true)
 await cells.nth(1).click()
 await btn(p,'本機記住這次修法').click()
 await p.keyboard.press("Control+z")
 const suggestion=p.getByRole('button',{name:/採用建議/}).first()
 await suggestion.waitFor()
 assert.equal(await p.getByText(/儲存 \d+ 個修改/).count(),0)
 await suggestion.click()
 assert.equal(await p.getByText(/儲存 \d+ 個修改/).count(),1)
})
test('U02 latest layout wins, play from selected bar, manual scroll can resume',async t=>{
 const p=await fixture(browser,t,async r=>{
   if(r.request().url().includes("layout=two"))await wait(1100)
 })
 await btn(p,'2 小節').click()
 await btn(p,'2 拍').click()
 await wait(1200)
 assert.equal(await p.locator('.overflow-x-auto div[title^="Bar 5 "]').count(),2)
 await bar(p,5).hover()
 await bar(p,5).locator('button[title^="從此"]').click()
 await p.waitForFunction(()=>!document.querySelector("audio").paused)
 await p.locator('.score-area').dispatchEvent("wheel")
 await btn(p,'回到播放位置').click()
})
test('U05 mocked batch rejection kept, back to song without losing form, retry polling',async t=>{
 let polls=0
 const p=await fixture(browser,t,async(r,path)=>{
   if(path==='/api/jobs/batch'){
     await r.fulfill({json:{batch_id:"batch",accepted:[{job_id:"mock"}],rejected:[{name:'https://test.invalid/b',reason:'fail'}]}})
     return true
   }
   if(path==='/api/jobs'){
     polls++
     if(polls===1) await r.fulfill({status:503,body:''})
     else await r.fulfill({json:[{job_id:"mock",title:"合成完成",status:"done",project_id:"demo-funk-pocket",updated_at:2,created_at:1,progress:1}]})
     return true
   }
 },390,844,true)
 await btn(p,'新增').tap()
 const field=p.locator('textarea').first()
 await field.fill('https://test.invalid/a\nhttps://test.invalid/b')
 await p.getByRole('button',{name:/加入排程/}).tap()
 await p.getByText(/未受理的項目仍留/).waitFor()
 await btn(p,'返回').tap()
 await p.getByText(/《合成完成》鼓譜分析完成/).waitFor({timeout:7000})
 assert.ok((await p.locator("audio").getAttribute("src")).includes("demo-rock-anthem"))
 await btn(p,'新增').tap()
 assert.equal(await field.inputValue(),'https://test.invalid/b')
})
for(const [width,height] of [[320,568],[390,844],[844,390],[768,1024],[1024,768],[1440,900]])test('U01 viewport '+width+'x'+height,async t=>{
 const p=await fixture(browser,t,undefined,width,height,width<1200)
 await btn(p,'專注練習').click()
 await bar(p,5).scrollIntoViewIfNeeded()
 const metrics=await p.evaluate(()=>{
   const play=document.querySelector('[data-play]').getBoundingClientRect()
   const sheet=document.querySelector('.score-area .overflow-x-auto')
   const stop=document.querySelector('[aria-label^="停止並回到"],[title^="停止並回到"]').getBoundingClientRect()
   return {play:play.width,stop:stop.width,right:stop.right,over:document.body.scrollWidth-innerWidth,extra:sheet.scrollWidth-sheet.clientWidth}
 })
 console.log(width,metrics)
 assert.ok(metrics.right<=width && metrics.over<=1 && metrics.extra<=2)
 if(width<1200)assert.ok(metrics.play>=56 && metrics.stop>=44)
})

test("D06 mocked WAV ZIP keeps the requested origin through download",async t=>{
 let mode=""
 const p=await fixture(browser,t,async(r,path)=>{
   if(path.endsWith('/stems-files')) {
     await r.fulfill({json:{instruments_ready:true,files:[]}})
   }else if(path.endsWith('/stems-pack')){
     mode=new URL(r.request().url()).searchParams.get('origin')
     await r.fulfill({json:{job_id:"stub",project_id:"demo-rock-anthem",status:"queued"}})
   }else if(path==="/api/jobs/stub/events"){
     await r.fulfill({contentType:'text/event-stream',body:'data: {"status":"done"}\n\n'})
   }else if(path.endsWith('/exports/stems_pack')){
     await r.fulfill({headers:{'content-disposition':'attachment; filename=mock.zip'},body:'mock'})
   }else return false
   return true
 })
 await btn(p,"匯出").click()
 await p.getByRole('button',{name:/WAV 分軌（鼓/}).click()
 const select=p.getByLabel("ZIP 起點")
 assert.equal(await select.inputValue(),"song")
 await select.selectOption("bar")
 const request=p.waitForRequest(r=>r.url().includes("/exports/stems_pack"))
 await p.getByRole('button',{name:/全部打包/}).click()
 assert.equal(new URL((await request).url()).searchParams.get("origin"),"bar")
 assert.equal(mode,"bar")
})

test('Space controls playback after a pointer click, arrows step BPM by 1 and Shift seeks bars',async t=>{
  const p=await fixture(browser,t)
  const rate=p.getByRole('slider',{name:'播放速度'})
  const audio=()=>p.evaluate(()=>{const a=document.querySelector('audio');return [a.currentTime,a.playbackRate,a.paused]})
  const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-6,`${a} !== ${b}`)
  await btn(p,'減速').click()
  close((await audio())[1],123/124)
  await p.keyboard.press('Space')
  await p.waitForFunction(()=>document.querySelector('audio').currentTime>.2)
  await p.keyboard.press('ArrowLeft')
  close((await audio())[1],122/124)
  assert.equal((await audio())[2],false)
  await p.keyboard.press('ArrowRight')
  close((await audio())[1],123/124)
  await p.keyboard.press('ArrowRight')
  assert.equal((await audio())[1],1)
  await p.keyboard.press('ArrowRight')
  close((await audio())[1],125/124)
  await p.keyboard.down('Space')
  await p.keyboard.down('Space')
  await p.keyboard.up('Space')
  assert.equal((await audio())[2],true)
  const at=(await audio())[0]
  await rate.focus()
  await p.keyboard.press('Home')
  close((await audio())[1],31/124)
  await p.keyboard.press('End')
  close((await audio())[1],186/124)
  assert.equal((await audio())[0],at)
  await bar(p,5).click()
  await p.keyboard.press('Shift+ArrowRight')
  await p.waitForFunction(t=>Math.abs(document.querySelector('audio').currentTime-t)<.05,score('demo-rock-anthem').bars[5].start_sec)
  await p.keyboard.press('Shift+ArrowLeft')
  await p.waitForFunction(t=>Math.abs(document.querySelector('audio').currentTime-t)<.05,score('demo-rock-anthem').bars[4].start_sec)
  await btn(p,'186 BPM').click()
  assert.equal((await audio())[1],1)
  await rate.focus()
  await p.keyboard.press('ArrowLeft')
  close((await audio())[1],123/124)
  await p.keyboard.press('Space')
  assert.equal((await audio())[2],true)
  await p.keyboard.press('Shift+Tab')
  await p.keyboard.press('Space')
  close((await audio())[1],122/124)
  assert.equal((await audio())[2],true)
})
