import {test,before,after} from 'node:test'
import assert from 'node:assert/strict'
import {launch,fixture,score} from './fixtures.mjs'
let browser
before(async()=>{browser=await launch()})
after(async()=>browser.close())
const bar=(p,n)=>p.locator('.overflow-x-auto div[title^="Bar '+n+' "]').first()
const button=(p,text)=>p.getByRole("button",{name:text,exact:true}).first()
for(const mobile of [false,true])test("G4 three complete loops bars 5-8 at .6x "+(mobile?'touch':'desktop'),async t=>{
 const p=await fixture(browser,t,undefined,mobile?390:1440,mobile?844:900,mobile)
 const click=async locator=>mobile?locator.tap():locator.click()
 if(mobile){
   await click(bar(p,5))
   await click(p.locator('[aria-label="設定循環起點 A"]'))
   await click(bar(p,8))
   await click(p.locator('[aria-label="設定循環終點 B"]'))
   await click(p.getByText("混音",{exact:true}).first())
 }else{
   await click(bar(p,5))
   await bar(p,8).click({modifiers:['Shift']})
 }
 for(let i=0;i<4;i++) await click(button(p,'減速'))
 if(!mobile) await click(button(p,"節拍器設定"))
 await click(p.getByText("1 小節",{exact:true}).last())
 if(!mobile) await click(button(p,"節拍器設定"))
 await click(p.getByRole("button",{name:/自己打/}).first())
 if(mobile) await p.keyboard.press('Escape')
 await p.waitForFunction(()=>document.querySelector('audio').src.includes('custom_mix') && document.querySelector('audio').readyState>=2)
 const a=p.locator("audio")
 assert.equal(await a.evaluate(a=>a.playbackRate),.6)
 const expected=score("demo-rock-anthem").bars
 const start=expected[4].start_sec,end=expected[7].end_sec
 const mix=new URL(await a.evaluate(a=>a.src)).searchParams.get('mix')
 assert.equal(mix,'no_drums:0.90:0.00')
 if(mobile) await click(bar(p,5))
 await click(p.locator('[aria-label="播放"]'))
 await p.locator('[aria-label="取消預備拍"]').waitFor()
 await p.locator('[aria-label="暫停"]').waitFor({timeout:8500})
 const laps=await a.evaluate((a,{start,end})=>new Promise(resolve=>{
   const startAt=performance.now()
   let prev=a.currentTime
   const turns=[]
   const timer=setInterval(()=>{
     if(a.currentTime<prev-3 && prev>end-.25 && a.currentTime<start+.25)turns.push(a.currentTime)
     prev=a.currentTime
     if(turns.length>=3 || performance.now()-startAt>45000){clearInterval(timer);resolve(turns)}
   },25)
 }),{start,end})
 console.log('lap returns',laps)
 assert.equal(laps.length,3)
 await click(p.locator('button[aria-label="停止並回到起點"],button[title="停止並回到起點"]').first())
 await click(bar(p,5))
 if(mobile)await click(button(p,'編輯'))
 else await p.keyboard.press('e')
 const ghost=p.locator('td button[aria-label*="鬼音"][aria-pressed=false]').first()
 await click(ghost)
 await click(button(p,'草稿循環'))
 await p.waitForTimeout(400)
 await click(button(p,'停止試聽'))
 await p.keyboard.press('Control+z')
 assert.equal(await p.getByText(/儲存 \d+ 個修改/).count(),0)
 await p.keyboard.press('Escape')
 assert.ok(Math.abs(await a.evaluate(a=>a.currentTime)-start)<.12)
 assert.ok(await p.getByText(/5–8/).count())
})
