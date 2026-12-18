// Exercise the real playback clock and visible position every ~75 ms, with synthetic PCM.
import {test,before,after} from "node:test"
import assert from "node:assert/strict"
import {launch,fixture,score} from "./fixtures.mjs"
let browser
before(async()=>{ browser=await launch() })
after(async()=>browser.close())
for (const [layout,width,height] of [["4 拍",390,844],["2 拍",390,844],["4 小節",390,844],["2 小節",844,390]]) {
  test("follow 16 bars "+layout,async t=>{
    const p=await fixture(browser,t,undefined,width,height,true)
    const button=name=>p.getByRole("button",{name,exact:true}).first()
    await button(layout).tap()
    await p.locator('button[aria-pressed="true"]').filter({hasText:new RegExp("^"+layout+"$")}).first().waitFor()
    await button("專注練習").tap()
    const b=score("demo-rock-anthem").bars
    await p.locator('.overflow-x-auto div[title^="Bar 5 "]').first().tap()
    await p.locator('button[aria-label="播放"]').tap()
    const data=await p.evaluate(async ([start,end])=>{
      const a=document.querySelector("audio")
      const seen=new Set()
      let n=0,out=0,max=0,first
      const begin=performance.now()
      while(a.currentTime<end && performance.now()-begin<40000){
        await new Promise(r=>setTimeout(r,75))
        if (a.currentTime<start+.25 || a.currentTime>=end) continue
        const line=document.querySelector('div[class*="bg-rose-500/90"]')
        const rect=line?.getBoundingClientRect()
        const main=document.querySelector('[data-viewport]').getBoundingClientRect()
        if(line)seen.add(line.parentElement)
        n++
        if(!rect || !rect.width || rect.left<0 || rect.right>innerWidth || rect.top<main.top-1 || rect.bottom>main.bottom+1){
          out++
          first??={time:a.currentTime,top:rect?.top,bottom:rect?.bottom,view:[main.top,main.bottom]}
          max=Math.max(max,rect?Math.max(main.top-rect.top,rect.bottom-main.bottom):0)
        }
      }
      return {n,out,max,first,rows:seen.size,completed:a.currentTime>=end}
    },[b[4].start_sec,b[19].end_sec])
    console.log(layout,data)
    assert.ok(data.completed && data.n>200 && data.out===0)
    assert.equal(data.rows,{"4 拍":16,"2 拍":32,"2 小節":8,"4 小節":4}[layout])
  })
}
