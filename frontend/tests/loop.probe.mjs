// Long-running browser probe. Only synthetic in-memory buffers. No microphone, files or network.
import {test} from 'node:test'
import assert from 'node:assert/strict'
import {launch,fixture} from './fixtures.mjs'
test('W04 twenty actual browser laps, monitor digital click bus',async t=>{
  const browser=await launch()
  const cleanups=[]
  t.after(async()=>{try {for(const f of cleanups) await f()} finally {await browser.close()}})
  const p=await fixture(browser,{after:f=>cleanups.push(f)})
  await p.evaluate(()=>{
    // Test-only tap after the click limiter. Store threshold times only.
    window.edges=[]
    const connect=AudioNode.prototype.connect
    WaveShaperNode.prototype.connect=function(dest,...args){
      if(dest===this.context.destination){
        const tap=this.context.createScriptProcessor(1024,1,1)
        let last=-1
        tap.onaudioprocess=e=>{
          const samples=e.inputBuffer.getChannelData(0)
          for(let i=0;i<samples.length;i++) if(Math.abs(samples[i])>.01){
            const now=e.playbackTime+i/e.inputBuffer.sampleRate
            if(now-last>.20) window.edges.push(now)
            last=now
          }
        }
        window.tap=tap
        connect.call(this,tap);connect.call(tap,dest)
      }
      return connect.call(this,dest,...args)
    }
  })
  await p.locator('button[title^="節拍器開/關"]').first().click()
  await p.locator('.overflow-x-auto div[title^="Bar 5 "]').first().click()
  await p.keyboard.press('l')
  await p.waitForFunction(()=>window.edges.length>=81,null,{timeout:51000})
  await p.locator('button[title^="停止並回到"]').first().click()
  const {scheduled,edges}=await p.evaluate(()=>({scheduled:[...new Set(window.starts)],edges:window.edges}))
  const worst=a=>Math.max(...a.slice(1).map((v,i)=>Math.abs(v-a[i]-60/124)))*1000
  console.log(JSON.stringify({scheduled:scheduled.length,edges:edges.length,maxScheduleErrorMs:worst(scheduled),maxBusErrorMs:worst(edges),
    elapsed:edges[80]-edges[0]}))
  assert.equal(scheduled.length,81) // from downbeat 1 through downbeat 21 inclusive
  assert.equal(edges.length,81)
  assert.ok(worst(scheduled)<90 && worst(edges)<90)
})
