import { test, before, after } from 'node:test'
import assert from 'node:assert/strict'
import {launch, fixture, score} from './fixtures.mjs'
let browser
before(async()=>{ browser = await launch() })
after(async()=>browser?.close())
const button=(p,t)=>p.locator('button[title^="'+t+'"]').first()
const bar=p=>p.locator('.overflow-x-auto div[title^="Bar 5 "]').first()
const select=(p,i)=>p.locator('div[draggable=true]').nth(i).click({position:{x:45,y:20}})
const title=p=>p.locator('main h1').innerText()
const cell=p=>p.locator('td button').first()
async function edit(p){
  await bar(p).click()
  await p.keyboard.press('e')
  await cell(p).click()
}
const dirty=p=>p.getByText(/儲存 \d+ 個修改/).count()
const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms))
for(const failure of ['waveform','score']) test('W01 coherent workspace after '+failure+' failure',async t=>{
  const p=await fixture(browser,t,async(r,path)=>{
    if(path==='/api/songs/demo-funk-pocket'+(failure==='score'?'':'/waveform')){
      await r.fulfill({status:failure==='score'?404:503,json:{detail:'unavailable'}})
      return true
    }
  })
  await select(p,1)
  await p.waitForTimeout(300)
  const id=failure==='score'?'demo-rock-anthem':'demo-funk-pocket'
  assert.equal(await title(p),score(id).meta.title)
  assert.ok((await p.locator('audio').getAttribute('src')).includes(id))
  assert.ok((await p.locator('main a[href*="exports"]').first().getAttribute('href')).includes(id))
})
test('W01 late answer cannot change latest selection',async t=>{
  const p=await fixture(browser,t,async(r,path)=>{
    if(path==='/api/songs/demo-funk-pocket') await pause(400)
  })
  await select(p,1)
  await select(p,0)
  await p.waitForTimeout(600)
  assert.equal(await title(p),score('demo-rock-anthem').meta.title)
})
test('W02 reselect keeps draft and undo clears dirty status',async t=>{
  const p=await fixture(browser,t)
  await edit(p)
  assert.equal(await dirty(p),1)
  await select(p,0)
  assert.equal(await dirty(p),1)
  await p.keyboard.press('Control+z')
  assert.equal(await dirty(p),0)
})
test('W02 edits during save survive, even undo back to baseline',async t=>{
  let match
  const p=await fixture(browser,t,async(r,path)=>{
    if(path.endsWith('/score')){
      match=r.request().headers()['if-match']
      await pause(500)
      await r.fulfill({json:r.request().postDataJSON(),headers:{etag:'"new"'}})
      return true
    }
  })
  await edit(p)
  await button(p,'儲存所有').click()
  await p.keyboard.press('Control+z')
  await p.waitForTimeout(700)
  assert.equal(await dirty(p),1)
  assert.equal(match,'"demo-rock-anthem"')
})
test('W03 stop loop then switch does not replay old request',async t=>{
  const p=await fixture(browser,t)
  await bar(p).click(); await p.keyboard.press('l')
  await p.waitForFunction(()=>!document.querySelector('audio').paused)
  await button(p,'停止並回到').click()
  await button(p,'下一首').click()
  await p.waitForTimeout(400)
  assert.equal(await title(p),score('demo-funk-pocket').meta.title)
  assert.deepEqual(await p.locator('audio').evaluate(a=>[a.paused,a.currentTime]),[true,0])
})
test('W04 loop schedules one downbeat and no boundary double',async t=>{
  const p=await fixture(browser,t)
  await button(p,'節拍器開/關').click()
  await bar(p).click(); await p.keyboard.press('l')
  // Lookahead can already include beat ten when a wall-clock timeout fires.
  // Wait for a witness beyond two bars and count only inside the musical window.
  const beat=60/124
  await p.waitForFunction(period=>window.starts.some(t=>t-window.starts[0]>=8.5*period),beat,{timeout:7000})
  const times=await p.evaluate(()=>[...new Set(window.starts)])
  assert.equal(times.filter(t=>t-times[0]<8.5*beat).length,9,JSON.stringify(times))
  assert.ok(times.slice(1).every((v,i)=>Math.abs(v-times[i]-beat)<0.09),JSON.stringify(times))
  assert.ok(Math.abs(times[8]-times[0]-8*beat)<0.09)
})
test('W05 rejected play returns to paused with visible error',async t=>{
  const p=await fixture(browser,t,nullHook,390)
  await p.evaluate(()=>{HTMLMediaElement.prototype.play=()=>Promise.reject(new Error('denied'))})
  await p.locator('[aria-label="播放"]').click()
  await p.waitForTimeout(200)
  assert.equal(await p.locator('[aria-label="播放"]').count(),1)
  assert.ok(await p.locator('[role=alert]').count())
})
function nullHook(){return false}
test('W05 silent preview and count-in at zero volume',async t=>{
  const p=await fixture(browser,t)
  await p.locator('[aria-label="節拍器設定"]').click()
  await p.locator('input[type=range][max="2"]').first().press('Home')
  await p.getByText('木魚',{exact:true}).click()
  await p.getByText('1 小節',{exact:true}).click()
  await button(p,'播放 / 暫停').click()
  await p.waitForTimeout(450)
  assert.equal(await p.evaluate(()=>window.starts.length),0)
})
test('W02 cancel navigation and failed PUT both keep edits',async t=>{
  const p=await fixture(browser,t,async(r,path)=>{
    if(!path.endsWith('/score')) return false
    await r.fulfill({status:412,json:{detail:'stale'}})
    return true
  })
  await edit(p)
  p.once('dialog', d=>d.dismiss())
  await select(p,1)
  assert.equal(await title(p),score('demo-rock-anthem').meta.title)
  await button(p,'儲存所有').click()
  await p.getByText('stale').waitFor()
  assert.equal(await dirty(p),1)
})

const play=p=>p.locator('[aria-label="播放"]')
const settings=p=>p.locator('[aria-label="節拍器設定"]')
async function countIn(p,bars){
  await settings(p).click()
  await p.getByText(bars+' 小節',{exact:true}).last().click()
  await settings(p).click()
}
test('W03 delayed decode cannot fire after song switch during count-in',async t=>{
  const p=await fixture(browser,t)
  await p.evaluate(()=>{
    const decode=AudioContext.prototype.decodeAudioData
    AudioContext.prototype.decodeAudioData=async function(data){
      const buffer=await decode.call(this,data)
      window.decoded=true
      await new Promise(resolve=>setTimeout(resolve,700))
      return buffer
    }
  })
  await button(p,'節拍器開/關').click()
  await countIn(p,2)
  await play(p).click()
  await p.waitForFunction(()=>window.decoded)
  await select(p,1)
  await p.waitForTimeout(900)
  assert.equal(await p.evaluate(()=>window.starts.length),0)
  assert.equal(await p.locator('audio').evaluate(a=>a.paused),true)
  await play(p).waitFor()
})
test('W03 mobile ingest remount consumes prior play command once',async t=>{
  const p=await fixture(browser,t,nullHook,390)
  await play(p).click()
  await p.locator('[aria-label="暫停"]').click()
  await p.getByText('新增',{exact:true}).first().click()
  await p.getByText('返回',{exact:true}).first().click()
  await play(p).waitFor()
  assert.equal(await p.locator('audio').evaluate(a=>a.paused),true)
})
test('W05 speed change during media preroll restores the selected bar',async t=>{
  const p=await fixture(browser,t)
  await countIn(p,1)
  await bar(p).click()
  await p.keyboard.press('l')
  await p.waitForFunction(()=>document.querySelector('audio').muted)
  await p.locator('[aria-label="減速"]').click()
  await play(p).waitFor()
  const [paused,muted,pos]=await p.locator('audio').evaluate(a=>[a.paused,a.muted,a.currentTime])
  assert.ok(paused && !muted)
  assert.ok(Math.abs(pos-score('demo-rock-anthem').bars[4].start_sec)<0.04)
})
test('W05 cancel slow warm-start, empty grid and muted preview',async t=>{
  const p=await fixture(browser,t)
  await settings(p).click()
  await p.getByText('木魚',{exact:true}).click()
  await p.getByText('4 分音符',{exact:true}).click()
  await p.getByText('4 小節',{exact:true}).last().click()
  await settings(p).click()
  await p.getByText('未選細分',{exact:true}).first().waitFor()
  await p.locator('[aria-label="減速"]').click()
  await play(p).click()
  await p.waitForTimeout(400)
  await p.locator('[aria-label="取消預備拍"]').click()
  await play(p).waitFor()
  assert.equal(await p.evaluate(()=>window.starts.length),0)
})
test('W05 play retry and stop while play promise still pending',async t=>{
  const p=await fixture(browser,t)
  await p.evaluate(()=>{
    const play=HTMLMediaElement.prototype.play
    HTMLMediaElement.prototype.play=function(){
      HTMLMediaElement.prototype.play=play
      return new Promise((_,reject)=>setTimeout(()=>reject(Error('late rejection')),400))
    }
  })
  await play(p).click()
  await p.locator('[aria-label="取消播放"]').click()
  await play(p).click()
  await p.waitForTimeout(550)
  assert.equal(await p.locator('[role=alert]').count(),0)
  assert.equal(await p.locator('audio').evaluate(a=>a.paused),false)
})
test('W05 five media presets and source failure recovery',async t=>{
  let fail=false
  const p=await fixture(browser,t,async(r,path)=>{
    if(fail && path.includes('/media/')){
      await r.fulfill({status:503,body:'unavailable'})
      return true
    }
  })
  const presets=p.locator('[title^="試聽預設（"] button')
  assert.equal(await presets.count(),5)
  await play(p).click()
  for(let i=0;i<5;i++){
    await presets.nth(i).click()
    await p.locator('[aria-label="暫停"]').waitFor()
    await p.waitForFunction(()=>!document.querySelector('audio').paused)
  }
  fail=true
  await presets.nth(0).click()
  await p.locator('[role=alert]').waitFor()
  fail=false
  await play(p).click()
  await p.locator('[aria-label="暫停"]').waitFor()
  assert.equal(await p.locator('[role=alert]').count(),0)
})

test('W01 reject mismatched score and rendered version',async t=>{
  const p=await fixture(browser,t,async(r,path)=>{
    if(!path.endsWith('/demo-funk-pocket/render-systems')) return false
    await r.fulfill({headers:{'x-score-version':'"stale"'},json:{}})
    return true
  })
  await select(p,1)
  await p.getByText(/鼓譜版本已變更/).waitFor()
  assert.equal(await title(p),score('demo-rock-anthem').meta.title)
})
test('W02 second edit during two-second save and export retry retain newer draft',async t=>{
  let count=0
  const p=await fixture(browser,t,async(r,path)=>{
    if(path.endsWith('/score')){
      const json=r.request().postDataJSON()
      await pause(2000)
      await r.fulfill({headers:{etag:'"r2"','x-export-status':'failed'},json})
      return true
    }
    if(path.endsWith('/reexport')){
      assert.equal(r.request().headers()['if-match'],'"r2"')
      count++
      await r.fulfill({headers:{etag:'"r3"'},json:score('demo-rock-anthem')})
      return true
    }
  })
  await edit(p)
  await button(p,'儲存所有').click()
  await p.locator('td button').nth(1).click()
  await p.getByText('重試匯出與重繪').waitFor()
  assert.equal(await dirty(p),1)
  assert.equal(await p.locator('audio').count(),0)
  await p.getByText('重試匯出與重繪').click()
  await play(p).waitFor()
  assert.equal(count,1)
  assert.equal(await dirty(p),1)
})
test('W05 instrument solo leaves Click audible, kit switches use latest token',async t=>{
  const kits=[]
  const p=await fixture(browser,t,async(r,path)=>{
    if(!path.endsWith('/kit')) return false
    const doc=score('demo-rock-anthem')
    doc.meta.drum_kit=r.request().postDataJSON().drum_kit
    kits.push([doc.meta.drum_kit,r.request().headers()['if-match']])
    await r.fulfill({headers:{etag:'"kit'+kits.length+'"'},json:doc})
    return true
  })
  await button(p,'節拍器開/關').click()
  await button(p,'多軌混音').click()
  for(const label of ['Ludwig 重搖滾','Pearl 清脆流行','Pearl 錄音室搖滾']){
    await p.getByText(label,{exact:true}).click()
    await p.getByText('已切換為「'+label+'」鼓組音色').waitFor()
  }
  assert.deepEqual(kits,[['red_zeppelin','"demo-rock-anthem"'],['pop_bright','"kit1"'],['black_pearl','"kit2"']])
  await button(p,'獨奏').click()
  await p.keyboard.press('Escape')
  await play(p).evaluate(b=>b.click())
  await p.waitForFunction(()=>window.starts.length>=2)
  assert.equal(await p.locator('[role=alert]').count(),0)
})
