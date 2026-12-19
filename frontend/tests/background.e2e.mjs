import { test, before, after } from 'node:test'
import assert from 'node:assert/strict'
import { launch, fixture, score } from './fixtures.mjs'

let browser
before(async () => { browser = await launch() })
after(async () => browser?.close())
const play = p => p.locator('[aria-label="播放"]').click()
const action = (p, key, detail = {}) => p.evaluate(([k,d]) => window.actions[k](d), [key,detail])
async function setup(t, width=1440) {
  const p = await fixture(browser, t, undefined, width, 844, width === 390)
  await p.evaluate(() => {
    window.actions = {}
    window.session = {setActionHandler(k,f) {
      if (k === 'seekbackward') throw new DOMException('unsupported')
      window.actions[k] = f
    }, setPositionState(value) { this.position = value }}
    Object.defineProperty(navigator,'mediaSession',{value:window.session,configurable:true})
    Object.defineProperty(navigator,'audioSession',{value:{type:'auto'},configurable:true})
    window.MediaMetadata = class {constructor(value){ Object.assign(this,value) }}
  })
  return p
}

test('mobile media controls share the native transport', async t => {
  const p=await setup(t,390)
  await play(p)
  await p.waitForFunction(()=>session.playbackState==='playing')
  assert.deepEqual(await p.evaluate(()=>[session.metadata.title,navigator.audioSession.type]),
    [score('demo-rock-anthem').meta.title,'playback'])
  await action(p,'pause')
  await p.waitForFunction(()=>session.playbackState==='paused')
  assert.deepEqual(await p.evaluate(()=>[document.querySelector('audio').paused,navigator.audioSession.type]),[true,'auto'])
  await action(p,'seekto',{seekTime:12})
  await action(p,'seekforward',{seekOffset:3})
  assert.equal(await p.evaluate(()=>session.position.position),15)
  await action(p,'play')
  await p.waitForFunction(()=>session.playbackState==='playing'&&document.querySelector('audio').currentTime>15)
  await action(p,'stop')
  await p.waitForFunction(()=>session.playbackState==='paused'&&document.querySelector('audio').currentTime===0)
})

test('native pause and resume without MediaSession reflect on the player',async t=>{
  const p=await setup(t)
  await p.evaluate(()=>{
    Object.defineProperty(navigator,'mediaSession',{value:undefined})
    Object.defineProperty(navigator,'audioSession',{value:{set type(v){throw new Error(v)}}})
  })
  await play(p)
  await p.locator('[aria-label="暫停"]').waitFor()
  await p.evaluate(()=>document.querySelector('audio').pause())
  await p.locator('[aria-label="播放"]').waitFor()
  await p.evaluate(()=>document.querySelector('audio').play())
  await p.locator('[aria-label="暫停"]').waitFor()
})

test('background Click and half speed queue past throttled timers and stop on interruption',async t=>{
  const p=await setup(t)
  await p.evaluate(()=>{
    const start=AudioBufferSourceNode.prototype.start
    window.buffers=[]
    AudioBufferSourceNode.prototype.start=function(at,...args){
      window.ctx=this.context
      window.buffers.push(at)
      return start.call(this,at,...args)
    }
  })
  for(let i=0;i<5;i++)await p.locator('[aria-label="減速"]').click()
  await p.locator('button[title^="節拍器開/關"]').first().click()
  await play(p)
  await p.waitForFunction(()=>window.ctx&&session.playbackState==='playing')
  const [speed,seconds,clicks]=await p.evaluate(()=>{
    Object.defineProperty(document,'hidden',{configurable:true,value:true})
    document.dispatchEvent(new Event('visibilitychange'))
    return [session.position.playbackRate,Math.max(...buffers)-ctx.currentTime,Math.max(...starts)-ctx.currentTime]
  })
  assert.equal(speed,.5)
  assert.ok(seconds>2 && clicks>1,[seconds,clicks].join(','))
  await p.evaluate(()=>ctx.suspend())
  await p.waitForFunction(()=>session.playbackState==='paused')
  await p.evaluate(()=>{
    Object.defineProperty(document,'hidden',{value:false})
    document.dispatchEvent(new Event('visibilitychange'))
  })
  await p.locator('[aria-label="播放"]').waitFor()
  await action(p,'play')
  await p.waitForFunction(()=>session.playbackState==='playing'&&ctx.state==='running')
  await action(p,'pause')
})

test('switching songs clears lock screen metadata and actions', async t=>{
  const p=await setup(t)
  await play(p)
  await p.waitForFunction(()=>session.playbackState==='playing')
  await p.locator('div[draggable=true]').nth(1).click({position:{x:45,y:20}})
  await p.waitForFunction(()=>session.playbackState==='none')
  assert.deepEqual(await p.evaluate(()=>[session.metadata,session.position??null,navigator.audioSession.type,
    Object.values(actions).every(x=>x===null)]),[null,null,'auto',true])
})

test('system pause cancels a count-in without a delayed restart', async t=>{
  const p=await setup(t)
  const panel=p.locator('[aria-label="節拍器設定"]')
  await panel.click()
  await p.getByText('1 小節',{exact:true}).last().click()
  await panel.click()
  await p.locator('button[title^="節拍器開/關"]').first().click()
  await play(p)
  await p.waitForFunction(()=>session.playbackState==='playing' && starts.length>=4)
  await action(p,'pause')
  await p.waitForFunction(()=>session.playbackState==='paused')
  await p.waitForTimeout(2550)
  await p.locator('[aria-label="播放"]').waitFor()
  assert.equal(await p.evaluate(()=>document.querySelector('audio').paused),true)
})
