import {test} from 'node:test'
import assert from 'node:assert/strict'
import {preflight,Rehearsal,routeSelfTest} from '../src/stage/routing.ts'
import {DecodeCache} from '../src/components/DecodeCache.ts'
const good={current:true,next:true,bytes:1024,channels:4,verified:true,meter:"6/8",groups:[3,3],downbeatLocked:true,free:false}
test("L04–06 require four verified channels, current and next, locked tempo, manual recovery",()=>{
  assert.ok(routeSelfTest())
  assert.deepEqual(preflight({...good,meter:"2/4",groups:[2]}),[])
  for(const patch of [{current:false},{next:false},{channels:2},{channels:NaN},{bytes:NaN},{meter:"6/8/4"},{verified:false},{bytes:1e9},{free:true},{groups:[2,3]},{downbeatLocked:false}]){
    const s=new Rehearsal()
    assert.ok(s.inspect({...good,...patch}).length)
    assert.throws(()=>s.start())
    assert.deepEqual(s.route([1,1],1,1),[0,0,0,0])
  }
  const s=new Rehearsal()
  s.inspect(good);s.start();s.downbeat()
  assert.throws(()=>s.inspect(good))
  s.interrupt();assert.throws(()=>s.start())
  s.inspect(good);s.start();s.stop();assert.throws(()=>s.start())
})
test("U07 bounded decoded buffers coalesce, evict and reject stale work",async()=>{
  let calls=0
  const cache=new DecodeCache()
  const ctx={async decodeAudioData(){calls++;return {length:10e6,numberOfChannels:2}}}
  const url="data:application/octet-stream,pcm"
  await Promise.all([cache.load("a",url,ctx),cache.load("a",url,ctx)])
  assert.equal(calls,1)
  await cache.load("b",url,ctx)
  assert.deepEqual([...cache.keys()],["b"])
  const request=cache.load("c",url,ctx)
  cache.clear()
  await assert.rejects(request)
  assert.equal(cache.size,0)
})
test('a single long preset survives replay without growing the multi-track cache', async () => {
  const cache = new DecodeCache()
  const url = 'data:application/octet-stream,pcm'
  let calls = 0
  const ctx = {async decodeAudioData() {
    calls++
    return {length: 48000 * 358, numberOfChannels: 2}
  }}
  const first = await cache.load('preset', url, ctx, true)
  assert.equal(await cache.load('preset', url, ctx, true), first)
  assert.equal(calls, 1)
  await cache.load('second', url, ctx, true)
  assert.deepEqual([...cache.keys()], ['second'])
  await cache.load('small', url, {async decodeAudioData(){ return {length:100,numberOfChannels:1} }})
  assert.deepEqual([...cache.keys()], ['small'])
  await cache.load('huge', url, {async decodeAudioData(){ return {length:48000*450,numberOfChannels:2} }}, true)
  assert.equal(cache.has('huge'),false)
  cache.clear()
  assert.equal(cache.size,0)
})
