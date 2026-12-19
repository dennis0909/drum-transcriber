import {test} from 'node:test'
import assert from 'node:assert/strict'
import {ClickQueue,trainerRate} from '../src/components/clickSchedule.ts'

for(const rate of [0.25,0.6,0.8,1,'trainer']) for(const offset of [-0.1,0,0.1])
test('W04 twenty laps incl B sentinel, rate='+rate+' offset='+offset,()=>{
  for (const beats of [4,8]) for(const grid of [1,2,4]) {
    const step=60/124/grid
    const n=beats*grid
    const loop={startSec:3.1,endSec:3.1+n*step}
    const track=Array.from({length:n+2},(_,i)=>({t:loop.startSec+(i-1)*step,level:i===1?0:1}))
    const queue=new ClickQueue()
    const log=[]
    let speed=rate==='trainer'?0.25:rate, start=1
    for(let lap=0;lap<20;lap++){
      const nextRate=trainerRate(speed,rate==='trainer')
      for(let dt=0;dt<n*step/speed;dt+=0.017){
        queue.schedule(track,{cur:loop.startSec+dt*speed,at:start+dt,rate:speed,nextRate,
          offset,ahead:0.12,lap,loop},e=>{log.push(e);return []})
      }
      const events=log.filter(e=>e.lap===lap)
      assert.equal(events.length,n)
      assert.equal(events.filter(e=>e.level===0).length,1)
      events.forEach((e,i)=>assert.ok(Math.abs(e.at-(start+i*step/speed+offset))<1e-7))
      start+=n*step/speed
      speed=nextRate
    }
    assert.equal(log.filter(e=>e.lap<20).length,20*n)
    if(rate==='trainer') assert.equal(speed,1)
  }
})
test('W04 cancel each voice once, new session can replay the same beat',()=>{
  const q=new ClickQueue()
  const log=[]
  let stops=0
  function schedule(){
    q.schedule([{t:2,level:0}],{cur:2,at:1,rate:1,nextRate:1,offset:0.1,ahead:0.12,lap:0,loop:null},
      ()=>[1,2].map(()=>({stop(){stops++},disconnect(){}})))
  }
  for(const reason of ['seek','pause']){
    schedule();schedule()
    q.cancel(reason,(e,why)=>log.push([e.key,why]))
  }
  assert.equal(stops,4)
  assert.deepEqual(log,[['0/0/2','seek'],['1/0/2','pause']])
})

test('trainerRate does not slow down speeds at or above 1x', () => {
  assert.equal(trainerRate(1, true), 1)
  assert.equal(trainerRate(1.2, true), 1.2)
  assert.equal(trainerRate(1.5, true), 1.5)
  assert.equal(trainerRate(0.98, true), 1)
})

for (const [fromRate, toRate] of [[1, 0.9], [0.95, 1.2]]) {
  for (const offset of [-0.1, 0, 0.1]) {
    test(`cancelFrom + minAt hands off cleanly ${fromRate}->${toRate} offset=${offset}`, () => {
      const step = 60 / 124
      const track = Array.from({ length: 16 }, (_, i) => ({ t: i * step, level: i % 4 === 0 ? 0 : 1 }))
      const q = new ClickQueue()
      const cancelled = new Set()
      const scheduled = []
      const fire = e => {
        scheduled.push(e)
        return [{ stop() { cancelled.add(e.key) }, disconnect() {} }]
      }
      const handoffSong = 2.15 * step
      const handoffAt = 1 + handoffSong / fromRate
      q.schedule(track, { cur: 0, at: 1, rate: fromRate, nextRate: fromRate, offset, ahead: 6, lap: 0, loop: null }, fire)
      q.cancelFrom(handoffAt, 'rate handoff')
      q.schedule(track, { cur: handoffSong, at: handoffAt, rate: toRate, nextRate: toRate, offset, ahead: 6, lap: 0, loop: null, minAt: handoffAt }, fire)
      const active = scheduled.filter(e => !cancelled.has(e.key)).sort((a, b) => a.t - b.t)
      const beats = active.map(e => e.t)
      assert.equal(new Set(beats).size, beats.length)
      for (const e of active) {
        const expected = e.at < handoffAt - 0.0005
          ? 1 + e.t / fromRate + offset
          : handoffAt + (e.t - handoffSong) / toRate + offset
        assert.ok(Math.abs(e.at - expected) < 1e-7, JSON.stringify({ e, expected, handoffAt }))
      }
      const expectedCount = track.filter(p => (1 + p.t / fromRate + offset < handoffAt - 0.0005)
        || (handoffAt + (p.t - handoffSong) / toRate + offset >= handoffAt - 0.0005 && handoffAt + (p.t - handoffSong) / toRate + offset <= handoffAt + 6)).length
      assert.equal(active.length, expectedCount)
    })
  }
}
