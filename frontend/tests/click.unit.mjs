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
