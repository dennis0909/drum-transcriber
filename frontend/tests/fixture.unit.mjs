import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
test('two independent demo clocks with complete beats',()=>{
  const docs=['demo-funk-pocket','demo-rock-anthem'].map(id=>JSON.parse(readFileSync(new URL('../public/demo/'+id+'/score.json',import.meta.url))))
  assert.notEqual(docs[0].meta.primary_bpm,docs[1].meta.primary_bpm)
  for(const doc of docs){
    assert.ok(doc.beats.every((b,i)=>!i||b.time_sec>doc.beats[i-1].time_sec))
    assert.equal(doc.beats.length,doc.bars.length*4)
  }
})
