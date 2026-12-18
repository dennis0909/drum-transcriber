import { useEffect, useState } from "react";
import { canLearn, fetchCorrections, type LearnedChange } from "../api/client";
import type { BarData, ScoreDocument, VoiceCode } from "../types/score";

const pref = "df.hideCorrectionHints";
const velocity: Partial<Record<VoiceCode,number>> = {SG:44,BD:108,CR:106,RD:82,HH:78};
function muted() {
  try { return localStorage.getItem(pref)==="1" } catch { return false }
}

export function CorrectionHints({songId,score,draft,saved,commit,saving}:{
  songId:string;score:ScoreDocument;draft:BarData;saved:BarData;
  commit:(bar:BarData)=>void;saving:boolean;
}) {
  const [hide, setHide] = useState(muted);
  const [response, setResponse] = useState<{doc:ScoreDocument;items:LearnedChange[];failed?:boolean}>();
  const enabled = canLearn(score);
  useEffect(()=>{
    if(!enabled || hide) return;
    const controller = new AbortController();
    fetchCorrections(songId,score,saved.bar,controller.signal).then(items=>{
      if(!controller.signal.aborted) setResponse({doc:score,items});
    }).catch(()=>{
      if(!controller.signal.aborted) setResponse({doc:score,items:[],failed:true});
    });
    return ()=>controller.abort();
  },[enabled,hide,songId,score,saved.bar]);
  if(!enabled) return null;
  const current = response?.doc===score ? response : undefined;
  const unchanged = saved===draft || JSON.stringify(saved)===JSON.stringify(draft);
  function apply(change:LearnedChange) {
    if(!unchanged || saving || hide || !current) return;
    const next = structuredClone(saved);
    const {beat,division,slot,add,remove} = change;
    const target = division===4 ? next.grid_16[4*beat+slot]
      : next.tuplets.find(g=>g.beat===beat && g.division===division)?.hits[slot];
    if(!target || remove.some(v=>!target.some(e=>e.v===v)) || add.some(v=>target.some(e=>e.v===v))) return;
    const keep = target.filter(e=>!remove.includes(e.v));
    target.splice(0,target.length,...keep,...add.map(v=>({v,vel:velocity[v]??94})));
    commit(next);
  }
  return <div className="flex items-center flex-wrap gap-2 text-xs text-slate-300">
    <button type="button" className="tool min-h-11" onClick={()=>{
      try { localStorage.setItem(pref,hide?"0":"1") } catch { /* per-session setting */ }
      setHide(!hide);
    }}>{hide?"顯示學習建議":"隱藏學習建議"}</button>
    {!hide && (current?.failed ? "無法讀取修正紀錄，請重新載入" :
      !unchanged ? "儲存後會在本機學習修正" :
      !current ? "比對中…" :
      current.items.length===0 ? "同曲同版本至少兩個相似小節有一致修正時，會在這裡建議。" :
      current.items.map(item=><button type="button" key={[item.beat,item.division,item.slot].join("/")}
        className="tool min-h-11 text-emerald-300" disabled={saving} onClick={()=>apply(item)}>
        套用至草稿 · 第 {item.beat+1} 拍第 {item.slot+1}/{item.division} 格
        {item.remove.map(v=>" −"+v)}{item.add.map(v=>" ＋"+v)}（依據 {item.examples.length} 小節）
      </button>))}
  </div>
}
