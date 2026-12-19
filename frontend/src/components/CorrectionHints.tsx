import { useEffect, useState } from "react";
import { canLearn, fetchCorrections, setCorrectionPreference, type LearnedChange } from "../api/client";
import type { BarData, ScoreDocument, VoiceCode } from "../types/score";

const names: Partial<Record<VoiceCode,string>> = {
  SG:"小鼓弱音", SD:"小鼓", SR:"框擊", RD:"Ride", RB:"Ride Bell", CR:"Crash", CR2:"Crash 2",
};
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
  const [pending,setPending] = useState(false);
  const [failed,setFailed] = useState(false);
  const enabled = canLearn(score);
  useEffect(()=>{
    if(!enabled || hide) return;
    setFailed(false);
    setResponse(undefined);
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
  async function remember(item:LearnedChange) {
    if (!unchanged || saving || pending || hide || !current) return;
    setPending(true);
    setFailed(false);
    try {
      const items = await setCorrectionPreference(songId,score,saved.bar,item,!item.kept);
      setResponse(previous => previous?.doc === score ? {doc:score,items} : previous);
    } catch {
      setFailed(true);
    } finally {
      setPending(false);
    }
  }
  function apply(change:LearnedChange) {
    if(!unchanged || saving || pending || change.kept || hide || !current) return;
    const next = structuredClone(saved);
    const {beat,division,slot,add,remove} = change;
    const target = division===4 ? next.grid_16[4*beat+slot]
      : next.tuplets.find(g=>g.beat===beat && g.division===division)?.hits[slot];
    if(!target || remove.some(v=>!target.some(e=>e.v===v)) || add.some(v=>target.some(e=>e.v===v))) return;
    const keep = target.filter(e=>!remove.includes(e.v));
    const replaced = remove.length===1 && add.length===1
      ? target.find(e=>e.v===remove[0]) : undefined;
    target.splice(0,target.length,...keep,...add.map(v=>({
      v, vel:velocity[v]??94, time_sec:replaced?.time_sec,
    })));
    commit(next);
  }
  return <div className="flex items-center flex-wrap gap-2 text-xs text-slate-300">
    {failed && <span role="alert">未能儲存偏好，請重新載入後再試。</span>}
    <button type="button" disabled={pending} className="tool min-h-11" onClick={()=>{
      try { localStorage.setItem(pref,hide?"0":"1") } catch { /* per-session setting */ }
      setHide(!hide);
    }}>{hide?"顯示學習建議":"隱藏學習建議"}</button>
    {!hide && (current?.failed ? "無法讀取修正紀錄，請重新載入" :
      !unchanged ? "儲存後會在本機學習修正" :
      !current ? "比對中…" :
      current.items.length===0 ? "同曲至少兩個相似小節的修正一致時，這裡會顯示建議。套用後仍需儲存。" :
      current.items.map(item=>{
        const location = `第 ${item.beat+1} 拍第 ${item.slot+1}/${item.division} 格`;
        return <div key={[item.beat,item.division,item.slot].join("/")} className="flex flex-wrap items-center gap-2">
          {item.kept ? <span>{location} 已保留原譜</span> :
            <button type="button" className="tool min-h-11 whitespace-normal text-emerald-300"
              disabled={saving || pending} onClick={()=>apply(item)}>
              套用至草稿 · {location}
              {item.remove.map(v=>" −"+(names[v]??v))}{item.add.map(v=>" ＋"+(names[v]??v))}
              （依據第 {item.examples.slice(0,4).join("、")}{item.examples.length>4?" 等":""} 小節）
            </button>}
          <button type="button" className="tool min-h-11" disabled={saving || pending}
            aria-label={`${item.kept?"恢復建議":"這格保留原譜"} · ${location}`} onClick={()=>remember(item)}>
            {item.kept?"恢復建議":"這格保留原譜"}
          </button>
        </div>
      }))}
  </div>
}
