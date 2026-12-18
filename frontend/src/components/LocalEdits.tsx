import {useState} from "react";
import {sha256} from "@noble/hashes/sha256";
import {bytesToHex} from "@noble/hashes/utils";
import {VOICE_CODES, type BarData, type VoiceCode} from "../types/score";

type Edit = {slot:number;v:VoiceCode;vel:number;add:boolean};
const storage="drumforge.local.rules.v1";

function signature(bar:BarData){
  const voices=bar.grid_16.map(sl=>sl.map(e=>e.v).sort());
  return bytesToHex(sha256(new TextEncoder().encode(JSON.stringify(voices))));
}

function difference(saved:BarData, draft:BarData){
  const edits:Edit[]=[];
  saved.grid_16.forEach((base,slot)=>{
    const next=draft.grid_16[slot]??[];
    for(const hit of base) if(!next.some(e=>e.v===hit.v)) edits.push({slot,v:hit.v,vel:hit.vel,add:false});
    for(const hit of next) if(!base.some(e=>e.v===hit.v)) edits.push({slot,v:hit.v,vel:hit.vel,add:true});
  });
  return edits;
}

function read():Record<string,Edit[]>{
  try{
    const obj=JSON.parse(localStorage.getItem(storage)??"{}");
    return obj && typeof obj==="object" ? obj : {};
  }catch{return {}}
}

export function LocalEdits({saved,draft,commit}:{saved:BarData;draft:BarData;commit:(bar:BarData)=>void}){
  const [message,setMessage]=useState("");
  if(draft.is_tacet || saved.is_tacet || draft.tuplets.length || saved.tuplets.length) return null;
  const id=signature(saved);
  const edits=difference(saved,draft);
  const remembered=read()[id];
  const pending=Array.isArray(remembered)?remembered.filter(e=>e && VOICE_CODES.includes(e.v) &&
    Number.isInteger(e.slot) && Number.isInteger(e.vel) && e.vel>0 && e.vel<=127 &&
    draft.grid_16[e.slot]?.some(hit=>hit.v===e.v)!==e.add && !!draft.grid_16[e.slot]):[];
  function remember(remove=false){
    const data=Object.entries(read()).filter(([key])=>key!==id).slice(-49);
    if(!remove)data.push([id,edits]);
    try{
      localStorage.setItem(storage,JSON.stringify(Object.fromEntries(data)));
      setMessage(remove?"已移除此節奏規則":"已記住相同十六分格的修法");
    }catch{setMessage("本機無法儲存")}
  }
  return <div className="flex gap-2 flex-wrap text-xs items-center">
    {edits.length>0 && <button className="tool" onClick={()=>remember()}>本機記住這次修法</button>}
    {pending.map((e,i)=><button className="tool" key={i} onClick={()=>{
      const next=structuredClone(draft);
      const slot=next.grid_16[e.slot];
      next.grid_16[e.slot]=e.add?[...slot,{v:e.v,vel:e.vel}]:slot.filter(h=>h.v!==e.v);
      commit(next);
    }}>採用建議 · 格 {e.slot+1} {e.add?"加":"移除"} {e.v}</button>)}
    {remembered && <button className="tool" onClick={()=>remember(true)}>忘記此規則</button>}
    <span>{message}</span>
  </div>
}
