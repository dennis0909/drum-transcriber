import { useState } from "react";
import type { BarData, LoopRange, ScoreDocument, TempoEdit } from "../types/score";
import { findBarIndexAt, usePlaybackSelector } from "../hooks/playbackClock";

const names = {start:"起速",step:"變速",accel:"漸快",rit:"漸慢",return:"回原速",hide:"隱藏標記"};
const round = Math.round;

// Keep display tempo independent of the exact beat clock. A review flag
// cannot start a new section. A manual edit only retimes its own measure.
export function displayTempos(bars:BarData[], primary:number) {
  let level = primary, ramp = false;
  return bars.map(bar => {
    const m = bar.tempo_mark;
    const before = level;
    if (m?.source === "manual") {
      return {before, bpm:m.bpm, at:bar.beat_times[m.beat-1]};
    }
    if (m?.source === "auto") {
      ramp = m.kind === "accel" || m.kind === "rit";
      if (!ramp) level = m.bpm;
    }
    return {before, bpm:ramp ? bar.local_bpm : level,
      at:m?.source === "auto" ? bar.beat_times[m.beat-1] : bar.start_sec};
  });
}

export function beatBpm(bar:BarData, sec:number, factor=60) {
  let k=0;
  while (k+1<bar.beat_times.length && bar.beat_times[k+1]<=sec) k++;
  return factor / ((bar.beat_times[k+1] ?? bar.end_sec)-bar.beat_times[k]);
}

export function TempoCue({score,rate,loop}:{
  score:ScoreDocument;rate:number;loop:LoopRange|null;
}) {
  const cue = usePlaybackSelector(sec=>{
    const i = Math.max(0,findBarIndexAt(score.bars,sec));
    if (sec >= (score.bars.at(-1)?.end_sec ?? 0)) return "";
    const cues:string[]=[];
    for (let j=i; j<=i+2; j++) {
      const bar = score.bars[j], m = bar?.tempo_mark;
      if (!m || m.kind==="start") continue;
      const at = bar.beat_times[m.beat-1];
      if (loop && (at>=loop.endSec || at<loop.startSec)) continue;
      const when = j===i ? (sec>=at ? "現在" : "本節") : (j-i)+" 小節後";
      cues.push(when+" · #"+bar.bar+" 第"+m.beat+"拍　"+
        (m.source==="review"?"待覆核 · ":"")+names[m.kind]+" "+round(m.bpm*rate)+" BPM");
    }
    return cues.join("　/　");
  });
  return cue ? <div role="status" data-tempo-cue className="bg-amber-950 text-amber-100 text-center text-xs font-bold tabular-nums px-1 py-1">{cue}</div> : null;
}

// Mirror the server's fixed boundary calculation solely for local draft audition.
// The save request still contains the server-issued beat times.
function preview(bar:BarData, edit:TempoEdit|null, factor:number) {
  const times = bar.original_beats ?? bar.beat_times;
  if (!edit?.bpm || edit.kind==="hide") return times;
  const k=edit.beat-1, goal=factor/edit.bpm;
  const spans=times.map((t,i)=>(times[i+1]??bar.end_sec)-t);
  const total=bar.end_sec-bar.start_sec;
  if (edit.kind==="rit" || edit.kind==="accel") {
    const count=spans.length-k, first=2*(bar.end_sec-times[k])/count-goal;
    if (count<2 || (goal-first)*(edit.kind==="rit"?1:-1)<=0) return null;
    for (let i=k;i<spans.length;i++) spans[i]=first+(goal-first)*(i-k)/(count-1);
  } else {
    if (spans.length<=1) return null;
    const ratio=(total-goal)/(total-spans[k]);
    spans.forEach((d,i)=>spans[i]=i===k?goal:d*ratio);
  }
  if (spans.some(d=>!(d>=factor/400 && d<=factor/20))) return null;
  return times.map((_,i)=>bar.start_sec+spans.slice(0,i).reduce((a,b)=>a+b,0));
}

export function tempoDraft(draft:BarData, factor:number) {
  return {...draft, beat_times:preview(draft,draft.tempo_edit??null,factor)??draft.beat_times};
}

type Choice = TempoEdit["kind"]|"auto";
export function TempoEditor({bar,commit,saving,factor}:{
  bar:BarData;commit:(next:BarData)=>void;saving:boolean;factor:number;
}) {
  const [kind,setKind] = useState<Choice>(bar.tempo_edit?.kind??"auto");
  const [beat,setBeat] = useState(bar.tempo_edit?.beat??bar.tempo_mark?.beat??1);
  const [value,setValue] = useState(bar.tempo_edit?.bpm ? String(round(bar.tempo_edit.bpm)) : "");
  const mark=bar.tempo_mark;
  const manual=kind!=="auto" && kind!=="hide", ramp=kind==="rit" || kind==="accel";
  const bpm=manual && value!=="" ? Number(value) : null;
  const edit = kind==="auto"?null:{kind,beat,bpm};
  const proposed = preview(bar,edit,factor);
  const valid = proposed && (bpm===null || (bpm>=20 && bpm<=400)) && (!ramp || (bpm && beat<bar.beat_times.length));
  const changed = JSON.stringify(edit)!==JSON.stringify(bar.tempo_edit??null);
  return <details className="rounded-xl border border-sky-900 bg-slate-950 text-slate-200 text-sm p-2">
    <summary className="cursor-pointer py-2 text-sky-200">變速標記 · {bar.tempo_edit?names[bar.tempo_edit.kind]:mark?
      (mark.source==="review"?"待覆核 · ":"")+names[mark.kind]+" "+round(mark.bpm)+" BPM":"自動偵測"}</summary>
    <fieldset disabled={saving} className="flex flex-wrap items-center gap-2 mt-1">
      <select className="tool min-h-11" aria-label="變速類型" value={kind} onChange={e=>setKind(e.target.value as Choice)}>
        <option value="auto">還原自動偵測</option><option value="step">變速</option>
        <option value="accel">漸快 accel.</option><option value="rit">漸慢 rit.</option>
        <option value="return">回原速 a tempo</option><option value="hide">隱藏標記</option>
      </select>
      {manual && <>
        <select className="tool min-h-11" aria-label="變速起拍" value={beat} onChange={e=>setBeat(Number(e.target.value))}>
          {bar.beat_times.map((_,k)=><option key={k} value={k+1}>第 {k+1} 拍</option>)}
        </select>
        <label>{ramp?"末拍":"該拍"} BPM <input className="w-24 min-h-11 bg-slate-800 rounded px-2"
          aria-label="目標 BPM" type="number" inputMode="numeric" min="20" max="400" step="1"
          value={value} placeholder={ramp?"必填":"原拍距"} onChange={e=>setValue(e.target.value === "" ? "" : String(round(Number(e.target.value))))}/></label>
      </>}
      <button type="button" className="tool min-h-11" disabled={!valid || !changed} onClick={()=>commit({...bar,tempo_edit:edit})}>套用變速至草稿</button>
    </fieldset>
    <p className="text-xs mt-2 leading-relaxed">固定小節首尾。{ramp?"從起拍漸變到末拍，至少兩拍。":"留空只標示原拍距。指定一拍速度會等比例調整本小節其餘拍。"}套用後試聽，儲存才更新譜與匯出。</p>
    {valid && proposed ? <p className="mt-1 text-xs text-sky-200">逐拍 BPM　{proposed.map((t,k)=>round(factor/((proposed[k+1]??bar.end_sec)-t))).join(" · ")}</p>
      : <p role="alert" className="text-xs text-amber-300">請確認起拍、漸變方向與速度，每拍需在 20–400 BPM。</p>}
  </details>;
}
