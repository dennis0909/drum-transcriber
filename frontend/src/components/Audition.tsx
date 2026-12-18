import {useEffect, useRef, useState} from "react";
import {auditionBuffer} from "../demo/demoAudio";
import {mediaUrl, DEMO_MODE} from "../api/client";
import type {BarData} from "../types/score";

export function Audition({draft, saved, songId, kit}:{draft:BarData; saved:BarData; songId:string; kit:string}) {
  const [label,setLabel]=useState("");
  const dispose=useRef(()=>{});
  const current=useRef(draft);
  current.current=draft;
  function stop() {
    dispose.current();
    dispose.current=()=>{};
    setLabel("");
  }
  useEffect(()=>{
    window.addEventListener("drum:transport",stop);
    return ()=>{window.removeEventListener("drum:transport",stop);dispose.current()};
  },[]);
  function listen(mode:"草稿"|"已存"|"原鼓") {
    stop();
    window.dispatchEvent(new Event("drum:pause"));
    setLabel(mode);
    let live=true;
    const fail=()=>{ if(live){stop();setLabel("無法試聽，請重試")} };
    if(mode==="原鼓"){
      const a=new Audio(mediaUrl(songId,"drums"));
      let frame=0;
      const follow=()=>{
        if(!live) return;
        if(a.currentTime>=saved.end_sec || a.ended) return stop();
        frame=requestAnimationFrame(follow);
      };
      dispose.current=()=>{live=false;cancelAnimationFrame(frame);a.pause();a.removeAttribute("src");a.load()};
      a.currentTime=saved.start_sec;
      a.play().then(follow).catch(fail);
      return;
    }
    const ctx=new AudioContext();
    let timer=0;
    dispose.current=()=>{live=false;window.clearTimeout(timer);void ctx.close()};
    let at=0;
    function next(){
      if(!live) return;
      const bar=mode==="草稿"?current.current:saved;
      const src=ctx.createBufferSource();
      src.buffer=auditionBuffer(ctx,bar,kit);
      src.connect(ctx.destination);
      at=Math.max(ctx.currentTime+.015,at);
      src.start(at);
      at+=src.buffer.duration;
      timer=window.setTimeout(next,Math.max(20,(at-ctx.currentTime-.07)*1000));
    }
    ctx.resume().then(next).catch(fail);
  }
  return <div className="flex gap-2 items-center flex-wrap text-xs p-2 bg-slate-900">
    <button className="tool" onClick={()=>listen("草稿")}>草稿循環</button>
    <button className="tool" onClick={()=>listen("已存")}>已存對照</button>
    <button className="tool" onClick={()=>listen("原鼓")}>{DEMO_MODE?"示範鼓軌":"原鼓對照"}</button>
    <button className="tool text-rose-300" onClick={()=>{stop();window.dispatchEvent(new Event("drum:pause"))}}>停止試聽</button>
    <span role="status">{label || "單節合成預聽"}</span>
  </div>;
}
