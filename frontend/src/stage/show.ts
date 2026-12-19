import {sha256} from "@noble/hashes/sha256";
import {bytesToHex} from "@noble/hashes/utils";
import {checkSystems, exportFailed, fetchRenderSystems, fetchScore} from "../api/client";
import type {RenderSystemItem} from "../types/score";
import reader from "./reader.js?raw";
import styles from "./reader.css?raw";

export type Cue = {start:number;name:string;meter:string;groups:string;locked:boolean;free:boolean;note:string};
export type Song = {
  id:string;title:string;revision:string;bpm:number;count:string;start:number;countIn:number;
  tempo?:{bar:number;label:string}[];
  bars:number;lead:number;ending:string;resume:string;cues:Cue[];rows:RenderSystemItem[];
};
export type Release = {html:string;hash:string;size:number;date:string;label:string};
const utf8=new TextEncoder();
const hash=(s:string)=>bytesToHex(sha256(utf8.encode(s)));
const esc=(s:string)=>s.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");

export async function readSong(id:string):Promise<Song>{
  const [score,sys]=await Promise.all([fetchScore(id),fetchRenderSystems(id,"two")]);
  checkSystems(score,sys,true);
  if(exportFailed(score)) throw Error("需先完成匯出與重繪");
  const {title,time_signature:meter,primary_bpm}=score.meta;
  const cues:Cue[]=score.sections.map(s=>({
    name:s.name,start:s.start_bar,meter,groups:meter==="6/8"?"3+3":meter.split("/")[0],
    locked:false,free:false,note:[s.feel,s.note].filter(Boolean).join(" · "),
  }));
  if(cues[0]?.start!==1) cues.unshift({name:"前奏",start:1,meter,groups:meter.split("/")[0],locked:false,free:false,note:""});
  for(const b of score.bars){
    if(b.cue){
      const cue=cues.filter(c=>c.start<=b.bar).at(-1);
      if(cue)cue.note+=" · "+b.bar+" "+b.cue;
    }
  }
  const tempo=score.bars.flatMap(b=>{
    const m=b.tempo_mark;
    if (!m || m.kind==="start") return [];
    const name={step:"變速",rit:"漸慢",accel:"漸快",return:"回原速"}[m.kind];
    return [{bar:b.bar,label:(m.source==="review"?"待覆核 · ":"")+"#"+b.bar+" 第"+m.beat+"拍 "+name+" "+Math.round(m.bpm)+" BPM"}];
  });
  return {id,title,tempo,revision:hash(JSON.stringify(score)),bpm:Math.round(score.bars[0]?.tempo_mark?.bpm??primary_bpm),count:"鼓手",start:1,
          countIn:0,bars:score.bars.length,lead:score.bars[0]?.start_sec??0,ending:"",resume:"",cues,rows:sys.systems};
}

function renderSong(song:Song){
  const {bars,cues,rows}=song;
  if(!bars || !Number.isInteger(song.start) || song.start<1 || song.start>bars ||
      !(song.bpm>=20 && song.bpm<=400) || !song.count.trim() || !song.ending.trim() || !song.resume.trim())
    throw Error(song.title+" 請確認速度、起點、誰數拍、接回方式及結尾");
  const covered=new Set<number>();
  for(const row of rows){
    if(!row.svg.trim().startsWith("<svg") || !row.svg.trim().endsWith("</svg>")) throw Error("向量譜損壞");
    const xml=new DOMParser().parseFromString(row.svg,"image/svg+xml");
    if(xml.querySelector("parsererror,script,foreignObject,image"))throw Error("譜行格式錯誤");
    for(const box of row.bars) for(let n=box.bar;n<=Math.min(bars,box.bar_end);n++) covered.add(n);
  }
  for(let n=1;n<=bars;n++) if(!covered.has(n))throw Error(song.title+" 缺第 "+n+" 小節");
  let entry=0;
  const pages=cues.map((c,i)=>{
    const end=(cues[i+1]?.start??bars+1)-1;
    if(!Number.isInteger(c.start)||end<c.start||c.start<1||end>bars||(!i && c.start!==1)||!c.name.trim())
      throw Error("請依序設定段落與起點");
    if(song.start>=c.start) entry=i;
    const groups=c.groups.split("+").map(Number);
    if(!c.free && (!/^\d+\/(4|8)$/.test(c.meter)||!groups.every(g=>Number.isInteger(g)&&g>0)||
       groups.reduce((a,b)=>a+b,0)!==Number(c.meter.split("/")[0]))) throw Error(c.name+" 的拍組與拍號不符");
    const staff=rows.filter(r=>r.bars.some(b=>b.bar<=end && b.bar_end>=c.start)).map(r=>
      (song.tempo??[]).filter(m=>r.bars.some(b=>b.bar<=Math.max(1,m.bar-2) && b.bar_end>=Math.max(1,m.bar-2)))
        .map(m=>'<p style="color:#fde68a">即將變速 · '+esc(m.label)+'</p>').join("")+
      '<img alt="譜行 '+(r.index+1)+'" src="data:image/svg+xml;charset=utf-8,'+encodeURIComponent(r.svg)+'">').join("");
    return `<section data-name="${esc(c.name)}"><h2>${esc(c.name)} · ${c.start}–${end}（${end-c.start+1} 節）</h2>
     <p>${c.free?"自由速度":esc(c.meter)+" · "+esc(c.groups)} · ${c.locked?"第一拍已確認":"手動進拍"}　${esc(c.note)}</p>${staff}</section>`;
  }).join("");
  return `<article data-name="${esc(song.title)}" data-start="${entry}">
    <h1>${esc(song.title)} · ♩ ${Math.round(song.bpm)}</h1><p>${esc(song.count)}數拍 · 預備 ${song.countIn} 節 · 起點 #${song.start} · 前導 ${song.lead.toFixed(3)}s</p>
    <p>接回 ${esc(song.resume)}　結尾 ${esc(song.ending)}</p>${pages}
    <small>核准譜 ${song.revision.slice(0,12)} · 手動提示拍號不改寫原譜</small></article>`;
}

export function freezeShow(songs:Song[], label:string):Release{
  if(!label.trim()||!songs.length) throw Error("請填入演出版本名稱並選曲");
  const date=new Date().toISOString();
  const content=songs.map(renderSong).join("");
  const manifest=songs.map(({rows,...data})=>({...data,assets:rows.map(r=>({size:utf8.encode(r.svg).length,sha256:hash(r.svg)}))}));
  const html=`<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
  <title>${esc(label)} · DrumForge</title><style>${styles}</style></head><body>
  <small>${esc(label)} · ${date} · 鼓手核准 · 看譜限定</small>
  <div id="panel" hidden><nav><button id="lock">解鎖選曲</button>
  <select id="song" aria-label="演出曲目">${songs.map((s,i)=>`<option value="${i}">${i+1} ${esc(s.title)}</option>`).join("")}</select>
  <button id="previous">上段</button><button id="forward">下段</button><button id="hold">停留</button>
  <select id="part" aria-label="預選下一段"></select><button id="ending">預選結尾</button><button id="execute">確認轉段</button><button id="stop">停止</button></nav>
  <div id="cue"></div><div id="next"></div></div>
  ${content}<script type="application/json" id="manifest">${JSON.stringify(manifest).replaceAll("<","\\u003c")}</script>
  <script>${reader}</script></body></html>`;
  const size=utf8.encode(html).length;
  if(size>64*1024*1024)throw Error("清單超過 64 MiB，請拆成上下半場");
  return {html,hash:hash(html),size,date,label};
}

export function verified(show:Release) {
  return show.size===utf8.encode(show.html).length && show.hash===hash(show.html);
}

function database():Promise<IDBDatabase>{
  return new Promise((resolve,reject)=>{
    const req=indexedDB.open("drumforge-shows",1);
    req.onupgradeneeded=()=>req.result.createObjectStore("shows",{keyPath:"date"});
    req.onerror=()=>reject(req.error);
    req.onsuccess=()=>resolve(req.result);
  });
}
export async function historyList():Promise<Release[]>{
  const db=await database();
  try {
    return await new Promise<Release[]>((resolve,reject)=>{
      const req=db.transaction("shows").objectStore("shows").getAll();
      req.onsuccess=()=>resolve(req.result.filter(verified).reverse());
      req.onerror=()=>reject(req.error);
    });
  } finally{db.close()}
}
export async function storeShow(show:Release){
  if(!verified(show))throw Error("清單校驗失敗");
  const space=await navigator.storage?.estimate?.();
  if(space?.quota && space.quota-(space.usage??0)<show.size*3) throw Error("可用空間不足，保留上次核准版");
  const db=await database();
  try{
    await new Promise<void>((resolve,reject)=>{
      const tx=db.transaction("shows","readwrite");
      tx.objectStore("shows").add(show);
      tx.oncomplete=()=>resolve();
      tx.onabort=()=>reject(tx.error);
    });
  }finally{db.close()}
  const saved=await historyList();
  if(!saved.some(s=>s.hash===show.hash))throw Error("回讀核對失敗，請使用舊版");
  return saved;
}
export async function installReader(show:Release){
  if(!verified(show) || !isSecureContext || !navigator.serviceWorker || !window.caches)
    throw Error("需安全連線與離線儲存支援，請改下載獨立譜");
  const reg=await navigator.serviceWorker.register("/stage/sw.js",{scope:"/stage/"});
  for(let i=0;i<100 && reg.active?.state!=="activated";i++) await new Promise(r=>setTimeout(r,100));
  if(reg.active?.state!=="activated") throw Error("離線程式未就緒");
  const cache=await caches.open("drumforge-stage-v1");
  const old=await cache.match("/stage/current");
  if(old && hash(await old.clone().text())===old.headers.get("X-Show-Hash")){
    if(old.headers.get("X-Show-Hash")===show.hash) return;
    await cache.put("/stage/backup",old);
  }
  const response=new Response(show.html,{headers:{"Content-Type":"text/html;charset=utf-8","X-Show-Hash":show.hash}});
  await cache.put("/stage/current",response);
  const check=await cache.match("/stage/current");
  if(!check || hash(await check.text())!==show.hash) throw Error("安裝後校驗失敗");
}
