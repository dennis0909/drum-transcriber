import {useEffect,useRef,useState} from "react";
import {freezeShow, historyList, installReader, readSong, storeShow, verified, type Release, type Song} from "./show";
import {routeSelfTest} from "./routing";
import type {SongSummary} from "../types/score";
import {DEMO_MODE} from "../api/client";

function openFile(r:Release, download=false){
  if(!verified(r))return;
  const url=URL.createObjectURL(new Blob([r.html],{type:"text/html;charset=utf-8"}));
  const link=document.createElement("a");
  link.href=url; link.rel="noopener";
  if(download) link.download="DrumForge-"+r.hash.slice(0,10)+".html";
  else link.target="_blank";
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),60000);
}

export function StagePanel({available,current,dirty,close}:{available:SongSummary[];current:string;dirty:boolean;close:()=>void}){
  const ref=useRef<HTMLDialogElement>(null);
  const [ids,setIds]=useState([current]);
  const [songs,setSongs]=useState<Song[]>([]);
  const [history,setHistory]=useState<Release[]>([]);
  const [busy,setBusy]=useState(false);
  const [label,setLabel]=useState("");
  const [status,setStatus]=useState("");
  const [ok,setOk]=useState(false);
  const [offline,setOffline]=useState(false);
  const [preview,setPreview]=useState<Release>();
  const [simulation,simulate]=useState("");
  useEffect(()=>{
    const d=ref.current!;
    d.showModal();
    window.dispatchEvent(new Event("drum:pause"));
    window.dispatchEvent(new Event("drum:transport"));
    void historyList().then(setHistory).catch(()=>setStatus("本機儲存無法讀取，請使用備援檔。"));
    return ()=>d.close();
  },[]);
  async function run(fn:()=>Promise<void>){
    setBusy(true);setStatus("驗證中…");
    try{await fn()}catch(e){setStatus(e instanceof Error?e.message:"操作失敗，保留已核准版本")}
    finally{setBusy(false)}
  }
  function reset(){setPreview(undefined);setOk(false)}
  function edit(i:number,patch:Partial<Song>){setSongs(songs.map((s,k)=>i===k?{...s,...patch}:s));reset()}
  function change(list:string[]){setIds(list);setSongs([]);reset()}
  async function prepare(){
    const next:Song[]=[];
    for(const id of ids)next.push(await readSong(id));
    setSongs(next);reset();setStatus("已固定譜面快照，請逐曲確認。修改過工作譜時請重新讀取。");
  }
  async function approve(){
    if(!preview || !ok)return;
    for(const s of songs){
      if((await readSong(s.id)).revision!==s.revision)throw Error("譜面已更動，請重新讀取。");
    }
    setHistory(await storeShow(preview));
    setStatus("已在此裝置核准。另下載備援，並試開離線入口。");
    reset();
  }
  return <dialog aria-label="演出清單" ref={ref} aria-modal="true" className="show-dialog" onCancel={e=>{e.preventDefault();if(!busy)close()}}>
    <header><div><small>DRUMFORGE　/　LIVE</small><h2>演出清單</h2></div><button disabled={busy} className="tool" onClick={close}>返回練習</button></header>
    <p>僅手動看譜。演出不帶入慢速、Solo、循環或混音。請勿在公開裝置保存曲譜。</p>
    <p role="status">{status}</p>
    <fieldset disabled={busy}>
      {history.length>0 && <section><h3>已核准版本 · 僅此瀏覽器</h3>
        {history.map(r=><div className="show-line" key={r.date}>
          <strong>{r.label}</strong><small>{new Date(r.date).toLocaleString()} · {Math.ceil(r.size/1024)} KB · {r.hash.slice(0,10)}</small>
          <button className="tool" onClick={()=>openFile(r)}>開啟</button>
          <button className="tool" onClick={()=>openFile(r,true)}>下載備援譜</button>
          <button className="tool" onClick={()=>void run(async()=>{
            await installReader(r);setOffline(true);setStatus("離線入口已校驗，請另開並在飛航模式重測。");
          })}>設為離線版</button>
        </div>)}
        {offline && <a className="tool" target="_blank" rel="noreferrer" href="/stage/reader.html">開啟離線入口</a>}
      </section>}
      <section><h3>1　排歌序</h3>
        {dirty && <p>請先返回練習，儲存尚未提交的小節。</p>}
        {DEMO_MODE && <p>Demo 的向量譜無法套用草稿，僅允許預覽。</p>}
        <input value={label} aria-label="演出版本名稱" placeholder="演出版本名稱，例如安可 B" onChange={e=>{setLabel(e.target.value);reset()}}/>
        <select aria-label="加入演出曲目" value="" onChange={e=>change([...ids,e.target.value])}>
          <option value="" disabled>加入曲目</option>
          {available.map(s=><option key={s.id} value={s.id}>{s.title}</option>)}
        </select>
        {ids.map((id,i)=><div key={i} className="show-line">
          <span>{i+1}. {available.find(s=>s.id===id)?.title}</span>
          <button className="tool" disabled={!i} onClick={()=>{const next=[...ids];[next[i],next[i-1]]=[next[i-1],next[i]];change(next)}}>上移</button>
          <button className="tool" onClick={()=>change(ids.filter((_,j)=>i!==j))}>移出</button>
        </div>)}
        <button className="tool" disabled={dirty||!ids.length} onClick={()=>void run(prepare)}>讀取演出譜面</button>
      </section>
      {songs.map((s,i)=><section key={i}>
        <h3>{i+1}　{s.title}</h3><small>共 {s.bars} 小節 · {s.revision.slice(0,12)}</small>
        <div className="show-line">
          <label>演出 BPM<input type="number" step={1} value={Math.round(s.bpm)} onChange={e=>edit(i,{bpm:Math.round(+e.target.value)})}/></label>
          <label>起始小節<input type="number" value={s.start} onChange={e=>edit(i,{start:+e.target.value})}/></label>
          <label>誰數拍<input value={s.count} onChange={e=>edit(i,{count:e.target.value})}/></label>
          <label>預備小節<select value={s.countIn} onChange={e=>edit(i,{countIn:+e.target.value})}>{[0,1,2,4].map(n=><option key={n}>{n}</option>)}</select></label>
        </div>
        <label>故障接回<input placeholder="例如由主唱數四拍回副歌" value={s.resume} onChange={e=>edit(i,{resume:e.target.value})}/></label>
        <label>結尾<input placeholder="例如齊奏三次後收鈸" value={s.ending} onChange={e=>edit(i,{ending:e.target.value})}/></label>
        <details><summary>逐段提示、拍組與第一拍</summary>
          <p>只變更提示，不改原譜。6/8 可填 3+3。插入 2/4 時在原譜相應小節新增分段。</p>
          {s.cues.map((c,j)=>{
            const cue=(patch:Partial<typeof c>)=>edit(i,{cues:s.cues.map((old,k)=>j===k?{...old,...patch}:old)});
            return <div key={j} className="show-line">
              <label>起點<input type="number" value={c.start} onChange={e=>cue({start:+e.target.value})}/></label>
              <label>段名<input value={c.name} onChange={e=>cue({name:e.target.value})}/></label>
              <label>拍號<input value={c.meter} onChange={e=>cue({meter:e.target.value})}/></label>
              <label>拍組<input value={c.groups} onChange={e=>cue({groups:e.target.value})}/></label>
              <label><input type="checkbox" checked={c.locked} onChange={e=>cue({locked:e.target.checked})}/>第一拍確認</label>
              <label><input type="checkbox" checked={c.free} onChange={e=>cue({free:e.target.checked})}/>自由速度</label>
              <label>律動／齊奏／停拍<input value={c.note} onChange={e=>cue({note:e.target.value})}/></label>
              <button className="tool" onClick={()=>edit(i,{cues:[...s.cues.slice(0,j+1),{...c,start:c.start+1,name:"插段",note:"",locked:false},...s.cues.slice(j+1)]})}>加分段</button>
              {j>0 && <button className="tool" onClick={()=>edit(i,{cues:s.cues.filter((_,k)=>k!==j)})}>移除分段</button>}
            </div>
          })}
        </details>
      </section>)}
      {!!songs.length && <section><h3>2　核對備援譜</h3>
        <button className="tool" onClick={()=>void run(async()=>{
          const show=freezeShow(songs,label);setPreview(show);setStatus("請確認所有譜行、提示與順序。");
        })}>建立預覽</button>
        {preview && <><iframe sandbox="" title="靜態演出譜預覽" srcDoc={preview.html}/>
          <label><input type="checkbox" checked={ok} onChange={e=>setOk(e.target.checked)}/>已逐曲核對譜面、提示及結尾</label>
          <button disabled={!ok||DEMO_MODE} className="tool" onClick={()=>void run(approve)}>核准並保存此版本</button></>}
      </section>}
      <section><h3>現場音訊鎖定 · iPhone / iPad</h3>
        <p>請先在外接介面與控台逐路錄回。預定 1/2 伴奏、3 Click、4 口令。未完成真人彩排前，由獨立播放器送音。</p>
        <button className="tool" onClick={()=>simulate(routeSelfTest()?"模擬通過 · 無實體訊號":"模擬失敗")}>模擬四路與拔線</button> {simulation}
      </section>
    </fieldset>
  </dialog>
}
