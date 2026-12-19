import {createContext,useContext,useEffect,useRef,useState,type ReactNode} from "react";
import type {SongSummary,PlaylistItem} from "../types/score";
import {download,entries,installShell,offline,removeCopy,type Entry} from "./storage";

const mb=(bytes:number)=>(bytes/1048576).toFixed(1)+" MB";
const Context=createContext<{
  copies:Entry[];busy:boolean;activeId:string|null;version?:string|null;start:(songs:SongSummary[])=>void;manage:()=>void
}|null>(null);

export function Downloads({children,playlists,activeId,version,dirty}:{children:ReactNode;playlists:PlaylistItem[];activeId:string|null;version?:string|null;dirty:boolean}){
  const [copies,setCopies]=useState<Entry[]>([]);
  const [status,setStatus]=useState("");
  const [busy,setBusy]=useState(false);
  const [space,setSpace]=useState("");
  const dialog=useRef<HTMLDialogElement>(null);
  const running=useRef<AbortController|null>(null);
  async function refresh(){
    try {
      setCopies(await entries());
      const usage=await navigator.storage?.estimate?.();
      if(usage?.quota) setSpace("網站剩餘約 "+mb(Math.max(0,usage.quota-(usage.usage??0))));
    } catch {setStatus("無法讀取此瀏覽器的離線儲存空間。")}
  }
  useEffect(()=>{
    if(import.meta.env.VITE_DEMO_MODE!=="true") void refresh();
  },[]);
  function manage(){
    void refresh();
    if(!dialog.current?.open) dialog.current?.showModal();
  }
  async function start(songs:SongSummary[]){
    if(running.current || !songs.length) return;
    manage();
    if(dirty && songs.some(s=>s.id===activeId)){
      setStatus("請先儲存這首歌的修改並完成匯出。");
      return;
    }
    const controller=new AbortController();
    running.current=controller;
    setBusy(true);
    setStatus("準備離線程式…");
    let done=0;
    try {
      await installShell(controller.signal);
      for(const song of songs){
        const report=(text:string)=>setStatus(`${done+1}/${songs.length} · ${song.title} · ${text}`);
        report("核對鼓譜");
        await download(song,playlists,controller.signal,report);
        done++;
        await refresh();
      }
      setStatus(`已下載 ${done} 首。請開啟離線練習，再用飛航模式試播。`);
    } catch(e){
      const message=controller.signal.aborted?"已取消":e instanceof TypeError?"網路中斷或無法連線，請重試。":e instanceof DOMException && e.name==="QuotaExceededError"?
        "空間不足，請移除不需要的副本。":e instanceof Error?e.message:"下載失敗";
      setStatus(`${message} 已完成 ${done}/${songs.length} 首，未完成的曲目保留原副本。`);
    } finally {running.current=null;setBusy(false)}
  }
  async function remove(entry:Entry){
    if(!window.confirm("只移除此裝置的「"+entry.song.title+"」離線副本？Mac 曲庫將保留。")) return;
    try{
      await removeCopy(entry.song.id);
      if(offline) window.location.reload();
      else {setStatus("已移除此裝置的副本。");await refresh()}
    }catch{setStatus("移除失敗，請重試。")}
  }
  return <Context.Provider value={{copies,busy,start,manage,activeId,version}}>
    {children}
    <dialog className="show-dialog" ref={dialog} aria-label="離線下載管理">
      <header><h2>離線下載</h2><button className="tool min-h-11" onClick={()=>dialog.current?.close()}>關閉</button></header>
      <p>{copies.length} 首 · {mb(copies.reduce((n,c)=>n+c.bytes,0))}　{space}</p>
      {!offline && <p>下載已儲存的鼓譜、原曲及現有分軌。請保持此頁開啟，完成後將「離線練習」加入書籤。</p>}
      <p>僅存於此裝置的目前瀏覽器。請勿使用共用裝置。清除網站資料或裝置空間不足時，副本可能被移除。</p>
      <p role="status" className="text-emerald-300">{status}</p>
      {busy ? <button className="tool min-h-11" onClick={()=>running.current?.abort()}>取消下載</button>
        : !offline && !!copies.length && <a className="tool inline-flex items-center min-h-11" href="/offline/" target="_blank" rel="noreferrer">開啟離線練習</a>}
      {copies.map(c=><section key={c.song.id}>
        <strong>{c.song.title}</strong>
        <div className="show-line"><span>{mb(c.bytes)} · {new Date(c.saved).toLocaleDateString()}</span>
          <button className="tool min-h-11" disabled={busy} onClick={()=>void remove(c)}>移除離線副本</button>
        </div></section>)}
    </dialog>
  </Context.Provider>
}

export function DownloadButton({song,list}:{song?:SongSummary;list?:SongSummary[]}){
  const ctx=useContext(Context);
  if(!ctx) return null;
  const entry=ctx.copies.find(c=>c.song.id===song?.id);
  const stale=entry && (ctx.activeId===song?.id && ctx.version
    ? ctx.version!==entry.version : entry.song.updated_at!==song?.updated_at);
  return <button className="tool min-h-11 text-xs text-emerald-300" disabled={ctx.busy && !!(list||song)}
    onClick={e=>{e.stopPropagation();if(song)ctx.start([song]);else if(list)ctx.start(list);else ctx.manage()}}>
    {list?"下載整份清單":song?entry?stale?"新版可下載":"✓ 更新副本":"↓ 離線下載":ctx.busy?"查看下載進度":"離線曲庫 · "+ctx.copies.length}
  </button>
}
