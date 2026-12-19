import type {LibraryState, SongSummary, ScoreDocument, WaveformData, RenderSystemsPayload} from "../types/score";

export const offline = globalThis.location?.pathname === "/offline/" && import.meta.env.VITE_DEMO_MODE !== "true";
export type Entry = {song:SongSummary; bytes:number; version:string; saved:number};
interface Pack {
  score:ScoreDocument; waveform:WaveformData; layouts:Record<string,RenderSystemsPayload>;
  audio:Record<string,Blob>; instruments:boolean;
}

let db:Promise<IDBDatabase> | undefined;
function database() {
  return db ??= new Promise<IDBDatabase>((resolve,reject)=>{
    const req=indexedDB.open("df-practice",1);
    req.onupgradeneeded=()=>{
      for(const name of ["index","packs","lists"]) req.result.createObjectStore(name);
    };
    req.onerror=()=>reject(req.error);
    req.onsuccess=()=>resolve(req.result);
  });
}
async function read<T>(store:string,id?:string):Promise<T> {
  const table=(await database()).transaction(store).objectStore(store);
  return new Promise((resolve,reject)=>{
    const req=id===undefined ? table.getAll() : table.get(id);
    req.onsuccess=()=>resolve(req.result);
    req.onerror=()=>reject(req.error);
  });
}
export const entries=()=>read<Entry[]>("index");
export async function offlineLibrary():Promise<LibraryState>{
  const songs=await entries();
  const ids=new Set(songs.map(e=>e.song.id));
  const lists=await read<LibraryState["playlists"]>("lists");
  return {song_order:[...ids],playlists:lists.map(p=>({...p,song_ids:p.song_ids.filter(id=>ids.has(id))})).filter(p=>p.song_ids.length)};
}

// Commit only a complete revision. Quota errors and cancelled refreshes leave the old copy intact.
async function write(id:string, data?:{entry:Entry;pack:Pack;lists:LibraryState["playlists"]}){
  const tx=(await database()).transaction(["index","packs","lists"],"readwrite");
  return new Promise<void>((resolve,reject)=>{
    tx.oncomplete=()=>resolve();
    tx.onabort=()=>reject(tx.error);
    try {
      if(data){
        tx.objectStore("packs").put(data.pack,id);
        tx.objectStore("index").put(data.entry,id);
        const lists=tx.objectStore("lists");
        lists.clear();
        const ids=tx.objectStore("index").getAllKeys();
        ids.onsuccess=()=>{
          const saved=new Set(ids.result);
          for(const list of data.lists){
            const song_ids=list.song_ids.filter(key=>saved.has(key));
            if(song_ids.length) lists.put({...list,song_ids},list.id);
          }
        };
      } else {
        tx.objectStore("index").delete(id);
        tx.objectStore("packs").delete(id);
        const cursor=tx.objectStore("lists").openCursor();
        cursor.onsuccess=()=>{
          const row=cursor.result;
          if(!row) return;
          const song_ids=row.value.song_ids.filter((key:string)=>key!==id);
          if(song_ids.length) row.update({...row.value,song_ids});
          else row.delete();
          row.continue();
        };
      }
    } catch(error){tx.abort(); reject(error)}
  });
}
export const removeCopy=(id:string)=>write(id);

export async function installShell(signal:AbortSignal){
  if(!isSecureContext || !navigator.serviceWorker || !window.caches || !window.indexedDB)
    throw Error("請用 HTTPS 或本機 localhost 開啟，並允許網站儲存資料。");
  const reg=await navigator.serviceWorker.register("/practice-sw.js",{scope:"/"});
  // Wait for this origin's worker without hanging the download UI.
  await new Promise<void>((resolve,reject)=>{
    const timer=setTimeout(()=>reject(Error("離線程式啟動逾時，請重試。")),15000);
    navigator.serviceWorker.ready.then(()=>{clearTimeout(timer);resolve()},reject);
    signal.addEventListener("abort",()=>{clearTimeout(timer);reject(signal.reason)},{once:true});
  });
  if(!reg.active) throw Error("離線程式尚未就緒，請重試。");
  const html=await request("/",signal);
  const doc=new DOMParser().parseFromString(await html.clone().text(),"text/html");
  const assets=[...doc.querySelectorAll<HTMLScriptElement|HTMLLinkElement>('script[src],link[rel="stylesheet"]')]
    .map(el=>el.getAttribute("src")||el.getAttribute("href")!);
  if(!assets.some(path=>path.endsWith(".js")) || assets.some(path=>!path.startsWith("/assets/")))
    throw Error("請使用正式版下載。");
  const cache=await caches.open("df-practice-shell-1");
  for(const path of [...assets,"/manifest.json"]){
    const file=await request(path,signal);
    if(file.headers.get("Content-Type")?.includes("html")) throw Error("離線程式不完整");
    await cache.put(path,file);
  }
  // Publish the reader last. Keep the last working reader on interrupted installs.
  await cache.put("/offline/",html);
}
async function request(url:string,signal:AbortSignal){
  const response=await fetch(url,{cache:"no-store",signal,redirect:"error"});
  if(response.status!==200) throw Error("下載失敗（"+response.status+"），請連線後重試。");
  return response;
}
export async function download(song:SongSummary,lists:LibraryState["playlists"],signal:AbortSignal,progress:(text:string)=>void){
  const path="/api/songs/"+encodeURIComponent(song.id);
  const get=(suffix="")=>request(path+suffix,signal);
  const scoreRes=await get();
  const version=scoreRes.headers.get("ETag");
  const score:ScoreDocument=await scoreRes.json();
  if(!version || !score.bars.length || scoreRes.headers.get("X-Export-Status")==="failed")
    throw Error("請先完成譜面匯出。");
  const layouts:Pack["layouts"]={};
  for(const layout of ["bars","two","bar","half"]){
    const res=await get("/render-systems?layout="+layout);
    if(res.headers.get("X-Score-Version")!==version) throw Error("鼓譜版本變更，請重試。");
    layouts[layout]=await res.json();
    if(!layouts[layout].systems?.length) throw Error("缺少譜面，請重試。");
  }
  const waveform=await (await get("/waveform")).json();
  const instruments=!!(await (await get("/instruments")).json()).available;
  const tracks=["original","drums","no_drums","synth","compare_mix","drums_ab","backing_plus_drums"];
  if(instruments) tracks.push("guitar","bass","vocals","piano","other");
  const audio:Pack["audio"]={};
  let bytes=new Blob([JSON.stringify({score,layouts,waveform})]).size;
  for(const [i,track] of tracks.entries()){
    progress("音軌 "+(i+1)+" / "+tracks.length);
    const res=await get("/media/"+track);
    const blob=await res.blob();
    const expected=Number(res.headers.get("Content-Length"));
    if(!blob.type.startsWith("audio/") || !blob.size || (expected && expected!==blob.size))
      throw Error("音軌不完整，請重試。");
    audio[track]=blob;
    bytes+=blob.size;
  }
  const check=await get();
  if(check.headers.get("ETag")!==version || check.headers.get("X-Export-Status")==="failed")
    throw Error("下載期間鼓譜已修改，請重試。");
  if(signal.aborted) throw signal.reason;
  await write(song.id,{entry:{song,version,saved:Date.now(),bytes},pack:{score,waveform,layouts,audio,instruments},lists});
}

let current:{id:string;pack:Pack;urls:Record<string,string>}|undefined;
let ticket=0;
export async function prepare(id:string){
  const seq=++ticket;
  const pack=await read<Pack>("packs",id);
  if(!pack) throw Error("找不到離線副本，請連線後重新下載。");
  if(seq!==ticket) throw Error("已切換曲目");
  if(current) Object.values(current.urls).forEach(url=>URL.revokeObjectURL(url));
  current={id,pack,urls:{}};
}
function loaded(id:string){
  if(!current || current.id!==id) throw Error("請先載入離線曲目");
  return current;
}
export const savedPack=(id:string)=>loaded(id).pack;
export function savedUrl(id:string,track:string){
  const {urls,pack}=loaded(id);
  return urls[track]??=URL.createObjectURL(pack.audio[track]);
}
