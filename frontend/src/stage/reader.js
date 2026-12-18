// Embedded in the downloaded document. The static score also works without JS.
(()=>{
  const $=id=>document.getElementById(id);
  const songs=[...document.querySelectorAll("article")];
  let song=0, part=0, pending=null, locked=true;
  const pages=()=>[...songs[song].querySelectorAll("section")];
  const name=i=>pages()[i]?.dataset.name || "曲終";
  function draw(){
    songs.forEach((s,i)=>s.hidden=i!==song);
    pages().forEach((s,i)=>s.hidden=i!==part);
    $("song").value=String(song);
    $("next").textContent="下一段 "+name(part+1)+"　下一首 "+(songs[song+1]?.dataset.name || "結束");
    $("cue").textContent=pending===null?"手動翻段 · 無音訊": "已預選 "+name(pending)+" · 到小節線按確認";
    $("execute").disabled=pending===null;
    $("part").replaceChildren(...pages().map((s,i)=>new Option(s.dataset.name,String(i))));
    $("part").value=String(pending??part);
    $("song").disabled=locked;
    $("lock").textContent=locked?"解鎖選曲":"鎖定選曲";
    $("previous").disabled=part===0;
    $("forward").disabled=part===pages().length-1;
    window.scrollTo(0,0);
  }
  function go(n){part=Math.max(0,Math.min(n,pages().length-1));pending=null;draw()}
  $("song").onchange=e=>{song=Number(e.target.value);locked=true;go(Number(songs[song].dataset.start))};
  $("part").onchange=e=>{pending=Number(e.target.value);draw()};
  $("execute").onclick=()=>{if(pending!==null)go(pending)};
  $("lock").onclick=()=>{locked=!locked;draw()};
  $("previous").onclick=()=>go(part-1);
  $("forward").onclick=()=>go(part+1);
  $("ending").onclick=()=>{pending=pages().length-1;draw()};
  $("hold").onclick=()=>{pending=null;draw();$("cue").textContent="已停留 · 等樂團訊號"};
  $("stop").onclick=()=>{pending=null;locked=true;draw();$("cue").textContent="停止 · 保留目前譜面"};
  document.addEventListener("keydown",e=>{
    if(e.repeat || e.isComposing || e.metaKey || e.ctrlKey || e.altKey) return;
    if(e.key==="Escape"){ $("stop").click();return }
    if(e.target.tagName==="SELECT") return;
    const action={ArrowRight:"forward",PageDown:"forward",ArrowLeft:"previous",PageUp:"previous",End:"ending"}[e.key];
    if(action){e.preventDefault();$(action).click()}
  });
  window.addEventListener("beforeprint",()=>document.querySelectorAll("[hidden]").forEach(el=>el.hidden=false));
  window.addEventListener("afterprint",draw);
  $("panel").hidden=false;
  go(Number(songs[0].dataset.start));
})();
