// A dedicated loopback origin is necessary to exercise service workers after restart.
import {test} from 'node:test'
import assert from 'node:assert/strict'
import {mkdtemp,rm} from 'node:fs/promises'
import {readFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {createServer} from 'node:http'
import {chromium} from 'playwright-core'
import {index,score} from './fixtures.mjs'

test('M5–7 offline reader survives restart, invalid update and cache corruption', async t=>{
  let broken=false
  const read=path=>readFileSync(new URL('../dist/'+path,import.meta.url))
  const db=index()
  let posts=0
  const server=createServer((req,res)=>{
    const u=new URL(req.url,'http://localhost')
    const path=u.pathname
    const send=(type,body)=>{res.setHeader('content-type',type);res.end(body)}
    const json=doc=>send('application/json',JSON.stringify(doc))
    if(req.method!=='GET'){posts++;res.writeHead(405);return res.end()}
    if(path==='/')return send('text/html',read('index.html'))
    if(path==='/stage/sw.js'||/^\/assets\/[\w.-]+$/.test(path))return send(path.endsWith('.js')?'text/javascript':'text/css',read(path.slice(1)))
    if(path==='/api/songs')return json(db.songs)
    if(path==='/api/library')return json(db.library)
    if(path==='/api/songs/drum-kits')return json([])
    const [,,,id,sub]=path.split('/')
    if(db.songs.find(s=>s.id===id)){
      res.setHeader('cache-control','no-store')
      if(!sub){res.setHeader('ETag','"v1"');return json(score(id))}
      if(sub==='instruments')return json({available:false})
      if(sub==='waveform')return json({peaks:[]})
      if(sub==='render-systems'){
        const layout=u.searchParams.get('layout')
        const sys=JSON.parse(read('demo/'+id+'/systems_'+layout+'.json'))
        if(broken)sys.systems.shift()
        res.setHeader('X-Score-Version','"v1"')
        return json(sys)
      }
    }
    res.writeHead(404);res.end()
  })
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve))
  const url='http://127.0.0.1:'+server.address().port
  const dir=await mkdtemp(join(tmpdir(),'drumforge-offline-'))
  const open=async()=>{
    const ctx=await chromium.launchPersistentContext(dir,{executablePath:process.env.CHROME_BIN,args:['--mute-audio'],viewport:{width:1024,height:768},hasTouch:true})
    ctx.setDefaultTimeout(7000)
    await ctx.route('**/*',r=>r.request().url().startsWith(url+'/')?r.continue():r.abort())
    return ctx
  }
  let ctx=await open()
  t.after(async()=>{server.close();await ctx.close();await rm(dir,{recursive:true,force:true})})
  const p=await ctx.newPage()
  p.on('pageerror',e=>console.log('reader:',e.message))
  await p.goto(url)
  const button=name=>p.getByRole('button',{name,exact:true}).first()
  await button('演出清單').click()
  await p.getByLabel('加入演出曲目').selectOption(db.songs[1].id)
  await button('讀取演出譜面').click()
  for(let i=0;i<2;i++){
    await p.getByLabel('故障接回').nth(i).fill('鼓手接回')
    await p.getByLabel('結尾',{exact:true}).nth(i).fill('尾奏 <b> 兩次')
  }
  await button('模擬四路與拔線').click()
  await p.getByText(/模擬通過/).waitFor()
  for(const label of ['V1','V2']){
    await p.getByLabel('演出版本名稱').fill(label)
    await button('建立預覽').click()
    await p.getByRole('checkbox',{name:/已逐曲/}).check()
    await button('核准並保存此版本').click()
    await p.getByText(label,{exact:true}).waitFor()
    await button('設為離線版').click()
    await p.getByText(/離線入口已校驗/).waitFor()
  }
  // Installing the same show again must not overwrite the distinct backup.
  await button('設為離線版').click()
  await p.getByText(/離線入口已校驗/).waitFor()
  broken=true
  await button('讀取演出譜面').click()
  await p.getByLabel('故障接回').first().waitFor()
  await p.getByText(/已固定譜面快照/).waitFor()
  for(let i=0;i<2;i++){
    await p.getByLabel('故障接回').nth(i).fill('重來')
    await p.getByLabel('結尾',{exact:true}).nth(i).fill('停')
  }
  await button('建立預覽').click()
  await p.getByText(/缺第 1 小節/).waitFor()
  assert.equal(posts,0)
  await ctx.close()
  await new Promise(resolve=>server.close(resolve))
  ctx=await open()
  await ctx.setOffline(true)
  const q=await ctx.newPage()
  await q.goto(url+'/stage/reader.html')
  await q.locator('#panel').waitFor()
  assert.match(await q.title(),/V2/)
  assert.ok(await q.locator('img').evaluateAll(imgs=>imgs.length>0&&imgs.every(i=>i.naturalWidth>0)))
  await q.locator('#lock').click()
  await q.locator('#song').selectOption("1")
  assert.match(await q.locator('article:visible h1').innerText(),/Funk/)
  const first=await q.locator('section:visible h2').innerText()
  const offset=await q.evaluate(()=>{window.scrollTo(0,100);return window.scrollY})
  await q.locator('#ending').click()
  assert.equal(await q.evaluate(()=>window.scrollY),offset)
  assert.equal(await q.locator('section:visible h2').innerText(),first)
  await q.locator('#execute').click()
  assert.notEqual(await q.locator('section:visible h2').innerText(),first)
  await q.keyboard.press('PageUp')
  await q.keyboard.press('Escape')
  assert.match(await q.locator('#cue').innerText(),/停止/)
  assert.equal(await q.locator('audio,video').count(),0)
  // Corrupt only the current cached snapshot, leaving its verified backup intact.
  await q.evaluate(async()=>{const c=await caches.open("drumforge-stage-v1");await c.put("/stage/current",new Response("bad"))})
  await q.reload()
  assert.match(await q.title(),/V1/)
})
