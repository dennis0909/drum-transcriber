import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {createServer} from 'node:http'
import {index,launch,wave} from './fixtures.mjs'

// Real loopback origin so the browser installs the production service worker.
test('download a set, reject a torn refresh, cold-start offline, play, switch songs and remove locally',async t=>{
  let mismatch=false, writes=0
  const {songs,library}=index()
  const server=createServer((req,res)=>{
    const {pathname,searchParams}=new URL(req.url,'http://localhost')
    const file=(name,type)=>{res.setHeader('Content-Type',type);res.end(readFileSync(new URL('../dist/'+name,import.meta.url)))}
    const json=value=>{res.setHeader('Content-Type','application/json');res.end(JSON.stringify(value))}
    if(req.method!=='GET'){writes++;res.writeHead(405).end();return}
    if(pathname==='/')return file('index.html','text/html')
    if(/^\/(assets\/[\w.-]+|practice-sw.js|manifest.json)$/.test(pathname))
      return file(pathname.slice(1),pathname.endsWith('.js')?'text/javascript':pathname.endsWith('.css')?'text/css':'application/json')
    if(pathname==='/api/songs')return json(songs)
    if(pathname==='/api/library')return json(library)
    if(pathname==='/api/songs/drum-kits')return json([])
    const [,,,id,sub]=pathname.split('/')
    if(!songs.some(s=>s.id===id)){res.writeHead(404).end();return}
    res.setHeader('ETag','"v1"')
    if(!sub)return file('demo/'+id+'/score.json','application/json')
    if(sub==='waveform')return file('demo/'+id+'/waveform.json','application/json')
    if(sub==='instruments')return json({available:false})
    if(sub==='render-systems'){
      res.setHeader('X-Score-Version',mismatch?'"v2"':'"v1"')
      return file('demo/'+id+'/systems_'+searchParams.get('layout')+'.json','application/json')
    }
    if(sub==='media'){res.setHeader('Content-Type','audio/wav');res.end(wave(id));return}
    res.writeHead(404).end()
  })
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve))
  const origin='http://127.0.0.1:'+server.address().port
  t.after(()=>{server.closeAllConnections();server.close()})
  const browser=await launch()
  t.after(()=>browser.close())
  const ctx=await browser.newContext({viewport:{width:1440,height:900}})
  ctx.setDefaultTimeout(9000)
  const errors=[]
  ctx.on('page',p=>p.on('pageerror',e=>errors.push(e.message)))
  let p=await ctx.newPage()
  const button=name=>p.getByRole('button',{name}).first()
  await p.goto(origin)
  await button(/示範練習歌單/).click()
  await button('下載整份清單').click()
  await p.getByText(/已下載 2 首/).waitFor()
  await p.locator('dialog[open]').getByText('關閉').click()
  mismatch=true
  await button(/更新副本/).click()
  await p.getByText(/鼓譜版本變更/).waitFor()
  await p.locator('dialog[open]').getByText('關閉').click()
  mismatch=false
  const source=await p.locator('audio').first().getAttribute('src')
  assert.match(source,/^blob:/)
  await p.locator('[data-play]').first().click()
  await p.waitForFunction(()=>document.querySelector('audio').currentTime>.35)
  const now=await p.evaluate(()=>document.querySelector('audio').currentTime)
  await ctx.setOffline(true)
  await p.getByText(/離線模式 ·/).waitFor()
  await p.waitForFunction(t=>document.querySelector('audio').currentTime>t+.2,now)
  assert.equal(await p.locator('audio').first().getAttribute('src'),source)
  assert.equal(await button(/新增歌曲/).isDisabled(),true)
  await ctx.setOffline(false)
  await p.getByText(/離線模式 ·/).waitFor({state:'hidden'})
  assert.equal(await p.locator('audio').first().getAttribute('src'),source)
  assert.equal(await p.evaluate(()=>document.querySelector('audio').paused),false)
  await p.close()
  await ctx.setOffline(true)
  const requests=[]
  ctx.on('request',r=>{if(r.url().includes('/api/'))requests.push(r.url())})
  p=await ctx.newPage()
  await p.goto(origin)
  assert.equal(p.url(),origin+'/')
  await p.getByText(/離線模式 ·/).waitFor()
  await p.waitForFunction(()=>document.querySelector('audio')?.readyState>=2)
  await button(/示範練習歌單/).click()
  await p.getByRole('group',{name:songs[1].title}).click()
  await p.waitForFunction(()=>document.querySelector('audio')?.duration>50)
  await p.evaluate(()=>{
    window.started=[]
    for(const node of [AudioBufferSourceNode,OscillatorNode]){
      const old=node.prototype.start
      node.prototype.start=function(...args){
        window.started.push([node.name,args[0]])
        return old.apply(this,args)
      }
    }
  })
  await p.locator('[title^="僅原曲"]').first().click()
  await p.keyboard.press('ArrowLeft')
  await p.keyboard.press('ArrowLeft')
  await p.keyboard.press('ArrowRight')
  await p.locator('[title^="節拍器開/關"]').first().click()
  await p.keyboard.press('Space')
  await p.waitForFunction(()=>started.some(([n])=>n==='AudioBufferSourceNode') &&
    new Set(started.filter(([n])=>n==='OscillatorNode').map(([,time])=>time)).size>=3)
  const clicks=await p.evaluate(()=>[...new Set(started.filter(([n])=>n==='OscillatorNode').map(([,time])=>time))])
  assert.ok(Math.abs(clicks[2]-clicks[1]-60/(Math.round(songs[1].primary_bpm)-1))<.005)
  await p.keyboard.press('Space')
  await p.locator('.overflow-x-auto div[title^="Bar 5 "]').first().click()
  await p.keyboard.press('l')
  await p.locator('[title^="取消循環"]').first().waitFor()
  await p.locator('[title^="多軌混音"]').first().click()
  await p.evaluate(()=>{window.started=[]})
  await p.locator('[title^="獨奏"]').first().click()
  await p.keyboard.press('Escape')
  await p.waitForFunction(()=>started.some(([n])=>n==='AudioBufferSourceNode'))
  assert.equal(await p.locator('[role=alert]').count(),0)
  await p.setViewportSize({width:390,height:844})
  await p.reload()
  await p.waitForFunction(()=>document.querySelector('audio')?.readyState>=2)
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1))
  await p.getByRole('button',{name:'曲庫',exact:true}).click()
  await p.getByRole('group',{name:songs[1].title}).click()
  await p.waitForFunction(()=>document.querySelector('audio')?.duration>50)
  await button(/離線曲庫/).click()
  p.once('dialog',d=>d.accept())
  await button('移除離線副本').click()
  await button(/離線曲庫 · 1/).waitFor()
  assert.deepEqual(requests,[])
  assert.deepEqual(errors,[])
  assert.equal(writes,0)
})
