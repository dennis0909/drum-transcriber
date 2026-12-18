/** Per-player cache. Active sources retain their own references. */
export class DecodeCache extends Map<string,AudioBuffer> {
  private pending = new Map<string,Promise<AudioBuffer>>();
  private controller = new AbortController();
  readonly budget = 96*1024*1024;
  // A single long preset may exceed the multi-track budget. Reuse the
  // playing buffer on seek/resume, evicting every other entry in this case.
  readonly singlePresetLimit = 144*1024*1024;
  async load(key:string,url:string,ctx:AudioContext,singlePreset=false) {
    const cached=this.get(key) ?? this.pending.get(key);
    if(cached) return cached;
    const {signal}=this.controller;
    const work=(async()=>{
      const res=await fetch(url,{signal});
      if(!res.ok) throw new Error("音軌載入失敗");
      const buffer=await ctx.decodeAudioData(await res.arrayBuffer());
      signal.throwIfAborted();
      const bytes=(b:AudioBuffer)=>b.length*b.numberOfChannels*4;
      if(bytes(buffer)<=(singlePreset ? this.singlePresetLimit : this.budget)){
        let total=bytes(buffer);
        for(const b of this.values()) total+=bytes(b);
        for(const [k,b] of this){
          if(total<=this.budget) break;
          total-=bytes(b);
          this.delete(k);
        }
        this.set(key,buffer);
      }
      return buffer;
    })();
    this.pending.set(key,work);
    try{return await work}finally{if(this.pending.get(key)===work) this.pending.delete(key)}
  }
  clear(){
    this.controller.abort();
    this.controller=new AbortController();
    this.pending.clear();
    super.clear();
  }
}
