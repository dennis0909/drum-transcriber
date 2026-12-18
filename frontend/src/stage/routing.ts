// Deliberately no hardware sink. Rehearsal evidence must precede a live driver.
export type TransportState = "missing"|"checking"|"standby"|"counting"|"playing"|"stopped"|"fault";
export interface Check {
  current:boolean; next:boolean; bytes:number; channels:number; verified:boolean;
  meter:string; groups:number[]; downbeatLocked:boolean; free:boolean;
}
export function preflight(check:Check):string[]{
  const issues:string[]=[];
  if(!check.current || !check.next) issues.push("曲目未驗證");
  if(!Number.isSafeInteger(check.bytes) || check.bytes<=0 || check.bytes>96*1024*1024) issues.push("解碼預算");
  if(!Number.isInteger(check.channels) || check.channels<4 || !check.verified) issues.push("輸出未確認");
  const [n,d]=check.meter.split("/").map(Number);
  if(!/^\d+\/(4|8)$/.test(check.meter) || ![4,8].includes(d) || check.groups.some(x=>!Number.isInteger(x)||x<1) ||
     !check.groups.length || check.groups.reduce((a,b)=>a+b,0)!==n ||
     check.free || !check.downbeatLocked) issues.push("拍組或第一拍未確認");
  return issues;
}
export class Rehearsal {
  state:TransportState="missing";
  inspect(check:Check){
    if(this.state==="playing" || this.state==="counting") throw Error("請先停播");
    this.state="checking";
    const issues=preflight(check);
    this.state=issues.length?"fault":"standby";
    return issues;
  }
  start(){
    if(this.state!=="standby") throw Error("需重新驗線");
    this.state="counting";
  }
  downbeat(){ if(this.state==="counting") this.state="playing" }
  interrupt(){this.state="fault"}
  stop(){this.state="stopped"}
  route(backing:[number,number],click:number,cue:number){
    if(this.state==="playing") return [...backing,click,cue];
    if(this.state==="counting") return [0,0,click,cue];
    return [0,0,0,0];
  }
}
export function routeSelfTest() {
  const sim=new Rehearsal();
  const check={current:true,next:true,bytes:1024,channels:4,verified:true,meter:"6/8",groups:[3,3],downbeatLocked:true,free:false};
  if(sim.inspect(check).length) return false;
  sim.start();
  if(sim.route([1,1],2,3).join()!=="0,0,2,3") return false;
  sim.downbeat();
  if(sim.route([1,1],2,3).join()!=="1,1,2,3") return false;
  sim.interrupt();
  return sim.route([1,1],2,3).every(x=>x===0);
}
