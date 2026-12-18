import type { BarData } from "../types/score";

export function reviewId(song:string, bar:BarData) {
  const raw=JSON.stringify([song,bar.bar,bar.start_sec,bar.end_sec,bar.grid_16,bar.tuplets,bar.is_tacet,bar.review_reason]);
  let a=0,b=1;
  for(let i=0;i<raw.length;i++){a=Math.imul(a^raw.charCodeAt(i),16777619);b=Math.imul(b+raw.charCodeAt(i),31)}
  return "df.review."+a+"."+b;
}
export const needsCheck=(bar:BarData)=>bar.needs_review || (!bar.is_tacet && !bar.grid_16.some(s=>s.length) && !bar.tuplets.some(t=>t.hits.some(s=>s.length)));
export function decision(song:string,bar:BarData) {
  try{return localStorage.getItem(reviewId(song,bar))} catch{return null}
}
