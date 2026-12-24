'use strict'
// M rows are missions. N columns are aircraft. -1 is a private defer option.
// Each atom exposes integer [lo,hi], refine() and optional posted price.
// a[j][i] is flight to site; r[j] is its shared recovery. Energy and budget
// use the same units. No coordinates, simulator state or hidden exact values
// are available in the matching operator.
const {hungarian}=require('../research/mixed')
function matrix({a,r,b},mode,plan=null){
 return a.map((row,j)=>row.map((x,i)=>{
   const y=r[j], lo=x.lo+y.lo,hi=x.hi+y.hi
   if(lo>b[i])return Infinity
   if(mode==='upper')return hi<=b[i]?hi:Infinity
   if(mode==='loss'){
     if(plan[j]===i)return hi
     return x.lo+(plan[j]<0?y.lo:y.hi)
   }
   if(mode==='independent')return plan[j]===i?hi:lo
   return lo
 }))
}
function total(Q,M,key){
 return M.reduce((v,i,j)=>v+(i<0?Q.p[j]:Q.a[j][i][key]+Q.r[j][key]),0)
}
function check(Q,M,independent=false){
 for(let j=0;j<M.length;j++){
  const i=M[j]
  if(i>=0&&Q.a[j][i].hi+Q.r[j].hi>Q.b[i])return {gap:Infinity}
 }
 const A=matrix(Q,independent?'independent':'loss',M)
 const {cost,match}=hungarian(A,Q.p)
 return {gap:total(Q,M,'hi')-cost,other:match,A}
}
function components(M,N,A,p){
 // Connect different rows iff a drone is exchanged between them.
 const owner=new Map(),seen=new Set(),out=[]
 const adj=M.map(()=>[])
 M.forEach((i,j)=>{if(i>=0)owner.set(i,j)})
 N.forEach((i,j)=>{
  if(i<0||i===M[j]||!owner.has(i))return
  const k=owner.get(i);adj[j].push(k);adj[k].push(j)
 })
 for(let j=0;j<M.length;j++)if(!seen.has(j)&&M[j]!==N[j]){
  const list=[j];seen.add(j)
  let gain=0
  for(const k of list){
   gain+=(M[k]<0?p[k]:A[k][M[k]])-(N[k]<0?p[k]:A[k][N[k]])
   for(const l of adj[k])if(!seen.has(l)){seen.add(l);list.push(l)}
  }
  if(gain<0)throw Error('nonoptimal challenger')
  if(gain>0)out.push({list,gain})
 }
 return out
}
function solve(Q,mode='exchange',tol=0){
 const {a,r,b,p}=Q
 const open=x=>x.lo<x.hi
 const stats={steps:0,solves:0,rounds:0,work:0}
 function step(x){
  if(!open(x))return
  stats.work+=x.price??1;stats.steps++
  const l=x.lo,h=x.hi
  x.refine()
  if(!(l<=x.lo&&x.lo<=x.hi&&x.hi<=h))throw Error('bad interval')
 }
 const finish=x=>{while(open(x))step(x)}
 if(mode==='dense')for(let j=0;j<a.length;j++){
   finish(r[j]);for(const x of a[j])finish(x)
 }
 const credit=new Map()
 function act(set){
  const W=[...new Set(set.filter(open))]
  if(!W.length)throw Error('empty unresolved support')
  if(mode==='priced'){
   const d=Math.min(...W.map(x=>(x.price??1)-(credit.get(x)||0)))
   for(const x of W){
    const z=(credit.get(x)||0)+d
    if(z>=(x.price??1)){step(x);credit.delete(x)}
    else credit.set(x,z)
   }
  }else if(mode==='batch')W.forEach(step)
  else {
   let best=W[0]
   const score=x=>(x.hi-x.lo)/(x.price??1)
   for(const x of W)if(score(x)>score(best))best=x
   step(best)
  }
 }
 for(;;){
  const {match:M,cost}=hungarian(matrix(Q,'lower'),p)
  stats.solves++;stats.rounds++
  const done=gap=>({...stats,match:M,gap,lo:cost,hi:total(Q,M,'hi')})
  const before=stats.steps
  if(mode==='dense')return done(0)
  if(mode==='lazy'||mode==='staged'||mode==='global'){
   if(mode==='global'&&total(Q,M,'hi')-cost<=tol&&M.every((i,j)=>i<0||a[j][i].hi+r[j].hi<=b[i]))return done(total(Q,M,'hi')-cost)
   M.forEach((i,j)=>{if(i>=0){
    const query=mode==='lazy'?finish:step
    query(a[j][i]);query(r[j])
   }})
   if(before===stats.steps)return done(0)
   continue
  }
  const active=M.flatMap((i,j)=>i<0?[]:[a[j][i],r[j]]).filter(open)
  const uncertain=[]
  M.forEach((i,j)=>{if(i>=0&&a[j][i].hi+r[j].hi>b[i])uncertain.push([a[j][i],r[j]])})
  if(uncertain.length){
   if(mode==='priced')act(active)
   else for(const pair of uncertain)act(pair)
   continue
  }
  if(!active.length)return done(0)
  const {other:N,gap,A}=check(Q,M,mode==='box')
  stats.solves++
  if(gap<=tol)return done(gap)
  for(const {list} of components(M,N,A,p)){
    const W=[]
    for(const j of list){
     const i=M[j],k=N[j]
     if(i>=0)W.push(a[j][i])
     if(k>=0)W.push(a[j][k])
     // With two different serving aircraft, the return cancels in the
     // objective. Its lower endpoint can still make the rival infeasible.
     if(mode==='box'||i<0||k<0||a[j][k].lo+r[j].hi>b[k])W.push(r[j])
    }
    if(mode==='priced'){act([...active,...W]);break}
    act(W)
  }
  if(before===stats.steps)throw Error('no progress')
 }
}
module.exports={check,solve,total,matrix,components}
