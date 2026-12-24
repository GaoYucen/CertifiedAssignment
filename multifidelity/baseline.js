'use strict'
const {shortest}=require('./incremental'),{ikm}=require('../research/ikm'),{total}=require('./solver')
function baseline(Q,mode,tol=0){
 const global=mode==='global';if(global)mode='queue'
 const {a,r,b,p}=Q
 let steps=0,rounds=0,solves=0
 function step(x){if(x.lo<x.hi){steps++;x.refine()}}
 function finish(x){while(x.lo<x.hi)step(x)}
 function cost(j,i){
  const v=a[j][i].lo+r[j].lo
  return v>b[i]?Infinity:v
 }
 function direct(j,i){finish(a[j][i]);finish(r[j]);return cost(j,i)}
 if(mode==='dense'||mode==='index')for(let j=0;j<a.length;j++){
  finish(r[j]);a[j].forEach(finish)
 }
 if(['queue','ikm1','gap'].includes(mode))for(const y of r)step(y)
 const L=a.map((row,j)=>Float64Array.from(row,(x,i)=>{
  if(mode==='ikm1')step(x)
  return cost(j,i)
 }))
 if(mode==='ikm'||mode==='ikm1'){
  const z=ikm(L.map(row=>Array.from(row)),p,direct)
  return {...z,steps,rounds:1,solves:1,hi:z.cost,lo:z.cost,gap:0}
 }
 let warm=null
 for(;;){
  const refresh=(j,i)=>{
   const x=a[j][i]
   if(x.level||x.lo===x.hi)return false
   step(x);L[j][i]=cost(j,i);return true
  }
  const z=shortest(L,p,mode==='queue'||mode==='gap'?refresh:null,warm)
  solves++;warm=z;rounds++
  if(global&&z.match.every((i,j)=>i<0||a[j][i].hi+r[j].hi<=b[i])){
   const hi=total(Q,z.match,'hi')
   if(hi-z.cost<=tol)return {steps,rounds,solves,match:z.match,hi,lo:z.cost,gap:hi-z.cost}
  }
  const before=steps
  z.match.forEach((i,j)=>{
   if(i<0)return
   if(mode==='staged'||mode==='queue'){step(a[j][i]);step(r[j])}
   else if(mode==='gap'){
    // Refine only the wider of the two intervals on each selected edge.
    const x=a[j][i],y=r[j];step(x.hi-x.lo>=y.hi-y.lo?x:y)
   }else direct(j,i)
   for(let k=0;k<b.length;k++)L[j][k]=cost(j,k)
  })
  if(steps===before)return {steps,rounds,solves,match:z.match,hi:z.cost,lo:z.cost,gap:0}
 }
}
module.exports={baseline}
