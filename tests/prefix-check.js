'use strict'
// Independently enumerate all 3^6 vectors of disclosure depths for two rows,
// two aircraft and two paid slots per term. Test every corner per prefix.
const {witness}=require('../prototype/witness'),assert=require('node:assert/strict')
const rng=require('../prototype/lib/random').random(2027),pick=n=>Math.floor(rng()*n)
const plans=[[-1,-1],[-1,0],[-1,1],[0,-1],[1,-1],[0,1],[1,0]]
let maxRatio=0,free=0
for(let test=0;test<500;test++){
 const data=Array.from({length:6},()=>{
  const l=pick(5),h=l+1+pick(5),v=l+pick(h-l+1)
  return {iv:[[l,h],[l+pick(v-l+1),v+pick(h-v+1)],[v,v]],prices:[1+pick(6),1+pick(6)]}
 })
 const b=[2+pick(13),2+pick(13)],p=[2+pick(15),2+pick(15)]
 const z=data.map(({iv,prices})=>({lo:iv[0][0],hi:iv[0][1],level:0,price:prices[0],refine(){
  this.level++;[this.lo,this.hi]=iv[this.level];this.price=prices[this.level]
 }}))
 const w=witness({a:[z.slice(0,2),z.slice(2,4)],r:z.slice(4),b,p},true)
 function winners(v){
  const costs=plans.map(M=>M.reduce((s,i,j)=>{
   if(i<0)return s+p[j]
   const t=v[2*j+i]+v[4+j]
   return t<=b[i]?s+t:Infinity
  },0))
  const l=Math.min(...costs)
  return costs.reduce((mask,x,i)=>mask|(x===l?1<<i:0),0)
 }
 const k=plans.findIndex(x=>x.every((v,j)=>v===w.match[j]))
 assert(k>=0)
 let best=Infinity
 for(let t=0;t<729;t++){
  let u=t,cost=0
  const ranges=data.map(({iv,prices})=>{
   const h=u%3;u=Math.floor(u/3)
   if(h)cost+=prices[0]
   if(h===2)cost+=prices[1]
   return iv[h]
  })
  if(cost>=best)continue
  let ok=127
  for(let mask=0;mask<64&&ok;mask++)ok&=winners(ranges.map((x,i)=>x[mask>>i&1]))
  if(ok)best=cost
 }
 for(let mask=0;mask<64;mask++)assert(winners(z.map((x,i)=>mask>>i&1?x.hi:x.lo))&(1<<k))
 assert(w.dual<=best&&best<=w.work&&w.work<=w.width*w.dual)
 if(!best)free++
 else maxRatio=Math.max(maxRatio,w.work/best)
}
console.log('500 two-slot optima checked',{free,maxRatio})
