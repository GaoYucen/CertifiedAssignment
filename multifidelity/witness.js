// A tie-safe query-competitive reference. Charged in per-atom refinement
// prices. All lower-optimal supports obtained here by a single residual decomposition.
'use strict'
const {matrix,check,components}=require('./solver'),{hungarian}=require('../research/mixed')
const {support}=require('./support')
function witness(Q,cross=false){
 const {a,r,b,p}=Q,m=a.length,n=b.length
 const open=x=>x.lo<x.hi
 const cap=2*m+1,scale=(m+1)*cap
 let width=0,work=0,dual=0,rounds=0
 const credit=new Map()
 for(;;){
  const L=matrix(Q,'lower')
  const encoded=L.map((row,j)=>row.map((c,i)=>c*scale+cap*Number(a[j][i].hi+r[j].hi>b[i])+Number(open(a[j][i]))+Number(open(r[j]))))
  const z=hungarian(encoded,p.map(x=>x*scale)),M=z.match,opt=Math.floor(z.cost/scale)
  const decision=check(Q,M)
  if(!decision.gap)return {match:M,width,work,dual,rounds}
  const atoms=new Set()
  function include(j,i){
   if(i<0)return
   for(const x of [a[j][i],r[j]])if(open(x))atoms.add(x)
  }
  const allowed=support(L,p)
  for(let j=0;j<m;j++)for(let i=0;i<n;i++){
   if(cross){
    const sub=L.filter((_,h)=>h!==j).map(row=>row.map((c,k)=>k===i?Infinity:c))
    const rest=m===1?0:hungarian(sub,p.filter((_,h)=>h!==j)).cost
    if((rest+L[j][i]===opt)!==allowed(j,i))throw Error('incorrect support')
   }
   if(allowed(j,i))include(j,i)
  }
  if(isFinite(decision.gap)){
   const {other:N,A}=decision
   const C=components(M,N,A,p)[0]
   for(const j of C.list)include(j,N[j])
  }
  if(!atoms.size)throw Error('no witness')
  const cost=x=>x.price??1
  const step=Math.min(...[...atoms].map(x=>cost(x)-(credit.get(x)||0)))
  dual+=step;rounds++;width=Math.max(width,atoms.size)
  for(const x of atoms){
   const paid=(credit.get(x)||0)+step
   if(paid===cost(x)){work+=paid;credit.delete(x);x.refine()}
   else credit.set(x,paid)
  }
 }
}
module.exports={witness}
