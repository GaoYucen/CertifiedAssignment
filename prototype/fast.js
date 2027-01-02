'use strict'
const {cycles}=require('./residual')
const {shortest}=require('./incremental'),{components,total}=require('./solver')
// The planning pass uses a virtual matrix of first refinements. A row is
// one mission. Price correction for the shared return happens on challengers.
function fast(Q,mode='star',tol=0){
 const {a,r,p,b}=Q,m=a.length,n=b.length
 const plain=['independent','boxes','split'].includes(mode),eager=mode==='all',uncached=mode==='restart'
 let steps=0,rounds=0,solves=0,work=0
 const open=x=>x.lo<x.hi
 function step(x){
  if(!open(x))return
  steps++;work+=x.price??1;x.refine()
 }
 function low(j,i){
  const v=a[j][i].lo+r[j].lo;return v>b[i]?Infinity:v
 }
 for(const y of r)if(!y.level)step(y)
 const L=a.map((row,j)=>Float64Array.from(row,(x,i)=>{
  if(eager&&!x.level)step(x)
  return low(j,i)
 }))
 const A=a.map(()=>new Float64Array(n))
 let warm=null
 function update(j,i){
  const x=a[j][i]
  if(x.level||!open(x))return false
  step(x);L[j][i]=low(j,i);return true
 }
 function refine(j,i){
  if(i<0){step(r[j]);for(let k=0;k<n;k++)L[j][k]=low(j,k)}
  else{step(a[j][i]);L[j][i]=low(j,i)}
 }
 function choose(j,ids){
  let k=-2,w=-1
  for(const i of ids){
   const x=i<0?r[j]:a[j][i]
   if(open(x)&&(x.hi-x.lo)/(x.price??1)>w){w=(x.hi-x.lo)/(x.price??1);k=i}
  }
  if(k===-2)throw Error('stalled')
  refine(j,k)
 }
 for(;;){
  const res=shortest(L,p,update,uncached?null:warm)
  warm=res;rounds++;solves++
  const M=res.match
  let changed=false
  for(let j=0;j<m;j++){
   const i=M[j]
   if(i>=0&&a[j][i].hi+r[j].hi>b[i]){
    choose(j,[i,-1]);changed=true
   }
  }
  if(changed)continue
  if(['cycle','split','multi'].includes(mode)&&!tol){
   const groups=cycles(L,p,M,Q,res.q,update,plain)
   if(!groups.length)return {steps,rounds,solves,work,gap:0,match:M,lo:res.cost,hi:total(Q,M,'hi')}
   for(const list of groups){
    const choices=[]
    for(const [j,k] of list){
     const i=M[j],opts=[]
     if(i>=0)opts.push(i)
     if(k>=0)opts.push(k)
     if(plain||i<0||k<0||a[j][k].lo+r[j].hi>b[k])opts.push(-1)
     for(const v of opts){
      const x=v<0?r[j]:a[j][v]
      if(open(x))choices.push([j,v,(x.hi-x.lo)/(x.price??1)])
     }
    }
    if(!choices.length)throw Error('closed cycle')
    if(mode==='multi')for(const [j,v]of choices)refine(j,v)
    else{
     const [j,v]=choices.reduce((x,y)=>x[2]>=y[2]?x:y)
     refine(j,v)
    }
   }
   continue
  }
  function transformed(j,i){
   const y=r[j],x=a[j][i]
   if(M[j]===i)return x.hi+y.hi
   if(L[j][i]===Infinity)return Infinity
   return x.lo+(!plain&&M[j]>=0?y.hi:y.lo)
  }
  for(let j=0;j<m;j++)for(let i=0;i<n;i++)A[j][i]=transformed(j,i)
  function challenge(j,i){
   if(update(j,i)){A[j][i]=transformed(j,i);return true}
   return false
  }
  const {match:N,cost}=shortest(A,p,challenge)
  solves++
  const hi=total(Q,M,'hi'),gap=hi-cost
  if(gap<=tol)return {steps,rounds,solves,work,gap,match:M,lo:res.cost,hi}
  for(const {list}of components(M,N,A,p)){
   let s=-1,t=-2,mx=-1
   const batch=[]
   for(const j of list){
    const i=M[j],k=N[j],options=[]
    if(i>=0)options.push(i)
    if(k>=0)options.push(k)
    if(plain||i<0||k<0||a[j][k].lo+r[j].hi>b[k])options.push(-1)
    let top=-1,best=-2
    for(const v of options){
     const x=v<0?r[j]:a[j][v]
     const score=(x.hi-x.lo)/(x.price??1)
     if(open(x)&&score>top){top=score;best=v}
     if(open(x)&&mode==='full')batch.push([j,v])
     if(open(x)&&score>mx){s=j;t=v;mx=score}
    }
    if(best!==-2&&['rows','boxes'].includes(mode))batch.push([j,best])
   }
   if(t===-2)throw Error('no refinement')
   if(batch.length)for(const [j,v]of batch)refine(j,v)
   else refine(s,t)
  }
 }
}
module.exports={fast}
