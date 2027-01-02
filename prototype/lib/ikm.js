'use strict'
// Abeywickrama et al., PVLDB 2021, Algorithms 1-3. All individual
// lower bounds are available, so testing an individual bound replaces
// temporary queue removals and reinsertion. Private columns are explicit.
function ikm(L,P,query){
 const n=L.length,m=L[0].length,N=n+m
 const A=L.map((r,i)=>r.map(x=>isFinite(x)?undefined:Infinity))
 const order=L.map(r=>r.map((_,j)=>j).filter(j=>isFinite(r[j])).sort((j,k)=>r[j]-r[k]))
 const u=new Float64Array(n),p=new Float64Array(N)
 const owner=new Int32Array(N).fill(-1),match=new Int32Array(n).fill(-1)
 const parent=new Int32Array(N),seen=new Uint8Array(n)
 let size=0
 while(size<n){
  const S=[]
  seen.fill(0);parent.fill(-1)
  let end=-1
  for(let root=0;root<n&&end<0;root++){
   if(match[root]!==-1||seen[root])continue
   let idx=S.length
   S.push(root);seen[root]=1
   while(idx<S.length&&end<0){
    const i=S[idx++]
    for(let j=0;j<N;j++){
     if(j>=m&&j!==m+i||parent[j]!==-1||match[i]===j)continue
     if(j<m&&A[i][j]===undefined){
      if(L[i][j]+p[j]>u[i])continue
      A[i][j]=query(i,j)
     }
     if((j<m?A[i][j]:P[i])+p[j]!==u[i])continue
     parent[j]=i
     const v=owner[j]
     if(v<0){end=j;break}
     if(!seen[v]){seen[v]=1;S.push(v)}
    }
   }
  }
  if(end>=0){
   for(let j=end;j>=0;){
    const i=parent[j],old=match[i]
    match[i]=j;owner[j]=i;j=old
   }
   size++;continue
  }
  let delta=Infinity
  for(const i of S){
   if(parent[m+i]<0)delta=Math.min(delta,P[i]-u[i])
   for(let j=0;j<m;j++)if(parent[j]<0&&A[i][j]!==undefined)
    delta=Math.min(delta,A[i][j]+p[j]-u[i])
  }
  for(const i of S)for(const j of order[i]){
   if(L[i][j]-u[i]>=delta)break
   if(A[i][j]!==undefined||parent[j]>=0||L[i][j]+p[j]-u[i]>=delta)continue
   A[i][j]=query(i,j)
   delta=Math.min(delta,A[i][j]+p[j]-u[i])
  }
  if(!(delta>0&&isFinite(delta)))throw Error('invalid label step')
  for(const i of S)u[i]+=delta
  for(let j=0;j<N;j++)if(parent[j]>=0)p[j]+=delta
 }
 return {cost:u.reduce((s,x)=>s+x,0)-p.reduce((s,x)=>s+x,0),match}
}
const {hungarian}=require('./mixed')
function optimistic(L,P,query){
 const A=L.map(r=>r.slice()),known=L.map(r=>r.map(x=>!isFinite(x)))
 for(;;){
  const r=hungarian(A,P)
  let done=true
  r.match.forEach((j,i)=>{
   if(j>=0&&!known[i][j]){
    A[i][j]=query(i,j);known[i][j]=true;done=false
   }
  })
  if(done)return r
 }
}
module.exports={ikm,optimistic}
