'use strict'
// Rectangular shortest augmenting paths, one implicit private sink.
// Refresh a tentative column winner before settlement if its lower
// cost has not yet reached the requested fidelity. Other entries remain
// lower bounds. All pending refinements must only increase the key.
function shortest(A,p,refresh=null,warm=null){
 const m=A.length,n=A[0].length
 const owner=new Int32Array(n).fill(-1),match=Array(m).fill(-1)
 const u=new Float64Array(m),q=new Float64Array(n)
 const next=new Float64Array(n),parent=new Int32Array(n)
 const entry=new Float64Array(m),rows=new Int32Array(m)
 const used=new Uint8Array(n),settled=new Int32Array(n)
 const fixed=new Uint8Array(m)
 if(warm){
  // Restore the dual. Positive-price columns must stay occupied. Repair is
  // valid for cost increases via the dummy-root construction below.
  u.set(warm.u);q.set(warm.q)
  for(let i=0;i<m;i++){
   const j=warm.match[i]
   if(j>=0&&A[i][j]+q[j]===u[i]){
    owner[j]=i;match[i]=j;fixed[i]=1
   }else if(j<0&&p[i]===u[i])fixed[i]=1
   else if(j>=0&&q[j]!==0)return shortest(A,p,refresh,null)
  }
 }
 for(let root=0;root<m;root++){
  if(fixed[root])continue
  let len=0,sc=0,best=Infinity,last=-1,end=-1
  next.fill(Infinity);used.fill(0)
  function reach(i,time){
   entry[i]=time;rows[len++]=i
   const d=time-u[i],a=A[i]
   if(d+p[i]<best){best=d+p[i];last=i}
   for(let j=0;j<n;j++)if(!used[j]){
    const t=d+a[j]+q[j]
    if(t<next[j]){next[j]=t;parent[j]=i}
   }
  }
  reach(root,0)
  for(;;){
   let t=best,j=-1
   for(let k=0;k<n;k++)if(!used[k]&&next[k]<t){t=next[k];j=k}
   if(j<0)break
   if(refresh&&refresh(parent[j],j)){
    let d=Infinity
    for(let l=0;l<len;l++){
     const i=rows[l],v=entry[i]+A[i][j]+q[j]-u[i]
     if(v<d){d=v;parent[j]=i}
    }
    next[j]=d;continue
   }
   if(owner[j]<0){end=j;last=parent[j];best=t;break}
   used[j]=1;settled[sc++]=j;reach(owner[j],t)
  }
  for(let l=0;l<len;l++){const i=rows[l];u[i]+=best-entry[i]}
  for(let l=0;l<sc;l++){const j=settled[l];q[j]+=best-next[j]}
  while(last>=0){
   const old=match[last];match[last]=end
   if(end>=0)owner[end]=last
   if(old<0)break
   end=old;last=parent[old]
  }
 }
 return {cost:match.reduce((s,j,i)=>s+(j<0?p[i]:A[i][j]),0),match,u,q}
}
module.exports={shortest}
