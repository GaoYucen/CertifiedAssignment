'use strict'
// Two-sided access uses the SAME positive edge cost at both endpoints.
// A client never sees the cost matrix. next() always returns a whole cost level.
function arrayStreams(C){
  function cursor(a){
    const q=a.map((c,j)=>[j,c]).filter(e=>isFinite(e[1])).sort((x,y)=>x[1]-y[1])
    let p=0
    return {next(){
      if(p===q.length)return null
      let k=p++
      while(p<q.length&&q[p][1]===q[k][1])p++
      return q.slice(k,p)
    }}
  }
  return C.map(cursor).concat(C[0].map((_,j)=>cursor(C.map(row=>row[j]))))
}
// Rectangular primal-dual solver with one shared set of n interchangeable
// dummy columns. Each row pays its own penalty at every dummy.
function hungarian(A,P){
  const n=P.length,m=A[0].length,N=n+m
  const u=new Float64Array(n+1),v=new Float64Array(N+1),p=new Int32Array(N+1)
  const way=new Int32Array(N+1),min=new Float64Array(N+1),seen=new Uint8Array(N+1)
  for(let i=1;i<=n;i++){
    p[0]=i;let j=0
    min.fill(Infinity);seen.fill(0)
    do{
      seen[j]=1
      const r=p[j],row=A[r-1]
      let delta=Infinity,k0=-1
      for(let k=1;k<=N;k++)if(!seen[k]){
        const w=(k>m?P[r-1]:row[k-1])-u[r]-v[k]
        if(w<min[k]){min[k]=w;way[k]=j}
        if(min[k]<delta){delta=min[k];k0=k}
      }
      for(let k=0;k<=N;k++)if(seen[k]){u[p[k]]+=delta;v[k]-=delta}else min[k]-=delta
      j=k0
    }while(p[j])
    do{const k=way[j];p[j]=p[k];j=k}while(j)
  }
  const match=Array(n).fill(-1)
  for(let j=1;j<=m;j++)if(p[j])match[p[j]-1]=j-1
  return {cost:-v[0],match}
}
function mixed(streams,m,P,{trace=false,rate=()=>1}={}){
  const n=P.length,L=n+m,scale=Math.min(n,m)+1
  const f=Array(L).fill(0),calls=Array(L).fill(0),credit=Array(L).fill(0)
  const C=P.map(()=>Array(m)),A=P.map(()=>new Float64Array(m)),penalty=P.map(c=>c*scale)
  const rounds=[]
  let cost=0,tuples=0,maxWidth=0,dual=0,iterations=0
  for(;;){
    for(let i=0;i<n;i++)for(let j=0;j<m;j++){
      const x=C[i][j],val=x===undefined?Math.max(f[i],f[n+j])*scale+1:x*scale
      if(val!==Infinity&&!Number.isSafeInteger(val))throw Error('bound overflow')
      A[i][j]=val
    }
    const opt=hungarian(A,penalty)
    if(!Number.isSafeInteger(opt.cost))throw Error('objective overflow')
    const W=[]
    opt.match.forEach((j,i)=>{if(j!==-1&&C[i][j]===undefined)W.push(i,n+j)})
    if(!W.length){
      return {cost:opt.cost/scale,match:opt.match,work:cost,calls,tuples,maxWidth,dual,iterations,rounds}
    }
    const slots=W.map(x=>[x,calls[x],rate(x,calls[x])])
    const step=Math.min(...slots.map(([x,,w])=>w-credit[x]))
    if(!(step>0&&isFinite(step)))throw Error('invalid query price')
    dual+=step;maxWidth=Math.max(maxWidth,W.length);iterations++
    if(trace)rounds.push({slots,step,lower:Math.floor(opt.cost/scale)})
    for(const [x,,w] of slots){
      credit[x]+=step
      if(credit[x]<w)continue
      cost+=w;credit[x]=0;calls[x]++
      const batch=streams[x].next()
      if(batch===null){f[x]=Infinity;continue}
      const level=batch[0][1]
      if(level<=f[x])throw Error('out of order')
      for(const [y,c] of batch){
        const [i,j]=x<n?[x,y]:[y,x-n]
        if(c!==level||(C[i][j]!==undefined&&C[i][j]!==c))throw Error('inconsistent streams')
        C[i][j]=c;tuples++
      }
      f[x]=level
    }
  }
}
// k core rows and columns plus L common decoys on each side.
// The core hides one exceptional diagonal, or none when special=-1.
function ring(k,L,special=-1){
  if(k<2||L<1)throw Error('invalid ring')
  const n=k+L,gap=8*k*(L+1),t=i=>gap*(i+1)
  const C=Array.from({length:n},()=>Array(n).fill(Infinity))
  for(let i=0;i<k;i++){
    const j=(i+1)%k
    C[i][i]=t(i)+(i===special?2*k:1)*(L+1)
    C[i][j]=(t(i)+t(j))/2+2*(L+1)
    for(let l=0;l<L;l++)C[i][k+l]=C[k+l][i]=t(i)+l
  }
  for(let l=0;l<L;l++)C[k+l][k+l]=1
  return {C,P:Array(n).fill(3*t(k)),t}
}
module.exports={arrayStreams,hungarian,mixed,ring}
