'use strict'
// Detect improving exchanges directly. The reservoir represents a free
// aircraft or a private option. Reweight with the current optimistic dual.
function cycles(L,p,M,Q,q,refresh,plain){
 const n=q.length,m=M.length,root=n,free=new Uint8Array(n).fill(1)
 for(const i of M)if(i>=0)free[i]=0
 const d=new Float64Array(n+1),parent=new Int32Array(n+1).fill(-1)
 const rows=new Int32Array(n+1),cols=new Int32Array(n+1),seen=new Int32Array(n+1)
 const high=new Float64Array(m),adj=new Float64Array(m)
 for(let j=0;j<m;j++){
  const i=M[j],r=Q.r[j]
  high[j]=i<0?p[j]:Q.a[j][i].hi+r.hi+q[i]
  if(!plain&&i>=0)adj[j]=r.hi-r.lo
 }
 for(let pass=0;pass<=n+1;pass++){
  let change=false
  for(let i=0;i<n;i++)if(!free[i]&&d[root]-q[i]>d[i]){
   d[i]=d[root]-q[i];parent[i]=root;rows[i]=-1;change=true
  }
  for(let j=0;j<m;j++){
   const i=M[j],src=i<0?root:i,v=d[src]+high[j],row=L[j]
   if(i>=0&&v-p[j]>d[root]){
    d[root]=v-p[j];parent[root]=src;rows[root]=j;cols[root]=-1;change=true
   }
   const z=v-adj[j]
   for(let k=0;k<n;k++){
    if(k===i)continue
    const dst=free[k]?root:k
    if(z-row[k]-q[k]<=d[dst])continue
    refresh(j,k)
    const w=z-row[k]-q[k]
    if(w>d[dst]){
     d[dst]=w;parent[dst]=src;rows[dst]=j;cols[dst]=k;change=true
    }
   }
  }
  if(!change)return []
  seen.fill(-1)
  const out=[]
  for(let x=0;x<=n;x++)if(seen[x]<0){
   let y=x
   while(y>=0&&seen[y]<0){seen[y]=x;y=parent[y]}
   if(y>=0&&seen[y]===x){
    let h=y,gain=0
    const list=[]
    do{
     const j=rows[h],k=cols[h]
     if(j>=0){
      list.push([j,k])
      gain+=high[j]-(M[j]<0?0:q[M[j]])-(k<0?p[j]:L[j][k]+adj[j])
     }
     h=parent[h]
    }while(h!==y)
    if(gain<=0)throw Error('invalid exchange')
    out.push(list)
   }
  }
  if(out.length)return out
 }
 throw Error('no fixed point')
}
module.exports={cycles}
