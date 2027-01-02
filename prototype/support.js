'use strict'
const {shortest}=require('./incremental')
// Project the zero-reduced-cost residual graph to aircraft and a reservoir.
// A free aircraft drains to the reservoir. Only a zero-price aircraft can
// be left unassigned. All private alternatives are represented by the reservoir.
function support(L,p){
 const {match:M,q,u}=shortest(L,p),n=q.length
 const g=Array.from({length:n+1},()=>[]),used=new Uint8Array(n)
 for(let j=0;j<M.length;j++){
  const src=M[j]<0?n:M[j]
  if(src<n)used[src]=1
  for(let i=0;i<n;i++)if(L[j][i]+q[i]===u[j])g[src].push(i)
  if(p[j]===u[j])g[src].push(n)
 }
 for(let i=0;i<n;i++)if(!used[i])g[i].push(n);else if(!q[i])g[n].push(i)
 let time=0
 const stack=[],lo=[],num=[],comp=[]
 function visit(x){
  num[x]=lo[x]=++time;stack.push(x)
  for(const y of g[x]){
   if(!num[y]){visit(y);lo[x]=Math.min(lo[x],lo[y])}
   else if(comp[y]===undefined)lo[x]=Math.min(lo[x],num[y])
  }
  if(num[x]===lo[x]){
   let y
   do{y=stack.pop();comp[y]=x}while(y!==x)
  }
 }
 for(let x=0;x<=n;x++)if(!num[x])visit(x)
 return (j,i)=>L[j][i]+q[i]===u[j]&&comp[M[j]<0?n:M[j]]===comp[i]
}
module.exports={support}
