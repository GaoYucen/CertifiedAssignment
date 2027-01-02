'use strict'
const {Heap}=require('./lib/heap'),{random}=require('./lib/random'),grids=require('../benchmark/data/grids.json')
const maps=new Map()
function network(city){
 if(maps.has(city))return maps.get(city)
 const {W,H,heights}=grids[city],D=W*H,N=3*D
 const good=v=>heights[v%D]<=39+30*Math.floor(v/D)
 const adj=Array.from({length:N},()=>[])
 for(let u=0;u<N;u++)if(good(u)){
  const x=u%W,y=Math.floor(u/W)%H
  for(const [dx,dy,dz] of [[1,0,0],[0,1,0],[-1,0,0],[0,-1,0],[0,0,1],[0,0,-1]]){
   const v=u+dx+dy*W+D*dz
   if(x+dx<0||x+dx>=W||y+dy<0||y+dy>=H||v<0||v>=N||!good(v))continue
   adj[u].push([v,dz?90:10])
  }
 }
 const base=Array.from({length:D},(_,u)=>u).filter(u=>adj[u].length)
 const seen=new Set()
 let sites=[]
 for(const v of base)if(!seen.has(v)){
  const q=[v];seen.add(v)
  for(const w of q)for(const [k]of adj[w])if(!seen.has(k)){seen.add(k);q.push(k)}
  const l=q.filter(u=>u<D)
  if(l.length>sites.length)sites=l
 }
 sites.sort((a,b)=>a-b)
 const G={sites,W,H,D,N,adj}
 maps.set(city,G);return G
}
function tree(G,s,targets){
 const {N,adj}=G,dist=new Float64Array(N).fill(Infinity),prev=new Int32Array(N).fill(-1)
 const q=new Heap(),todo=new Set(targets)
 dist[s]=0;q.push(s)
 while(q.a.length&&todo.size){
  const key=q.pop(),u=key%N,d=(key-u)/N
  if(d!==dist[u])continue
  todo.delete(u)
  for(const [v,w]of adj[u])if(dist[v]>d+w){
   dist[v]=d+w;prev[v]=u;q.push((d+w)*N+v)
  }
 }
 return targets.map(v=>{
  const path=[v]
  while(v!==s){v=prev[v];if(v<0)throw Error('unreachable');path.push(v)}
  return path.reverse()
 })
}
function workload(city,m,n,seed,profile='standard'){
 const G=network(city),rng=random(seed),pool=G.sites.slice()
 for(let i=pool.length-1;i>0;i--){let j=Math.floor(rng()*(i+1));[pool[i],pool[j]]=[pool[j],pool[i]]}
 const pad=pool.pop(),targets=pool.splice(0,m),origins=pool.splice(0,n)
 const payload=targets.map(()=>[0,.25,.5][Math.floor(rng()*3)])
 const speed=origins.map(()=>[8,10,12][Math.floor(rng()*3)])
 const budget=origins.map(()=>Math.round(1000*((profile==='tight'?10:profile==='ample'?36:17)+rng()*19)))
 const recover=tree(G,pad,targets).map(path=>path.reverse())
 const routes=origins.map(v=>tree(G,v,targets))
 return {G,city,m,n,seed,pad,targets,origins,payload,speed,budget,recover,routes}
}
module.exports={network,tree,workload}
