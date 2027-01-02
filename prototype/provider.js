// Each route uses a frozen finite ensemble of along-track and cross-track winds.
// One statistical record per occupied spatial tile, altitude and heading.
// All energies returned in mWh. Lower/upper intervals enclose rounding.
'use strict'
const {w,t}=require('./power.json'),{random}=require('./lib/random')
function watts(v,k){return w[0]+w[1]*k+w[2]*(v-8)+w[3]*(v-8)**2}
function weather(G,seed,W=5,K=128){
 const {D}=G,cache=new Map(),start=performance.now()
 const phase=random(seed)()*Math.PI*2
 // Use synthetic correlated fields; sample vectors at each 40 m tile.
 function tile(key){
  const rng=random((Math.imul(key+1,47963)^seed)>>>0)
  const h=Math.floor(key/320),x=key%20,y=Math.floor(key/20)%16
  const angle=phase+.55*Math.sin(.43*x+.3*h)+.7*Math.cos(.5*y-.3*h)
  const a=new Float64Array(K),b=new Float64Array(K)
  for(let k=0;k<K;k++){
   const theta=angle+.4*Math.sin(k*6.28/K)+.55*(rng()-.5)
   const s=W*(.25+.32*rng()+.13*(1+Math.cos(.27*x+.4*y))+.08*h)
   a[k]=s*Math.cos(theta);b[k]=s*Math.sin(theta)
  }
  return [a,b]
 }
 for(let id=0;id<960;id++){
  const [u,v]=tile(id)
  for(let d=0;d<4;d++){
   let sx=0,sy=0,vx=0,vy=0,xmin=Infinity,ymax=0
   for(let k=0;k<K;k++){
    const x=(d%2?v[k]:u[k])*(d<2?1:-1),y=d%2?u[k]:v[k]
    sx+=x;sy+=y;vx+=x*x;vy+=y*y;xmin=Math.min(xmin,x);ymax=Math.max(ymax,Math.abs(y))
   }
   const x=sx/K,y=sy/K
   cache.set(id*4+d,{x,y,vx:Math.max(0,vx/K-x*x),vy:Math.max(0,vy/K-y*y),xmin,ymax,u,v,d})
  }
 }
 return {G,W,K,cache,ms:performance.now()-start}
}
function key(G,u,v){
 const tile=Math.floor((u%80)/4)+20*Math.floor((Math.floor(u/80)%64)/4)+320*Math.floor(u/G.D)
 return tile*4+(v-u===1?0:v-u===80?1:v-u===-1?2:3)
}
function bounds(c,v,W){
 const q=Math.sqrt(v*v-c.ymax*c.ymax),g=Math.sqrt(v*v-c.y*c.y)+c.x
 const a=Math.max(v-W,q+c.xmin)
 const error=v*v*c.vy/(2*q**3)+v*v*(c.vx+c.vy)/(q*q*a)
 return [1/g,Math.min(1/a,1/g+error/(g*g))]
}
function exact(c,v){
 let s=0
 const {u,v:z,d}=c
 const a=d%2?z:u,b=d%2?u:z,sgn=d<2?1:-1
 for(let k=0;k<a.length;k++)s+=1/(sgn*a[k]+Math.sqrt(v*v-b[k]*b[k]))
 return s/a.length
}
// Mean of the largest K/8 entries. Linear-time on average, with a
// deterministic sort fallback on adversarial partitions. Mutates x.
function tail(x){
 const n=x.length,t=n-n/8
 let l=0,h=n-1,it=0
 while(l<h){
  if(++it>32){x.sort();break}
  const pivot=x[(l+h)>>1]
  let i=l,j=h
  while(i<=j){
   while(x[i]<pivot)i++
   while(x[j]>pivot)j--
   if(i<=j){const a=x[i];x[i++]=x[j];x[j--]=a}
  }
  if(t<=j)h=j
  else if(t>=i)l=i
  else break
 }
 let s=0
 for(let k=t;k<n;k++)s+=x[k]
 return s/(n-t)
}
function riskIndex(F,policy="eager"){
 const now=performance.now(),{K}=F
 if(K%16)throw Error('ensemble must be divisible by 16')
 F.built=0
 for(const c of F.cache.values()){
  c.risk=[]
  function build(v){
   F.built++
   const {u,v:z,d}=c,a=d%2?z:u,b=d%2?u:z,sgn=d<2?1:-1
   const vec=new Float64Array(K)
   let mean=0,left=0,right=0
   for(let k=0;k<K;k++){
    const f=1/(sgn*a[k]+Math.sqrt(v*v-b[k]*b[k]))
    vec[k]=f;if(policy==='vectors')continue
    mean+=f
    if(k>=3*K/16&&k<5*K/16)left+=f
    if(k>=11*K/16&&k<13*K/16)right+=f
   }
   return policy==='vectors'?{vec}:{vec,mean:mean/K,left:left*8/K,right:right*8/K,upper:tail(vec.slice())}
  }
  for(const v of [8,10,12]){
   if(policy==='eager')c.risk[v]=build(v)
   else{
    let value
    Object.defineProperty(c.risk,v,{get(){return value??=build(v)}})
   }
  }
 }
 F.risk=true;F.ms+=performance.now()-now
 return F
}
function provider(data,F,opts={}){
 const {m,n,G,payload,budget,speed,routes,recover}=data
 const stats={coarse:0,fine:0,returns:0,read:0,hits:0,blocked:0}
 const memo=new Map(),moments=new Map()
 const units=(q,v)=>q*16+v
 function lookup(id,v,coarse){
  const h=units(id,v),map=coarse?moments:memo
  if(opts.cache!==false&&map.has(h)){if(!coarse)stats.hits++;return map.get(h)}
  const c=F.cache.get(id)
  const val=coarse?bounds(c,v,F.W):exact(c,v)
  if(!coarse)stats.read+=F.K
  if(opts.cache!==false)map.set(h,val)
  return val
 }
 if(opts.precompute)for(const id of F.cache.keys())for(const v of [8,10,12])lookup(id,v,false)
 function atom(path,v,kg,ret){
  const f=watts(v,kg)/3.6
  let vertical=0
  for(let i=1;i<path.length;i++)vertical+=Number(Math.abs(path[i]-path[i-1])===G.D)
  const fixed=(t[0]+45*t[2])/2+vertical*15
  const len=10*(path.length-1-vertical)
  let groups=null
  function prepare(){
   groups=new Map()
   for(let i=1;i<path.length;i++){
    const u=path[i-1],v=path[i]
    if(Math.abs(v-u)===G.D)continue
    const id=key(G,u,v);groups.set(id,(groups.get(id)||0)+10)
   }
  }
  const initial=opts.direct||opts.precompute
  return {lo:Math.floor(f*(fixed+len/(v+F.W))-1e-6),hi:Math.ceil(f*(fixed+len/(v-F.W))+1e-6),
   price:initial?4:1,level:0,ret,refine(){
    if(!groups)prepare()
    if(F.risk){
     if(this.level===0&&!initial){
      let l=0,r=0,m=0,h=0
      for(const [id,dist]of groups){
       const z=F.cache.get(id).risk[v]
       l+=z.left*dist;r+=z.right*dist;m+=z.mean*dist;h+=z.upper*dist
      }
      this.lo=Math.max(this.lo,Math.floor(f*(fixed+Math.max(l,r,m))-1e-6))
      this.hi=Math.min(this.hi,Math.ceil(f*(fixed+h)+1e-6))
      this.level=1;this.price=4;stats.coarse++
     }else{
      const a=new Float64Array(F.K)
      for(const [id,dist]of groups){
       const z=F.cache.get(id).risk[v].vec
       for(let i=0;i<a.length;i++)a[i]+=dist*z[i]
       stats.read+=a.length
      }
      this.lo=this.hi=Math.round(f*(fixed+tail(a)))
      this.level=2;stats.fine++;if(ret)stats.returns++
     }
     return
    }
    if(this.level===0&&!initial){
     let l=fixed,h=fixed
     for(const [id,dist]of groups){
      const [a,b]=lookup(id,v,true);l+=dist*a;h+=dist*b
     }
     this.lo=Math.max(this.lo,Math.floor(f*l-1e-6))
     this.hi=Math.min(this.hi,Math.ceil(f*h+1e-6))
     stats.coarse++;this.price=4;this.level=1
    }else{
     let cost=fixed
     for(const [id,dist]of groups)cost+=dist*lookup(id,v,false)
     stats.fine++;if(ret)stats.returns++
     this.lo=this.hi=Math.round(f*cost);this.level=2
    }
   }}
 }
 const a=recover.map((_,j)=>routes.map((ps,i)=>atom(ps[j],speed[i],payload[j],false)))
 const r=recover.map(p=>atom(p,10,0,true))
 const p=recover.map(()=>80000)
 return {a,r,p,b:budget,stats}
}
module.exports={tail,riskIndex,weather,key,bounds,exact,provider,watts}
