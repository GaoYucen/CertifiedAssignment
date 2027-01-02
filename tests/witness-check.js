'use strict'
const {witness}=require('../prototype/witness'),assert=require('node:assert/strict'),rng=require('../prototype/lib/random').random(1234)
const pick=n=>Math.floor(n*rng())
function build(m,n,X,b,p){
 const atoms=X.map(([lo,hi,t,price])=>({lo,hi,price,level:0,
 refine(){this.lo=this.hi=t;this.level++}}))
 return {a:p.map((_,j)=>atoms.slice(n*j,n*j+n)),r:atoms.slice(m*n),p,b}
}
// Test all extreme completions and intersect the optimal assignment sets.
// Independent of both the regret transformation and the witness algorithm.
function verify(m,n,X,b,p){
 const open=X.map((a,k)=>k).filter(k=>X[k][0]!==X[k][1])
 const Q=build(m,n,X,b,p),z=witness(Q,true)
 let best=Infinity
 function winners(v){
  let value=Infinity,ids=new Set()
  function recur(j,used,t,id){
   if(t>value)return
   if(j===m){if(t<value){value=t;ids.clear()}ids.add(id);return}
   recur(j+1,used,t+p[j],id+'-1,')
   for(let i=0;i<n;i++)if(!(used>>i&1)){
    const cost=v[j*n+i]+v[n*m+j]
    if(cost<=b[i])recur(j+1,used|1<<i,t+cost,id+i+',')
   }
  }
  recur(0,0,0,'');return ids
 }
 const actual=X.map(x=>x[2])
 assert(winners(actual).has(z.match.join(',')+','))
 for(let mask=0;mask<2**open.length;mask++){
  const free=open.filter((k,j)=>!(mask>>j&1))
  const price=open.reduce((s,k,j)=>s+((mask>>j&1)?X[k][3]:0),0)
  if(price>=best)continue
  let common=null
  for(let val=0;val<2**free.length;val++){
   const V=actual.slice()
   free.forEach((k,j)=>V[k]=X[k][val>>j&1])
   const w=winners(V)
   if(common===null)common=w
   else for(const a of common)if(!w.has(a))common.delete(a)
   if(common.size===0)break
  }
  if(common.size>0)best=price
 }
 assert(z.dual<=best&&z.work<=z.width*z.dual)
}
for(let k=0;k<1500;k++){
 const m=1+pick(2),n=1+pick(3)
 const X=Array.from({length:m*(n+1)},()=>{
  const l=1+pick(3),d=pick(4)
  return [l,l+d,l+pick(d+1),1+pick(5)]
 })
 verify(m,n,X,Array.from({length:n},()=>2+pick(9)),Array.from({length:m},()=>3+pick(10)))
}
console.log('1500 weighted certificate optima checked')
for(let k=2;k<=10;k++){
 const m=2*k,fix=x=>[x,x,x,1]
 const b=Array(m).fill(3),p=Array(m).fill(3),R=p.map(()=>fix(1))
 const A=p.flatMap((_,j)=>p.map((_,i)=>j<k?(i<k-1?fix(1):[1,3,3,1]):fix(i>=k-1?1:3)))
 A[(k-1)*m+m-1][2]=1
 const z=witness(build(m,m,A.concat(R),b,p))
 assert.equal(z.work,k*(k+1));assert(z.match.every(i=>i>=0))
 const B=p.flatMap((_,j)=>p.map((_,i)=>i===j?[1,3*k,j?1:3*k,1]:i===(j+1)%m?fix(2):fix(10*k)))
 const h=witness(build(m,m,B.concat(R),p.map(()=>8*k),p.map(()=>10*k)))
 assert.equal(h.work,m);assert(h.match.every((i,j)=>i===(j+1)%m))
}
console.log('18 adversarial families checked')

// The single-class tight example in the competitive price proof.
// The first witness contains m diagonal, m successor and m shared atoms.
// Revealing just the expensive successor rules out the only competing cycle.
for (let m = 2; m <= 20; m += 2) {
  const p = Array(m).fill(10 * m)
  const high = 6 * m + 1
  const pairs = p.flatMap((_, j) => p.map((_, i) => {
    if (i === j) return [1, 3, 1, 1]
    if (i === (j + 1) % m) return [2, high, j === 0 ? high : 2, 1]
    return [p[j], p[j], p[j], 1]
  }))
  const data = pairs.concat(p.map(() => [1, 3, 1, 1]))
  const run = witness(build(m, m, data, p, p))
  assert.equal(run.width, 3 * m)
  assert.equal(run.work, 3 * m)
  assert.equal(run.rounds, 1)
  const revealed = build(m, m, data, p, p)
  revealed.a[0][1].refine()
  const certified = witness(revealed)
  assert.equal(certified.work, 0)
  assert(certified.match.every((i, j) => i === j))
}
console.log('10 single-class tight examples checked')
