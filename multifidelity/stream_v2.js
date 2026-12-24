'use strict'
// Consecutive 16 dispatches sharing one K=4096 forecast, starting from an empty index.
// Charges all method-specific index creation + query execution. Uses 3 independent
// timing repetitions per stream (shuffled method order) to address variance/CI (C5).
const assert = require('node:assert/strict')
const { pdWorkload, pdProvider, fastV2, baselineV2, totalGrouped } = require('./engine_v2')
const { weather, riskIndex } = require('./provider')
const { random } = require('../engine')

console.log('city,m,seed,rep,method,policy,query,field,index,time,cumulative,entries,fine,returns,objective')

for (const city of ['ny', 'sf', 'ch']) {
 for (const m of [16, 48, 96]) {
  // 1 warmup seed (31000) + 4 measured seeds (31001..31004) => 12 streams per size x 3 reps
  for (let seed = 31000; seed <= 31004; seed++) {
   const isWarm = seed === 31000
   const nQueries = isWarm ? 2 : 16
   const cases = Array.from({ length: nQueries }, (_, k) => pdWorkload(city, m, m, seed * 100 + k, 'standard', 1))
   const F = weather(cases[0].G, Math.imul(seed, 0x9e3779b1) >>> 0, 5, 4096)
   const field = F.ms

   // Ground-truth exact objectives (computed outside timed reps)
   riskIndex(F, 'eager')
   const refQs = cases.map(d => {
    const q = pdProvider(d, F, { direct: true })
    baselineV2(q, 'dense', 0)
    return q
   })
   const refObjs = refQs.map((q, k) => {
    const { hungarian } = require('../research/mixed')
    const C = q.a.map((row, j) => row.map((x, i) => x.lo + q.r[j][0].lo <= q.b[i] ? x.lo + q.r[j][0].lo : Infinity))
    return hungarian(C, q.p).cost
   })

   const modes = [
    ['flat', 'vectors'],
    ['queue+', 'eager'],
    ['full+', 'eager'],
    ['queue+', 'lazy'],
    ['rows+', 'lazy'],
    ['full+', 'lazy']
   ]
   const reps = isWarm ? 1 : 3
   for (let rep = 1; rep <= reps; rep++) {
    const rng = random(seed * 31 + rep * 17)
    const order = modes.slice()
    for (let i = order.length - 1; i > 0; i--) {
     const j = Math.floor(rng() * (i + 1))
     ;[order[i], order[j]] = [order[j], order[i]]
    }
    for (const [method, policy] of order) {
     const tIdx = performance.now()
     riskIndex(F, policy)
     const indexMs = performance.now() - tIdx
     let cumulative = indexMs
     for (let k = 0; k < cases.length; k++) {
      const d = cases[k]
      const t0 = performance.now()
      const q = pdProvider(d, F, { direct: method === 'flat' })
      const z = (method === 'queue+' || method === 'flat') ? baselineV2(q, method, 0) : fastV2(q, method, 0)
      const time = performance.now() - t0
      cumulative += time
      if (rep === 1) {
       assert.equal(z.gap, 0)
       assert.equal(totalGrouped(refQs[k], z.match, 'lo'), refObjs[k])
      }
      if (!isWarm) {
       console.log([
        city, m, seed, rep, method, policy, k + 1,
        field.toFixed(3), indexMs.toFixed(4), time.toFixed(4), cumulative.toFixed(4),
        F.built, q.stats.fine, q.stats.returns, refObjs[k]
       ].join(','))
      }
     }
    }
   }
  }
 }
}
