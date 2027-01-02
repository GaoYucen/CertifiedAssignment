'use strict'
// VLDB targeted benchmarks:
// 1. vldb_adapt.csv: Cost-based Adapt+ vs Queue+, Box+, Star+, Rows+, Full+, Cycle+ across
//    mean (m=96), CVaR tail (m=16,48,96, K=4096), and index-free gust-drag (m=16,48,96, K=4096).
// 2. vldb_scale512.csv: Scalability up to m=n=512 (262,144 pairs) on mean and m=n=288 on gust K=1024.
const fs = require('node:fs')
fs.mkdirSync('results_v2', { recursive: true })
const assert = require('node:assert/strict')
const { pdWorkload, pdProvider, fastV2, baselineV2, checkGrouped, totalGrouped } = require('./engine_v2')
const { weather, riskIndex } = require('./provider')
const { hungarian } = require('../research/mixed')
const { random } = require('../engine')

const baseModes = new Set(['dense', 'flat', 'queue', 'queue+'])
const rng = random(20261219)

function runSuite(outPath, jobs) {
 const lines = ['regime,city,m,n,K,seed,rep,method,ms,tEvalL1,tEvalL2,tOpt,tVer,served,opt,cost,loss,bound,solves,coarse,fine,returns,read']
 for (const job of jobs) {
  const { regime, cities, sizes, K, risk, gust, seeds, seed0, reps, modes } = job
  for (const city of cities) {
   for (const m of sizes) {
    for (let seed = seed0; seed <= seed0 + seeds; seed++) {
     const isWarm = seed === seed0
     const data = pdWorkload(city, m, m, seed, 'standard', 1)
     const wSeed = Math.imul(seed ^ 2654435761, 0x9e3779b1) >>> 0
     const F = weather(data.G, wSeed, 5, K)
     if (risk) riskIndex(F)

     // Exact ground truth outside timed loops
     const refQ = pdProvider(data, F, { direct: true, gust: Boolean(gust) })
     baselineV2(refQ, 'dense', 0)
     const exactMat = refQ.a.map((row, j) => row.map((x, i) => {
      const y = refQ.r[j][0]
      return x.lo + y.lo <= refQ.b[i] ? x.lo + y.lo : Infinity
     }))
     const refOpt = hungarian(exactMat, refQ.p).cost

     const nReps = isWarm ? 1 : reps
     for (let rep = 1; rep <= nReps; rep++) {
      const order = modes.slice()
      for (let i = order.length - 1; i > 0; i--) {
       const j = Math.floor(rng() * (i + 1))
       ;[order[i], order[j]] = [order[j], order[i]]
      }
      for (const mode of order) {
       const direct = mode === 'dense' || mode === 'flat'
       const t0 = performance.now()
       const q = pdProvider(data, F, { direct, gust: Boolean(gust) })
       const z = baseModes.has(mode) ? baselineV2(q, mode, 0) : fastV2(q, mode, 0)
       const ms = performance.now() - t0
       const M = z.match.map(i => i >= m ? -1 : i)
       const cost = totalGrouped(refQ, M, 'lo')
       assert.equal(M.filter(x => x >= 0).length, new Set(M.filter(x => x >= 0)).size)
       assert(M.every((i, j) => i < 0 || isFinite(exactMat[j][i])))
       assert.equal(cost, refOpt, `opt mismatch ${regime} ${mode} m=${m}`)
       assert.equal(z.gap, 0)
       if (rep === 1 && m <= 288) assert.equal(checkGrouped(q, M).gap, 0)
       const s = q.stats
       if (!isWarm) {
        lines.push([
         regime, city, m, m, K, seed, rep, mode,
         ms.toFixed(4), s.tEvalL1.toFixed(4), s.tEvalL2.toFixed(4),
         (z.tOpt || 0).toFixed(4), (z.tVer || 0).toFixed(4),
         M.filter(x => x >= 0).length, refOpt, cost, 0, 0,
         z.solves, s.coarse, s.fine, s.returns, s.read
        ].join(','))
       }
      }
     }
    }
   }
  }
 }
 fs.writeFileSync(outPath, lines.join('\n') + '\n')
 console.log(`Wrote ${outPath} (${lines.length - 1} rows)`)
}

// Part 1: Adapt+ head-to-head across mean, CVaR tail, and gust-drag
runSuite('results_v2/vldb_adapt.csv', [
 {
  regime: 'mean', cities: ['ny', 'sf', 'ch'], sizes: [96], K: 128,
  risk: false, gust: false, seeds: 8, seed0: 41000, reps: 3,
  modes: ['queue+', 'box+', 'star+', 'rows+', 'full+', 'cycle+', 'adapt+']
 },
 {
  regime: 'tail', cities: ['ny', 'sf', 'ch'], sizes: [16, 48, 96], K: 4096,
  risk: true, gust: false, seeds: 8, seed0: 42000, reps: 3,
  modes: ['queue+', 'box+', 'star+', 'rows+', 'full+', 'cycle+', 'adapt+']
 },
 {
  regime: 'gust', cities: ['ny', 'sf', 'ch'], sizes: [16, 48, 96], K: 4096,
  risk: false, gust: true, seeds: 8, seed0: 43000, reps: 3,
  modes: ['queue+', 'box+', 'star+', 'rows+', 'full+', 'cycle+', 'adapt+']
 }
])

// Part 2: High-scale stress up to m=n=512 (mean) and m=n=288 (gust K=1024)
runSuite('results_v2/vldb_scale512.csv', [
 {
  regime: 'mean512', cities: ['ny', 'sf', 'ch'], sizes: [512], K: 128,
  risk: false, gust: false, seeds: 3, seed0: 44000, reps: 3,
  modes: ['dense', 'queue', 'queue+', 'full+', 'adapt+']
 },
 {
  regime: 'gust288', cities: ['ny', 'sf', 'ch'], sizes: [288], K: 1024,
  risk: false, gust: true, seeds: 3, seed0: 45000, reps: 3,
  modes: ['dense', 'queue+', 'box+', 'rows+', 'full+', 'adapt+']
 }
])
