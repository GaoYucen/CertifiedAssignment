'use strict'
// Unified v2 benchmark runner for Pickup-and-Delivery UAV dispatch with
// grouped sharing and primal-dual incremental repair.
const assert = require('node:assert/strict')
const { pdWorkload, pdProvider, fastV2, baselineV2, checkGrouped, totalGrouped } = require('./engine_v2')
const { weather, riskIndex } = require('./provider')
const { hungarian } = require('../research/mixed')
const { random } = require('../engine')

const groupName = process.argv[2] || 'main'
const rng = random(20261218)

const baseModes = new Set(['dense', 'flat', 'ikm', 'ikm1', 'queue', 'queue+', 'global', 'global+', 'gap', 'staged'])

const configs = {
 main: {
  cities: ['ny', 'sf', 'ch'], sizes: [16, 48, 96], ratios: [0.5, 1, 1.5],
  params: [['standard', 5, 128, 0, 1]], seeds: 12, seed: 21000, reps: 3,
  modes: ['dense', 'ikm', 'queue', 'queue+', 'box+', 'star', 'star+', 'rows+', 'full+', 'cycle+']
 },
 large: {
  cities: ['ny', 'sf', 'ch'], sizes: [192, 288], ratios: [1],
  params: [['standard', 5, 128, 0, 1]], seeds: 5, seed: 22000, reps: 3,
  modes: ['dense', 'queue', 'queue+', 'box+', 'star', 'star+', 'rows+', 'full+']
 },
 tail: {
  risk: true, cities: ['ny', 'sf', 'ch'], sizes: [16, 48, 96], ratios: [1],
  params: [['standard', 5, 128, 0, 1], ['standard', 5, 1024, 0, 1], ['standard', 5, 4096, 0, 1]],
  seeds: 8, seed: 23000, reps: 3,
  modes: ['flat', 'queue', 'queue+', 'box+', 'star', 'star+', 'rows+', 'full+', 'cycle+']
 },
 gust: {
  gust: true, cities: ['ny', 'sf', 'ch'], sizes: [16, 48, 96], ratios: [1],
  params: [['standard', 5, 1024, 0, 1], ['standard', 5, 4096, 0, 1]],
  seeds: 8, seed: 24000, reps: 3,
  modes: ['dense', 'queue', 'queue+', 'box+', 'star+', 'rows+', 'full+', 'cycle+']
 },
 groups: {
  cities: ['ny', 'sf', 'ch'], sizes: [48, 96], ratios: [1],
  params: [
   ['standard', 5, 128, 0, 1],
   ['standard', 5, 128, 0, 2],
   ['standard', 5, 128, 0, 4],
   ['standard', 5, 128, 0, 8],
   ['standard', 5, 128, 0, 9999]
  ],
  seeds: 8, seed: 25000, reps: 3,
  modes: ['queue+', 'box+', 'star+', 'rows+', 'full+']
 },
 groups_tail: {
  risk: true, cities: ['ny', 'sf', 'ch'], sizes: [48], ratios: [1],
  params: [
   ['standard', 5, 4096, 0, 1],
   ['standard', 5, 4096, 0, 2],
   ['standard', 5, 4096, 0, 4],
   ['standard', 5, 4096, 0, 8],
   ['standard', 5, 4096, 0, 9999]
  ],
  seeds: 6, seed: 26000, reps: 3,
  modes: ['queue+', 'box+', 'star+', 'rows+', 'full+']
 },
 tolerance: {
  cities: ['ny', 'sf', 'ch'], sizes: [16, 48, 96], ratios: [1],
  params: [
   ['standard', 5, 128, 0, 1],
   ['standard', 5, 128, 50, 1],
   ['standard', 5, 128, 200, 1]
  ],
  seeds: 10, seed: 27000, reps: 3,
  modes: ['global+', 'queue+', 'box+', 'star+', 'rows+', 'full+']
 }
}

const cfg = configs[groupName]
assert(cfg, `unknown group ${groupName}`)

console.log('city,m,n,G,profile,W,K,tol,seed,rep,method,routeMs,weatherMs,ms,tEvalL1,tEvalL2,tOpt,tVer,served,opt,cost,loss,bound,rounds,solves,repOpt,repVer,fastCerts,coarse,fine,returns,read,hits')

for (const city of cfg.cities) {
 for (const m of cfg.sizes) {
  for (const ratio of cfg.ratios) {
   const n = Math.round(m * ratio)
   for (let seed = cfg.seed; seed <= cfg.seed + cfg.seeds; seed++) {
    for (const [profile, W, K, per, Graw] of cfg.params) {
     const G = Math.min(Graw, n)
     const tol = per * m
     const tRoute = performance.now()
     const data = pdWorkload(city, m, n, seed, profile, G)
     const routeMs = performance.now() - tRoute
     const wSeed = Math.imul(seed ^ (G * 2654435761), 0x9e3779b1) >>> 0
     const F = weather(data.G, wSeed, W, K)
     if (cfg.risk) riskIndex(F)

     // Ground-truth exact reference
     const refQ = pdProvider(data, F, { direct: true, gust: Boolean(cfg.gust) })
     baselineV2(refQ, 'dense', 0)
     const exactMat = refQ.a.map((row, j) => row.map((x, i) => {
      const y = refQ.r[j][data.group[i]]
      return x.lo + y.lo <= refQ.b[i] ? x.lo + y.lo : Infinity
     }))
     const refOpt = hungarian(exactMat, refQ.p).cost

     const reps = seed === cfg.seed ? 1 : cfg.reps
     for (let rep = 1; rep <= reps; rep++) {
      const order = cfg.modes.slice()
      for (let i = order.length - 1; i > 0; i--) {
       const j = Math.floor(rng() * (i + 1))
       ;[order[i], order[j]] = [order[j], order[i]]
      }
      for (const mode of order) {
       const direct = ['dense', 'flat', 'ikm'].includes(mode)
       const start = performance.now()
       const q = pdProvider(data, F, { direct, gust: Boolean(cfg.gust) })
       const z = baseModes.has(mode) ? baselineV2(q, mode, tol) : fastV2(q, mode, tol)
       const ms = performance.now() - start
       const M = z.match.map(i => i >= n ? -1 : i)
       const cost = totalGrouped(refQ, M, 'lo')
       assert.equal(M.filter(x => x >= 0).length, new Set(M.filter(x => x >= 0)).size)
       assert(M.every((i, j) => i < 0 || isFinite(exactMat[j][i])))
       assert(cost >= refOpt && cost - refOpt <= z.gap && z.gap <= tol,
        `verify failed ${groupName} ${mode} m=${m} G=${G}: cost=${cost} opt=${refOpt} gap=${z.gap} tol=${tol}`)
       if (rep === 1) {
        assert(checkGrouped(q, M).gap <= tol, `box cert failed ${mode}`)
        for (let j = 0; j < m; j++) {
         for (let i = 0; i < n; i++) {
          const x = q.a[j][i], y = refQ.a[j][i]
          assert(x.lo <= y.lo && x.hi >= y.hi)
         }
         for (let c = 0; c < data.numGroups; c++) {
          const x = q.r[j][c], y = refQ.r[j][c]
          assert(x.lo <= y.lo && x.hi >= y.hi)
         }
        }
       }
       const s = q.stats
       if (seed > cfg.seed) {
        console.log([
         city, m, n, G, profile, W, K, tol, seed, rep, mode,
         routeMs.toFixed(3), F.ms.toFixed(3), ms.toFixed(4),
         s.tEvalL1.toFixed(4), s.tEvalL2.toFixed(4),
         (z.tOpt || 0).toFixed(4), (z.tVer || 0).toFixed(4),
         M.filter(x => x >= 0).length, refOpt, cost, cost - refOpt, z.gap,
         z.rounds, z.solves, z.repOpt || 0, z.repVer || 0, z.fastCerts || 0,
         s.coarse, s.fine, s.returns, s.read, s.hits
        ].join(','))
       }
      }
     }
    }
   }
  }
 }
}
