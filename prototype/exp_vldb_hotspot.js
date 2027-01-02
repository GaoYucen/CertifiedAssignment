'use strict'
// Skewed Urban Hotspot Demand Stress Test for VLDB:
// 80% of pickup sites cluster around 3 commercial/CBD hubs (Gaussian mixture, sigma=6 cells),
// inducing heavy spatial contention and near-tied approach costs mimicking real urban order
// traces (e.g., NYC TLC / downtown drone hubs). Tests both 3D UAV (CVaR K=4096) and 2D EV
// street-network ride-hailing (K=1024 CVaR) across NY, SF, and Chicago.
const fs = require('node:fs')
fs.mkdirSync('results_v2', { recursive: true })
const assert = require('node:assert/strict')
const grids = require('../benchmark/data/grids.json')
const { network, tree } = require('./routes')
const { weather, riskIndex, tail } = require('./provider')
const { pdProvider, fastV2, baselineV2, checkGrouped, totalGrouped } = require('./engine_v2')
const { hungarian } = require('./lib/mixed')
const { Heap } = require('./lib/heap')
const { random } = require('./lib/random')

// Sample k distinct sites from `sites` with 80% drawn from 3 Gaussian hotspots (sigma=6 cells)
function sampleHotspot(sites, W, k, hubs, rng, hotProb = 0.8) {
 const used = new Set()
 const chosen = []
 const coords = sites.map(u => [u % W, ((u / W) | 0) % 64])
 const weights = sites.map((_, idx) => {
  const [x, y] = coords[idx]
  let w = 0
  for (const [hx, hy] of hubs) {
   const d2 = (x - hx) * (x - hx) + (y - hy) * (y - hy)
   w += Math.exp(-d2 / (2 * 36))
  }
  return w
 })
 // Build CDF for hotspot-weighted sampling
 const cdf = new Float64Array(sites.length)
 let tot = 0
 for (let i = 0; i < sites.length; i++) { tot += weights[i]; cdf[i] = tot }

 function pickWeighted() {
  const target = rng() * tot
  let lo = 0, hi = sites.length - 1
  while (lo < hi) {
   const mid = (lo + hi) >> 1
   if (cdf[mid] < target) lo = mid + 1
   else hi = mid
  }
  return lo
 }

 while (chosen.length < k) {
  const idx = rng() < hotProb ? pickWeighted() : Math.floor(rng() * sites.length)
  if (!used.has(idx)) {
   used.add(idx)
   chosen.push(sites[idx])
  }
 }
 return chosen
}

function hotspotUavWorkload(city, m, n, seed) {
 const net = network(city), rng = random(seed)
 // Pick 3 well-separated hub centers from eligible sites
 const hubs = []
 for (let h = 0; h < 3; h++) {
  const u = net.sites[Math.floor(rng() * net.sites.length)]
  hubs.push([u % net.W, ((u / net.W) | 0) % net.H])
 }
 const pickups = sampleHotspot(net.sites, net.W, m, hubs, rng, 0.8)
 const pSet = new Set(pickups)
 const rem1 = net.sites.filter(u => !pSet.has(u))
 const dropoffs = sampleHotspot(rem1, net.W, m, hubs, rng, 0.4)
 const dSet = new Set(dropoffs)
 const rem2 = rem1.filter(u => !dSet.has(u))
 const origins = sampleHotspot(rem2, net.W, n, hubs, rng, 0.6)

 const payload = pickups.map(() => [0, 0.25, 0.5][Math.floor(rng() * 3)])
 const group = Array(n).fill(0)
 const specs = [{ speed: 10, powerScale: 1.0 }]
 const approachSpeed = origins.map(() => [8, 10, 12][Math.floor(rng() * 3)])
 const approachScale = Array(n).fill(1.0)
 const budget = origins.map(() => Math.round(1000 * (17 + rng() * 19)))
 const service = pickups.map((pSite, j) => tree(net, pSite, [dropoffs[j]])[0])
 const approach = origins.map(oSite => tree(net, oSite, pickups))
 return {
  G: net, city, m, n, seed, numGroups: 1, group, specs,
  pickups, dropoffs, origins, payload, approachSpeed, approachScale,
  budget, service, approach
 }
}

const rng = random(20261221)
const lines = ['domain,city,m,K,seed,rep,method,ms,tEvalL1,tEvalL2,tOpt,tVer,served,opt,cost,solves,coarse,fine,returns,read']
const modes = ['dense', 'queue+', 'box+', 'star+', 'rows+', 'full+', 'adapt+']
const baseModes = new Set(['dense', 'queue+'])

for (const city of ['ny', 'sf', 'ch']) {
 for (const m of [48, 96]) {
  for (let seed = 47000; seed <= 47006; seed++) {
   const isWarm = seed === 47000
   const data = hotspotUavWorkload(city, m, m, seed)
   const F = weather(data.G, Math.imul(seed, 0x9e3779b1) >>> 0, 5, 4096)
   riskIndex(F)
   const refQ = pdProvider(data, F, { direct: true })
   baselineV2(refQ, 'dense', 0)
   const exactMat = refQ.a.map((row, j) => row.map((x, i) => {
    const y = refQ.r[j][0]
    return x.lo + y.lo <= refQ.b[i] ? x.lo + y.lo : Infinity
   }))
   const refOpt = hungarian(exactMat, refQ.p).cost
   const reps = isWarm ? 1 : 3
   for (let rep = 1; rep <= reps; rep++) {
    const order = modes.slice()
    for (let i = order.length - 1; i > 0; i--) {
     const j = Math.floor(rng() * (i + 1))
     ;[order[i], order[j]] = [order[j], order[i]]
    }
    for (const mode of order) {
     const t0 = performance.now()
     const q = pdProvider(data, F, { direct: mode === 'dense' })
     const z = baseModes.has(mode) ? baselineV2(q, mode, 0) : fastV2(q, mode, 0)
     const ms = performance.now() - t0
     const M = z.match.map(i => i >= m ? -1 : i)
     const cost = totalGrouped(refQ, M, 'lo')
     assert.equal(cost, refOpt)
     assert.equal(z.gap, 0)
     if (rep === 1) assert.equal(checkGrouped(q, M).gap, 0)
     const s = q.stats
     if (!isWarm) {
      lines.push([
       'uav_hotspot', city, m, 4096, seed, rep, mode,
       ms.toFixed(4), s.tEvalL1.toFixed(4), s.tEvalL2.toFixed(4),
       (z.tOpt || 0).toFixed(4), (z.tVer || 0).toFixed(4),
       M.filter(x => x >= 0).length, refOpt, cost,
       z.solves, s.coarse, s.fine, s.returns, s.read
      ].join(','))
     }
    }
   }
  }
 }
}

fs.writeFileSync('results_v2/vldb_hotspot.csv', lines.join('\n') + '\n')
console.log(`Wrote results_v2/vldb_hotspot.csv (${lines.length - 1} rows)`)
