'use strict'
// Second-Domain Cross-Application Validation for VLDB:
// Urban EV Ride-Hailing Dispatch on the 2D street networks (height == 0) of
// New York, San Francisco, and Chicago, with stochastic congestion ensembles
// (K = 1024) and CVaR range-anxiety energy risk. Runs the EXACT SAME unmodified
// fastV2 / baselineV2 / repairShortest / verifyWarm operators!
const fs = require('node:fs')
fs.mkdirSync('results_v2', { recursive: true })
const assert = require('node:assert/strict')
const grids = require('../benchmark/data/grids.json')
const { Heap } = require('./lib/heap')
const { random } = require('./lib/random')
const { tail } = require('./provider')
const { fastV2, baselineV2, checkGrouped, totalGrouped } = require('./engine_v2')
const { hungarian } = require('./lib/mixed')

const streetMaps = new Map()
function streetNetwork(city) {
 if (streetMaps.has(city)) return streetMaps.get(city)
 const { W, H, heights } = grids[city], D = W * H
 const ok = u => heights[u] === 0
 const adj = Array.from({ length: D }, () => [])
 for (let u = 0; u < D; u++) if (ok(u)) {
  const x = u % W, y = (u / W) | 0
  for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
   const nx = x + dx, ny = y + dy
   if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue
   const v = ny * W + nx
   if (ok(v)) adj[u].push([v, 100]) // 100 m urban road block
  }
 }
 const seen = new Uint8Array(D)
 let sites = []
 for (let u = 0; u < D; u++) if (ok(u) && !seen[u]) {
  const q = [u]; seen[u] = 1
  for (let i = 0; i < q.length; i++) {
   for (const [v] of adj[q[i]]) if (!seen[v]) { seen[v] = 1; q.push(v) }
  }
  if (q.length > sites.length) sites = q
 }
 sites.sort((a, b) => a - b)
 const net = { W, H, D, adj, sites }
 streetMaps.set(city, net)
 return net
}

function roadTree(net, src, targets) {
 const { D, adj } = net
 const dist = new Float64Array(D).fill(Infinity)
 const prev = new Int32Array(D).fill(-1)
 const q = new Heap(), todo = new Set(targets)
 dist[src] = 0; q.push(src)
 while (q.a.length && todo.size) {
  const key = q.pop(), u = key % D, d = (key - u) / D
  if (d !== dist[u]) continue
  todo.delete(u)
  for (const [v, w] of adj[u]) if (dist[v] > d + w) {
   dist[v] = d + w; prev[v] = u; q.push((d + w) * D + v)
  }
 }
 return targets.map(t => {
  const path = [t]
  let cur = t
  while (cur !== src) { cur = prev[cur]; if (cur < 0) throw Error('unreachable'); path.push(cur) }
  return path.reverse()
 })
}

// Stochastic urban traffic speed field: 4x4 block zones (320 zones), K=1024 scenarios.
// Speed V_{z,s} in [Vmin, Vmax] = [3.5, 16.0] m/s with citywide rush-hour phase + local congestion.
function trafficField(city, seed, K = 1024) {
 const zones = new Map()
 const phase = random(seed)() * Math.PI * 2
 const Vmin = 3.5, Vmax = 16.0
 for (let zid = 0; zid < 320; zid++) {
  const rng = random((Math.imul(zid + 1, 61987) ^ seed) >>> 0)
  const zx = zid % 20, zy = (zid / 20) | 0
  const baseSpeed = 8.5 + 2.2 * Math.sin(0.35 * zx + phase) + 1.8 * Math.cos(0.4 * zy - phase)
  const invV = new Float64Array(K)
  let mean = 0, left = 0, right = 0
  for (let s = 0; s < K; s++) {
   const wave = 2.4 * Math.sin(2 * Math.PI * s / K + 0.25 * zx)
   const jitter = 2.6 * (rng() - 0.5)
   const v = Math.min(Vmax, Math.max(Vmin, baseSpeed + wave + jitter))
   const iv = 1 / v
   invV[s] = iv
   mean += iv
   if (s >= 3 * K / 16 && s < 5 * K / 16) left += iv
   if (s >= 11 * K / 16 && s < 13 * K / 16) right += iv
  }
  zones.set(zid, {
   vec: invV,
   mean: mean / K,
   left: left * 8 / K,
   right: right * 8 / K,
   upper: tail(invV.slice())
  })
 }
 return { K, Vmin, Vmax, zones }
}

// EV classes: traction (Wh/m) and auxiliary HVAC/drivetrain idle power (W)
const EV_CLASSES = [
 { trac: 0.175, auxW: 2400 }, // Compact sedan robotaxi
 { trac: 0.205, auxW: 2900 }, // Mid-size SUV EV
 { trac: 0.235, auxW: 3400 }  // Electric van / MPV
]

function evWorkload(city, m, n, seed, G = 1) {
 const net = streetNetwork(city), rng = random(seed), pool = net.sites.slice()
 for (let i = pool.length - 1; i > 0; i--) {
  const j = Math.floor(rng() * (i + 1))
  ;[pool[i], pool[j]] = [pool[j], pool[i]]
 }
 const pickups = pool.splice(0, m)
 const dropoffs = pool.splice(0, m)
 const origins = pool.splice(0, n)
 const effG = Math.min(G, n)
 const group = Array.from({ length: n }, (_, i) => i % effG)
 const specs = Array.from({ length: effG }, (_, c) => EV_CLASSES[c % EV_CLASSES.length])
 // Residual usable range budgets before mandatory recharge: [900, 2200] Wh (integer Wh)
 const budget = origins.map(() => Math.round(900 + rng() * 1300))
 const service = pickups.map((pSite, j) => roadTree(net, pSite, [dropoffs[j]])[0])
 const approach = origins.map(oSite => roadTree(net, oSite, pickups))
 return { net, city, m, n, seed, numGroups: effG, group, specs, budget, service, approach }
}

function evProvider(data, F, opts = {}) {
 const { net, numGroups, group, specs, budget, service, approach } = data
 const stats = { coarse: 0, fine: 0, returns: 0, read: 0, hits: 0, tEvalL1: 0, tEvalL2: 0 }
 const initial = Boolean(opts.direct)

 function atom(path, spec, isShared) {
  const lenM = 100 * (path.length - 1)
  const tracWh = lenM * spec.trac
  const auxFactor = spec.auxW / 3600 // Wh per second
  let groups = null
  function prepare() {
   groups = new Map()
   for (let i = 1; i < path.length; i++) {
    const u = path[i - 1], x = u % net.W, y = (u / net.W) | 0
    const zid = (x >> 2) + 20 * (y >> 2)
    groups.set(zid, (groups.get(zid) || 0) + 100)
   }
  }
  return {
   lo: Math.floor(tracWh + auxFactor * lenM / F.Vmax - 1e-6),
   hi: Math.ceil(tracWh + auxFactor * lenM / F.Vmin + 1e-6),
   price: initial ? 4 : 1,
   level: 0,
   ret: isShared,
   refine() {
    const t0 = performance.now()
    if (!groups) prepare()
    if (this.level === 0 && !initial) {
     let l = 0, r = 0, mn = 0, h = 0
     for (const [zid, dist] of groups) {
      const z = F.zones.get(zid)
      l += dist * z.left; r += dist * z.right; mn += dist * z.mean; h += dist * z.upper
     }
     this.lo = Math.max(this.lo, Math.floor(tracWh + auxFactor * Math.max(l, r, mn) - 1e-6))
     this.hi = Math.min(this.hi, Math.ceil(tracWh + auxFactor * h + 1e-6))
     this.level = 1; this.price = 4; stats.coarse++
     stats.tEvalL1 += performance.now() - t0
    } else {
     const vec = new Float64Array(F.K)
     for (const [zid, dist] of groups) {
      const z = F.zones.get(zid).vec
      for (let k = 0; k < vec.length; k++) vec[k] += dist * z[k]
      stats.read += vec.length
     }
     this.lo = this.hi = Math.round(tracWh + auxFactor * tail(vec))
     this.level = 2; stats.fine++; if (isShared) stats.returns++
     stats.tEvalL2 += performance.now() - t0
    }
   }
  }
 }

 const a = service.map((_, j) =>
  approach.map((ps, i) => atom(ps[j], specs[group[i]], false))
 )
 const r = service.map((path, j) =>
  specs.map(sp => atom(path, sp, true))
 )
 const p = service.map(() => 5000)
 return { a, r, group, numGroups, p, b: budget, stats }
}

const rng = random(20261220)
const lines = ['city,m,G,seed,rep,method,ms,tEvalL1,tEvalL2,tOpt,tVer,served,opt,cost,solves,coarse,fine,returns,read']
const modes = ['dense', 'queue+', 'box+', 'star+', 'rows+', 'full+', 'adapt+']
const baseModes = new Set(['dense', 'queue+'])

for (const city of ['ny', 'sf', 'ch']) {
 for (const [m, G] of [[16, 1], [48, 1], [96, 1], [48, 3]]) {
  for (let seed = 46000; seed <= 46008; seed++) {
   const isWarm = seed === 46000
   const data = evWorkload(city, m, m, seed, G)
   const F = trafficField(city, Math.imul(seed ^ (G * 1315423911), 0x9e3779b1) >>> 0, 1024)
   const refQ = evProvider(data, F, { direct: true })
   baselineV2(refQ, 'dense', 0)
   const exactMat = refQ.a.map((row, j) => row.map((x, i) => {
    const y = refQ.r[j][data.group[i]]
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
     const q = evProvider(data, F, { direct: mode === 'dense' })
     const z = baseModes.has(mode) ? baselineV2(q, mode, 0) : fastV2(q, mode, 0)
     const ms = performance.now() - t0
     const M = z.match.map(i => i >= m ? -1 : i)
     const cost = totalGrouped(refQ, M, 'lo')
     assert.equal(cost, refOpt, `EV opt mismatch ${city} m=${m} G=${G} ${mode}`)
     assert.equal(z.gap, 0)
     if (rep === 1) assert.equal(checkGrouped(q, M).gap, 0)
     const s = q.stats
     if (!isWarm) {
      lines.push([
       city, m, G, seed, rep, mode,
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

fs.writeFileSync('results_v2/vldb_ev.csv', lines.join('\n') + '\n')
console.log(`Wrote results_v2/vldb_ev.csv (${lines.length - 1} rows)`)
