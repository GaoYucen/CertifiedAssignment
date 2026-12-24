'use strict'
// Unified v2 engine for Budget-Constrained Assignment Queries with Shared
// (and Grouped-Shared) Expensive Attributes, instantiated on urban UAV
// Pickup-and-Delivery (Approach O_i -> P_j + Shared Service Leg P_j -> D_j).
const { network, tree } = require('./routes')
const { weather, key, bounds, exact, tail, watts, riskIndex } = require('./provider')
const { shortest } = require('./incremental')
const { repairShortest, verifyWarm } = require('./repair')
const { components } = require('./solver')
const { hungarian } = require('../research/mixed')
const { ikm } = require('../research/ikm')
const { random } = require('../engine')
const { t: durParam } = require('./power.json')

// Class definitions for heterogeneous fleets (G >= 1).
// G=1: homogeneous fleet (regulated loaded delivery speed 10 m/s, power scale 1.0).
// G>1: G distinct airframe/cruise classes sharing service legs within each class.
function classSpec(c, G) {
 if (G === 1) return { speed: 10, powerScale: 1.0 }
 const speeds = [10, 8, 12]
 const v = speeds[c % 3]
 // Distinct power scaling across classes within [0.90, 1.14]
 const scale = G <= 4
  ? [1.0, 0.92, 1.08, 1.14][c]
  : 0.90 + 0.24 * (c / Math.max(1, G - 1))
 return { speed: v, powerScale: scale }
}

// Pickup-and-Delivery urban UAV workload with distinct (P_j, D_j) per task
// and G fleet classes (G=1 full sharing, 1<G<n grouped sharing, G=n independent).
function pdWorkload(city, m, n, seed, profile = 'standard', G = 1) {
 const net = network(city), rng = random(seed), pool = net.sites.slice()
 for (let i = pool.length - 1; i > 0; i--) {
  const j = Math.floor(rng() * (i + 1))
  ;[pool[i], pool[j]] = [pool[j], pool[i]]
 }
 const pickups = pool.splice(0, m)
 const dropoffs = pool.splice(0, m)
 const origins = pool.splice(0, n)
 const payload = pickups.map(() => [0, 0.25, 0.5][Math.floor(rng() * 3)])
 const effG = Math.min(G, n)
 const group = Array.from({ length: n }, (_, i) => i % effG)
 const specs = Array.from({ length: effG }, (_, c) => classSpec(c, effG))
 // Unloaded approach speed varies by aircraft (or class speed for heterogeneous)
 const approachSpeed = origins.map((_, i) => effG === 1 ? [8, 10, 12][Math.floor(rng() * 3)] : specs[group[i]].speed)
 const approachScale = origins.map((_, i) => specs[group[i]].powerScale)
 const budget = origins.map(() =>
  Math.round(1000 * ((profile === 'tight' ? 10 : profile === 'ample' ? 36 : 17) + rng() * 19))
 )
 // Service legs: distinct point-to-point shortest paths P_j -> D_j
 const service = pickups.map((pSite, j) => tree(net, pSite, [dropoffs[j]])[0])
 // Approach legs: shortest-path tree from each UAV origin O_i to all pickups P_j
 const approach = origins.map(oSite => tree(net, oSite, pickups))
 return {
  G: net, city, m, n, seed, numGroups: effG, group, specs,
  pickups, dropoffs, origins, payload, approachSpeed, approachScale,
  budget, service, approach
 }
}

// Provider supporting mean energy, aligned CVaR tail risk, and an optional
// high-fidelity segment-level nonlinear wind/power integration kernel (opts.simSteps)
// with provable Level-1 interval enclosures.
function pdProvider(data, F, opts = {}) {
 const { m, n, G: net, numGroups, group, specs, payload, approachSpeed, approachScale, budget, service, approach } = data
 const stats = { coarse: 0, fine: 0, returns: 0, read: 0, hits: 0, tEvalL1: 0, tEvalL2: 0 }
 const memo = new Map(), moments = new Map()
 const units = (q, v) => q * 16 + v
 const simGust = Boolean(opts.gust) // Genuine K-scenario nonlinear crosswind-drag integration without tile exact cache

 function lookup(id, v, coarse) {
  const h = units(id, v), map = coarse ? moments : memo
  if (opts.cache !== false && map.has(h)) {
   if (!coarse) stats.hits++
   return map.get(h)
  }
  const c = F.cache.get(id)
  const val = coarse ? bounds(c, v, F.W) : exact(c, v)
  if (!coarse) stats.read += F.K
  if (opts.cache !== false) map.set(h, val)
  return val
 }

 if (opts.precompute) {
  for (const id of F.cache.keys()) for (const v of [8, 10, 12]) lookup(id, v, false)
 }

 function atom(path, v, kg, powerScale, isShared) {
  const f = (watts(v, kg) * powerScale) / 3.6
  let vertical = 0
  for (let i = 1; i < path.length; i++) vertical += Number(Math.abs(path[i] - path[i - 1]) === net.D)
  const fixed = (durParam[0] + 45 * durParam[2]) / 2 + vertical * 15
  const len = 10 * (path.length - 1 - vertical)
  let groups = null
  function prepare() {
   groups = new Map()
   for (let i = 1; i < path.length; i++) {
    const u = path[i - 1], w = path[i]
    if (Math.abs(w - u) === net.D) continue
    const id = key(net, u, w)
    groups.set(id, (groups.get(id) || 0) + 10)
   }
  }
  // If simGust: L2 computes nonlinear crosswind-drag energy over all F.K wind
  // scenarios directly from the weather field (zero 360 MiB vector index, no scalar
  // tile memoization), using aerodynamic factor 1 + alpha*(|Y|/v)^2 with alpha = 0.08.
  // Since 0 <= (|Y|/v)^2 <= (ymax/v)^2 <= (W/v)^2, L0 and L1 rigorously enclose L2.
  const alpha = simGust ? 0.08 : 0
  const dragMaxGlobal = 1 + alpha * (F.W / v) * (F.W / v)
  const initial = opts.direct || opts.precompute
  return {
   lo: Math.floor(f * (fixed + len / (v + F.W)) - 1e-6),
   hi: Math.ceil(f * (fixed + dragMaxGlobal * len / (v - F.W)) + 1e-6),
   price: initial ? 4 : 1,
   level: 0,
   ret: isShared,
   refine() {
    const t0 = performance.now()
    if (!groups) prepare()
    if (simGust) {
     if (this.level === 0 && !initial) {
      let l = fixed, h = fixed
      for (const [id, dist] of groups) {
       const c = F.cache.get(id)
       const [bl, bh] = lookup(id, v, true)
       const dMax = 1 + alpha * (c.ymax / v) * (c.ymax / v)
       l += dist * bl
       h += dist * bh * dMax
      }
      this.lo = Math.max(this.lo, Math.floor(f * l - 1e-6))
      this.hi = Math.min(this.hi, Math.ceil(f * h + 1e-6))
      this.level = 1; this.price = 4; stats.coarse++
      stats.tEvalL1 += performance.now() - t0
     } else {
      const K = F.K
      const invV2 = alpha / (v * v)
      let totalTime = fixed
      for (const [id, dist] of groups) {
       const c = F.cache.get(id)
       const aVec = c.d % 2 ? c.v : c.u
       const bVec = c.d % 2 ? c.u : c.v
       const sgn = c.d < 2 ? 1 : -1
       let acc = 0
       for (let k = 0; k < K; k++) {
        const x = sgn * aVec[k], y = bVec[k]
        const z = x + Math.sqrt(v * v - y * y)
        acc += (1 + invV2 * y * y) / z
       }
       totalTime += dist * (acc / K)
       stats.read += K
      }
      this.lo = this.hi = Math.round(f * totalTime)
      this.level = 2; stats.fine++; if (isShared) stats.returns++
      stats.tEvalL2 += performance.now() - t0
     }
     return
    }
    if (F.risk) {
     if (this.level === 0 && !initial) {
      let l = 0, r = 0, mean = 0, h = 0
      for (const [id, dist] of groups) {
       const z = F.cache.get(id).risk[v]
       l += z.left * dist; r += z.right * dist; mean += z.mean * dist; h += z.upper * dist
      }
      this.lo = Math.max(this.lo, Math.floor(f * (fixed + Math.max(l, r, mean)) - 1e-6))
      this.hi = Math.min(this.hi, Math.ceil(f * (fixed + h) + 1e-6))
      this.level = 1; this.price = 4; stats.coarse++
      stats.tEvalL1 += performance.now() - t0
     } else {
      const vec = new Float64Array(F.K)
      for (const [id, dist] of groups) {
       const z = F.cache.get(id).risk[v].vec
       for (let i = 0; i < vec.length; i++) vec[i] += dist * z[i]
       stats.read += vec.length
      }
      this.lo = this.hi = Math.round(f * (fixed + tail(vec)))
      this.level = 2; stats.fine++; if (isShared) stats.returns++
      stats.tEvalL2 += performance.now() - t0
     }
     return
    }
    if (this.level === 0 && !initial) {
     let l = fixed, h = fixed
     for (const [id, dist] of groups) {
      const [a0, b0] = lookup(id, v, true)
      l += dist * a0; h += dist * b0
     }
     this.lo = Math.max(this.lo, Math.floor(f * l - 1e-6))
     this.hi = Math.min(this.hi, Math.ceil(f * h + 1e-6))
     stats.coarse++; this.price = 4; this.level = 1
     stats.tEvalL1 += performance.now() - t0
    } else {
     let cost = fixed
     for (const [id, dist] of groups) cost += dist * lookup(id, v, false)
     stats.fine++; if (isShared) stats.returns++
     this.lo = this.hi = Math.round(f * cost); this.level = 2
     stats.tEvalL2 += performance.now() - t0
    }
   }
  }
 }

 // Approach legs a[j][i]: unloaded (0 kg) from origin O_i to pickup P_j
 const a = service.map((_, j) =>
  approach.map((ps, i) => atom(ps[j], approachSpeed[i], 0, approachScale[i], false))
 )
 // Shared service legs r[j][c]: loaded (payload[j]) from P_j to D_j for fleet class c
 const r = service.map((path, j) =>
  specs.map(sp => atom(path, sp.speed, payload[j], sp.powerScale, true))
 )
 const p = service.map(() => 80000)
 return { a, r, group, numGroups, p, b: budget, stats }
}

// Helper: get shared atom for (j, i) whether Q.r is 1D (legacy) or 2D (grouped)
function sharedAtom(Q, j, i) {
 return Q.group ? Q.r[j][Q.group[i]] : Q.r[j]
}

function totalGrouped(Q, M, keyName) {
 let s = 0
 for (let j = 0; j < M.length; j++) {
  const i = M[j]
  s += i < 0 ? Q.p[j] : Q.a[j][i][keyName] + sharedAtom(Q, j, i)[keyName]
 }
 return s
}

// Reference exact verifier for Grouped Sharing (Theorem 1 generalized to R_{j, g(i)})
function checkGrouped(Q, M, independent = false) {
 const { a, b, p, group } = Q, m = a.length, n = b.length
 for (let j = 0; j < m; j++) {
  const i = M[j]
  if (i >= 0 && a[j][i].hi + sharedAtom(Q, j, i).hi > b[i]) return { gap: Infinity }
 }
 const A = a.map((row, j) => row.map((x, i) => {
  const y = sharedAtom(Q, j, i)
  const lo = x.lo + y.lo
  if (lo > b[i]) return Infinity
  if (M[j] === i) return x.hi + y.hi
  const same = !independent && M[j] >= 0 && (!group || group[i] === group[M[j]])
  return x.lo + (same ? y.hi : y.lo)
 }))
 const { cost, match } = hungarian(A, p)
 return { gap: totalGrouped(Q, M, 'hi') - cost, other: match, A }
}

// Residual positive-cycle detector generalized to grouped sharing R_{j, g(i)}
function cyclesGrouped(L, p, M, Q, q, refresh, plain) {
 const n = q.length, m = M.length, root = n, free = new Uint8Array(n).fill(1)
 const group = Q.group || null
 for (const i of M) if (i >= 0) free[i] = 0
 const d = new Float64Array(n + 1), parent = new Int32Array(n + 1).fill(-1)
 const rows = new Int32Array(n + 1), cols = new Int32Array(n + 1), seen = new Int32Array(n + 1)
 const high = new Float64Array(m)
 for (let j = 0; j < m; j++) {
  const i = M[j]
  high[j] = i < 0 ? p[j] : Q.a[j][i].hi + sharedAtom(Q, j, i).hi + q[i]
 }
 for (let pass = 0; pass <= n + 1; pass++) {
  let change = false
  for (let i = 0; i < n; i++) if (!free[i] && d[root] - q[i] > d[i]) {
   d[i] = d[root] - q[i]; parent[i] = root; rows[i] = -1; change = true
  }
  for (let j = 0; j < m; j++) {
   const i = M[j], src = i < 0 ? root : i, v = d[src] + high[j], row = L[j]
   if (i >= 0 && v - p[j] > d[root]) {
    d[root] = v - p[j]; parent[root] = src; rows[root] = j; cols[root] = -1; change = true
   }
   const gi = (i >= 0 && group) ? group[i] : -1
   const rInc = i >= 0 ? sharedAtom(Q, j, i) : null
   const sameAdj = (!plain && i >= 0) ? (rInc.hi - rInc.lo) : 0
   for (let k = 0; k < n; k++) {
    if (k === i) continue
    const dst = free[k] ? root : k
    const adj = (!plain && i >= 0 && (!group || group[k] === gi)) ? sameAdj : 0
    if (v - adj - row[k] - q[k] <= d[dst]) continue
    refresh(j, k)
    const w = v - adj - row[k] - q[k]
    if (w > d[dst]) {
     d[dst] = w; parent[dst] = src; rows[dst] = j; cols[dst] = k; change = true
    }
   }
  }
  if (!change) return []
  seen.fill(-1)
  const out = []
  for (let x = 0; x <= n; x++) if (seen[x] < 0) {
   let y = x
   while (y >= 0 && seen[y] < 0) { seen[y] = x; y = parent[y] }
   if (y >= 0 && seen[y] === x) {
    let h = y, gain = 0
    const list = []
    do {
     const j = rows[h], k = cols[h]
     if (j >= 0) {
      list.push([j, k])
      const i = M[j]
      const adj = (!plain && i >= 0 && k >= 0 && (!group || group[k] === group[i]))
       ? (sharedAtom(Q, j, i).hi - sharedAtom(Q, j, i).lo) : 0
      gain += high[j] - (i < 0 ? 0 : q[i]) - (k < 0 ? p[j] : L[j][k] + adj)
     }
     h = parent[h]
    } while (h !== y)
    if (gain <= 0) throw Error('invalid exchange')
    out.push(list)
   }
  }
  if (out.length) return out
 }
 throw Error('no fixed point')
}

// Upgraded v2 query operator supporting:
// - Primal-dual incremental repair (useRepair = true for *+ modes, false for legacy ablation)
// - Grouped sharing R_{j, g(i)}
// - Optional zero-cost initial check (zeroCheck)
// - Fine-grained phase timing breakdown (tOpt, tVer, tEvalL1, tEvalL2)
function fastV2(Q, mode = 'full+', tol = 0) {
 const { a, r, p, b } = Q, m = a.length, n = b.length
 const group = Q.group || null
 const useRepair = mode.endsWith('+') || mode.endsWith('+0')
 const zeroCheck = mode.endsWith('+0')
 const baseMode = mode.replace(/\+0?$/, '')
 const plain = baseMode === 'box' || baseMode === 'independent'
 const full = baseMode === 'full'
 const rowsMode = baseMode === 'rows'
 const adaptMode = baseMode === 'adapt'
 const cycleMode = baseMode === 'cycle'

 let steps = 0, rounds = 0, solves = 0, work = 0, fastCerts = 0, repOpt = 0, repVer = 0
 let tOpt = 0, tVer = 0, optRepairLastMs = 0
 const open = x => x.lo < x.hi
 const rAtom = (j, i) => group ? r[j][group[i]] : r[j]

 function step(x) {
  if (!open(x)) return
  steps++; work += x.price ?? 1; x.refine()
 }
 function low(j, i) {
  const v = a[j][i].lo + rAtom(j, i).lo
  return v > b[i] ? Infinity : v
 }

 // Optional zero-cost certificate check on initial Level-0 box (fixes C1 for P*=0!)
 if (zeroCheck) {
  const L0 = a.map((row, j) => Float64Array.from(row, (_, i) => low(j, i)))
  const t0 = performance.now()
  const res0 = shortest(L0, p)
  tOpt += performance.now() - t0
  solves++
  const M0 = res0.match
  if (M0.every((i, j) => i < 0 || a[j][i].hi + rAtom(j, i).hi <= b[i])) {
   const t1 = performance.now()
   const A0 = a.map((row, j) => Float64Array.from(row, (x, i) => {
    const y = rAtom(j, i)
    if (M0[j] === i) return x.hi + y.hi
    if (L0[j][i] === Infinity) return Infinity
    const same = !plain && M0[j] >= 0 && (!group || group[i] === group[M0[j]])
    return x.lo + (same ? y.hi : y.lo)
   }))
   const hi0 = totalGrouped(Q, M0, 'hi')
   const v0 = verifyWarm(A0, p, M0, res0.u, res0.q, hi0, tol, null)
   tVer += performance.now() - t1
   solves++
   if (v0.fastCert) fastCerts++
   if (v0.gap <= tol) {
    return { steps, rounds: 1, solves, work, gap: v0.gap, match: M0, lo: res0.cost, hi: hi0, fastCerts, repOpt, repVer, tOpt, tVer }
   }
  }
 }

 // Advance shared attributes to Level 1
 if (group) {
  for (let j = 0; j < m; j++) for (const y of r[j]) if (!y.level) step(y)
 } else {
  for (const y of r) if (!y.level) step(y)
 }

 const L = a.map((row, j) => Float64Array.from(row, (_, i) => low(j, i)))
 const A = a.map(() => new Float64Array(n))
 let warm = null

 function update(j, i) {
  const x = a[j][i]
  if (x.level || !open(x)) return false
  step(x); L[j][i] = low(j, i); return true
 }
 function refine(j, i, grp = -1) {
  if (i < 0) {
   if (group) {
    step(r[j][grp])
    for (let k = 0; k < n; k++) if (group[k] === grp) L[j][k] = low(j, k)
   } else {
    step(r[j])
    for (let k = 0; k < n; k++) L[j][k] = low(j, k)
   }
  } else {
   step(a[j][i]); L[j][i] = low(j, i)
  }
 }
 function chooseFeas(j, i) {
  const x = a[j][i], y = rAtom(j, i)
  const sx = open(x) ? (x.hi - x.lo) / (x.price ?? 1) : -1
  const sy = open(y) ? (y.hi - y.lo) / (y.price ?? 1) : -1
  if (sx < 0 && sy < 0) throw Error('stalled')
  if (sx >= sy) refine(j, i)
  else refine(j, -1, group ? group[i] : 0)
 }

 for (;;) {
  const t0 = performance.now(), e0 = (Q.stats ? Q.stats.tEvalL1 + Q.stats.tEvalL2 : 0)
  const wasWarm = warm !== null
  const res = useRepair ? repairShortest(L, p, update, warm) : shortest(L, p, update, warm)
  const e1 = (Q.stats ? Q.stats.tEvalL1 + Q.stats.tEvalL2 : 0)
  const optMs = Math.max(0, performance.now() - t0 - (e1 - e0))
  tOpt += optMs
  if (wasWarm) optRepairLastMs = optMs
  warm = res; rounds++; solves++; repOpt += res.repaired || 0
  const M = res.match

  let changed = false
  for (let j = 0; j < m; j++) {
   const i = M[j]
   if (i >= 0 && a[j][i].hi + rAtom(j, i).hi > b[i]) {
    chooseFeas(j, i); changed = true
   }
  }
  if (changed) continue

  if (cycleMode && !tol) {
   const t1 = performance.now(), ev0 = (Q.stats ? Q.stats.tEvalL1 + Q.stats.tEvalL2 : 0)
   const groups = cyclesGrouped(L, p, M, Q, res.q, update, plain)
   const ev1 = (Q.stats ? Q.stats.tEvalL1 + Q.stats.tEvalL2 : 0)
   tVer += Math.max(0, performance.now() - t1 - (ev1 - ev0))
   if (!groups.length) {
    return { steps, rounds, solves, work, gap: 0, match: M, lo: res.cost, hi: totalGrouped(Q, M, 'hi'), fastCerts, repOpt, repVer, tOpt, tVer }
   }
   for (const list of groups) {
    let best = null, mx = -1
    for (const [j, k] of list) {
     const i = M[j], opts = []
     if (i >= 0) opts.push([j, i, -1, a[j][i]])
     if (k >= 0) opts.push([j, k, -1, a[j][k]])
     if (plain) {
      if (i >= 0) opts.push([j, -1, group ? group[i] : 0, rAtom(j, i)])
      if (k >= 0 && (!group || group[k] !== group[i])) opts.push([j, -1, group ? group[k] : 0, rAtom(j, k)])
     } else if (i >= 0 && k >= 0 && (!group || group[i] === group[k])) {
      if (a[j][k].lo + rAtom(j, k).hi > b[k]) opts.push([j, -1, group ? group[k] : 0, rAtom(j, k)])
     } else {
      if (i >= 0) opts.push([j, -1, group ? group[i] : 0, rAtom(j, i)])
      if (k >= 0) opts.push([j, -1, group ? group[k] : 0, rAtom(j, k)])
     }
     for (const item of opts) {
      const x = item[3]
      if (!open(x)) continue
      const sc = (x.hi - x.lo) / (x.price ?? 1)
      if (sc > mx) { mx = sc; best = item }
     }
    }
    if (!best) throw Error('closed cycle')
    refine(best[0], best[1], best[2])
   }
   continue
  }

  const t1 = performance.now(), ev0 = (Q.stats ? Q.stats.tEvalL1 + Q.stats.tEvalL2 : 0)
  function transformed(j, i) {
   const x = a[j][i], y = rAtom(j, i)
   if (M[j] === i) return x.hi + y.hi
   if (L[j][i] === Infinity) return Infinity
   const same = !plain && M[j] >= 0 && (!group || group[i] === group[M[j]])
   return x.lo + (same ? y.hi : y.lo)
  }
  for (let j = 0; j < m; j++) for (let i = 0; i < n; i++) A[j][i] = transformed(j, i)
  function challenge(j, i) {
   if (update(j, i)) { A[j][i] = transformed(j, i); return true }
   return false
  }
  const hi = totalGrouped(Q, M, 'hi')
  let ver
  if (useRepair) {
   ver = verifyWarm(A, p, M, res.u, res.q, hi, tol, challenge)
  } else {
   const z = shortest(A, p, challenge)
   ver = { ...z, gap: hi - z.cost, fastCert: false, repaired: 0 }
  }
  const ev1 = (Q.stats ? Q.stats.tEvalL1 + Q.stats.tEvalL2 : 0)
  const verLastMs = Math.max(0, performance.now() - t1 - (ev1 - ev0))
  tVer += verLastMs
  solves++
  if (ver.fastCert) fastCerts++
  repVer += ver.repaired || 0
  if (ver.gap <= tol) {
   return { steps, rounds, solves, work, gap: ver.gap, match: M, lo: res.cost, hi, fastCerts, repOpt, repVer, tOpt, tVer }
  }
  const N = ver.match
  for (const { list } of components(M, N, A, p)) {
   // Cost-based adaptive batching budget: number of L2 evaluations equivalent to one
   // incremental round (verification CPU + optimistic repair CPU).
   let adaptBudget = 0
   if (adaptMode && Q.stats && Q.stats.fine > 0) {
    const avgL2 = Math.max(Q.stats.tEvalL2 / Q.stats.fine, 1e-4)
    adaptBudget = (verLastMs + optRepairLastMs) / avgL2
   }
   let bestAtom = null, mx = -1
   const allActive = []
   const rowBests = []
   for (const j of list) {
    const i = M[j], k = N[j], opts = []
    if (i >= 0) opts.push([j, i, -1, a[j][i]])
    if (k >= 0) opts.push([j, k, -1, a[j][k]])
    if (plain) {
     if (i >= 0) opts.push([j, -1, group ? group[i] : 0, rAtom(j, i)])
     if (k >= 0 && (!group || group[k] !== group[i])) opts.push([j, -1, group ? group[k] : 0, rAtom(j, k)])
    } else if (i >= 0 && k >= 0 && (!group || group[i] === group[k])) {
     if (a[j][k].lo + rAtom(j, k).hi > b[k]) opts.push([j, -1, group ? group[k] : 0, rAtom(j, k)])
    } else {
     if (i >= 0) opts.push([j, -1, group ? group[i] : 0, rAtom(j, i)])
     if (k >= 0) opts.push([j, -1, group ? group[k] : 0, rAtom(j, k)])
    }
    let top = -1, rowBest = null
    for (const item of opts) {
     const x = item[3]
     if (!open(x)) continue
     const score = (x.hi - x.lo) / (x.price ?? 1)
     if (score > top) { top = score; rowBest = item }
     allActive.push(item)
     if (score > mx) { mx = score; bestAtom = item }
    }
    if (rowBest) rowBests.push(rowBest)
   }
   if (!bestAtom) throw Error('no refinement')
   let chosen
   if (full) chosen = allActive
   else if (rowsMode) chosen = rowBests
   else if (adaptMode) {
    if (allActive.length <= adaptBudget) chosen = allActive
    else if (rowBests.length <= adaptBudget) chosen = rowBests
    else chosen = [bestAtom]
   } else chosen = [bestAtom]
   for (const [j, i, g] of chosen) refine(j, i, g)
  }
 }
}

// Baselines generalized to grouped sharing + fair Queue+ (using repairShortest)
function baselineV2(Q, mode, tol = 0) {
 const useRepair = mode === 'queue+' || mode === 'global+'
 const base = mode.replace(/\+$/, '')
 const global = base === 'global'
 const eff = global ? 'queue' : base
 const { a, r, b, p } = Q, m = a.length, n = b.length
 const group = Q.group || null
 const rAtom = (j, i) => group ? r[j][group[i]] : r[j]
 let steps = 0, rounds = 0, solves = 0, tOpt = 0, repOpt = 0
 function step(x) { if (x.lo < x.hi) { steps++; x.refine() } }
 function finish(x) { while (x.lo < x.hi) step(x) }
 function cost(j, i) {
  const v = a[j][i].lo + rAtom(j, i).lo
  return v > b[i] ? Infinity : v
 }
 function direct(j, i) { finish(a[j][i]); finish(rAtom(j, i)); return cost(j, i) }

 if (eff === 'dense' || eff === 'index') {
  for (let j = 0; j < m; j++) {
   if (group) r[j].forEach(finish)
   else finish(r[j])
   a[j].forEach(finish)
  }
 }
 if (['queue', 'ikm1', 'gap'].includes(eff)) {
  if (group) for (let j = 0; j < m; j++) r[j].forEach(step)
  else r.forEach(step)
 }
 const L = a.map((row, j) => Float64Array.from(row, (_, i) => {
  if (eff === 'ikm1') step(a[j][i])
  return cost(j, i)
 }))
 if (eff === 'ikm' || eff === 'ikm1') {
  const t0 = performance.now(), ev0 = (Q.stats ? Q.stats.tEvalL1 + Q.stats.tEvalL2 : 0)
  const z = ikm(L.map(row => Array.from(row)), p, direct)
  const ev1 = (Q.stats ? Q.stats.tEvalL1 + Q.stats.tEvalL2 : 0)
  tOpt += Math.max(0, performance.now() - t0 - (ev1 - ev0))
  return { ...z, steps, rounds: 1, solves: 1, hi: z.cost, lo: z.cost, gap: 0, tOpt, tVer: 0, repOpt: 0, repVer: 0, fastCerts: 0 }
 }
 let warm = null
 for (;;) {
  const refresh = (j, i) => {
   const x = a[j][i]
   if (x.level || x.lo === x.hi) return false
   step(x); L[j][i] = cost(j, i); return true
  }
  const t0 = performance.now(), ev0 = (Q.stats ? Q.stats.tEvalL1 + Q.stats.tEvalL2 : 0)
  const useLazy = eff === 'queue' || eff === 'gap'
  const z = useRepair
   ? repairShortest(L, p, useLazy ? refresh : null, warm)
   : shortest(L, p, useLazy ? refresh : null, warm)
  const ev1 = (Q.stats ? Q.stats.tEvalL1 + Q.stats.tEvalL2 : 0)
  tOpt += Math.max(0, performance.now() - t0 - (ev1 - ev0))
  solves++; warm = z; rounds++; repOpt += z.repaired || 0
  if (global && z.match.every((i, j) => i < 0 || a[j][i].hi + rAtom(j, i).hi <= b[i])) {
   const hi = totalGrouped(Q, z.match, 'hi')
   if (hi - z.cost <= tol) return { steps, rounds, solves, match: z.match, hi, lo: z.cost, gap: hi - z.cost, tOpt, tVer: 0, repOpt, repVer: 0, fastCerts: 0 }
  }
  const before = steps
  z.match.forEach((i, j) => {
   if (i < 0) return
   const x = a[j][i], y = rAtom(j, i)
   if (eff === 'staged' || eff === 'queue') { step(x); step(y) }
   else if (eff === 'gap') { step(x.hi - x.lo >= y.hi - y.lo ? x : y) }
   else direct(j, i)
   if (group) {
    const g = group[i]
    for (let k = 0; k < n; k++) if (group[k] === g || k === i) L[j][k] = cost(j, k)
   } else {
    for (let k = 0; k < n; k++) L[j][k] = cost(j, k)
   }
  })
  if (steps === before) return { steps, rounds, solves, match: z.match, hi: z.cost, lo: z.cost, gap: 0, tOpt, tVer: 0, repOpt, repVer: 0, fastCerts: 0 }
 }
}

module.exports = { pdWorkload, pdProvider, fastV2, baselineV2, checkGrouped, totalGrouped, sharedAtom }
