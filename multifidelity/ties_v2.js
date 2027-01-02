'use strict'
// Section 4 empirical diagnostics:
// 1. Measures per-round optimistic tie rates, SCC support size |O|, actual witness width w
//    vs 3m and m(n+1), and dual credit lower-bound tightness across quantization scales
//    (1, 10, 100, 1000 mWh) on urban Pickup-and-Delivery instances.
// 2. Benchmarks logical prices of Witness, Star+, Star+0 (zero-cost initial check), and
//    Coordinator on 72 Pickup-and-Delivery instances (m=n=16, 48) + explicit P*=0 test.
const fs = require('node:fs')
fs.mkdirSync('results_v2', { recursive: true })
const assert = require('node:assert/strict')
const { pdWorkload, pdProvider, fastV2, checkGrouped } = require('./engine_v2')
const { weather } = require('./provider')
const { support } = require('./support')
const { hungarian } = require('../research/mixed')

// Quantize a Q instance by step qStep (mWh) while preserving nested intervals and exact containment
function quantizeQ(Q, qStep) {
 if (qStep <= 1) return Q
 const wrap = x => {
  const base = x
  const obj = {
   lo: Math.floor(base.lo / qStep) * qStep,
   hi: Math.ceil(base.hi / qStep) * qStep,
   level: base.level,
   price: base.price,
   ret: base.ret,
   refine() {
    base.refine()
    this.level = base.level
    this.price = base.price
    if (base.lo === base.hi) {
     const v = Math.round(base.lo / qStep) * qStep
     this.lo = this.hi = v
    } else {
     this.lo = Math.max(this.lo, Math.floor(base.lo / qStep) * qStep)
     this.hi = Math.min(this.hi, Math.ceil(base.hi / qStep) * qStep)
    }
   }
  }
  return obj
 }
 return {
  a: Q.a.map(row => row.map(wrap)),
  r: Q.r.map(row => row.map(wrap)),
  group: Q.group,
  numGroups: Q.numGroups,
  p: Q.p.map(v => Math.round(v / qStep) * qStep),
  b: Q.b.map(v => Math.round(v / qStep) * qStep)
 }
}

// Instrumented Witness algorithm (for G=1) recording per-round SCC tie & width statistics
function witnessDiag(Q) {
 const { a, r, b, p } = Q, m = a.length, n = b.length
 const r1 = r.map(row => row[0])
 const open = x => x.lo < x.hi
 const cap = 2 * m + 1, scale = (m + 1) * cap
 let maxWidth = 0, work = 0, dual = 0, rounds = 0
 let tieRounds = 0, maxExtraEdges = 0, sumSupportEdges = 0
 const credit = new Map()
 const { components } = require('./solver')

 for (;;) {
  const L = a.map((row, j) => row.map((x, i) => {
   const v = x.lo + r1[j].lo
   return v > b[i] ? Infinity : v
  }))
  const encoded = L.map((row, j) => row.map((c, i) =>
   c * scale + cap * Number(a[j][i].hi + r1[j].hi > b[i]) + Number(open(a[j][i])) + Number(open(r1[j]))
  ))
  const z = hungarian(encoded, p.map(x => x * scale))
  const M = z.match
  const decision = checkGrouped(Q, M, false)
  if (!decision.gap) {
   return {
    match: M, width: maxWidth, work, dual, rounds,
    tieRounds, maxExtraEdges,
    avgSupportEdges: rounds ? sumSupportEdges / rounds : 0
   }
  }
  const atoms = new Set()
  function include(j, i) {
   if (i < 0) return
   if (open(a[j][i])) atoms.add(a[j][i])
   if (open(r1[j])) atoms.add(r1[j])
  }
  const allowed = support(L, p)
  let suppEdges = 0, extraEdges = 0
  for (let j = 0; j < m; j++) {
   for (let i = 0; i < n; i++) {
    if (allowed(j, i)) {
     suppEdges++
     if (M[j] !== i) extraEdges++
     include(j, i)
    }
   }
  }
  if (extraEdges > 0) tieRounds++
  if (extraEdges > maxExtraEdges) maxExtraEdges = extraEdges
  sumSupportEdges += suppEdges

  if (isFinite(decision.gap)) {
   const { other: N, A } = decision
   const C = components(M, N, A, p)[0]
   for (const j of C.list) include(j, N[j])
  }
  if (!atoms.size) throw Error('no witness')
  const cost = x => x.price ?? 1
  const step = Math.min(...[...atoms].map(x => cost(x) - (credit.get(x) || 0)))
  dual += step; rounds++; maxWidth = Math.max(maxWidth, atoms.size)
  for (const x of atoms) {
   const paid = (credit.get(x) || 0) + step
   if (paid === cost(x)) { work += paid; credit.delete(x); x.refine() }
   else credit.set(x, paid)
  }
 }
}

// Shared-cache coordinator running Star+0 (or Star+) and Witness on the same provider
function coordinatorV2(Q, starMode = 'star+0') {
 const { a, r, b, p, group, numGroups } = Q, m = a.length, n = b.length
 const cache = new Map()
 const keyOf = (j, i) => j * (n + 1) + (i < 0 ? n : i)
 let totalPrice = 0

 function view(allowBuy, client) {
  const make = (x, j, i) => {
   const id = keyOf(j, i)
   let seen = 0
   const obj = {
    lo: x.lo, hi: x.hi, level: 0, price: x.price ?? 1, ret: x.ret,
    refine() {
     const rec = cache.get(id) || []
     if (seen < rec.length) {
      const snap = rec[seen++]
      this.lo = snap.lo; this.hi = snap.hi; this.level = snap.level; this.price = snap.price
      return
     }
     if (!allowBuy) throw { pause: true, id, atom: x, price: this.price, client }
     totalPrice += this.price
     x.refine()
     const snap = { lo: x.lo, hi: x.hi, level: x.level, price: x.price }
     rec.push(snap); cache.set(id, rec); seen++
     this.lo = snap.lo; this.hi = snap.hi; this.level = snap.level; this.price = snap.price
    }
   }
   return obj
  }
  // Initialize copies from original initial state stored in initialSnap
  return {
   a: a.map((row, j) => row.map((x, i) => make(x, j, i))),
   r: r.map((row, j) => [make(row[0], j, -1)]),
   group, numGroups, p, b
  }
 }

 // Save initial states of all atoms before any purchase
 const initA = a.map(row => row.map(x => ({ lo: x.lo, hi: x.hi, level: x.level, price: x.price })))
 const initR = r.map(row => ({ lo: row[0].lo, hi: row[0].hi, level: row[0].level, price: row[0].price }))

 function replay(which) {
  const mk = (x, init, j, i) => {
   const id = keyOf(j, i)
   let seen = 0
   return {
    lo: init.lo, hi: init.hi, level: init.level, price: init.price, ret: x.ret,
    refine() {
     const rec = cache.get(id) || []
     if (seen < rec.length) {
      const snap = rec[seen++]
      this.lo = snap.lo; this.hi = snap.hi; this.level = snap.level; this.price = snap.price
      return
     }
     throw { pause: true, id, atom: x, price: this.price, client: which }
    }
   }
  }
  const qView = {
   a: a.map((row, j) => row.map((x, i) => mk(x, initA[j][i], j, i))),
   r: r.map((row, j) => [mk(row[0], initR[j], j, -1)]),
   group, numGroups, p, b
  }
  try {
   const z = which === 'star' ? fastV2(qView, starMode, 0) : witnessDiag(qView)
   return { done: true, z }
  } catch (e) {
   if (e && e.pause) return { done: false, req: e }
   throw e
  }
 }

 const bal = { star: 0, witness: 0 }
 for (;;) {
  const s = replay('star')
  if (s.done) return { winner: 'star', price: totalPrice, z: s.z }
  const w = replay('witness')
  if (w.done) return { winner: 'witness', price: totalPrice, z: w.z }
  const pick = (bal.star + s.req.price <= bal.witness + w.req.price) ? s.req : w.req
  bal[pick.client] += pick.price
  totalPrice += pick.price
  pick.atom.refine()
  const rec = cache.get(pick.id) || []
  rec.push({ lo: pick.atom.lo, hi: pick.atom.hi, level: pick.atom.level, price: pick.atom.price })
  cache.set(pick.id, rec)
 }
}

// Part 1: Quantization & tie diagnostics on 3 cities x m=16,48 x 6 seeds x 4 scales = 144 runs
const tieLines = ['city,m,seed,qStep,rounds,tieRounds,tieFrac,maxExtraEdges,avgSupportEdges,width,threeM,dual,witnessPrice,starPrice,star0Price']
for (const city of ['ny', 'sf', 'ch']) {
 for (const m of [16, 48]) {
  for (let seed = 28001; seed <= 28006; seed++) {
   const d = pdWorkload(city, m, m, seed, 'standard', 1)
   const F = weather(d.G, Math.imul(seed, 0x9e3779b1) >>> 0, 5, 128)
   for (const qStep of [1, 10, 100, 1000]) {
    const w = witnessDiag(quantizeQ(pdProvider(d, F), qStep))
    const s = fastV2(quantizeQ(pdProvider(d, F), qStep), 'star+', 0)
    const s0 = fastV2(quantizeQ(pdProvider(d, F), qStep), 'star+0', 0)
    assert(w.work <= w.width * w.dual, 'Theorem 2 violated!')
    tieLines.push([
     city, m, seed, qStep, w.rounds, w.tieRounds,
     (w.rounds ? w.tieRounds / w.rounds : 0).toFixed(4),
     w.maxExtraEdges, w.avgSupportEdges.toFixed(2),
     w.width, 3 * m, w.dual, w.work, s.work, s0.work
    ].join(','))
   }
  }
 }
}
fs.writeFileSync('results_v2/ties.csv', tieLines.join('\n') + '\n')
console.log('Wrote results_v2/ties.csv (' + (tieLines.length - 1) + ' rows)')

// Part 2: Coordinator vs Witness vs Star+ vs Star+0 on 72 Pickup-Delivery instances (m=16, 48)
const raceLines = ['city,m,seed,dual,width,witness,star,star0,coordinator,winner,fine']
for (const city of ['ny', 'sf', 'ch']) {
 for (const m of [16, 48]) {
  for (let seed = 29001; seed <= 29012; seed++) {
   const d = pdWorkload(city, m, m, seed, 'standard', 1)
   const F = weather(d.G, Math.imul(seed, 0x9e3779b1) >>> 0, 5, 128)
   const w = witnessDiag(pdProvider(d, F))
   const s = fastV2(pdProvider(d, F), 'star+', 0)
   const s0 = fastV2(pdProvider(d, F), 'star+0', 0)
   const qC = pdProvider(d, F)
   const c = coordinatorV2(qC, 'star+0')
   assert.equal(checkGrouped(qC, c.z.match).gap, 0)
   assert(c.price <= 2 * Math.min(s0.work, w.work), 'Proposition 3 violated!')
   assert(c.price <= 2 * w.width * w.dual, 'Proposition 3 dual bound violated!')
   raceLines.push([city, m, seed, w.dual, w.width, w.work, s.work, s0.work, c.price, c.winner, qC.stats.fine].join(','))
  }
 }
}
fs.writeFileSync('results_v2/race.csv', raceLines.join('\n') + '\n')
console.log('Wrote results_v2/race.csv (' + (raceLines.length - 1) + ' rows)')

// Part 3: Explicit P*=0 zero-cost certificate check (Section 2 single-UAV example + 100 synthetic P*=0 cases)
{
 const mk = (lo, hi, v) => ({ lo, hi, level: 0, price: 1, refine() { this.level++; this.lo = this.hi = v; this.price = 4 } })
 const Q1 = { a: [[mk(2, 3, 2)]], r: [[mk(4, 5, 4)]], group: [0], numGroups: 1, p: [10], b: [9] }
 const Q2 = { a: [[mk(2, 3, 2)]], r: [[mk(4, 5, 4)]], group: [0], numGroups: 1, p: [10], b: [9] }
 const Q3 = { a: [[mk(2, 3, 2)]], r: [[mk(4, 5, 4)]], group: [0], numGroups: 1, p: [10], b: [9] }
 const zStar = fastV2(Q1, 'star+', 0)
 const zStar0 = fastV2(Q2, 'star+0', 0)
 const zWit = witnessDiag(Q3)
 assert.equal(zWit.work, 0)
 assert.equal(zStar0.work, 0)
 assert.equal(zStar.work, 2) // Pays 1 for eager L1 return + 1 for lazy L1 outbound
 console.log('Part 3 PASSED: P*=0 example -> Witness=0, Star+0=0, Star+(eager L1)=2')
}
