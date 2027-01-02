'use strict'
// Exhaustive verification & randomized fuzzing of:
// 1. Grouped-sharing Theorem 1 (R_{j, g(i)}) vs full corner enumeration (1,000 cases, G=1..3)
// 2. Seven operators plus cycle+ at zero tolerance on 5,000 randomized
//    multi-level grouped-sharing instances (including P*=0 zero-cost certificate checks!)
// 3. Nonlinear gust-drag high-fidelity kernel enclosure check (simK > 0)
const assert = require('node:assert/strict')
const { fastV2, baselineV2, checkGrouped, totalGrouped, pdWorkload, pdProvider } = require('../prototype/engine_v2')
const { weather } = require('../prototype/provider')
const { hungarian } = require('../prototype/lib/mixed')
const { random } = require('../prototype/lib/random')

const rng = random(20261217)

// Part 1: Verify grouped-sharing Theorem 1 against exhaustive corner enumeration
for (let t = 0; t < 1000; t++) {
 const m = 2, n = 2 + (t % 2)
 const G = 1 + (t % n)
 const group = Array.from({ length: n }, (_, i) => i % G)
 const p = Array.from({ length: m }, () => 8 + Math.floor(rng() * 12))
 const b = Array.from({ length: n }, () => 8 + Math.floor(rng() * 14))
 const a = Array.from({ length: m }, () => Array.from({ length: n }, () => {
  const lo = Math.floor(rng() * 8)
  return { lo, hi: lo + Math.floor(rng() * 4) }
 }))
 const r = Array.from({ length: m }, () => Array.from({ length: G }, () => {
  const lo = Math.floor(rng() * 6)
  return { lo, hi: lo + Math.floor(rng() * 4) }
 }))
 const Q = { a, r, group, numGroups: G, p, b }

 // Collect all atoms to enumerate all 2^(#atoms) corners
 const atoms = []
 for (let j = 0; j < m; j++) {
  for (let i = 0; i < n; i++) atoms.push(a[j][i])
  for (let c = 0; c < G; c++) atoms.push(r[j][c])
 }
 const plans = []
 function genPlans(j, cur, used) {
  if (j === m) { plans.push(cur.slice()); return }
  cur[j] = -1; genPlans(j + 1, cur, used)
  for (let i = 0; i < n; i++) if (!used[i]) {
   used[i] = 1; cur[j] = i; genPlans(j + 1, cur, used); used[i] = 0
  }
 }
 genPlans(0, Array(m), new Uint8Array(n))

 // Pick a random universally feasible plan M (all-deferral always feasible)
 const feas = plans.filter(M => M.every((i, j) => i < 0 || a[j][i].hi + r[j][group[i]].hi <= b[i]))
 const M = feas[Math.floor(rng() * feas.length)]
 const formulaGap = checkGrouped(Q, M, false).gap

 // Enumerate all corners
 let maxRegret = 0
 const totalCorners = 1 << atoms.length
 for (let mask = 0; mask < totalCorners; mask++) {
  const aVal = a.map((row, j) => row.map((x, i) => ((mask >> (j * (n + G) + i)) & 1) ? x.hi : x.lo))
  const rVal = r.map((row, j) => row.map((y, c) => ((mask >> (j * (n + G) + n + c)) & 1) ? y.hi : y.lo))
  const C = aVal.map((row, j) => row.map((v, i) => v + rVal[j][group[i]] <= b[i] ? v + rVal[j][group[i]] : Infinity))
  const opt = hungarian(C, p).cost
  let costM = 0
  for (let j = 0; j < m; j++) costM += M[j] < 0 ? p[j] : C[j][M[j]]
  if (costM - opt > maxRegret) maxRegret = costM - opt
 }
 assert.equal(formulaGap, maxRegret, `Grouped Theorem 1 mismatch at t=${t}, G=${G}: formula=${formulaGap} corner=${maxRegret}`)
}
console.log('Part 1 PASSED: 1,000 grouped-sharing Theorem 1 cases matched exhaustive corner enumeration!')

// Part 2: 5,000 randomized multi-level grouped-sharing fuzz tests across all operators
let zeroCertWins = 0
for (let t = 0; t < 5000; t++) {
 const m = 2 + Math.floor(rng() * 5)
 const n = 2 + Math.floor(rng() * 6)
 const G = [1, 2, Math.min(3, n), n][t % 4]
 const group = Array.from({ length: n }, (_, i) => i % G)
 const p = Array.from({ length: m }, () => 15 + Math.floor(rng() * 25))
 const b = Array.from({ length: n }, () => 14 + Math.floor(rng() * 30))

 function makeSpec() {
  const trueVal = Math.floor(rng() * 14)
  const w1 = Math.floor(rng() * 5)
  const l1 = Math.max(0, trueVal - Math.floor(rng() * (w1 + 1)))
  const h1 = l1 + w1
  const w0 = w1 + Math.floor(rng() * 6)
  const l0 = Math.max(0, l1 - Math.floor(rng() * (w0 - w1 + 1)))
  const h0 = Math.max(h1, l0 + w0)
  return { l0, h0, l1, h1, v: trueVal }
 }
 const aSpec = Array.from({ length: m }, () => Array.from({ length: n }, makeSpec))
 const rSpec = Array.from({ length: m }, () => Array.from({ length: G }, makeSpec))

 function makeQ() {
  const mk = sp => ({
   lo: sp.l0, hi: sp.h0, level: 0, price: 1,
   refine() {
    if (this.level === 0) { this.lo = sp.l1; this.hi = sp.h1; this.level = 1; this.price = 4 }
    else { this.lo = this.hi = sp.v; this.level = 2 }
   }
  })
  return {
   a: aSpec.map(row => row.map(mk)),
   r: rSpec.map(row => row.map(mk)),
   group, numGroups: G, p, b
  }
 }

 const exactC = aSpec.map((row, j) => row.map((x, i) =>
  x.v + rSpec[j][group[i]].v <= b[i] ? x.v + rSpec[j][group[i]].v : Infinity
 ))
 const refOpt = hungarian(exactC, p).cost
 const tol = t % 5 === 0 ? Math.floor(rng() * 8) : 0

 for (const mode of ['queue+', 'star+', 'rows+', 'full+', 'adapt+', 'box+', 'star+0', ...(tol === 0 ? ['cycle+'] : [])]) {
  const q = makeQ()
  const z = mode === 'queue+' ? baselineV2(q, 'queue+', tol) : fastV2(q, mode, tol)
  // Verify distinct aircraft & budget feasibility & regret bound
  const used = new Set()
  let trueCost = 0
  for (let j = 0; j < m; j++) {
   const i = z.match[j]
   if (i >= 0) {
    assert(!used.has(i), `duplicate col in ${mode}`)
    used.add(i)
    assert(isFinite(exactC[j][i]), `budget violated in ${mode}`)
    trueCost += exactC[j][i]
   } else trueCost += p[j]
  }
  assert(trueCost >= refOpt && trueCost - refOpt <= z.gap && z.gap <= tol,
   `regret bound violated in ${mode} t=${t}: true=${trueCost} opt=${refOpt} gap=${z.gap} tol=${tol}`)
  assert(checkGrouped(q, z.match).gap <= tol, `final box does not certify in ${mode}`)
  if (mode === 'star+0' && z.steps === 0) zeroCertWins++
 }
}
console.log(`Part 2 PASSED: 5,000 grouped-sharing multi-level fuzz cases across 7 operators plus cycle+ at zero tolerance (star+0 zero-cost certs: ${zeroCertWins})!`)

// Part 3: Verify nonlinear gust-drag high-fidelity kernel enclosure on NY city grid
const d = pdWorkload('ny', 16, 16, 1201, 'standard', 2)
const F = weather(d.G, 1201, 5, 128)
const qExact = pdProvider(d, F, { gust: true, direct: true })
const qMulti = pdProvider(d, F, { gust: true })
for (let j = 0; j < 16; j++) {
 for (let i = 0; i < 16; i++) {
  qExact.a[j][i].refine()
  const tv = qExact.a[j][i].lo
  assert(qMulti.a[j][i].lo <= tv && tv <= qMulti.a[j][i].hi, 'L0 enclosure failed')
  qMulti.a[j][i].refine()
  assert(qMulti.a[j][i].lo <= tv && tv <= qMulti.a[j][i].hi, 'L1 enclosure failed')
  qMulti.a[j][i].refine()
  assert.equal(qMulti.a[j][i].lo, tv, 'L2 exact mismatch')
 }
 for (let c = 0; c < d.numGroups; c++) {
  qExact.r[j][c].refine()
  const tv = qExact.r[j][c].lo
  assert(qMulti.r[j][c].lo <= tv && tv <= qMulti.r[j][c].hi, 'R L0 enclosure failed')
  qMulti.r[j][c].refine()
  assert(qMulti.r[j][c].lo <= tv && tv <= qMulti.r[j][c].hi, 'R L1 enclosure failed')
  qMulti.r[j][c].refine()
  assert.equal(qMulti.r[j][c].lo, tv, 'R L2 exact mismatch')
 }
}
console.log('Part 3 PASSED: Nonlinear gust-drag kernel L0/L1/L2 enclosures verified on NY grid!')
