'use strict'
const assert = require('node:assert/strict')
const { shortest } = require('../prototype/incremental')
const { repairShortest, verifyWarm } = require('../prototype/repair')
const { hungarian } = require('../prototype/lib/mixed')
const { random } = require('../prototype/lib/random')

const rng = random(20261216)

function verifyDual(A, p, res) {
 const m = A.length, n = A[0].length
 const used = new Uint8Array(n)
 let primal = 0
 for (let r = 0; r < m; r++) {
  const k = res.match[r]
  assert(res.u[r] <= p[r] + 1e-9, `u[${r}] > p[${r}]`)
  for (let j = 0; j < n; j++) {
   assert(res.u[r] <= A[r][j] + res.q[j] + 1e-9, `dual infeasible at (${r},${j})`)
  }
  if (k >= 0) {
   assert(!used[k], `col ${k} used twice`)
   used[k] = 1
   assert(Math.abs(A[r][k] + res.q[k] - res.u[r]) < 1e-9, `not tight at (${r},${k})`)
   primal += A[r][k]
  } else {
   assert(Math.abs(p[r] - res.u[r]) < 1e-9, `deferred not tight at ${r}`)
   primal += p[r]
  }
 }
 let dual = 0
 for (let r = 0; r < m; r++) dual += res.u[r]
 for (let k = 0; k < n; k++) {
  assert(res.q[k] >= -1e-9, `negative q[${k}]=${res.q[k]}`)
  if (!used[k]) assert(Math.abs(res.q[k]) < 1e-9, `unused col ${k} has q=${res.q[k]}`)
  dual -= res.q[k]
 }
 assert(Math.abs(primal - dual) < 1e-9, `duality gap ${primal} vs ${dual}`)
 assert(Math.abs(primal - res.cost) < 1e-9, `cost mismatch`)
}

// Test 1: 20,000 randomized cost-increase repairs (including q > 0, Inf, deferrals, rectangular)
let totalRepaired = 0, totalRows = 0
for (let t = 0; t < 20000; t++) {
 const m = 1 + Math.floor(rng() * 10)
 const n = 1 + Math.floor(rng() * 10)
 const p = Array.from({ length: m }, () => 1 + Math.floor(rng() * 30))
 const L = Array.from({ length: m }, () =>
  Float64Array.from({ length: n }, () => rng() < 0.2 ? Infinity : Math.floor(rng() * 30))
 )
 const opt0 = shortest(L, p)
 verifyDual(L, p, opt0)

 // Raise random entries (including matched entries and making some Infinity)
 const L2 = L.map(row => Float64Array.from(row))
 const numChanges = 1 + Math.floor(rng() * (m + 2))
 for (let c = 0; c < numChanges; c++) {
  const r = Math.floor(rng() * m), k = Math.floor(rng() * n)
  if (isFinite(L2[r][k])) {
   L2[r][k] = rng() < 0.25 ? Infinity : L2[r][k] + 1 + Math.floor(rng() * 25)
  }
 }
 // Also simulate lazy Level-1 increases on random cells during Dijkstra!
 const hidden = L2.map(row => Float64Array.from(row, v =>
  isFinite(v) && rng() < 0.4 ? (rng() < 0.15 ? Infinity : v + Math.floor(rng() * 15)) : v
 ))
 const revealed = Array.from({ length: m }, () => new Uint8Array(n))
 // Ensure incumbent matched edges start revealed (like in Star) or even unrevealed?
 // Wait: in L2, only non-incumbent or any edge can increase on refresh, as long as
 // matched broken edges are already at their raised value or refresh only increases!
 // Let's keep matched edges of opt0 already revealed in L2 (matching Star's invariant).
 for (let r = 0; r < m; r++) {
  const k = opt0.match[r]
  if (k >= 0) { L2[r][k] = hidden[r][k]; revealed[r][k] = 1 }
 }
 const refresh = (r, k) => {
  if (revealed[r][k]) return false
  revealed[r][k] = 1
  if (hidden[r][k] > L2[r][k]) { L2[r][k] = hidden[r][k]; return true }
  return false
 }

 const res = repairShortest(L2, p, refresh, opt0)
 const ref = hungarian(hidden.map(row => Array.from(row)), p)
 assert.equal(res.cost + 0, ref.cost + 0, `case ${t}: repair=${res.cost} ref=${ref.cost}`)
 verifyDual(L2, p, res)
 // Verify chosen edges in res.match match their true hidden cost
 for (let r = 0; r < m; r++) {
  const k = res.match[r]
  if (k >= 0) assert.equal(L2[r][k], hidden[r][k], `unrevealed chosen edge`)
 }
 totalRepaired += res.repaired
 totalRows += m
}
console.log(`Test 1 PASSED: 20,000 randomized repair cases (avg repaired rows ${(totalRepaired/20000).toFixed(2)} / ${(totalRows/20000).toFixed(2)})`)

// Test 2: 20,000 randomized verifyWarm tests on transformed regret matrices D(M)
let fastCerts = 0
for (let t = 0; t < 20000; t++) {
 const m = 1 + Math.floor(rng() * 10)
 const n = 1 + Math.floor(rng() * 10)
 const p = Array.from({ length: m }, () => 5 + Math.floor(rng() * 40))
 const b = Array.from({ length: n }, () => 15 + Math.floor(rng() * 40))
 const rLo = Array.from({ length: m }, () => Math.floor(rng() * 15))
 const rHi = rLo.map(v => v + Math.floor(rng() * 10))
 const aLo = Array.from({ length: m }, () => Array.from({ length: n }, () => Math.floor(rng() * 20)))
 const aHi = aLo.map(row => row.map(v => v + Math.floor(rng() * 12)))

 const L = aLo.map((row, j) => Float64Array.from(row, (v, i) => v + rLo[j] > b[i] ? Infinity : v + rLo[j]))
 const opt = shortest(L, p)
 const M = opt.match
 // Skip if M violates upper budget
 if (M.some((i, j) => i >= 0 && aHi[j][i] + rHi[j] > b[i])) continue

 const D = aLo.map((row, j) => Float64Array.from(row, (v, i) => {
  if (L[j][i] === Infinity) return Infinity
  if (M[j] === i) return aHi[j][i] + rHi[j]
  return v + (M[j] >= 0 ? rHi[j] : rLo[j])
 }))
 const hiTotal = M.reduce((s, i, j) => s + (i < 0 ? p[j] : aHi[j][i] + rHi[j]), 0)
 const ref = hungarian(D.map(row => Array.from(row)), p)
 const trueGap = hiTotal - ref.cost

 const tol = rng() < 0.7 ? 0 : Math.floor(rng() * 10)
 const vw = verifyWarm(D, p, M, opt.u, opt.q, hiTotal, tol, null)
 if (vw.fastCert) {
  fastCerts++
  assert(trueGap <= vw.gap && vw.gap <= tol, `bad fastCert: true=${trueGap} dual=${vw.gap} tol=${tol}`)
 } else {
  assert.equal(vw.gap, trueGap, `verifyWarm gap mismatch: ${vw.gap} vs ${trueGap}`)
  verifyDual(D, p, vw)
 }
}
console.log(`Test 2 PASSED: verifyWarm matched exact Hungarian on all feasible cases (${fastCerts} zero-Dijkstra dual certificates!)`)
