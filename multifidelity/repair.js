'use strict'
// Exact primal-dual incremental repair for rectangular bipartite assignment
// with an implicit private deferral option (-1) and lazy cost increases.
//
// Given a dual-feasible state (match, u, q) where u[r] <= A[r][k] + q[k],
// u[r] <= p[r], q[k] >= 0, q[k] == 0 for unmatched columns, and every
// unmatched/deferred row is tight (u[r] == p[r]), repairs any subset of
// "broken" matched rows where A[r][match[r]] + q[match[r]] > u[r] in
// O(|B| * m * n) time without ever falling back to a cold O(m^2 n) solve.
function repairShortest(A, p, refresh = null, warm = null) {
 const m = A.length, n = A[0].length
 const owner = new Int32Array(n).fill(-1)
 const match = Array(m).fill(-1)
 const u = new Float64Array(m)
 const q = new Float64Array(n)
 const dRow = new Float64Array(m)
 const dCol = new Float64Array(n)
 const parentCol = new Int32Array(n)
 const settledCol = new Uint8Array(n)
 const reachedRows = new Int32Array(m)
 const rowSeen = new Uint8Array(m)
 const broken = new Uint8Array(m)
 const oldMatched = new Uint8Array(n)

 if (!warm) {
  // Cold start via standard shortest augmenting paths.
  const { shortest } = require('./incremental')
  return shortest(A, p, refresh, null)
 }

 u.set(warm.u)
 q.set(warm.q)
 let brokenCount = 0
 for (let r = 0; r < m; r++) {
  const k = warm.match[r]
  match[r] = k
  if (k >= 0) {
   owner[k] = r
   if (A[r][k] + q[k] > u[r]) {
    broken[r] = 1
    brokenCount++
   }
  }
 }

 if (!brokenCount) {
  let cost = 0
  for (let r = 0; r < m; r++) cost += match[r] < 0 ? p[r] : A[r][match[r]]
  return { cost, match, u, q, repaired: 0 }
 }

 let repaired = 0
 for (let r0 = 0; r0 < m; r0++) {
  if (!broken[r0]) continue
  const i0 = match[r0]
  if (i0 < 0) { broken[r0] = 0; continue }
  const delta = A[r0][i0] + q[i0] - u[r0]
  if (delta <= 0) { broken[r0] = 0; continue }
  repaired++

  // Dijkstra from r0 to target i0 in the residual graph of M \ {(r0, i0)},
  // capped at distance delta.
  dRow.fill(Infinity)
  dCol.fill(Infinity)
  parentCol.fill(-2)
  settledCol.fill(0)
  rowSeen.fill(0)
  let rLen = 0
  let dT = Infinity
  let settledT = false
  let parentTType = 0 // 1 = defer(row), 2 = freeCol(col)
  let parentTIdx = -1

  function reachRow(r, time) {
   if (rowSeen[r]) return
   rowSeen[r] = 1
   dRow[r] = time
   reachedRows[rLen++] = r
   const base = time - u[r]
   const defDist = base + p[r]
   if (!settledT && defDist < dT) {
    dT = defDist
    parentTType = 1
    parentTIdx = r
   }
   const row = A[r]
   for (let k = 0; k < n; k++) {
    if (settledCol[k]) continue
    if (r === r0 && k === i0) continue
    const t = base + row[k] + q[k]
    if (t < dCol[k]) {
     dCol[k] = t
     parentCol[k] = r
    }
   }
  }

  reachRow(r0, 0)
  let dStar = delta
  let augmented = false

  for (;;) {
   let best = delta
   let kind = 0 // 0 = stop at delta, 1 = settle T, 2 = settle col
   let bestCol = -1
   if (!settledT && dT < best) {
    best = dT
    kind = 1
   }
   for (let k = 0; k < n; k++) {
    if (!settledCol[k] && dCol[k] < best) {
     best = dCol[k]
     kind = 2
     bestCol = k
    }
   }
   if (kind === 0) {
    dStar = delta
    break
   }
   if (kind === 1) {
    settledT = true
    for (let k = 0; k < n; k++) {
     if (!settledCol[k] && owner[k] >= 0) {
      const t = dT + q[k]
      if (t < dCol[k]) {
       dCol[k] = t
       parentCol[k] = -1
      }
     }
    }
    for (let r = 0; r < m; r++) {
     if (match[r] < 0 && !rowSeen[r]) reachRow(r, dT)
    }
    continue
   }
   // kind === 2: tentative column bestCol
   const src = parentCol[bestCol]
   if (src >= 0 && refresh && refresh(src, bestCol)) {
    // Recompute dCol[bestCol] from all reached rows and (if settled) T.
    let bestD = Infinity, bestP = -2
    if (settledT && owner[bestCol] >= 0) {
     bestD = dT + q[bestCol]
     bestP = -1
    }
    for (let l = 0; l < rLen; l++) {
     const r = reachedRows[l]
     if (r === r0 && bestCol === i0) continue
     const t = dRow[r] + A[r][bestCol] + q[bestCol] - u[r]
     if (t < bestD) { bestD = t; bestP = r }
    }
    dCol[bestCol] = bestD
    parentCol[bestCol] = bestP
    continue
   }

   settledCol[bestCol] = 1
   if (bestCol === i0) {
    dStar = best
    augmented = true
    break
   }
   const own = owner[bestCol]
   if (own >= 0) {
    reachRow(own, best)
   } else if (!settledT && best < dT) {
    dT = best
    parentTType = 2
    parentTIdx = bestCol
   }
  }

  // Record which columns were matched BEFORE augmentation for dual update.
  for (let k = 0; k < n; k++) oldMatched[k] = owner[k] >= 0 ? 1 : 0

  // Update potentials to preserve exact dual feasibility and slackness.
  const shift = settledT ? dT : dStar
  for (let r = 0; r < m; r++) {
   const dr = dRow[r] < dStar ? dRow[r] : dStar
   u[r] += shift - dr
  }
  for (let k = 0; k < n; k++) {
   if (oldMatched[k]) {
    const dk = dCol[k] < dStar ? dCol[k] : dStar
    q[k] += shift - dk
   } else {
    q[k] = 0
   }
  }

  broken[r0] = 0
  if (augmented) {
   let cur = i0
   for (;;) {
    const src = parentCol[cur]
    if (src >= 0) {
     const old = match[src]
     match[src] = cur
     owner[cur] = src
     broken[src] = 0
     if (src === r0) break
     if (old >= 0) {
      cur = old
     } else {
      // src was deferred and reached from T
      if (parentTType === 1) {
       const r2 = parentTIdx
       const old2 = match[r2]
       match[r2] = -1
       broken[r2] = 0
       if (r2 === r0) break
       cur = old2
      } else {
       cur = parentTIdx
      }
     }
    } else {
     // cur was reached via T -> cur, so cur becomes free
     owner[cur] = -1
     if (parentTType === 1) {
      const r2 = parentTIdx
      const old2 = match[r2]
      match[r2] = -1
      broken[r2] = 0
      if (r2 === r0) break
      cur = old2
     } else {
      cur = parentTIdx
     }
    }
   }
  }
 }

 let cost = 0
 for (let r = 0; r < m; r++) cost += match[r] < 0 ? p[r] : A[r][match[r]]
 return { cost, match, u, q, repaired }
}

// Dual-warm verification for the transformed regret matrix D(M), starting
// directly from the optimistic assignment (M, u, q).
// Step 1: O(mn) row-tightening lift computes a valid dual (u', q) for D and an
//         immediate dual upper bound on worst-case regret G(M, B). If dualBound <= tol,
//         certifies G <= tol with ZERO Dijkstra calls!
// Step 2: Otherwise calls repairShortest on only the few broken rows where
//         D[r][M[r]] + q[M[r]] > u'[r].
function verifyWarm(D, p, M, uOpt, qOpt, hiTotal, tol, refresh = null) {
 const m = D.length, n = D[0].length
 const u = new Float64Array(m)
 let dualGap = 0
 for (let r = 0; r < m; r++) {
  const i = M[r]
  if (i < 0) {
   u[r] = uOpt[r]
   continue
  }
  const inc = D[r][i] + qOpt[i]
  let bestRival = p[r]
  const row = D[r]
  for (let k = 0; k < n; k++) {
   if (k === i) continue
   const v = row[k] + qOpt[k]
   if (v < bestRival) bestRival = v
  }
  const lifted = inc < bestRival ? inc : bestRival
  u[r] = lifted
  dualGap += inc - lifted
 }
 if (dualGap <= tol) {
  return { cost: hiTotal - dualGap, match: M.slice(), u, q: qOpt.slice(), gap: dualGap, fastCert: true, repaired: 0 }
 }
 const res = repairShortest(D, p, refresh, { match: M, u, q: qOpt })
 return { ...res, gap: hiTotal - res.cost, fastCert: false }
}

module.exports = { repairShortest, verifyWarm }
