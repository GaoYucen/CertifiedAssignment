// Native C++17 (-O3) implementation of Budget-Constrained Assignment Queries
// with Shared Expensive Attributes, Primal-Dual Incremental Repair (Prop. 2),
// Dual-Warm Verification, and Cost-Based Adaptive Batching (Adapt+).
// Benchmarks scaling up to m = n = 1,024 (1,048,576 candidate pairs) on
// municipal 3D building grids (New York, San Francisco, Chicago).
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using Clock = std::chrono::steady_clock;
static inline double now_ms() {
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

static constexpr double INF = std::numeric_limits<double>::infinity();

// Deterministic PRNG matching engine.js (Mulberry32 / LCG-style 32-bit generator)
struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed) {}
    double next() {
        s = s * 1664525u + 1013904223u;
        return static_cast<double>(s) / 4294967296.0;
    }
    int randint(int n) { return static_cast<int>(next() * n); }
};

struct CityGrid {
    std::string name;
    int W = 80, H = 64, D = 5120, N = 15360;
    std::vector<double> heights;
    std::vector<std::vector<std::pair<int, int>>> adj;
    std::vector<int> sites;
};

static std::vector<double> parse_heights(const std::string& json, const std::string& city) {
    std::string key = "\"" + city + "\"";
    size_t pos = json.find(key);
    assert(pos != std::string::npos);
    pos = json.find("\"heights\"", pos);
    assert(pos != std::string::npos);
    pos = json.find('[', pos);
    size_t end = json.find(']', pos);
    std::vector<double> out;
    out.reserve(5120);
    const char* p = json.c_str() + pos + 1;
    const char* lim = json.c_str() + end;
    while (p < lim) {
        while (p < lim && (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r')) ++p;
        if (p >= lim) break;
        char* nxt = nullptr;
        out.push_back(std::strtod(p, &nxt));
        assert(nxt > p);
        p = nxt;
    }
    assert(out.size() == 5120);
    return out;
}

static CityGrid load_city(const std::string& json, const std::string& city, bool road=false) {
    CityGrid g;
    g.name = city;
    g.heights = parse_heights(json, city);
    if (road) g.N=g.D;
    g.adj.resize(g.N);
    auto good = [&](int v) { return road ? g.heights[v]==0 : g.heights[v % g.D] <= 39 + 30 * (v / g.D); };
    const int dirs[6][3] = {{1,0,0},{0,1,0},{-1,0,0},{0,-1,0},{0,0,1},{0,0,-1}};
    for (int u = 0; u < g.N; ++u) {
        if (!good(u)) continue;
        int x = u % g.W, y = (u / g.W) % g.H;
        for (auto& d : dirs) {
            int nx = x + d[0], ny = y + d[1];
            int v = u + d[0] + d[1] * g.W + d[2] * g.D;
            if (nx < 0 || nx >= g.W || ny < 0 || ny >= g.H || v < 0 || v >= g.N || !good(v)) continue;
            g.adj[u].push_back({v, road?100:(d[2] ? 90 : 10)});
        }
    }
    std::vector<uint8_t> seen(g.N, 0);
    for (int u = 0; u < g.D; ++u) {
        if (g.adj[u].empty() || seen[u]) continue;
        std::vector<int> q = {u}, base_nodes;
        seen[u] = 1;
        for (size_t idx = 0; idx < q.size(); ++idx) {
            int cur = q[idx];
            if (cur < g.D) base_nodes.push_back(cur);
            for (auto [v, w] : g.adj[cur]) {
                if (!seen[v]) { seen[v] = 1; q.push_back(v); }
            }
        }
        if (base_nodes.size() > g.sites.size()) g.sites = std::move(base_nodes);
    }
    std::sort(g.sites.begin(), g.sites.end());
    return g;
}

static std::vector<std::vector<int>> shortest_paths(const CityGrid& g, int src, const std::vector<int>& targets) {
    std::vector<int> dist(g.N, 1e9), prev(g.N, -1);
    std::vector<uint8_t> want(g.N, 0);
    int rem = 0;
    for (int t : targets) {
        if (!want[t]) { want[t] = 1; rem++; }
    }
    using P = std::pair<int, int>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
    dist[src] = 0;
    pq.push({0, src});
    while (!pq.empty() && rem > 0) {
        auto [d, u] = pq.top(); pq.pop();
        if (d != dist[u]) continue;
        if (want[u]) { want[u] = 0; rem--; }
        for (auto [v, w] : g.adj[u]) {
            if (dist[v] > d + w) {
                dist[v] = d + w;
                prev[v] = u;
                pq.push({dist[v], v});
            }
        }
    }
    std::vector<std::vector<int>> res;
    res.reserve(targets.size());
    for (int t : targets) {
        std::vector<int> path;
        int cur = t;
        while (cur != src) {
            path.push_back(cur);
            cur = prev[cur];
            assert(cur >= 0);
        }
        path.push_back(src);
        std::reverse(path.begin(), path.end());
        res.push_back(std::move(path));
    }
    return res;
}

struct TileStats {
    double x, y, vx, vy, xmin, ymax;
    int d;
    std::vector<double> u, v;
};

struct WindField {
    double W;
    int K;
    std::vector<TileStats> tiles; // size 3840 (960 * 4)
};

static WindField build_weather(uint32_t seed, double W, int K) {
    WindField F;
    F.W = W; F.K = K;
    F.tiles.resize(960 * 4);
    Rng prng(seed);
    double phase = prng.next() * 2.0 * M_PI;
    for (int id = 0; id < 960; ++id) {
        Rng rng((static_cast<uint32_t>(id + 1) * 47963u) ^ seed);
        int h = id / 320, tx = id % 20, ty = (id / 20) % 16;
        double angle = phase + 0.55 * std::sin(0.43 * tx + 0.3 * h) + 0.7 * std::cos(0.5 * ty - 0.3 * h);
        std::vector<double> a(K), b(K);
        for (int k = 0; k < K; ++k) {
            double theta = angle + 0.4 * std::sin(k * 6.28 / K) + 0.55 * (rng.next() - 0.5);
            double s = W * (0.25 + 0.32 * rng.next() + 0.13 * (1.0 + std::cos(0.27 * tx + 0.4 * ty)) + 0.08 * h);
            a[k] = s * std::cos(theta);
            b[k] = s * std::sin(theta);
        }
        for (int d = 0; d < 4; ++d) {
            double sx = 0, sy = 0, vx = 0, vy = 0, xmin = INF, ymax = 0;
            double sgn = d < 2 ? 1.0 : -1.0;
            for (int k = 0; k < K; ++k) {
                double x = (d % 2 ? b[k] : a[k]) * sgn;
                double y = (d % 2 ? a[k] : b[k]);
                sx += x; sy += y; vx += x * x; vy += y * y;
                if (x < xmin) xmin = x;
                if (std::abs(y) > ymax) ymax = std::abs(y);
            }
            double mx = sx / K, my = sy / K;
            TileStats ts;
            ts.x = mx; ts.y = my;
            ts.vx = std::max(0.0, vx / K - mx * mx);
            ts.vy = std::max(0.0, vy / K - my * my);
            ts.xmin = xmin; ts.ymax = ymax; ts.d = d;
            ts.u = a; ts.v = b;
            F.tiles[id * 4 + d] = std::move(ts);
        }
    }
    return F;
}

static inline int tile_key(int D, int u, int v) {
    int tile = ((u % 80) / 4) + 20 * (((u / 80) % 64) / 4) + 320 * (u / D);
    int dir = (v - u == 1) ? 0 : (v - u == 80 ? 1 : (v - u == -1 ? 2 : 3));
    return tile * 4 + dir;
}

static inline double watts(double v, double kg) {
    return 473.44 + 189.60 * kg + 1.735 * (v - 8.0) + 0.415 * (v - 8.0) * (v - 8.0);
}

struct RouteMeta {
    double f, fixed, len;
    int speed;
    bool is_ret;
    std::vector<std::pair<int, int>> groups; // (tile_key, dist_m)
};

static RouteMeta make_route_meta(const CityGrid& g, const std::vector<int>& path, int v, double kg, bool is_ret) {
    RouteMeta rm;
    rm.f = watts(v, kg) / 3.6;
    rm.speed = v;
    rm.is_ret = is_ret;
    int vertical = 0;
    std::unordered_map<int, int> mp;
    for (size_t i = 1; i < path.size(); ++i) {
        int u = path[i - 1], w = path[i];
        if (std::abs(w - u) == g.D) vertical++;
        else mp[tile_key(g.D, u, w)] += 10;
    }
    rm.fixed = (46.31 + 45.0 * 0.717) / 2.0 + vertical * 15.0;
    rm.len = 10.0 * (static_cast<int>(path.size()) - 1 - vertical);
    rm.groups.assign(mp.begin(), mp.end());
    std::sort(rm.groups.begin(), rm.groups.end());
    return rm;
}

struct Atom {
    double lo, hi;
    int level = 0;
    int price = 1;
    const RouteMeta* meta = nullptr;
};

#include "risk.hpp"

struct EvalStats {
    int coarse = 0, fine = 0, returns = 0;
    double tEvalL1 = 0, tEvalL2 = 0;
};

struct QueryEnv {
    const RiskIndex* risk=nullptr;
    std::vector<double> work;
    bool cachedGust=false;
    int shifts=0, batches=0, fallbacks=0;
    double decision=0, probe=0, graph_ms=0;
    std::string selected;
    int m, n;
    const WindField* F;
    bool gust;
    bool direct;
    std::vector<Atom> a; // m * n
    std::vector<Atom> r; // m
    std::vector<double> p, b;
    // Query-local memoization for mean mode (3840 * 3)
    std::vector<uint8_t> has_mom, has_ex;
    std::vector<std::pair<double, double>> mom_cache;
    std::vector<double> ex_cache;
    EvalStats stats;

    static inline int sidx(int v) { return v == 8 ? 0 : (v == 10 ? 1 : 2); }

    std::pair<double, double> get_moment(int tid, int v) {
        int idx = tid * 3 + sidx(v);
        if (has_mom[idx]) return mom_cache[idx];
        const auto& c = F->tiles[tid];
        double q = std::sqrt(v * v - c.ymax * c.ymax);
        double g = std::sqrt(v * v - c.y * c.y) + c.x;
        double a0 = std::max(v - F->W, q + c.xmin);
        double err = v * v * c.vy / (2.0 * q * q * q) + v * v * (c.vx + c.vy) / (q * q * a0);
        auto res = std::make_pair(1.0 / g, std::min(1.0 / a0, 1.0 / g + err / (g * g)));
        has_mom[idx] = 1;
        mom_cache[idx] = res;
        return res;
    }

    double get_exact_mean(int tid, int v) {
        int idx = tid * 3 + sidx(v);
        if (has_ex[idx]) return ex_cache[idx];
        const auto& c = F->tiles[tid];
        const auto& av = (c.d % 2) ? c.v : c.u;
        const auto& bv = (c.d % 2) ? c.u : c.v;
        double sgn = c.d < 2 ? 1.0 : -1.0;
        double s = 0, vv = v * v;
        int K = F->K;
        for (int k = 0; k < K; ++k) s += 1.0 / (sgn * av[k] + std::sqrt(vv - bv[k] * bv[k]));
        double val = s / K;
        has_ex[idx] = 1;
        ex_cache[idx] = val;
        return val;
    }

    void refine(Atom& at) {
        if (at.lo >= at.hi) return;
        double t0 = now_ms();
        const RouteMeta& rm = *at.meta;
        int v = rm.speed;
        double alpha = gust ? 0.08 : 0.0;
        if(risk){
            bool coarse=!at.level && !direct;
            risk->eval(at,coarse,work);
            at.level=coarse?1:2; at.price=4;
            if(coarse){++stats.coarse; stats.tEvalL1+=now_ms()-t0;}
            else {++stats.fine; stats.returns+=rm.is_ret; stats.tEvalL2+=now_ms()-t0;}
            return;
        }
        if (at.level == 0 && !direct) {
            double l = rm.fixed, h = rm.fixed;
            for (auto [tid, dist] : rm.groups) {
                auto [bl, bh] = get_moment(tid, v);
                double dmax = gust ? (1.0 + alpha * (F->tiles[tid].ymax / v) * (F->tiles[tid].ymax / v)) : 1.0;
                l += dist * bl;
                h += dist * bh * dmax;
            }
            at.lo = std::max(at.lo, std::floor(rm.f * l - 1e-6));
            at.hi = std::min(at.hi, std::ceil(rm.f * h + 1e-6));
            at.level = 1; at.price = 4;
            stats.coarse++;
            stats.tEvalL1 += now_ms() - t0;
        } else {
            double cost = rm.fixed;
            if (gust) {
                double invV2 = alpha / (v * v), vv = v * v;
                int K = F->K;
                for (auto [tid, dist] : rm.groups) {
                    int key=3*tid+sidx(v);
                    if(cachedGust && has_ex[key]){cost+=dist*ex_cache[key];continue;}
                    const auto& c = F->tiles[tid];
                    const auto& av = (c.d % 2) ? c.v : c.u;
                    const auto& bv = (c.d % 2) ? c.u : c.v;
                    double sgn = c.d < 2 ? 1.0 : -1.0;
                    double acc = 0;
                    for (int k = 0; k < K; ++k) {
                        double x = sgn * av[k], y = bv[k];
                        acc += (1.0 + invV2 * y * y) / (x + std::sqrt(vv - y * y));
                    }
                    if(cachedGust){has_ex[key]=1;ex_cache[key]=acc/K;}
                    cost += dist * (acc / K);
                }
            } else {
                for (auto [tid, dist] : rm.groups) cost += dist * get_exact_mean(tid, v);
            }
            double val = std::round(rm.f * cost);
            at.lo = at.hi = val;
            at.level = 2;
            stats.fine++;
            if (rm.is_ret) stats.returns++;
            stats.tEvalL2 += now_ms() - t0;
        }
    }
};

struct MatchState {
    double cost = 0;
    std::vector<int> match;
    std::vector<double> u, q;
    int repaired = 0;
};

template <typename RefreshFn>
static MatchState shortest_cold(int m, int n, const std::vector<double>& A, const std::vector<double>& p, RefreshFn refresh, const MatchState* warm = nullptr) {
    std::vector<int> owner(n, -1), match(m, -1), parent(n, -1), rows(m), settled(n);
    std::vector<double> u(m, 0.0), q(n, 0.0), next(n), entry(m);
    std::vector<uint8_t> used(n), fixed(m, 0);
    if (warm) {
        u = warm->u; q = warm->q;
        for (int i = 0; i < m; ++i) {
            int j = warm->match[i];
            if (j >= 0 && A[i * n + j] + q[j] == u[i]) {
                owner[j] = i; match[i] = j; fixed[i] = 1;
            } else if (j < 0 && p[i] == u[i]) {
                fixed[i] = 1;
            } else if (j >= 0 && q[j] != 0.0) {
                return shortest_cold(m, n, A, p, refresh, nullptr);
            }
        }
    }
    for (int root = 0; root < m; ++root) {
        if (fixed[root]) continue;
        int len = 0, sc = 0, last = -1, end = -1;
        double best = INF;
        std::fill(next.begin(), next.end(), INF);
        std::fill(used.begin(), used.end(), 0);
        auto reach = [&](int i, double time) {
            entry[i] = time; rows[len++] = i;
            double d = time - u[i];
            if (d + p[i] < best) { best = d + p[i]; last = i; }
            const double* row = &A[i * n];
            for (int j = 0; j < n; ++j) if (!used[j]) {
                double t = d + row[j] + q[j];
                if (t < next[j]) { next[j] = t; parent[j] = i; }
            }
        };
        reach(root, 0.0);
        for (;;) {
            double t = best; int j = -1;
            for (int k = 0; k < n; ++k) if (!used[k] && next[k] < t) { t = next[k]; j = k; }
            if (j < 0) break;
            if (refresh(parent[j], j)) {
                double d = INF;
                for (int l = 0; l < len; ++l) {
                    int i = rows[l];
                    double v = entry[i] + A[i * n + j] + q[j] - u[i];
                    if (v < d) { d = v; parent[j] = i; }
                }
                next[j] = d; continue;
            }
            if (owner[j] < 0) { end = j; last = parent[j]; best = t; break; }
            used[j] = 1; settled[sc++] = j; reach(owner[j], t);
        }
        for (int l = 0; l < len; ++l) u[rows[l]] += best - entry[rows[l]];
        for (int l = 0; l < sc; ++l) q[settled[l]] += best - next[settled[l]];
        while (last >= 0) {
            int old = match[last]; match[last] = end;
            if (end >= 0) owner[end] = last;
            if (old < 0) break;
            end = old; last = parent[old];
        }
    }
    double cost = 0;
    for (int i = 0; i < m; ++i) cost += match[i] < 0 ? p[i] : A[i * n + match[i]];
    return {cost, std::move(match), std::move(u), std::move(q), 0};
}

// Proposition 2: Exact Primal-Dual Incremental Repair in C++17
template <typename RefreshFn>
static MatchState repair_shortest(int m, int n, const std::vector<double>& A, const std::vector<double>& p, RefreshFn refresh, const MatchState* warm) {
    if (!warm) return shortest_cold(m, n, A, p, refresh, nullptr);
    std::vector<int> owner(n, -1), match = warm->match;
    std::vector<double> u = warm->u, q = warm->q;
    std::vector<uint8_t> broken(m, 0);
    int broken_cnt = 0;
    for (int r = 0; r < m; ++r) {
        int k = match[r];
        if (k >= 0) {
            owner[k] = r;
            if (A[r * n + k] + q[k] > u[r]) { broken[r] = 1; broken_cnt++; }
        }
    }
    if (!broken_cnt) {
        double cost = 0;
        for (int r = 0; r < m; ++r) cost += match[r] < 0 ? p[r] : A[r * n + match[r]];
        return {cost, std::move(match), std::move(u), std::move(q), 0};
    }

    std::vector<double> dRow(m), dCol(n);
    std::vector<int> parentCol(n), reachedRows(m);
    std::vector<uint8_t> settledCol(n), rowSeen(m), oldMatched(n);
    int repaired = 0;

    for (int r0 = 0; r0 < m; ++r0) {
        if (!broken[r0]) continue;
        int i0 = match[r0];
        if (i0 < 0) { broken[r0] = 0; continue; }
        double delta = A[r0 * n + i0] + q[i0] - u[r0];
        if (delta <= 0.0) { broken[r0] = 0; continue; }
        repaired++;

        std::fill(dRow.begin(), dRow.end(), INF);
        std::fill(dCol.begin(), dCol.end(), INF);
        std::fill(parentCol.begin(), parentCol.end(), -2);
        std::fill(settledCol.begin(), settledCol.end(), 0);
        std::fill(rowSeen.begin(), rowSeen.end(), 0);
        int rLen = 0;
        double dT = INF;
        bool settledT = false;
        int parentTType = 0, parentTIdx = -1;

        auto reachRow = [&](int r, double time) {
            if (rowSeen[r]) return;
            rowSeen[r] = 1; dRow[r] = time; reachedRows[rLen++] = r;
            double base = time - u[r];
            double defDist = base + p[r];
            if (!settledT && defDist < dT) { dT = defDist; parentTType = 1; parentTIdx = r; }
            const double* row = &A[r * n];
            for (int k = 0; k < n; ++k) {
                if (settledCol[k] || (r == r0 && k == i0)) continue;
                double t = base + row[k] + q[k];
                if (t < dCol[k]) { dCol[k] = t; parentCol[k] = r; }
            }
        };

        reachRow(r0, 0.0);
        double dStar = delta;
        bool augmented = false;

        for (;;) {
            double best = delta;
            int kind = 0, bestCol = -1;
            if (!settledT && dT < best) { best = dT; kind = 1; }
            for (int k = 0; k < n; ++k) {
                if (!settledCol[k] && dCol[k] < best) { best = dCol[k]; kind = 2; bestCol = k; }
            }
            if (kind == 0) { dStar = delta; break; }
            if (kind == 1) {
                settledT = true;
                for (int k = 0; k < n; ++k) {
                    if (!settledCol[k] && owner[k] >= 0) {
                        double t = dT + q[k];
                        if (t < dCol[k]) { dCol[k] = t; parentCol[k] = -1; }
                    }
                }
                for (int r = 0; r < m; ++r) {
                    if (match[r] < 0 && !rowSeen[r]) reachRow(r, dT);
                }
                continue;
            }
            int src = parentCol[bestCol];
            if (src >= 0 && refresh(src, bestCol)) {
                double bestD = INF; int bestP = -2;
                if (settledT && owner[bestCol] >= 0) { bestD = dT + q[bestCol]; bestP = -1; }
                for (int l = 0; l < rLen; ++l) {
                    int r = reachedRows[l];
                    if (r == r0 && bestCol == i0) continue;
                    double t = dRow[r] + A[r * n + bestCol] + q[bestCol] - u[r];
                    if (t < bestD) { bestD = t; bestP = r; }
                }
                dCol[bestCol] = bestD; parentCol[bestCol] = bestP;
                continue;
            }
            settledCol[bestCol] = 1;
            if (bestCol == i0) { dStar = best; augmented = true; break; }
            int own = owner[bestCol];
            if (own >= 0) reachRow(own, best);
            else if (!settledT && best < dT) { dT = best; parentTType = 2; parentTIdx = bestCol; }
        }

        for (int k = 0; k < n; ++k) oldMatched[k] = owner[k] >= 0 ? 1 : 0;
        double shift = settledT ? dT : dStar;
        for (int r = 0; r < m; ++r) u[r] += shift - (dRow[r] < dStar ? dRow[r] : dStar);
        for (int k = 0; k < n; ++k) {
            if (oldMatched[k]) q[k] += shift - (dCol[k] < dStar ? dCol[k] : dStar);
            else q[k] = 0.0;
        }
        broken[r0] = 0;
        if (augmented) {
            int cur = i0;
            for (;;) {
                int src = parentCol[cur];
                if (src >= 0) {
                    int old = match[src];
                    match[src] = cur; owner[cur] = src; broken[src] = 0;
                    if (src == r0) break;
                    if (old >= 0) { cur = old; }
                    else {
                        if (parentTType == 1) {
                            int r2 = parentTIdx, old2 = match[r2];
                            match[r2] = -1; broken[r2] = 0;
                            if (r2 == r0) break;
                            cur = old2;
                        } else cur = parentTIdx;
                    }
                } else {
                    owner[cur] = -1;
                    if (parentTType == 1) {
                        int r2 = parentTIdx, old2 = match[r2];
                        match[r2] = -1; broken[r2] = 0;
                        if (r2 == r0) break;
                        cur = old2;
                    } else cur = parentTIdx;
                }
            }
        }
    }
    double cost = 0;
    for (int r = 0; r < m; ++r) cost += match[r] < 0 ? p[r] : A[r * n + match[r]];
    return {cost, std::move(match), std::move(u), std::move(q), repaired};
}

struct RunResult {
    std::vector<int> match;
    double ms, tEvalL1, tEvalL2, tOpt, tVer;
    int solves, coarse, fine, returns;
};

static std::vector<std::vector<int>> find_components(int m, int n, const std::vector<int>& M, const std::vector<int>& N, const std::vector<double>& D, const std::vector<double>& p) {
    std::vector<int> owner(n, -1);
    for (int j = 0; j < m; ++j) if (M[j] >= 0) owner[M[j]] = j;
    std::vector<std::vector<int>> adj(m);
    for (int j = 0; j < m; ++j) {
        int i = N[j];
        if (i < 0 || i == M[j] || owner[i] < 0) continue;
        int k = owner[i];
        adj[j].push_back(k); adj[k].push_back(j);
    }
    std::vector<uint8_t> seen(m, 0);
    std::vector<std::vector<int>> out;
    for (int j = 0; j < m; ++j) {
        if (seen[j] || M[j] == N[j]) continue;
        std::vector<int> list = {j}; seen[j] = 1;
        double gain = 0;
        for (size_t idx = 0; idx < list.size(); ++idx) {
            int k = list[idx];
            gain += (M[k] < 0 ? p[k] : D[k * n + M[k]]) - (N[k] < 0 ? p[k] : D[k * n + N[k]]);
            for (int l : adj[k]) if (!seen[l]) { seen[l] = 1; list.push_back(l); }
        }
        assert(gain >= -1e-6);
        if (gain > 0) out.push_back(std::move(list));
    }
    return out;
}

#include "external.hpp"
#include "xwrap.hpp"
#include "warm.hpp"

static RunResult run_operator(QueryEnv& Q, const std::string& requested) {
    if(requested=="mu"||requested=="cold")return warm_run(Q,requested=="mu");
    if(requested=="xw") return xw_run(Q);
    if(requested=="ikm" || requested=="otc") return external_km(Q,requested=="otc");
    const int m = Q.m, n = Q.n;
    double tStart = now_ms();
    if(requested=="plan"){
        // Charge probes and reuse their intervals/caches. Units are milliseconds.
        // Development-calibrated proxies, fixed before unseen seeds.
        int samples=std::min(8,m), groups=0;
        for(int h=0;h<samples;++h){
            int j=(h*m+m/2)/samples, i=((h*5)%samples*n+n/2)/samples;
            auto& a=Q.a[j*n+i];
            groups+=int(a.meta->groups.size());
            Q.refine(a); Q.refine(a);
        }
        double t2=Q.stats.tEvalL2/samples;
        double rows=double(m)*n;
        double tile=t2*samples/std::max(groups,1);
        bool scalar=!Q.risk&&(!Q.gust||Q.cachedGust);
        double dense=scalar? (rows*(0.000095+0.00000006*m)+tile*Q.has_ex.size())
                           : rows*t2+rows*0.00004;
        double lazy=rows*(0.00008+0.00000018*m)+1.5*m*t2;
        double verify=rows*(0.000035+0.00000010*m);
        if(dense<=lazy) Q.selected="dense";
        else if(0.45*m*t2>verify) Q.selected="adapt+";
        else if(m*t2<0.1*lazy) Q.selected="queue+";
        else Q.selected="shift";
        Q.direct=Q.selected=="dense";
        Q.probe=t2;
        Q.decision=now_ms()-tStart;
    }
#include "plan2.inc"
    const std::string& mode=(requested=="plan"||requested=="plan2")?Q.selected:requested;
    double tOpt = 0, tVer = 0, optRepairLast = 0;
    int solves = 0;

    auto low = [&](int j, int i) {
        double v = Q.a[j * n + i].lo + Q.r[j].lo;
        return v > Q.b[i] ? INF : v;
    };

    if (mode == "dense" || requested=="oracle") {
        for (int j = 0; j < m; ++j) {
            Q.refine(Q.r[j]);
            for (int i = 0; i < n; ++i) Q.refine(Q.a[j * n + i]);
        }
        std::vector<double> L(m * n);
        for (int j = 0; j < m; ++j) for (int i = 0; i < n; ++i) L[j * n + i] = low(j, i);
        double t0 = now_ms();
        auto res = shortest_cold(m, n, L, Q.p, [](int, int) { return false; }, nullptr);
        tOpt = now_ms() - t0; solves = 1;
        if(requested=="oracle"){
            // Full dual and primal check, including complementary slackness on
            // deferred rows and non-owned columns. Never in measured runs.
            std::vector<bool> used(n);
            for(int j=0;j<m;++j){
                int i=res.match[j];
                assert(res.u[j]<=Q.p[j]);
                if(i<0) assert(res.u[j]==Q.p[j]);
                else { assert(!used[i] && L[j*n+i]+res.q[i]==res.u[j]); used[i]=true; }
                for(int k=0;k<n;++k) assert(res.u[j]<=L[j*n+k]+res.q[k]);
            }
            for(int k=0;k<n;++k) assert(res.q[k]>=0 && (used[k]||res.q[k]==0));
        }
        return {std::move(res.match), now_ms() - tStart, Q.stats.tEvalL1, Q.stats.tEvalL2, tOpt, 0.0, solves, Q.stats.coarse, Q.stats.fine, Q.stats.returns};
    }

    for (int j = 0; j < m; ++j) if (!Q.r[j].level) Q.refine(Q.r[j]);
    std::vector<double> L(m * n);
    for (int j = 0; j < m; ++j) for (int i = 0; i < n; ++i) L[j * n + i] = low(j, i);

    auto updateL = [&](int j, int i) -> bool {
        Atom& x = Q.a[j * n + i];
        if (x.level || x.lo >= x.hi) return false;
        Q.refine(x);
        L[j * n + i] = low(j, i);
        return true;
    };

    if (mode == "queue" || mode == "queue+") {
        bool useRep = (mode == "queue+");
        MatchState warm; bool hasWarm = false;
        for (;;) {
            double t0 = now_ms(), e0 = Q.stats.tEvalL1 + Q.stats.tEvalL2;
            MatchState z = useRep
                ? repair_shortest(m, n, L, Q.p, updateL, hasWarm ? &warm : nullptr)
                : shortest_cold(m, n, L, Q.p, updateL, hasWarm ? &warm : nullptr);
            double e1 = Q.stats.tEvalL1 + Q.stats.tEvalL2;
            tOpt += std::max(0.0, now_ms() - t0 - (e1 - e0));
            solves++; warm = std::move(z); hasWarm = true;
            int before = Q.stats.coarse + Q.stats.fine;
            for (int j = 0; j < m; ++j) {
                int i = warm.match[j];
                if (i < 0) continue;
                Q.refine(Q.a[j * n + i]); Q.refine(Q.r[j]);
                for (int k = 0; k < n; ++k) L[j * n + k] = low(j, k);
            }
            if (Q.stats.coarse + Q.stats.fine == before) {
                return {std::move(warm.match), now_ms() - tStart, Q.stats.tEvalL1, Q.stats.tEvalL2, tOpt, 0.0, solves, Q.stats.coarse, Q.stats.fine, Q.stats.returns};
            }
        }
    }

    // Exchange verifiers: box+, full+, rows+, star+, adapt+
    bool plain = (mode == "box+");
    bool full = (mode == "full+");
    bool rowsM = (mode == "rows+");
    const bool shift = mode=="shift" || mode=="cert";
    bool adaptM = (mode == "adapt+" || shift);
    double previousVer=0;
    std::vector<double> D(shift ? 0 : m * n);
    MatchState warm; bool hasWarm = false;

    auto refine_atom = [&](int j, int i) {
        if (i < 0) {
            Q.refine(Q.r[j]);
            for (int k = 0; k < n; ++k) L[j * n + k] = low(j, k);
        } else {
            Q.refine(Q.a[j * n + i]);
            L[j * n + i] = low(j, i);
        }
    };

    for (;;) {
        double t0 = now_ms(), e0 = Q.stats.tEvalL1 + Q.stats.tEvalL2;
        bool wasWarm = hasWarm;
        MatchState res = repair_shortest(m, n, L, Q.p, updateL, hasWarm ? &warm : nullptr);
        double e1 = Q.stats.tEvalL1 + Q.stats.tEvalL2;
        double optMs = std::max(0.0, now_ms() - t0 - (e1 - e0));
        tOpt += optMs;
        if (wasWarm) optRepairLast = optMs;
        solves++; warm = std::move(res); hasWarm = true;
        const auto& M = warm.match;

        // G=1 only. Costs in L already exclude all edges that fail lower admission.
        // If matched approaches are exact, row-shifting u by the full shared
        // width preserves every real-column inequality. Deferral caps the shift.
        if (shift) {
            double tick=now_ms();
            int open=0, conflicts=0;
            for (int j=0;j<m;++j) if (M[j]>=0) {
                int i=M[j]; const Atom &a=Q.a[j*n+i], &r=Q.r[j];
                open += a.hi>a.lo;
                conflicts += a.hi+r.hi>Q.b[i] || warm.u[j]+(r.hi-r.lo)>Q.p[j];
            }
            tVer+=now_ms()-tick;
            if (!open && !conflicts) {
                ++Q.shifts;
                return {M,now_ms()-tStart,Q.stats.tEvalL1,Q.stats.tEvalL2,tOpt,tVer,solves,Q.stats.coarse,Q.stats.fine,Q.stats.returns};
            }
            // Use a first batch to observe actual L2 costs. Compare subsequent
            // batches to measured verification/repair work, never to offline times.
            double estimate=Q.stats.fine ? Q.stats.tEvalL2/Q.stats.fine : 0.;
            if (mode=="shift" && (!open || !Q.stats.fine ||
                   open*estimate<=std::max(previousVer,optMs))) {
                ++Q.batches;
                for (int j=0;j<m;++j) if (M[j]>=0) {
                    int i=M[j]; const Atom &a=Q.a[j*n+i], &r=Q.r[j];
                    if (a.hi>a.lo) refine_atom(j,i);
                    else if (a.hi+r.hi>Q.b[i] || warm.u[j]+(r.hi-r.lo)>Q.p[j]) {
                        assert(r.hi>r.lo);
                        refine_atom(j,-1);
                    }
                }
                continue;
            }
        }
        bool changed = false;
        for (int j = 0; j < m; ++j) {
            int i = M[j];
            if (i >= 0 && Q.a[j * n + i].hi + Q.r[j].hi > Q.b[i]) {
                Atom& x = Q.a[j * n + i]; Atom& y = Q.r[j];
                double sx = x.lo < x.hi ? (x.hi - x.lo) / x.price : -1.0;
                double sy = y.lo < y.hi ? (y.hi - y.lo) / y.price : -1.0;
                assert(sx >= 0 || sy >= 0);
                refine_atom(j, sx >= sy ? i : -1);
                changed = true;
            }
        }
        if (changed) continue;

        double t1 = now_ms(), ev0 = Q.stats.tEvalL1 + Q.stats.tEvalL2;
        if (shift) {
            ++Q.fallbacks;
            if (D.empty()) D.resize(m*n);
        }
        auto transformed = [&](int j, int i) -> double {
            const Atom& x = Q.a[j * n + i]; const Atom& y = Q.r[j];
            if (M[j] == i) return x.hi + y.hi;
            if (!std::isfinite(L[j * n + i])) return INF;
            return x.lo + ((!plain && M[j] >= 0) ? y.hi : y.lo);
        };
        for (int j = 0; j < m; ++j) for (int i = 0; i < n; ++i) D[j * n + i] = transformed(j, i);
        auto challenge = [&](int j, int i) -> bool {
            if (updateL(j, i)) { D[j * n + i] = transformed(j, i); return true; }
            return false;
        };

        double hiTot = 0;
        for (int j = 0; j < m; ++j) hiTot += M[j] < 0 ? Q.p[j] : (Q.a[j * n + M[j]].hi + Q.r[j].hi);

        // O(mn) row-tightening dual lift (Eq. 5-6)
        MatchState vwarm;
        vwarm.match = M; vwarm.u.resize(m); vwarm.q = warm.q;
        double dualGap = 0;
        for (int r = 0; r < m; ++r) {
            int i = M[r];
            if (i < 0) { vwarm.u[r] = warm.u[r]; continue; }
            double inc = D[r * n + i] + warm.q[i];
            double bestR = Q.p[r];
            const double* row = &D[r * n];
            for (int k = 0; k < n; ++k) {
                if (k == i) continue;
                double v = row[k] + warm.q[k];
                if (v < bestR) bestR = v;
            }
            double lifted = inc < bestR ? inc : bestR;
            vwarm.u[r] = lifted;
            dualGap += inc - lifted;
        }

        if (dualGap <= 0.0) {
            double ev1 = Q.stats.tEvalL1 + Q.stats.tEvalL2;
            tVer += std::max(0.0, now_ms() - t1 - (ev1 - ev0));
            solves++;
            return {M, now_ms() - tStart, Q.stats.tEvalL1, Q.stats.tEvalL2, tOpt, tVer, solves, Q.stats.coarse, Q.stats.fine, Q.stats.returns};
        }

        MatchState ver = repair_shortest(m, n, D, Q.p, challenge, &vwarm);
        double ev1 = Q.stats.tEvalL1 + Q.stats.tEvalL2;
        double verLastMs = std::max(0.0, now_ms() - t1 - (ev1 - ev0));
        tVer += verLastMs; previousVer=verLastMs; solves++;
        if (hiTot - ver.cost <= 0.0) {
            return {M, now_ms() - tStart, Q.stats.tEvalL1, Q.stats.tEvalL2, tOpt, tVer, solves, Q.stats.coarse, Q.stats.fine, Q.stats.returns};
        }

        auto comps = find_components(m, n, M, ver.match, D, Q.p);
        for (const auto& list : comps) {
            double adaptBudget = 0.0;
            if (adaptM && Q.stats.fine > 0) {
                double avgL2 = std::max(Q.stats.tEvalL2 / Q.stats.fine, 1e-4);
                adaptBudget = (verLastMs + optRepairLast) / avgL2;
            }
            std::pair<int, int> bestAtom = {-1, -2};
            double mx = -1.0;
            std::vector<std::pair<int, int>> allAct, rowBests;
            for (int j : list) {
                int i = M[j], k = ver.match[j];
                int opts[3]; int oc = 0;
                if (i >= 0) opts[oc++] = i;
                if (k >= 0) opts[oc++] = k;
                if (plain || i < 0 || k < 0 || Q.a[j * n + k].lo + Q.r[j].hi > Q.b[k]) opts[oc++] = -1;
                double top = -1.0; int rBest = -2;
                for (int t = 0; t < oc; ++t) {
                    int col = opts[t];
                    const Atom& x = col < 0 ? Q.r[j] : Q.a[j * n + col];
                    if (x.lo >= x.hi) continue;
                    double sc = (x.hi - x.lo) / x.price;
                    allAct.push_back({j, col});
                    if (sc > top) { top = sc; rBest = col; }
                    if (sc > mx) { mx = sc; bestAtom = {j, col}; }
                }
                if (rBest != -2) rowBests.push_back({j, rBest});
            }
            assert(bestAtom.first >= 0);
            if (full || (adaptM && static_cast<double>(allAct.size()) <= adaptBudget)) {
                for (auto [j, col] : allAct) refine_atom(j, col);
            } else if (rowsM || (adaptM && static_cast<double>(rowBests.size()) <= adaptBudget)) {
                for (auto [j, col] : rowBests) refine_atom(j, col);
            } else {
                refine_atom(bestAtom.first, bestAtom.second);
            }
        }
    }
}

#ifndef UAV_UNIT
static std::string train_path;
int main(int argc, char** argv) {
    // regime m K city seed reps csv modes...
    assert(argc>=9);
    const std::string tag(argv[1]), city(argv[4]);
    int size=std::stoi(argv[2]), K=std::stoi(argv[3]), reps=std::stoi(argv[6]);
    uint32_t seed=std::stoul(argv[5]);
    assert(size>0 && size<=1024 && reps>0 && (city=="ny"||city=="sf"||city=="ch"));
    const bool road=tag=="ev", risk=road||tag=="cvar";
    assert(tag=="gust"||tag=="memo"||tag=="mean"||risk);
    std::vector<std::string> modes(argv+8,argv+argc);
    for(const auto& mode:modes) assert(mode=="plan2"||mode=="mu"||mode=="cold"||mode=="xw"||mode=="ikm"||mode=="otc"||mode=="dense"||mode=="queue"||mode=="queue+"||
        mode=="box+"||mode=="full+"||mode=="adapt+"||mode=="cert"||mode=="shift"||mode=="plan");
    if(std::find(modes.begin(),modes.end(),"mu")!=modes.end()){
        assert((tag=="mean"||tag=="memo"||tag=="gust")&&size==256);
        std::ifstream mod("models/"+(tag=="mean"?tag:std::string("memo"))+"-"+city);
        pred23.resize(512);for(auto &v:pred23){mod>>v;assert(mod&&std::isfinite(v));}
    }
    std::ifstream in("grids.json");
    assert(in.good());
    std::stringstream ss; ss << in.rdbuf();
    std::string json = ss.str();
    CityGrid g = load_city(json,city,road);
    struct Job { std::string regime; int m,K; bool gust; std::vector<std::string> modes; };
    Job job{tag,size,K,tag=="gust"||tag=="memo",modes};
    int m=size,n=size;
    assert(!std::ifstream(argv[7]).good());
    std::ofstream out; if(train_path.empty())out.open(argv[7]); assert(out.good());
    out<<"regime,city,m,K,seed,rep,method,ms,tEvalL1,tEvalL2,tOpt,tVer,opt,cost,solves,coarse,fine,returns,shift,batches,fallbacks,selected,decision,probe,prep,graph_ms\n";
    Rng shuf(seed^20261222u);
    double prep=now_ms();
    Rng rng(seed);
    // Sample m distinct pickups and m distinct dropoffs; origins sampled independently (distinct among origins)
    std::vector<int> pool = g.sites;
    for (int i = static_cast<int>(pool.size()) - 1; i > 0; --i) std::swap(pool[i], pool[rng.randint(i + 1)]);
    assert(static_cast<int>(pool.size()) >= m + 1);
    std::vector<int> pickups(pool.begin(), pool.begin() + m);
    // If 2*m <= sites.size(), disjoint dropoffs; else sample distinct dropoffs != pickup[j]
    std::vector<int> dropoffs(m);
    if (static_cast<int>(pool.size()) >= 2 * m) {
        dropoffs.assign(pool.begin() + m, pool.begin() + 2 * m);
    } else {
        for (int j = 0; j < m; ++j) dropoffs[j] = pool[(j + m) % pool.size()];
    }
    std::vector<int> opool = g.sites;
    for (int i = static_cast<int>(opool.size()) - 1; i > 0; --i) std::swap(opool[i], opool[rng.randint(i + 1)]);
    std::vector<int> origins(opool.begin(), opool.begin() + n);

    std::vector<double> payload(m), budget(n), penalty(m, 80000.0);
    std::vector<int> speed(n);
    const double pChoices[3] = {0.0, 0.25, 0.5};
    const int sChoices[3] = {8, 10, 12};
    for (int j = 0; j < m; ++j) payload[j] = pChoices[rng.randint(3)];
    for (int i = 0; i < n; ++i) {
        speed[i] = sChoices[rng.randint(3)];
        budget[i] = std::round(1000.0 * (17.0 + rng.next() * 19.0));
    }

    if(road){
        assert(int(pool.size())>=3*m);
        origins.assign(pool.begin()+2*m,pool.begin()+3*m);
        Rng ev(seed);
        for(int k=int(pool.size())-1;k>0;--k) ev.next();
        for(int i=0;i<n;++i){budget[i]=round(900+ev.next()*1300);penalty[i]=5000;}
    }
    // Precompute route metadata (outside query timer, matching JS protocol)
    std::vector<RouteMeta> rMeta(m);
    for (int j = 0; j < m; ++j) {
        auto ps = shortest_paths(g, pickups[j], {dropoffs[j]});
        rMeta[j] = road?road_meta(ps[0],true):make_route_meta(g, ps[0], 10, payload[j], true);
    }
    std::vector<RouteMeta> aMeta(m * n);
    for (int i = 0; i < n; ++i) {
        auto ps = shortest_paths(g, origins[i], pickups);
        for (int j = 0; j < m; ++j) aMeta[j * n + i] = road?road_meta(ps[j],false):make_route_meta(g, ps[j], speed[i], 0.0, false);
    }

    WindField F = road?WindField{0.,job.K,{}}:build_weather(seed * 2654435761u, 5.0, job.K);
    std::unique_ptr<RiskIndex> index;
    if(risk) index=std::make_unique<RiskIndex>(F,road,(seed^1315423911u)*0x9e3779b1u);

    auto make_env = [&](bool direct) {
        QueryEnv Q;
        Q.m = m; Q.n = n; Q.F = &F; Q.gust = job.gust; Q.direct = direct;
        Q.risk=index.get(); Q.cachedGust=tag=="memo";
        Q.p = penalty; Q.b = budget;
        Q.has_mom.assign(3840 * 3, 0); Q.mom_cache.resize(3840 * 3);
        Q.has_ex.assign(3840 * 3, 0); Q.ex_cache.resize(3840 * 3);
        Q.a.resize(m * n); Q.r.resize(m);
        double alpha = job.gust ? 0.08 : 0.0;
        for (int j = 0; j < m; ++j) {
            const auto& rm = rMeta[j];
            double dmax = 1.0 + alpha * (F.W / rm.speed) * (F.W / rm.speed);
            Q.r[j] = road?Atom{floor(rm.fixed+rm.f*rm.len/16.-1e-6),ceil(rm.fixed+rm.f*rm.len/3.5+1e-6),0,direct?4:1,&rm}:Atom{std::floor(rm.f * (rm.fixed + rm.len / (rm.speed + F.W)) - 1e-6),
                      std::ceil(rm.f * (rm.fixed + dmax * rm.len / (rm.speed - F.W)) + 1e-6),
                      0, direct ? 4 : 1, &rm};
        }
        for (int j = 0; j < m; ++j) {
            for (int i = 0; i < n; ++i) {
                const auto& rm = aMeta[j * n + i];
                double dmax = 1.0 + alpha * (F.W / rm.speed) * (F.W / rm.speed);
                Q.a[j * n + i] = road?Atom{floor(rm.fixed+rm.f*rm.len/16.-1e-6),ceil(rm.fixed+rm.f*rm.len/3.5+1e-6),0,direct?4:1,&rm}:Atom{std::floor(rm.f * (rm.fixed + rm.len / (rm.speed + F.W)) - 1e-6),
                                  std::ceil(rm.f * (rm.fixed + dmax * rm.len / (rm.speed - F.W)) + 1e-6),
                                  0, direct ? 4 : 1, &rm};
            }
        }
        return Q;
    };

    prep=now_ms()-prep;
    // Exact ground truth reference
    QueryEnv refQ = make_env(true);
    if(tag=="gust") refQ.cachedGust=true; // Algebraically identical tile sums. Untimed oracle only.
    auto refRes = run_operator(refQ, "oracle");
    double refOpt = 0;
    for (int j = 0; j < m; ++j) {
        int i = refRes.match[j];
        refOpt += i < 0 ? refQ.p[j] : (refQ.a[j * n + i].lo + refQ.r[j].lo);
    }


    if(!train_path.empty()){
        std::ofstream f(train_path,std::ios::binary);
        for(int j=0;j<m;j++)for(int i=0;i<n;i++){
            double c=refQ.a[j*n+i].lo+refQ.r[j].lo;
            int w=c<=budget[i]?int(std::max(0.,penalty[j]-c)):0;
            f.write((char*)&w,sizeof(w));
        }
        f.close();assert(f.good());return 0;
    }
    for (int rep = 1; rep <= reps; ++rep) {
        auto order = job.modes;
        for (int i = static_cast<int>(order.size()) - 1; i > 0; --i) std::swap(order[i], order[shuf.randint(i + 1)]);
        for (const auto& mode : order) {
            QueryEnv q = make_env(mode == "dense");
            RunResult rr = run_operator(q, mode);
            // Check all intervals against the exact matrix outside the timer.
            for(size_t k=0;k<q.a.size();++k) assert(q.a[k].lo<=refQ.a[k].lo && q.a[k].hi>=refQ.a[k].lo);
            for(size_t k=0;k<q.r.size();++k) assert(q.r[k].lo<=refQ.r[k].lo && q.r[k].hi>=refQ.r[k].lo);
            // Verify uniqueness, budget feasibility, exact optimality
            std::vector<uint8_t> used(n, 0);
            double realCost = 0;
            for (int j = 0; j < m; ++j) {
                int i = rr.match[j];
                if (i >= 0) {
                    assert(!used[i]); used[i] = 1;
                    double e = refQ.a[j * n + i].lo + refQ.r[j].lo;
                    assert(e <= refQ.b[i]);
                    realCost += e;
                } else realCost += refQ.p[j];
            }
            assert(std::abs(realCost - refOpt) < 1e-6);
            {
                out << job.regime << ',' << g.name << ',' << m << ',' << job.K << ','
                    << seed << ',' << rep << ',' << mode << ','
                    << std::fixed << std::setprecision(4)
                    << rr.ms << ',' << rr.tEvalL1 << ',' << rr.tEvalL2 << ','
                    << rr.tOpt << ',' << rr.tVer << ','
                    << std::setprecision(0) << refOpt << ',' << realCost << ','
                    << rr.solves << ',' << rr.coarse << ',' << rr.fine << ',' << rr.returns << ',' << q.shifts << ',' << q.batches << ',' << q.fallbacks
                    << ',' << (q.selected.empty()?mode:q.selected) << ',' << std::setprecision(6) << q.decision << ',' << q.probe << ',' << prep << ',' << q.graph_ms << '\n';
            }
        }
    }
    out.close(); assert(out.good());
    return 0;
}
#endif
