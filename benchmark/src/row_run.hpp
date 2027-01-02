#pragma once
#include "row26.hpp"

static Row26::RowNet net26;
static std::string loaded_row_key;

static void ensure_row_loaded(const std::string& tag, int m, int K, const std::string& city) {
    std::string key = model_cfg_key(tag, m, K) + "-" + city;
    if (loaded_row_key == key) return;
    net26.load("weights/" + key + ".bin");
    loaded_row_key = key;
}

static RunResult row_run(QueryEnv& q, bool learned) {
    const double start = now_ms();
    q.direct = true;
    for (auto& r : q.r) q.refine(r);
    for (auto& a : q.a) q.refine(a);
    const int n = q.n;
    assert(n == q.m);
    const double after_eval = now_ms();
    std::vector<double> c(n * n);
    std::vector<int> m(n);
    std::vector<double> u(n);
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
        const double v = q.a[i * n + j].lo + q.r[i].lo;
        c[i * n + j] = v <= q.b[j] ? std::min(q.p[i], v) : q.p[i];
    }
    q.graph_ms = now_ms() - after_eval;
    double t_inf = now_ms();
    std::vector<double> pred;
    if (learned) {
        net26.infer(n, c.data(), pred);
        for (double& v : pred) v = std::rint(v);
    }
    q.decision = now_ms() - t_inf;
    double t_opt = now_ms();
    double info[4] = {0, 0, 0, 0};
    int rc = runJV(n, c.data(), m.data(), u.data(), learned ? pred.data() : nullptr, learned ? net26.tau : 0.0, info);
    assert(rc == 0);
    double opt = now_ms() - t_opt;
    q.fallbacks = int(info[1]);
    for (int i = 0; i < n; i++) {
        assert(m[i] >= 0 && m[i] < n);
        if (c[i * n + m[i]] == q.p[i]) m[i] = -1;
    }
    return {std::move(m), now_ms() - start, q.stats.tEvalL1, q.stats.tEvalL2, opt, 0, 1, q.stats.coarse, q.stats.fine, q.stats.returns};
}
