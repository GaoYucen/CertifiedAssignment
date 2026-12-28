#pragma once
#include "so.hpp"

static SO::Real pred23;
static std::string loaded_so_key;

static std::string model_cfg_key(const std::string& tag, int m, int K) {
    if (tag == "gust" && K == 1024 && m == 256) return "gust1k256";
    if ((tag == "gust" || tag == "memo") && K == 4096 && m == 256) return "memo4k256";
    if (tag == "gust" && K == 1024 && m == 512) return "gust1k512";
    if (tag == "cvar" && K == 4096 && m == 256) return "cvar4k256";
    if (tag == "ev"   && K == 4096 && m == 256) return "ev4k256";
    assert(false && "unknown model_cfg_key");
    return "";
}

static void ensure_so_loaded(const std::string& tag, int m, int K, const std::string& city) {
    std::string key = model_cfg_key(tag, m, K) + "-" + city;
    if (loaded_so_key == key) return;
    std::ifstream mod("models/" + key);
    assert(mod.good());
    pred23.resize(2 * m);
    for (auto& v : pred23) {
        mod >> v;
        assert(mod && std::isfinite(v));
    }
    loaded_so_key = key;
}

static RunResult warm_run(QueryEnv& q, bool learned) {
    const double start = now_ms();
    q.direct = true;
    for (auto& r : q.r) q.refine(r);
    for (auto& a : q.a) q.refine(a);
    const int n = q.n;
    assert(n == q.m);
    const double after_eval = now_ms();
    SO::Vec w(n * n);
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
        const double c = q.a[i * n + j].lo + q.r[i].lo;
        w[i * n + j] = c <= q.b[j] ? int(std::max(0., q.p[i] - c)) : 0;
    }
    q.graph_ms = now_ms() - after_eval;
    double clock = now_ms();
    auto d = SO::project(w, learned ? pred23 : SO::Real(2 * n, 0.), n);
    q.decision = now_ms() - clock;
    clock = now_ms();
    auto res = SO::solve(w, std::move(d), n);
    double opt = now_ms() - clock;
    for (int i = 0; i < n; i++) if (!w[i * n + res.M[i]]) res.M[i] = -1;
    return {std::move(res.M), now_ms() - start, q.stats.tEvalL1, q.stats.tEvalL2, opt, 0, res.rounds, q.stats.coarse, q.stats.fine, q.stats.returns};
}
