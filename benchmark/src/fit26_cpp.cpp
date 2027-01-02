#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include "row26.hpp"

using namespace Row26;

struct Sample {
    std::vector<double> cost; // n*n
    std::vector<float> feat;  // n*F_DIM (standardized)
    std::vector<float> low;   // n*TOPK
    std::vector<int> x;       // optimal assignment
    std::vector<float> y;     // centered normalized dual u
};

static float forward_and_grad(RowNet& net, int n, const Sample& s, bool do_backward, float grad_scale) {
    // Forward with saved activations
    std::vector<float> e0_pre(n * H_DIM), e0_act(n * H_DIM), e0_mu(n), e0_inv(n), z0(n * H_DIM);
    net.enc_fc.forward(n, s.feat.data(), e0_pre.data());
    for (int i = 0; i < n * H_DIM; ++i) e0_act[i] = gelu(e0_pre[i]);
    net.enc_ln.forward(n, e0_act.data(), z0.data(), e0_mu.data(), e0_inv.data());

    std::vector<float> z_in[3], b1_pre[3], b1_act[3], b2_pre[3], bln_mu[3], bln_inv[3], b_out[3];
    std::vector<float> z = z0;
    for (int bi = 0; bi < 3; ++bi) {
        z_in[bi] = z;
        b1_pre[bi].resize(n * H_DIM); b1_act[bi].resize(n * H_DIM);
        b2_pre[bi].resize(n * H_DIM); b_out[bi].resize(n * H_DIM);
        bln_mu[bi].resize(n); bln_inv[bi].resize(n);
        net.blk_fc1[bi].forward(n, z.data(), b1_pre[bi].data());
        for (int i = 0; i < n * H_DIM; ++i) b1_act[bi][i] = gelu(b1_pre[bi][i]);
        net.blk_fc2[bi].forward(n, b1_act[bi].data(), b2_pre[bi].data());
        net.blk_ln[bi].forward(n, b2_pre[bi].data(), b_out[bi].data(), bln_mu[bi].data(), bln_inv[bi].data());
        for (int i = 0; i < n * H_DIM; ++i) z[i] += b_out[bi][i];
    }

    std::vector<float> u(n);
    net.pre.forward(n, z.data(), u.data());

    std::vector<float> red(n * TOPK), e1_pre(n * TOPK * 16), e1_act(n * TOPK * 16), e2(n * TOPK * 16);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < TOPK; ++k)
            red[i * TOPK + k] = s.low[i * TOPK + k] - u[i];
    net.edge1.forward(n * TOPK, red.data(), e1_pre.data());
    for (int i = 0; i < n * TOPK * 16; ++i) e1_act[i] = gelu(e1_pre[i]);
    net.edge2.forward(n * TOPK, e1_act.data(), e2.data());

    std::vector<float> w_soft(n * TOPK), h_in(n * (H_DIM + 16), 0.0f);
    for (int i = 0; i < n; ++i) {
        std::copy(z.data() + i * H_DIM, z.data() + (i + 1) * H_DIM, h_in.data() + i * (H_DIM + 16));
        float mx = -1e30f;
        for (int k = 0; k < TOPK; ++k) mx = std::max(mx, -red[i * TOPK + k]);
        float wsum = 0.0f;
        for (int k = 0; k < TOPK; ++k) { w_soft[i * TOPK + k] = std::exp(-red[i * TOPK + k] - mx); wsum += w_soft[i * TOPK + k]; }
        float* pool = h_in.data() + i * (H_DIM + 16) + H_DIM;
        for (int k = 0; k < TOPK; ++k) {
            w_soft[i * TOPK + k] /= wsum;
            float wk = w_soft[i * TOPK + k];
            const float* ek = e2.data() + (i * TOPK + k) * 16;
            for (int d = 0; d < 16; ++d) pool[d] += wk * ek[d];
        }
    }

    std::vector<float> h1_pre(n * 64), h1_act(n * 64), h2(n);
    net.head1.forward(n, h_in.data(), h1_pre.data());
    for (int i = 0; i < n * 64; ++i) h1_act[i] = gelu(h1_pre[i]);
    net.head2.forward(n, h1_act.data(), h2.data());

    std::vector<float> raw(n), pred(n);
    float mu_out = 0.0f;
    for (int i = 0; i < n; ++i) { raw[i] = u[i] + h2[i]; mu_out += raw[i]; }
    mu_out /= float(n);
    for (int i = 0; i < n; ++i) pred[i] = raw[i] - mu_out;

    // Loss = mean(|pred - y|) + 0.1 * mean(ReLU(c[i, x[i]] - pred[i] - v[x[i]]))
    const float inv_sc = float(1.0 / net.scale);
    float l1 = 0.0f;
    std::vector<float> dpred(n, 0.0f);
    for (int i = 0; i < n; ++i) {
        float diff = pred[i] - s.y[i];
        l1 += std::fabs(diff);
        if (do_backward) dpred[i] += (diff > 0.0f ? 1.0f : (diff < 0.0f ? -1.0f : 0.0f)) / float(n);
    }
    l1 /= float(n);

    std::vector<float> vmin(n, 1e30f);
    std::vector<int> varg(n, -1);
    for (int i = 0; i < n; ++i) {
        const double* ci = s.cost.data() + i * n;
        for (int j = 0; j < n; ++j) {
            float val = float(ci[j]) * inv_sc - pred[i];
            if (val < vmin[j]) { vmin[j] = val; varg[j] = i; }
        }
    }
    float gap_loss = 0.0f;
    for (int i = 0; i < n; ++i) {
        int col = s.x[i];
        float g = float(s.cost[i * n + col]) * inv_sc - pred[i] - vmin[col];
        if (g > 0.0f) {
            gap_loss += g;
            if (do_backward) {
                float coeff = 0.1f / float(n);
                dpred[i] -= coeff;
                dpred[varg[col]] += coeff;
            }
        }
    }
    gap_loss /= float(n);
    float total_loss = l1 + 0.1f * gap_loss;
    if (!do_backward) return total_loss;

    for (int i = 0; i < n; ++i) dpred[i] *= grad_scale;
    float mean_dp = 0.0f;
    for (int i = 0; i < n; ++i) mean_dp += dpred[i];
    mean_dp /= float(n);
    std::vector<float> draw(n);
    for (int i = 0; i < n; ++i) draw[i] = dpred[i] - mean_dp;

    // Backprop through head2, head1
    std::vector<float> dh1_act(n * 64), dh1_pre(n * 64), dh_in(n * (H_DIM + 16));
    net.head2.backward(n, h1_act.data(), draw.data(), dh1_act.data());
    for (int i = 0; i < n * 64; ++i) dh1_pre[i] = dh1_act[i] * gelu_grad(h1_pre[i]);
    net.head1.backward(n, h_in.data(), dh1_pre.data(), dh_in.data());

    std::vector<float> dz(n * H_DIM, 0.0f), du = draw;
    std::vector<float> de2(n * TOPK * 16, 0.0f), dred(n * TOPK, 0.0f);
    for (int i = 0; i < n; ++i) {
        const float* dhi = dh_in.data() + i * (H_DIM + 16);
        for (int d = 0; d < H_DIM; ++d) dz[i * H_DIM + d] += dhi[d];
        const float* dpool = dhi + H_DIM;
        float dw[TOPK];
        float dot_w_dw = 0.0f;
        for (int k = 0; k < TOPK; ++k) {
            float wk = w_soft[i * TOPK + k];
            const float* ek = e2.data() + (i * TOPK + k) * 16;
            float* dek = de2.data() + (i * TOPK + k) * 16;
            float s_dw = 0.0f;
            for (int d = 0; d < 16; ++d) {
                dek[d] = wk * dpool[d];
                s_dw += ek[d] * dpool[d];
            }
            dw[k] = s_dw;
            dot_w_dw += wk * s_dw;
        }
        for (int k = 0; k < TOPK; ++k) {
            float d_neg_red = w_soft[i * TOPK + k] * (dw[k] - dot_w_dw);
            dred[i * TOPK + k] = -d_neg_red;
        }
    }

    std::vector<float> de1_act(n * TOPK * 16), de1_pre(n * TOPK * 16), dred_edge(n * TOPK);
    net.edge2.backward(n * TOPK, e1_act.data(), de2.data(), de1_act.data());
    for (int i = 0; i < n * TOPK * 16; ++i) de1_pre[i] = de1_act[i] * gelu_grad(e1_pre[i]);
    net.edge1.backward(n * TOPK, red.data(), de1_pre.data(), dred_edge.data());
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < TOPK; ++k)
            du[i] -= (dred[i * TOPK + k] + dred_edge[i * TOPK + k]);

    std::vector<float> dz_pre(n * H_DIM);
    net.pre.backward(n, z.data(), du.data(), dz_pre.data());
    for (int i = 0; i < n * H_DIM; ++i) dz[i] += dz_pre[i];

    for (int bi = 2; bi >= 0; --bi) {
        std::vector<float> db2_pre(n * H_DIM), db1_act(n * H_DIM), db1_pre(n * H_DIM), dz_blk(n * H_DIM);
        net.blk_ln[bi].backward(n, b2_pre[bi].data(), bln_mu[bi].data(), bln_inv[bi].data(), dz.data(), db2_pre.data());
        net.blk_fc2[bi].backward(n, b1_act[bi].data(), db2_pre.data(), db1_act.data());
        for (int i = 0; i < n * H_DIM; ++i) db1_pre[i] = db1_act[i] * gelu_grad(b1_pre[bi][i]);
        net.blk_fc1[bi].backward(n, z_in[bi].data(), db1_pre.data(), dz_blk.data());
        for (int i = 0; i < n * H_DIM; ++i) dz[i] += dz_blk[i];
    }

    std::vector<float> de0_act(n * H_DIM), de0_pre(n * H_DIM);
    net.enc_ln.backward(n, e0_act.data(), e0_mu.data(), e0_inv.data(), dz.data(), de0_act.data());
    for (int i = 0; i < n * H_DIM; ++i) de0_pre[i] = de0_act[i] * gelu_grad(e0_pre[i]);
    net.enc_fc.backward(n, s.feat.data(), de0_pre.data(), nullptr);
    return total_loss;
}

static void zero_all(RowNet& net) {
    net.enc_fc.zero_grad(); net.enc_ln.zero_grad();
    for (int b = 0; b < 3; ++b) { net.blk_fc1[b].zero_grad(); net.blk_fc2[b].zero_grad(); net.blk_ln[b].zero_grad(); }
    net.pre.zero_grad(); net.edge1.zero_grad(); net.edge2.zero_grad(); net.head1.zero_grad(); net.head2.zero_grad();
}
static void step_all(RowNet& net, int step, float lr) {
    const float wd = 1e-4f;
    net.enc_fc.step(step, lr, wd); net.enc_ln.step(step, lr);
    for (int b = 0; b < 3; ++b) { net.blk_fc1[b].step(step, lr, wd); net.blk_fc2[b].step(step, lr, wd); net.blk_ln[b].step(step, lr); }
    net.pre.step(step, lr, wd); net.edge1.step(step, lr, wd); net.edge2.step(step, lr, wd);
    net.head1.step(step, lr, wd); net.head2.step(step, lr, wd);
}

int main(int argc, char** argv) {
    assert(argc == 5);
    std::string cfg = argv[1];
    int n = std::stoi(argv[2]);
    double sc = std::stod(argv[3]);
    std::string held_city = argv[4];

    std::string out_path = "weights/" + cfg + "-" + held_city + ".bin";
    if (std::ifstream(out_path).good()) {
        std::cout << out_path << " exists, skipping" << std::endl;
        return 0;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> cities = {"ny", "sf", "ch"};
    int cidx = int(std::find(cities.begin(), cities.end(), held_city) - cities.begin());
    assert(cidx < 3);

    std::vector<Sample> samples;
    samples.reserve(32);
    for (int j = 0; j < 16; ++j) {
        for (int i = 0; i < 3; ++i) {
            if (cities[i] == held_city) continue;
            std::string fpath = "train/" + cfg + "-" + cities[i] + "-" + std::to_string(713000 + 100 * i + j);
            std::ifstream f(fpath, std::ios::binary);
            assert(f.good());
            std::vector<int32_t> w(n * n);
            f.read((char*)w.data(), w.size() * 4);
            assert(f.good());
            Sample s;
            s.cost.resize(n * n);
            for (int k = 0; k < n * n; ++k) s.cost[k] = sc - double(w[k]);
            s.x.resize(n);
            std::vector<double> u(n);
            double info[4];
            int rc = runJV(n, s.cost.data(), s.x.data(), u.data(), nullptr, 0.0, info);
            assert(rc == 0);
            s.y.resize(n);
            double um = 0.0;
            for (int r = 0; r < n; ++r) um += u[r];
            um /= double(n);
            for (int r = 0; r < n; ++r) s.y[r] = float((u[r] - um) / sc);
            RowNet::extract_features(n, s.cost.data(), sc, s.feat, s.low);
            samples.push_back(std::move(s));
        }
    }
    assert(samples.size() == 32);

    // Standardize features using first 28 training matrices only
    RowNet net;
    net.init(7126u + uint32_t(cidx) + 31u * uint32_t(cfg[0]), sc);
    for (int k = 0; k < F_DIM; ++k) {
        double sum = 0.0, sq = 0.0;
        for (int s = 0; s < 28; ++s) {
            for (int r = 0; r < n; ++r) {
                double v = samples[s].feat[r * F_DIM + k];
                sum += v; sq += v * v;
            }
        }
        double cnt = 28.0 * n;
        double mu = sum / cnt;
        double sd = std::max(1e-5, std::sqrt(std::max(0.0, sq / cnt - mu * mu)));
        net.f_mean[k] = float(mu);
        net.f_sd[k] = float(sd);
        for (int s = 0; s < 32; ++s)
            for (int r = 0; r < n; ++r)
                samples[s].feat[r * F_DIM + k] = float((samples[s].feat[r * F_DIM + k] - mu) / sd);
    }

    std::mt19937 shuf(7126u + uint32_t(cidx));
    float lr = 1e-3f;
    float best_val = 1e30f;
    int bad_epochs = 0, step = 0, best_ep = 1;
    RowNet best_net = net;

    std::vector<int> perm(28);
    std::iota(perm.begin(), perm.end(), 0);
    for (int ep = 1; ep <= 32; ++ep) {
        std::shuffle(perm.begin(), perm.end(), shuf);
        for (int b0 = 0; b0 < 28; b0 += 4) {
            zero_all(net);
            int b1 = std::min(28, b0 + 4);
            float gs = 1.0f / float(b1 - b0);
            for (int idx = b0; idx < b1; ++idx) forward_and_grad(net, n, samples[perm[idx]], true, gs);
            step_all(net, ++step, lr);
        }
        float val = 0.0f;
        for (int s = 28; s < 32; ++s) val += forward_and_grad(net, n, samples[s], false, 0.0f);
        val /= 4.0f;
        if (val < best_val) {
            best_val = val; best_ep = ep; best_net = net; bad_epochs = 0;
        } else {
            if (++bad_epochs > 10) { lr *= 0.5f; bad_epochs = 0; }
        }
    }

    // Select fallback tau on the 4 validation matrices
    struct ValRec { double rho, seeded_greedy, cold_greedy; };
    std::vector<ValRec> cand;
    for (int s = 28; s < 32; ++s) {
        std::vector<double> pred;
        best_net.infer(n, samples[s].cost.data(), pred);
        for (double& v : pred) v = std::rint(v);
        std::vector<int> x(n); std::vector<double> u(n);
        double r_info[4], c_info[4];
        assert(runJV(n, samples[s].cost.data(), x.data(), u.data(), pred.data(), 0.0, r_info) == 0);
        assert(runJV(n, samples[s].cost.data(), x.data(), u.data(), nullptr, 0.0, c_info) == 0);
        cand.push_back({r_info[0], r_info[2], c_info[2]});
    }
    double taus[7] = {0.0, 1.01, 1.1, 1.25, 1.5, 2.0, 3.0};
    double best_tau = 0.0, best_score = -1e30;
    for (double t : taus) {
        double score = 0.0;
        for (auto& rec : cand) score += (rec.rho >= t ? rec.seeded_greedy : rec.cold_greedy);
        if (score > best_score) { best_score = score; best_tau = t; }
    }
    best_net.tau = best_tau;
    best_net.save(out_path);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << out_path << " ep=" << best_ep << " val=" << best_val << " tau=" << best_tau << " sec=" << sec << std::endl;
    return 0;
}
