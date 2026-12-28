#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

extern "C" int runJV(int n, const double* cost, int* x, double* row, const double* pred, double tau, double* info);

namespace Row26 {

static constexpr int F_DIM = 21;
static constexpr int H_DIM = 192;
static constexpr int TOPK = 16;

static inline float gelu(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475f));
}
static inline float gelu_grad(float x) {
    float cdf = 0.5f * (1.0f + std::erff(x * 0.7071067811865475f));
    float pdf = 0.3989422804014327f * std::exp(-0.5f * x * x);
    return cdf + x * pdf;
}

struct Linear {
    int in_d = 0, out_d = 0;
    std::vector<float> w, b; // w: [out_d, in_d]
    std::vector<float> gw, gb, mw, vw, mb, vb;

    void init(int in_dim, int out_dim, std::mt19937& rng) {
        in_d = in_dim; out_d = out_dim;
        w.resize(out_d * in_d);
        b.assign(out_d, 0.0f);
        float lim = std::sqrt(1.0f / float(in_d));
        std::uniform_real_distribution<float> dist(-lim, lim);
        for (float& x : w) x = dist(rng);
        for (float& x : b) x = dist(rng);
        gw.assign(w.size(), 0.0f); gb.assign(b.size(), 0.0f);
        mw.assign(w.size(), 0.0f); vw.assign(w.size(), 0.0f);
        mb.assign(b.size(), 0.0f); vb.assign(b.size(), 0.0f);
    }

    void forward(int rows, const float* x, float* y) const {
        for (int r = 0; r < rows; ++r) {
            const float* xr = x + r * in_d;
            float* yr = y + r * out_d;
            for (int o = 0; o < out_d; ++o) {
                const float* wo = w.data() + o * in_d;
                float acc = b[o];
                for (int k = 0; k < in_d; ++k) acc += xr[k] * wo[k];
                yr[o] = acc;
            }
        }
    }

    void backward(int rows, const float* x, const float* dy, float* dx) {
        if (dx) std::fill(dx, dx + rows * in_d, 0.0f);
        for (int r = 0; r < rows; ++r) {
            const float* xr = x + r * in_d;
            const float* dyr = dy + r * out_d;
            float* dxr = dx ? (dx + r * in_d) : nullptr;
            for (int o = 0; o < out_d; ++o) {
                float d = dyr[o];
                gb[o] += d;
                float* gwo = gw.data() + o * in_d;
                const float* wo = w.data() + o * in_d;
                for (int k = 0; k < in_d; ++k) {
                    gwo[k] += d * xr[k];
                    if (dxr) dxr[k] += d * wo[k];
                }
            }
        }
    }

    void zero_grad() {
        std::fill(gw.begin(), gw.end(), 0.0f);
        std::fill(gb.begin(), gb.end(), 0.0f);
    }

    void step(int t, float lr, float wd) {
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        const float bc1 = 1.0f - std::pow(b1, float(t));
        const float bc2 = 1.0f - std::pow(b2, float(t));
        for (size_t i = 0; i < w.size(); ++i) {
            w[i] -= lr * wd * w[i];
            mw[i] = b1 * mw[i] + (1.0f - b1) * gw[i];
            vw[i] = b2 * vw[i] + (1.0f - b2) * gw[i] * gw[i];
            w[i] -= lr * (mw[i] / bc1) / (std::sqrt(vw[i] / bc2) + eps);
        }
        for (size_t i = 0; i < b.size(); ++i) {
            mb[i] = b1 * mb[i] + (1.0f - b1) * gb[i];
            vb[i] = b2 * vb[i] + (1.0f - b2) * gb[i] * gb[i];
            b[i] -= lr * (mb[i] / bc1) / (std::sqrt(vb[i] / bc2) + eps);
        }
    }

    void save(std::ofstream& f) const {
        f.write((const char*)&in_d, sizeof(int));
        f.write((const char*)&out_d, sizeof(int));
        f.write((const char*)w.data(), w.size() * sizeof(float));
        f.write((const char*)b.data(), b.size() * sizeof(float));
    }
    void load(std::ifstream& f) {
        f.read((char*)&in_d, sizeof(int));
        f.read((char*)&out_d, sizeof(int));
        w.resize(out_d * in_d); b.resize(out_d);
        f.read((char*)w.data(), w.size() * sizeof(float));
        f.read((char*)b.data(), b.size() * sizeof(float));
    }
};

struct LayerNorm {
    int d = 0;
    std::vector<float> g, b, gg, gb, mg, vg, mb, vb;

    void init(int dim) {
        d = dim;
        g.assign(d, 1.0f); b.assign(d, 0.0f);
        gg.assign(d, 0.0f); gb.assign(d, 0.0f);
        mg.assign(d, 0.0f); vg.assign(d, 0.0f);
        mb.assign(d, 0.0f); vb.assign(d, 0.0f);
    }

    void forward(int rows, const float* x, float* y, float* mean_out = nullptr, float* inv_std_out = nullptr) const {
        for (int r = 0; r < rows; ++r) {
            const float* xr = x + r * d;
            float* yr = y + r * d;
            float mu = 0.0f;
            for (int k = 0; k < d; ++k) mu += xr[k];
            mu /= float(d);
            float var = 0.0f;
            for (int k = 0; k < d; ++k) { float t = xr[k] - mu; var += t * t; }
            float inv = 1.0f / std::sqrt(var / float(d) + 1e-5f);
            if (mean_out) mean_out[r] = mu;
            if (inv_std_out) inv_std_out[r] = inv;
            for (int k = 0; k < d; ++k) yr[k] = (xr[k] - mu) * inv * g[k] + b[k];
        }
    }

    void backward(int rows, const float* x, const float* mean_in, const float* inv_std_in, const float* dy, float* dx) {
        for (int r = 0; r < rows; ++r) {
            const float* xr = x + r * d;
            const float* dyr = dy + r * d;
            float* dxr = dx + r * d;
            float mu = mean_in[r], inv = inv_std_in[r];
            float sum_dyg = 0.0f, sum_dygx = 0.0f;
            for (int k = 0; k < d; ++k) {
                float xhat = (xr[k] - mu) * inv;
                gg[k] += dyr[k] * xhat;
                gb[k] += dyr[k];
                float dyg = dyr[k] * g[k];
                sum_dyg += dyg;
                sum_dygx += dyg * xhat;
            }
            float inv_d = 1.0f / float(d);
            for (int k = 0; k < d; ++k) {
                float xhat = (xr[k] - mu) * inv;
                dxr[k] = inv * (dyr[k] * g[k] - inv_d * (sum_dyg + xhat * sum_dygx));
            }
        }
    }

    void zero_grad() { std::fill(gg.begin(), gg.end(), 0.0f); std::fill(gb.begin(), gb.end(), 0.0f); }
    void step(int t, float lr) {
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        const float bc1 = 1.0f - std::pow(b1, float(t));
        const float bc2 = 1.0f - std::pow(b2, float(t));
        for (int i = 0; i < d; ++i) {
            mg[i] = b1 * mg[i] + (1.0f - b1) * gg[i];
            vg[i] = b2 * vg[i] + (1.0f - b2) * gg[i] * gg[i];
            g[i] -= lr * (mg[i] / bc1) / (std::sqrt(vg[i] / bc2) + eps);
            mb[i] = b1 * mb[i] + (1.0f - b1) * gb[i];
            vb[i] = b2 * vb[i] + (1.0f - b2) * gb[i] * gb[i];
            b[i] -= lr * (mb[i] / bc1) / (std::sqrt(vb[i] / bc2) + eps);
        }
    }
    void save(std::ofstream& f) const {
        f.write((const char*)&d, sizeof(int));
        f.write((const char*)g.data(), d * sizeof(float));
        f.write((const char*)b.data(), d * sizeof(float));
    }
    void load(std::ifstream& f) {
        f.read((char*)&d, sizeof(int));
        g.resize(d); b.resize(d);
        f.read((char*)g.data(), d * sizeof(float));
        f.read((char*)b.data(), d * sizeof(float));
    }
};

struct RowNet {
    Linear enc_fc;
    LayerNorm enc_ln;
    Linear blk_fc1[3], blk_fc2[3];
    LayerNorm blk_ln[3];
    Linear pre;
    Linear edge1, edge2;
    Linear head1, head2;
    std::array<float, F_DIM> f_mean{}, f_sd{};
    double tau = 0.0;
    double scale = 80000.0;

    void init(uint32_t seed, double sc) {
        scale = sc;
        std::mt19937 rng(seed);
        enc_fc.init(F_DIM, H_DIM, rng);
        enc_ln.init(H_DIM);
        for (int b = 0; b < 3; ++b) {
            blk_fc1[b].init(H_DIM, H_DIM, rng);
            blk_fc2[b].init(H_DIM, H_DIM, rng);
            blk_ln[b].init(H_DIM);
        }
        pre.init(H_DIM, 1, rng);
        edge1.init(1, 16, rng);
        edge2.init(16, 16, rng);
        head1.init(H_DIM + 16, 64, rng);
        head2.init(64, 1, rng);
    }

    static void extract_features(int n, const double* cost, double sc, std::vector<float>& feat, std::vector<float>& low) {
        feat.assign(n * F_DIM, 0.0f);
        low.assign(n * TOPK, 0.0f);
        std::vector<float> c(n * n);
        const float inv_sc = float(1.0 / sc);
        for (int i = 0; i < n * n; ++i) c[i] = float(cost[i]) * inv_sc;

        // Column mins and column ranks
        std::vector<float> col_min(n, 1e30f);
        for (int i = 0; i < n; ++i) {
            const float* ci = c.data() + i * n;
            for (int j = 0; j < n; ++j) if (ci[j] < col_min[j]) col_min[j] = ci[j];
        }
        std::vector<float> rank_sum(n, 0.0f), rank_sq(n, 0.0f), rank_rec(n, 0.0f);
        std::vector<int> idx(n);
        for (int j = 0; j < n; ++j) {
            std::iota(idx.begin(), idx.end(), 0);
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return c[a * n + j] < c[b * n + j]; });
            for (int rk = 0; rk < n; ++rk) {
                int r = idx[rk];
                float rf = float(rk);
                rank_sum[r] += rf;
                rank_sq[r] += rf * rf;
                rank_rec[r] += 1.0f / (rf + 1.0f);
            }
        }

        std::vector<float> row_buf(n);
        for (int i = 0; i < n; ++i) {
            const float* ci = c.data() + i * n;
            float mn = 1e30f, mx = -1e30f, sum = 0.0f;
            for (int j = 0; j < n; ++j) {
                float v = ci[j];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
                sum += v;
            }
            float mu = sum / float(n);
            float var = 0.0f, near_min = 0.0f, eq_cmin = 0.0f;
            // softmax(-ci) entropy: shift by +mn (max of -ci is -mn)
            float zsum = 0.0f;
            for (int j = 0; j < n; ++j) {
                float v = ci[j];
                float t = v - mu; var += t * t;
                if (v <= 1.1f * mn) near_min += 1.0f;
                if (v == col_min[j]) eq_cmin += 1.0f;
                zsum += std::exp(mn - v);
            }
            float lse = -mn + std::log(zsum);
            float ent = 0.0f;
            for (int j = 0; j < n; ++j) {
                float lp = -ci[j] - lse;
                ent -= std::exp(lp) * lp;
            }
            std::copy(ci, ci + n, row_buf.begin());
            std::nth_element(row_buf.begin(), row_buf.begin() + TOPK, row_buf.end());
            std::sort(row_buf.begin(), row_buf.begin() + TOPK);
            for (int k = 0; k < TOPK; ++k) low[i * TOPK + k] = row_buf[k];
            float l10_mu = 0.0f;
            for (int k = 0; k < 10; ++k) l10_mu += row_buf[k];
            l10_mu /= 10.0f;
            float l10_var = 0.0f;
            for (int k = 0; k < 10; ++k) { float t = row_buf[k] - l10_mu; l10_var += t * t; }

            float r_mu = rank_sum[i] / float(n);
            float r_var = std::max(0.0f, rank_sq[i] / float(n) - r_mu * r_mu);

            float* fi = feat.data() + i * F_DIM;
            fi[0] = mn;
            fi[1] = mx;
            fi[2] = mu;
            fi[3] = std::sqrt(var / float(n));
            fi[4] = ent;
            fi[5] = 1.0f / ((mx - mn) / float(n - 1) + 1e-5f);
            fi[6] = near_min / float(n);
            fi[7] = eq_cmin / float(n);
            fi[8] = l10_mu;
            fi[9] = std::sqrt(l10_var / 10.0f);
            fi[10] = r_mu;
            fi[11] = std::sqrt(r_var);
            fi[12] = rank_rec[i] / float(n);
            float pos = float(i) * (2.0f * float(M_PI) / float(n));
            int ks[4] = {1, 2, 4, 8};
            for (int q = 0; q < 4; ++q) {
                fi[13 + 2 * q] = std::sin(pos * float(ks[q]));
                fi[14 + 2 * q] = std::cos(pos * float(ks[q]));
            }
        }
    }

    void infer(int n, const double* cost, std::vector<double>& pred_out) const {
        std::vector<float> feat, low;
        extract_features(n, cost, scale, feat, low);
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < F_DIM; ++k)
                feat[i * F_DIM + k] = (feat[i * F_DIM + k] - f_mean[k]) / f_sd[k];

        std::vector<float> a(n * H_DIM), b(n * H_DIM), z(n * H_DIM);
        enc_fc.forward(n, feat.data(), a.data());
        for (float& v : a) v = gelu(v);
        enc_ln.forward(n, a.data(), z.data());

        for (int bi = 0; bi < 3; ++bi) {
            blk_fc1[bi].forward(n, z.data(), a.data());
            for (float& v : a) v = gelu(v);
            blk_fc2[bi].forward(n, a.data(), b.data());
            blk_ln[bi].forward(n, b.data(), a.data());
            for (int i = 0; i < n * H_DIM; ++i) z[i] += a[i];
        }

        std::vector<float> u(n);
        pre.forward(n, z.data(), u.data());

        std::vector<float> red(n * TOPK), e1(n * TOPK * 16), e2(n * TOPK * 16);
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < TOPK; ++k)
                red[i * TOPK + k] = low[i * TOPK + k] - u[i];
        edge1.forward(n * TOPK, red.data(), e1.data());
        for (float& v : e1) v = gelu(v);
        edge2.forward(n * TOPK, e1.data(), e2.data());

        std::vector<float> h_in(n * (H_DIM + 16), 0.0f);
        for (int i = 0; i < n; ++i) {
            std::copy(z.data() + i * H_DIM, z.data() + (i + 1) * H_DIM, h_in.data() + i * (H_DIM + 16));
            float mx = -1e30f;
            for (int k = 0; k < TOPK; ++k) mx = std::max(mx, -red[i * TOPK + k]);
            float wsum = 0.0f;
            float ws[TOPK];
            for (int k = 0; k < TOPK; ++k) { ws[k] = std::exp(-red[i * TOPK + k] - mx); wsum += ws[k]; }
            float* pool = h_in.data() + i * (H_DIM + 16) + H_DIM;
            for (int k = 0; k < TOPK; ++k) {
                float wk = ws[k] / wsum;
                const float* ek = e2.data() + (i * TOPK + k) * 16;
                for (int d = 0; d < 16; ++d) pool[d] += wk * ek[d];
            }
        }

        std::vector<float> h1(n * 64), h2(n);
        head1.forward(n, h_in.data(), h1.data());
        for (float& v : h1) v = gelu(v);
        head2.forward(n, h1.data(), h2.data());

        float mean_out = 0.0f;
        for (int i = 0; i < n; ++i) { h2[i] += u[i]; mean_out += h2[i]; }
        mean_out /= float(n);
        pred_out.resize(n);
        for (int i = 0; i < n; ++i) pred_out[i] = double(h2[i] - mean_out) * scale;
    }

    void save(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        assert(f.good());
        enc_fc.save(f); enc_ln.save(f);
        for (int b = 0; b < 3; ++b) { blk_fc1[b].save(f); blk_fc2[b].save(f); blk_ln[b].save(f); }
        pre.save(f); edge1.save(f); edge2.save(f); head1.save(f); head2.save(f);
        f.write((const char*)f_mean.data(), F_DIM * sizeof(float));
        f.write((const char*)f_sd.data(), F_DIM * sizeof(float));
        f.write((const char*)&tau, sizeof(double));
        f.write((const char*)&scale, sizeof(double));
        f.close(); assert(f.good());
    }

    void load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        assert(f.good());
        enc_fc.load(f); enc_ln.load(f);
        for (int b = 0; b < 3; ++b) { blk_fc1[b].load(f); blk_fc2[b].load(f); blk_ln[b].load(f); }
        pre.load(f); edge1.load(f); edge2.load(f); head1.load(f); head2.load(f);
        f.read((char*)f_mean.data(), F_DIM * sizeof(float));
        f.read((char*)f_sd.data(), F_DIM * sizeof(float));
        f.read((char*)&tau, sizeof(double));
        f.read((char*)&scale, sizeof(double));
        assert(f.good());
    }
};

} // namespace Row26
