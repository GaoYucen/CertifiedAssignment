#include <vector>
#include <algorithm>
#include <cassert>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <string>
#include "so.hpp"

struct Cfg { std::string name; int n; };

int main(int argc, char** argv) {
    using namespace SO;
    std::vector<Cfg> cfgs = {
        {"gust1k256", 256},
        {"memo4k256", 256},
        {"gust1k512", 512},
        {"cvar4k256", 256},
        {"ev4k256",   256}
    };
    std::vector<std::string> cities = {"ny", "sf", "ch"};
    std::string only_cfg = argc >= 2 ? argv[1] : "";
    std::string only_city = argc >= 3 ? argv[2] : "";

    for (const auto& cfg : cfgs) {
        if (!only_cfg.empty() && cfg.name != only_cfg) continue;
        const int n = cfg.n, D = 2 * n;
        for (int c = 0; c < 3; c++) {
            if (!only_city.empty() && cities[c] != only_city) continue;
            std::string path = "models/" + cfg.name + "-" + cities[c];
            if (std::ifstream(path).good()) {
                std::cout << path << " exists, skipping" << std::endl;
                continue;
            }
            std::vector<Vec> data;
            int W = 0;
            for (int j = 0; j < 16; j++) for (int k = 0; k < 3; k++) if (k != c) {
                std::string fpath = "train/" + cfg.name + "-" + cities[k] + "-" + std::to_string(713000 + 100 * k + j);
                std::ifstream f(fpath, std::ios::binary);
                assert(f.good());
                Vec w(n * n);
                f.read((char*)w.data(), w.size() * 4);
                assert(f.good());
                W = std::max(W, *std::max_element(w.begin(), w.end()));
                data.push_back(std::move(w));
            }
            int t = 0, gsum = 0;
            Real q(D, 0.0), p(D, 0.0);
            const double rate = 0.01, B = double(W) * std::pow(double(D), 1.5), lim = double(D) * W;
            for (auto& w : data) {
                auto s = solve(w, project(w, q, n), n);
                auto [a, b] = endpoints(w, s, q, n);
                if (a != b) {
                    gsum += 2;
                    double step = rate * rate * B * std::sqrt(2.0 / gsum);
                    p[a] = std::min(lim, p[a] + step);
                    p[b] = std::max(-lim, p[b] - step);
                }
                for (int i = 0; i < D; i++) q[i] = (q[i] * t + p[i]) / (t + 1);
                ++t;
            }
            std::ofstream o(path);
            for (double x : q) o << std::setprecision(17) << x << '\n';
            o.close();
            assert(o.good());
            std::cout << path << " n=" << n << " ntrain=" << t << " grad=" << gsum / 2 << " W=" << W << std::endl;
        }
    }
    return 0;
}
