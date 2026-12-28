# Certifying Budget-Constrained Assignment Queries with Shared Expensive Attributes

## Reproduce PVLDB Table 2

From the repository root, use a POSIX shell, Python 3.9+ (standard library) and Clang with C++17 support. Allow a quiet machine for timing. No pretrained weights, GPU, Node.js or external downloads are required for this table.

```sh
sh R08/reproduce.sh
```

For a compile-only check, run `sh R08/reproduce.sh --build-only`. Both commands generate the benchmark source and build the exporter, two trainers and benchmark with `clang++ -std=c++17 -O3 -pthread`. Keep assertions enabled. Each invocation uses a fresh directory under `R08/runs/`. The full command writes its own `RESULTS.md`, `summary.csv` and per-snapshot files under `results/` there. It leaves the [reported results](R08/RESULTS.md) and [reference CSV](R08/summary.csv) intact.

The exporter uses two workers by default. Set `EXPORT_WORKERS` to change only preprocessing parallelism. It produces 240 training matrices across five model configurations. Gust and cached gust at K = 4096 share training weights. For each held-out city, SO’23 uses 32 matrices from the other cities and RDN’26 uses 28 for training and four for validation. Training and static model loading are outside the query timer. The single-worker benchmark discards a warmup for each city and configuration, shuffles method order for three repetitions and checks feasibility and optimality. Run it without competing jobs to approximate the paper’s exclusive timing conditions. Absolute times vary by machine.

### Table 2 · Median query latency (ms)

Each row has 18 snapshots (three cities, six seeds each). Compute the median of three repetitions per snapshot, then the median across snapshots. Speedup divides the lowest median among the five external baselines by the lower median of Adapt+ and Shift, using unrounded values. A lower time is better.

| Workload | K | m | IKM | OTC | X-Wim | SO’23 | RDN’26 (CPU) | Adapt+ | Shift | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gust | 1024 | 256 | 122.04 | 117.77 | 651.39 | 646.86 | 660.47 | 12.72 | 10.78 | 10.92x |
| Gust | 4096 | 256 | 137.64 | 130.26 | 2486.76 | 2492.66 | 2500.19 | 16.81 | 14.20 | 9.17x |
| Gust | 1024 | 512 | 990.92 | 856.93 | 2524.05 | 2554.52 | 2538.41 | 74.82 | 52.52 | 16.31x |
| UAV CVaR | 4096 | 256 | 151.15 | 140.00 | 1665.43 | 1667.17 | 1672.49 | 21.41 | 21.00 | 6.67x |
| EV CVaR | 4096 | 256 | 38.23 | 14.72 | 1249.77 | 1239.22 | 1248.26 | 7.63 | 8.69 | 1.93x |
| Cached gust | 4096 | 256 | 128.57 | 120.28 | 21.54 | 26.19 | 32.99 | 14.86 | 12.59 | 1.71x |

IKM and OTC are adaptations to the shared query interface. X-Wim uses one worker. SO’23 adapts the optimal-dual-set predictor and RDN’26 is a CPU C++17 implementation of RowDualNet with LAPJV. These timings describe the implementations in this repository.

### Sources and notices

- [X-Wim](https://github.com/Davis-Fan/X-Wim) is in `R08/xw/`. The preparation script checks the original Git blob IDs against `pins.json` and generates C++17-compatible headers and sources.
- [Sakaue and Oki](https://github.com/ssakaue/alps-l-convex-optset-code) provided the basis for SO’23. See [the MIT notice](R08/ICML23_LICENSE.md).
- [RowDualNet](https://proceedings.mlr.press/v306/yavlovich26a.html) uses an adapted [LAPJV](https://github.com/gatagat/lap) backend. [R08/LICENSE](R08/LICENSE) covers the LAPJV source.

## Earlier Node.js correctness test

Use a recent Node.js runtime (22 or newer). No package installation is needed for the following test.

```sh
cd multifidelity
node repair-test.js
```

This seeded test checks incremental assignment repair on 20,000 randomized cases and validates the warm verifier against exact Hungarian solutions. Both checks should print PASSED. It requires no city grids or telemetry.

The main implementation is in engine_v2.js. See incremental.js and repair.js for the assignment kernels, provider.js and routes.js for the cost model, and cpp_bench.cpp for the native port (compile with `c++ -O3 -std=c++17 cpp_bench.cpp -o cpp_bench`). The scenario drivers and full benchmark require additional inputs including grids.json and power.json. The R08 release includes its derived grids in `R08/grids.json`. Raw data and telemetry are excluded. The standalone test checks correctness and does not reproduce the reported timing measurements.
