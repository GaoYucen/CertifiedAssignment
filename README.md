# Certifying Budget-Constrained Assignment Queries with Shared Expensive Attributes

This repository contains the C++17 benchmark for **Table 2** and small-instance correctness tests for grouped regret, incremental assignment repair and the Witness algorithm. Table 2 compares seven methods on six high-cost, single-class dispatch workloads. Its speedups apply to these workloads. With cheaper attributes or multiple agent classes, the cost of verification and the opportunity for sharing can change substantially.

## Quick start

Run these commands from the repository root. Each row is a separate entry point.

| Goal | Command | Requirements |
|---|---|---|
| Recompute the published table from recorded measurements | `sh R08/reproduce.sh --check` | POSIX shell and Python 3.9+ |
| Check the table and run the correctness tests | `sh check.sh` | Also Node.js 22+ |
| Compile the four Table 2 executables | `sh R08/reproduce.sh --build-only` | Python 3.9+ and Clang with C++17 |
| Train both predictors and run the full Table 2 benchmark | `sh R08/reproduce.sh` | Same as the build, on an otherwise idle machine |

Python and Node.js use only their standard libraries. The C++ benchmark needs no GPU, pretrained files, Node.js or network access.

## Table 2 · Median query latency (ms)

The reported timings were measured on an Apple M5 Max with one benchmark worker. Lower is better. Each row uses the same 18 held-out city and seed pairs, giving **108 workload/snapshot pairs** across the six rows. The two rightmost method columns are our operators.

| Workload | K | m | IKM | OTC | X-Wim | SO’23 | RowDualNet (CPU) | Adapt+ | Shift | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UAV CVaR | 4096 | 256 | 151.15 | 140.00 | 1665.43 | 1667.17 | 1672.49 | 21.41 | **21.00** | 6.67x |
| Gust | 1024 | 256 | 122.04 | 117.77 | 651.39 | 646.86 | 660.47 | 12.72 | **10.78** | 10.92x |
| Gust | 4096 | 256 | 137.64 | 130.26 | 2486.76 | 2492.66 | 2500.19 | 16.81 | **14.20** | 9.17x |
| Gust | 1024 | 512 | 990.92 | 856.93 | 2524.05 | 2554.52 | 2538.41 | 74.82 | **52.52** | 16.31x |
| Cached gust | 4096 | 256 | 128.57 | 120.28 | 21.54 | 26.19 | 32.99 | 14.86 | **12.59** | 1.71x |
| EV CVaR | 4096 | 256 | 38.23 | 14.72 | 1249.77 | 1239.22 | 1248.26 | **7.63** | 8.69 | 1.93x |

Here `K` is the scenario count and `m` is the number of tasks, equal to the number of agents. Take the median of three repetitions per method and snapshot, then the median across the 18 snapshots. Speedup divides the fastest external median by the faster of Adapt+ and Shift, before rounding. For example, EV CVaR gives **1.93×** for Adapt+ and **1.69×** for Shift. This explains the different lower endpoints for the two speedup ranges.

### Audit the recorded results

[measurements.csv](R08/measurements.csv) contains 2,268 timed observations from the original 108 result files, with warmups excluded. It retains the identifiers, repetition, total query time (`ms`), decision time (`decision`), Level-2 evaluation time (`tEvalL2`), reference objective (`opt`) and returned objective (`cost`). All times are in milliseconds. Method codes `xw`, `mu` and `row` denote X-Wim, SO’23 and RowDualNet. Regime `memo` denotes cached gust.

[check_table2.py](R08/check_table2.py) checks city and seed coverage, missing or duplicate repetitions, timing validity and agreement of recorded objectives. It reconstructs all three timing columns in [summary.csv](R08/summary.csv) and compares the displayed latencies and speedups with [RESULTS.md](R08/RESULTS.md) and this page. Testing individual assignments for budget feasibility, uniqueness and interval containment requires running the benchmark.

### Run a fresh benchmark

The script builds the exporter, two trainers and benchmark with `clang++ -std=c++17 -O3 -pthread`. Keep assertions enabled for the C++ checks. Each build or full run creates a separate directory under `R08/runs/` and records compiler, OS, architecture and Python versions in `environment.txt`.

1. Export 240 training matrices for five configurations. Gust and cached gust at K = 4096 share weights. The default is two export workers. Set `EXPORT_WORKERS=1` to reduce preprocessing concurrency.
2. Hold out each city in turn. SO’23 uses 32 training matrices from the other cities. RowDualNet uses 28 for training and four for validation. Training and static model loading are outside the query timer.
3. Discard one warmup per city and configuration. Measure six seeds per city with shuffled method order in each repetition. The timed seeds are 905001–905006 (New York), 905011–905016 (San Francisco) and 905021–905026 (Chicago).
4. Check solutions against the full-matrix optimum, write the per-snapshot files under `results/`, and verify the new `summary.csv` and `RESULTS.md` against those files. Absolute timings vary with hardware and system load.

To recheck a completed run, pass the directory printed by the script to `python3 R08/check_table2.py <run-directory>`. This checks internal consistency without requiring the same latency as the reference machine.

## Correctness tests

The tests in [multifidelity/](multifidelity/) use seeded examples. Run them together with `sh check.sh` or individually with `node multifidelity/<filename>`.

| File | Coverage |
|---|---|
| [repair-test.js](multifidelity/repair-test.js) | 20,000 randomized repair cases and a separate warm-verification comparison against Hungarian solutions for feasible candidates |
| [grouped-test.js](multifidelity/grouped-test.js) | Exhaustive corner enumeration on 1,000 small instances, 5,000 multi-level cases and gust-bound checks on the New York grid |
| [witness-check.js](multifidelity/witness-check.js) | 1,500 weighted single-slot cases, 18 lower-bound instances and 10 single-class examples attaining the 3m bound |
| [prefix-check.js](multifidelity/prefix-check.js) | 500 two-slot instances with exhaustive prefix search on two tasks and two agents |

The Witness reference implementation is single-class. The grouped tests exercise the multi-class verifier. The scenario drivers in `multifidelity/` are separate prototypes. Run them from that directory to keep their outputs in `multifidelity/results_v2/`. The one-command benchmark covers Table 2 only.

## Implementation and data

- [bench_base.cpp](R08/bench_base.cpp) implements the query operators and correctness checks. [make_r08.py](R08/make_r08.py) integrates the learned baselines. [stream_r08.cpp](R08/stream_r08.cpp) runs successive snapshots and [run_r08.py](R08/run_r08.py) orchestrates the timing protocol.
- [external.hpp](R08/external.hpp) adapts IKM and OTC to the same budget, deferral and cache interface. X-Wim uses one worker. SO’23 adapts the optimal-dual-set predictor. RowDualNet uses a CPU implementation with LAPJV.
- [grids.json](R08/grids.json) contains derived height grids for New York, San Francisco and Chicago. [power.json](multifidelity/power.json) contains the fitted power and duration coefficients for the Node.js prototype. Raw flight telemetry and generated training matrices are excluded.

### Third-party sources

- [X-Wim](https://github.com/Davis-Fan/X-Wim) is in [R08/xw/](R08/xw/). The preparation script checks the original Git blob IDs against `pins.json` before generating C++17-compatible files.
- [Sakaue and Oki](https://github.com/ssakaue/alps-l-convex-optset-code) provided the basis for SO’23. See the [MIT notice](R08/ICML23_LICENSE.md).
- [RowDualNet](https://proceedings.mlr.press/v306/yavlovich26a.html) uses an adapted [LAPJV](https://github.com/gatagat/lap) backend. [R08/LICENSE](R08/LICENSE) covers the LAPJV source.
