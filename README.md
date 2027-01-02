# Certifying Budget-Constrained Assignment Queries with Shared Expensive Attributes

Companion code and reproduction scripts for *Certifying Budget-Constrained Assignment Queries with Shared Expensive Attributes* (PVLDB Vol. 20). The repository provides the single-threaded C++17 benchmark reproducing **Table 2**, along with the Node.js prototype and correctness tests for grouped regret certification, primal-dual incremental repair, and the Witness algorithm.

## Quick start

Run these commands from the repository root. Each row is a separate entry point.

| Goal | Command | Requirements |
|---|---|---|
| Recompute the published table from recorded measurements | `sh reproduce.sh --check` | POSIX shell and Python 3.9+ |
| Check the table and run the correctness tests | `sh check.sh` | Also Node.js 22+ |
| Compile the four Table 2 executables | `sh reproduce.sh --build-only` | Python 3.9+ and Clang with C++17 |
| Train both predictors and run the full Table 2 benchmark | `sh reproduce.sh` | Same as the build, on an otherwise idle machine |

Python and Node.js use only their standard libraries. The C++ benchmark needs no GPU, pretrained files, Node.js or network access.

## Repository guide

| Paper | Code and evidence |
|---|---|
| Sections 2–3 · Shared attributes and regret | [Grouped verifier](prototype/engine_v2.js) and [exhaustive corner checks](tests/grouped-test.js) |
| Section 4 · Execution operators | [C++ operators](benchmark/src/bench_base.cpp), [primal-dual repair](prototype/repair.js) and [repair tests](tests/repair-test.js) |
| Section 5 · Competitive refinement | [Single-class Witness](prototype/witness.js), [optimal support](prototype/support.js), [tight examples](tests/witness-check.js) and [prefix tests](tests/prefix-check.js) |
| Section 6 · Table 2 | [C++ sources](benchmark/src/), [scripts](benchmark/scripts/), [city grids](benchmark/data/), [third-party code](benchmark/third_party/) and [recorded results](results/) |
| Sections 6.5–6.7 · Additional experiments | [Prototype drivers](prototype/) for batching, streaming, heterogeneous fleets, EV dispatch and ties |

The full benchmark command targets Table 2. The [tests](tests/) run independently of model training.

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

Here `K` is the scenario count and `m` is the number of tasks (equal to the number of agents). Each cell reports the median across the 18 snapshots of the per-snapshot median over three repetitions. Speedup divides the fastest external baseline median by the faster of Adapt+ and Shift before rounding.

### Verify recorded results

[measurements.csv](results/measurements.csv) contains 2,268 timed observations from the 108 snapshot runs (warmups excluded), recording workload identifiers, repetition, total query latency (`ms`), decision time (`decision`), Level-2 evaluation time (`tEvalL2`), reference optimum (`opt`), and returned objective (`cost`). Only timing fields use milliseconds. Method codes `xw`, `mu`, and `row` denote X-Wim, SO’23, and RowDualNet. Regime `memo` denotes cached gust.

[check_table2.py](benchmark/scripts/check_table2.py) verifies city/seed coverage, repetition completeness, timing validity, and objective agreement, reconstructing [summary.csv](results/summary.csv) and checking it against [the results table](results/README.md) and this README.

### Run a fresh benchmark

The script builds the exporter, two trainers and benchmark with `clang++ -std=c++17 -O3 -pthread`. Keep assertions enabled for the C++ checks. Each build or full run creates a separate directory under `benchmark/runs/` and records compiler, OS, architecture and Python versions in `environment.txt`.

**Toolchain sensitivity.** In a replay of the New York cached-gust configuration (K = 4096, m = 256) on macOS arm64, Apple Clang 15.0.0 with SDK 14.2 reproduced the original RowDualNet weights byte for byte. Apple Clang 21.0.0 produced different weights. All seven methods still returned the recorded optimum on the checked snapshot (seed 905001). Compare objectives and independently check the timing aggregates when using a different toolchain.

1. Export 240 training matrices for five configurations. Gust and cached gust at K = 4096 share weights. The default is two export workers. Set `EXPORT_WORKERS=1` to reduce preprocessing concurrency.
2. Hold out each city in turn. SO’23 uses 32 training matrices from the other cities. RowDualNet uses 28 for training and four for validation. Training and static model loading are outside the query timer.
3. Discard one warmup per city and configuration. Measure six seeds per city with shuffled method order in each repetition. The timed seeds are 905001–905006 (New York), 905011–905016 (San Francisco) and 905021–905026 (Chicago).
4. Check solutions against the full-matrix optimum, write per-snapshot files into the new run’s `results/` subdirectory, and verify the new `summary.csv` and `RESULTS.md` against those files. Absolute timings vary with hardware and system load.

To recheck a completed run, pass the directory printed by the script to `python3 benchmark/scripts/check_table2.py <run-directory>`. This checks internal consistency without requiring the same latency as the reference machine.

## Correctness tests

The tests in [tests/](tests/) use seeded examples. Run them together with `sh check.sh` or individually with `node tests/<filename>`.

| File | Coverage |
|---|---|
| [repair-test.js](tests/repair-test.js) | 20,000 randomized repair cases and a separate warm-verification comparison against Hungarian solutions for feasible candidates |
| [grouped-test.js](tests/grouped-test.js) | Exhaustive corner enumeration on 1,000 small instances, 5,000 multi-level cases and gust-bound checks on the New York grid |
| [witness-check.js](tests/witness-check.js) | 1,500 weighted single-slot cases, 18 lower-bound instances and 10 single-class examples attaining the 3m bound |
| [prefix-check.js](tests/prefix-check.js) | 500 two-slot instances with exhaustive prefix search on two tasks and two agents |

Run the additional drivers from [prototype/](prototype/). `bench_v2.js` and `stream_v2.js` write CSV to standard output. `ties_v2.js` and `exp_vldb_*.js` write files under `prototype/results_v2/`. The shared modules in [prototype/lib/](prototype/lib/) include the seeded random generator and matching utilities.

## Implementation and data

- [bench_base.cpp](benchmark/src/bench_base.cpp) implements the query operators and correctness checks. [prepare_benchmark.py](benchmark/scripts/prepare_benchmark.py) integrates the learned baselines. [stream.cpp](benchmark/src/stream.cpp) runs successive snapshots and [run_benchmark.py](benchmark/scripts/run_benchmark.py) orchestrates the timing protocol.
- [external.hpp](benchmark/src/external.hpp) adapts IKM and OTC to the same budget, deferral and cache interface. X-Wim uses one worker. SO’23 adapts the optimal-dual-set predictor. RowDualNet uses a CPU implementation with LAPJV.
- [grids.json](benchmark/data/grids.json) contains derived height grids for New York, San Francisco and Chicago. [power.json](prototype/power.json) contains the fitted power and duration coefficients for the Node.js prototype. Raw flight telemetry and generated training matrices are excluded.

### Third-party sources

- [X-Wim](https://github.com/Davis-Fan/X-Wim) is in [benchmark/third_party/xw/](benchmark/third_party/xw/). The preparation script checks the original Git blob IDs against `pins.json` before generating C++17-compatible files.
- [Sakaue and Oki](https://github.com/ssakaue/alps-l-convex-optset-code) provided the basis for SO’23. See the [MIT notice](benchmark/third_party/ICML23_LICENSE.md).
- [RowDualNet](https://proceedings.mlr.press/v306/yavlovich26a.html) uses an adapted [LAPJV](https://github.com/gatagat/lap) backend. [benchmark/third_party/lapjv/LICENSE](benchmark/third_party/lapjv/LICENSE) covers the LAPJV source.
