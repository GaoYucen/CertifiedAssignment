# R08 Unified 6x7 Top-Venue Main Table Benchmark

Single-thread exclusive C++17 (`clang++ -O3`), 6 target high-cost workloads x 18 snapshots (3 cities x 6 seeds) x 7 methods x 3 shuffled reps. Per-snapshot median of 3 reps, then median across 18 snapshots (ms). All runs verified for exact optimality, budget feasibility, one-to-one matching, and interval enclosure.

| Workload | K | m | IKM (VLDB'21) | OTC (ICAPS'22) | X-Wim (VLDB'26) | ICML'23 | ICML'26 (CPU) | Adapt+ | Shift | Best Ours vs Best Ext |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gust | 1024 | 256 | 122.04 | 117.77 | 651.39 | 646.86 | 660.47 | 12.72 | 10.78 | 10.92x |
| Gust | 4096 | 256 | 137.64 | 130.26 | 2486.76 | 2492.66 | 2500.19 | 16.81 | 14.20 | 9.17x |
| Gust | 1024 | 512 | 990.92 | 856.93 | 2524.05 | 2554.52 | 2538.41 | 74.82 | 52.52 | 16.31x |
| UAV CVaR | 4096 | 256 | 151.15 | 140.00 | 1665.43 | 1667.17 | 1672.49 | 21.41 | 21.00 | 6.67x |
| EV CVaR | 4096 | 256 | 38.23 | 14.72 | 1249.77 | 1239.22 | 1248.26 | 7.63 | 8.69 | 1.93x |
| Cached gust | 4096 | 256 | 128.57 | 120.28 | 21.54 | 26.19 | 32.99 | 14.86 | 12.59 | 1.71x |
