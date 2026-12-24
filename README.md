# Certifying Budget-Constrained Assignment Queries with Shared Expensive Attributes

Use a recent Node.js runtime (22 or newer). No package installation is needed for the following test.

```sh
cd multifidelity
node repair-test.js
```

This seeded test checks incremental assignment repair on 20,000 randomized cases and validates the warm verifier against exact Hungarian solutions. Both checks should print PASSED. It requires no city grids or telemetry.

The main implementation is in engine_v2.js. See incremental.js and repair.js for the assignment kernels, provider.js and routes.js for the cost model, and cpp_bench.cpp for the native port (compile with `c++ -O3 -std=c++17 cpp_bench.cpp -o cpp_bench`). The scenario drivers and full benchmark require additional inputs including grids.json and power.json. Raw data, telemetry and derived city grids are excluded. The standalone test checks correctness and does not reproduce the reported timing measurements.
