"""Recompute Table 2 from the released timings or a completed reproduction run."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("ikm", "otc", "xw", "mu", "row", "adapt+", "shift")
CITIES = ("ny", "sf", "ch")
WORKLOADS = {
    ("cvar", 4096, 256): "UAV CVaR",
    ("gust", 1024, 256): "Gust",
    ("gust", 4096, 256): "Gust",
    ("gust", 1024, 512): "Gust",
    ("memo", 4096, 256): "Cached gust",
    ("ev", 4096, 256): "EV CVaR",
}
METRICS = {"ms": "median_ms", "decision": "median_decision_ms", "tEvalL2": "median_l2_ms"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def workload(row):
    return row["regime"], int(row["K"]), int(row["m"])


def load_samples(paths):
    samples = defaultdict(dict)
    optima = {}
    for path in paths:
        for r in read_csv(path):
            snapshot = (workload(r), r["city"], int(r["seed"]))
            key = (r["method"], int(r["rep"]))
            if key in samples[snapshot]:
                raise ValueError(f"Duplicate measurement: {snapshot} {key}")
            cost = int(r["cost"])
            if cost < 0 or cost != int(r["opt"]) or cost != optima.setdefault(snapshot, cost):
                raise ValueError(f"Objective mismatch: {snapshot} {key}")
            for field in METRICS:
                value = float(r[field])
                if not math.isfinite(value) or value < 0 or (field == "ms" and value == 0):
                    raise ValueError(f"Invalid {field}: {snapshot} {key}")
            samples[snapshot][key] = r
    expected = {(w, city, 905000 + 10*i + j) for w in WORKLOADS
                for i, city in enumerate(CITIES) for j in range(1, 7)}
    if samples.keys() != expected:
        raise ValueError(f"Missing or unexpected snapshots: {samples.keys() ^ expected}")
    cells = {(method, rep) for method in METHODS for rep in (1, 2, 3)}
    for snapshot, rows in samples.items():
        if rows.keys() != cells:
            raise ValueError(f"{snapshot}: missing or unexpected entries {rows.keys() ^ cells}")
    return samples


def check_summary(path, samples):
    summary = {}
    for row in read_csv(path):
        key = (workload(row), row["method"])
        if key in summary:
            raise ValueError(f"Duplicate summary: {key}")
        summary[key] = row
    table = []
    for w, name in WORKLOADS.items():
        snapshots = [rows for (cfg, _, _), rows in samples.items() if cfg == w]
        times = []
        for method in METHODS:
            row = summary.pop((w, method))
            if row["workload"] != name or int(row["n_snapshots"]) != len(snapshots):
                raise ValueError(f"Wrong workload or snapshot count: {w} {method}")
            for field, column in METRICS.items():
                value = median(median(float(rows[method, rep][field]) for rep in (1, 2, 3))
                               for rows in snapshots)
                if round(value, 4) != float(row[column]):
                    raise ValueError(f"{w} {method}: {column} differs from measurements")
                if field == "ms":
                    times.append(value)
        speedup = min(times[:5]) / min(times[5:])
        table.append([name, str(w[1]), str(w[2]), *[f"{t:.2f}" for t in times], f"{speedup:.2f}x"])
    if summary:
        raise ValueError(f"Unexpected summary rows: {list(summary)}")
    return table


def check_markdown(path, expected):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("|"):
            cells = [s.strip().strip("*") for s in line.strip("|").split("|")]
            if len(cells) == 11 and cells[1].isdigit():
                rows.append(cells)
    if sorted(rows) != sorted(expected):
        raise ValueError(f"{path.name}: Table 2 differs from measurements")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, help="directory printed by reproduce.sh")
    args = parser.parse_args()
    base = args.run or ROOT / "results"
    paths = [base / "measurements.csv"] if not args.run else sorted((base / "results").glob("*.csv"))
    samples = load_samples(paths)
    table = check_summary(base / "summary.csv", samples)
    check_markdown(base / ("RESULTS.md" if args.run else "README.md"), table)
    if not args.run:
        check_markdown(ROOT / "README.md", table)
    print("Workload | K | m | " + " | ".join(METHODS) + " | Speedup")
    for row in table:
        print(" | ".join(row))
    print(f"Verified {sum(map(len, samples.values()))} records, {len(samples)} workload/snapshot pairs, "
          f"{len(table) * len(METHODS)} summary rows and {len(table)} speedups.")


if __name__ == "__main__":
    main()
