import csv, itertools, math, os, statistics, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

CITIES = ["ny", "sf", "ch"]
MODES = ["ikm", "otc", "xw", "mu", "row", "adapt+", "shift"]
CONFIGS = [
    ("memo", 4096, 256, "Cached gust"),
    ("gust", 1024, 256, "Gust"),
    ("ev",   4096, 256, "EV CVaR"),
    ("cvar", 4096, 256, "UAV CVaR"),
    ("gust", 1024, 512, "Gust"),
    ("gust", 4096, 256, "Gust"),
]

DEST = Path("results")
DEST.mkdir(exist_ok=True)
WARM = Path("results/warmup")
WARM.mkdir(exist_ok=True)

def prefix(tag, K, m, city, seed):
    return f"{tag}-{K}-{m}-{city}-{seed}"

def verify(path, cfg, reps=3):
    tag, K, m, city, seed = cfg
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == reps * len(MODES), (path, len(rows))
    assert {(r["method"], int(r["rep"])) for r in rows} == set(itertools.product(MODES, range(1, reps + 1))), path
    assert len({r["opt"] for r in rows}) == 1, path
    for r in rows:
        assert (r["regime"], int(r["K"]), int(r["m"]), r["city"], int(r["seed"])) == cfg
        assert r["opt"] == r["cost"] and int(r["cost"]) >= 0, path
        assert 0 < float(r["ms"]) < math.inf, path
    return rows

def summarize():
    summary_rows = []
    md_lines = [
        "# R08 Unified 6x7 Top-Venue Main Table Benchmark\n",
        "Single-thread exclusive C++17 (`clang++ -O3`), 6 target high-cost workloads x 18 snapshots (3 cities x 6 seeds) x 7 methods x 3 shuffled reps. Per-snapshot median of 3 reps, then median across 18 snapshots (ms). All runs verified for exact optimality, budget feasibility, one-to-one matching, and interval enclosure.\n",
        "| Workload | K | m | IKM (VLDB'21) | OTC (ICAPS'22) | X-Wim (VLDB'26) | ICML'23 | ICML'26 (CPU) | Adapt+ | Shift | Best Ours vs Best Ext |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    display_order = [
        ("gust", 1024, 256, "Gust"),
        ("gust", 4096, 256, "Gust"),
        ("gust", 1024, 512, "Gust"),
        ("cvar", 4096, 256, "UAV CVaR"),
        ("ev",   4096, 256, "EV CVaR"),
        ("memo", 4096, 256, "Cached gust"),
    ]
    for tag, K, m, label in display_order:
        per_method = {md: [] for md in MODES}
        per_method_dec = {md: [] for md in MODES}
        per_method_l2 = {md: [] for md in MODES}
        for i, city in enumerate(CITIES):
            base = 905000 + 10 * i
            for j in range(1, 7):
                p = DEST / f"{prefix(tag, K, m, city, base + j)}.csv"
                if not p.exists():
                    continue
                with open(p) as f:
                    rows = list(csv.DictReader(f))
                for md in MODES:
                    sub = [r for r in rows if r["method"] == md]
                    per_method[md].append(statistics.median(float(r["ms"]) for r in sub))
                    per_method_dec[md].append(statistics.median(float(r["decision"]) for r in sub))
                    per_method_l2[md].append(statistics.median(float(r["tEvalL2"]) for r in sub))
        if len(per_method["shift"]) < 18:
            continue
        meds = {md: statistics.median(per_method[md]) for md in MODES}
        best_ext = min(meds["ikm"], meds["otc"], meds["xw"], meds["mu"], meds["row"])
        best_ours = min(meds["adapt+"], meds["shift"])
        sp = best_ext / best_ours
        md_lines.append(
            f"| {label} | {K} | {m} | {meds['ikm']:.2f} | {meds['otc']:.2f} | {meds['xw']:.2f} | "
            f"{meds['mu']:.2f} | {meds['row']:.2f} | {meds['adapt+']:.2f} | {meds['shift']:.2f} | {sp:.2f}x |"
        )
        for md in MODES:
            summary_rows.append({
                "workload": label, "regime": tag, "K": K, "m": m, "method": md,
                "median_ms": round(meds[md], 4),
                "median_decision_ms": round(statistics.median(per_method_dec[md]), 4),
                "median_l2_ms": round(statistics.median(per_method_l2[md]), 4),
                "n_snapshots": len(per_method[md]),
            })
    Path("RESULTS.md").write_text("\n".join(md_lines) + "\n")
    if summary_rows:
        with open("summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

def main():
    total = len(CONFIGS) * len(CITIES) * 6
    done = 0
    t_all = time.monotonic()
    for tag, K, m, label in CONFIGS:
        for i, city in enumerate(CITIES):
            base = 905000 + 10 * i
            pending = []
            for j in range(1, 7):
                cfg = (tag, K, m, city, base + j)
                final = DEST / f"{prefix(*cfg)}.csv"
                if final.exists():
                    verify(final, cfg, 3)
                    done += 1
                else:
                    pending.append(cfg)
            if not pending:
                continue
            warm_cfg = (tag, K, m, city, base)
            batch = [warm_cfg] + pending
            with subprocess.Popen(["./stream_r08"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
                for idx, cfg in enumerate(batch):
                    t0 = time.monotonic()
                    t_, k_, m_, c_, s_ = cfg
                    if idx == 0:
                        outp = WARM / f"{prefix(*cfg)}.warm.csv"
                        if outp.exists():
                            outp.unlink()
                        reps = 1
                    else:
                        outp = DEST / f"{prefix(*cfg)}.part.csv"
                        if outp.exists():
                            outp.unlink()
                        reps = 3
                    line = f"{t_} {m_} {k_} {c_} {s_} {reps} {outp} " + " ".join(MODES)
                    print(line, file=proc.stdin, flush=True)
                    ack = proc.stdout.readline().strip()
                    assert ack == f"OK {outp}", (ack, outp)
                    verify(outp, cfg, reps)
                    if idx > 0:
                        final = DEST / f"{prefix(*cfg)}.csv"
                        outp.rename(final)
                        done += 1
                    dt = time.monotonic() - t0
                    print(f"[{done}/{total}] {'WARM' if idx == 0 else 'DONE'} {prefix(*cfg)} ({dt:.1f}s, total {(time.monotonic()-t_all)/60:.1f}m)", flush=True)
                proc.stdin.close()
                assert proc.wait() == 0
        summarize()
        print(f"=== Completed workload {tag} K={K} m={m} ===", flush=True)
    summarize()
    print("ALL COMPLETE", flush=True)

if __name__ == "__main__":
    main()
