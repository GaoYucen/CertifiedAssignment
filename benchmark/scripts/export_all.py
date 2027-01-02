import os, sys, subprocess, concurrent.futures as cf, time
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)

CONFIGS = [
    ("gust1k256", "gust", 256, 1024),
    ("memo4k256", "memo", 256, 4096),
    ("gust1k512", "gust", 512, 1024),
    ("cvar4k256", "cvar", 256, 4096),
    ("ev4k256",   "ev",   256, 4096),
]
CITIES = ["ny", "sf", "ch"]

def one(t):
    name, tag, m, k, city, seed = t
    out = Path(f"train/{name}-{city}-{seed}")
    expected = m * m * 4
    if out.exists() and out.stat().st_size == expected:
        return
    tmp = out.with_suffix(".partial")
    if tmp.exists():
        tmp.unlink()
    subprocess.run(["./export", tag, str(m), str(k), city, str(seed), str(tmp)], check=True)
    assert tmp.stat().st_size == expected, (out, tmp.stat().st_size, expected)
    tmp.rename(out)

tasks = [
    (name, tag, m, k, city, 713000 + i * 100 + j)
    for name, tag, m, k in CONFIGS
    for j in range(16)
    for i, city in enumerate(CITIES)
]
Path("train").mkdir(exist_ok=True)
t0 = time.monotonic()
workers = int(sys.argv[1]) if len(sys.argv) > 1 else 16
with cf.ThreadPoolExecutor(workers) as ex:
    for idx, _ in enumerate(ex.map(one, tasks), 1):
        if idx % 24 == 0 or idx == len(tasks):
            print(f"exported {idx}/{len(tasks)} ({time.monotonic()-t0:.1f}s)", flush=True)
