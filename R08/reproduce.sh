#!/bin/sh
set -eu
cd "$(dirname "$0")"
case "${1:-run}" in run|--build-only) ;; *) echo "Usage: sh R08/reproduce.sh [--build-only]" >&2; exit 2;; esac
unset PYTHONOPTIMIZE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
work=$(mktemp -d "$PWD/runs/table2.XXXXXX")
echo "Working directory: $work"
cp *.cpp *.h *.hpp *.inc *.py grids.json "$work/"
cp -R xw "$work/"
cd "$work"
python3 xw/prepare.py
python3 make_r08.py
clang++ -std=c++17 -O3 -pthread export.cpp -o export
clang++ -std=c++17 -O3 -pthread fit_all.cpp -o fit_all
clang++ -std=c++17 -O3 -pthread fit26_cpp.cpp seeded.cpp -o fit26_cpp
clang++ -std=c++17 -O3 -pthread stream_r08.cpp seeded.cpp -o stream_r08
if [ "${1:-run}" = --build-only ]; then exit 0; fi
mkdir models weights
python3 export_all.py "${EXPORT_WORKERS:-2}"
./fit_all
for city in ny sf ch; do
    ./fit26_cpp gust1k256 256 80000 "$city"
    ./fit26_cpp memo4k256 256 80000 "$city"
    ./fit26_cpp gust1k512 512 80000 "$city"
    ./fit26_cpp cvar4k256 256 80000 "$city"
    ./fit26_cpp ev4k256 256 5000 "$city"
done
python3 run_r08.py
echo "Results: $work/RESULTS.md and $work/summary.csv"
