#!/usr/bin/env bash
# Random-LP benchmark of FLEX-E against GLPK, HiGHS and Gurobi.
# 8 classes (2 sizes x 2 densities x feasible/infeasible) x 2 methods.
#
# Usage: run_benchmark.sh [core] [n_problems] [repeats]
# Put the core into benchmark mode first, e.g.
#   sudo <ocp_qp_benchmark>/scripts/cpu_benchmark_mode.sh setup <core>
set -euo pipefail

CORE=${1:-2}
N=${2:-100}
REPEATS=${3:-5}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

run() { taskset -c "$CORE" python "$HERE/main.py" --quiet --n-problems "$N" --repeats "$REPEATS" "$@"; }

for method in primal auto; do
    for density in 0.2 0.05; do
        for size in "--nv 200 --ng 400 --nb 100 --ne 20" "--nv 50 --ng 40 --nb 30 --ne 2"; do
            echo "== method=$method density=$density $size"
            # shellcheck disable=SC2086
            run --method "$method" --fillin-density "$density" $size
            # shellcheck disable=SC2086
            run --method "$method" --fillin-density "$density" $size --infeasible --infeasibility-kind farkas_weak
        done
    done
done
