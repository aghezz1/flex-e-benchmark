# FLEX-E benchmarks

Benchmark scripts and results for **FLEX-E**, the dense Phase-I simplex feasibility solver in
[acados](https://github.com/acados/acados), as reported in the paper

> A. Ghezzi et al., *FLEX-E: a structure-exploiting linear feasibility solver for embedded
optimization*, submitted to the European Control Conference (ECC) 2027.

## Random feasibility LPs (`random_lp_qp/`)

FLEX-E is compared with GLPK, HiGHS, and Gurobi on random dense and sparse feasibility LPs.

| File | Content |
|---|---|
| `qp_generator.py` | Random LP generator (feasible and barely infeasible `farkas_weak` instances), written as an acados `AcadosOcpQp` with zero cost |
| `main.py` | Runs one problem class for all solvers and writes `experiments/benchmark_results_<tag>.csv` and a performance profile |
| `run_benchmark.sh` | Runs the 8 classes of the paper (2 sizes × 2 densities × feasible/infeasible) for both methods (`primal`, `auto`) |
| `solve_one_qp.py` | Solves a single instance, for debugging |
| `results/` | The CSV files used in the paper (100 instances per class, minimum of 5 repeats) |

All solvers use primal feasibility tolerance `1e-6` and dual feasibility tolerance `1e-7`.
`method=primal` forces the primal simplex in every solver; `method=auto` uses the default strategy of each solver (Gurobi automatic, HiGHS dual simplex, GLPK dual simplex with primal fallback); FLEX-E has a single algorithm and ignores this option.

### Running

Requirements: acados with FLEX-E installed (Python interface `acados_template`), plus
`numpy`, `scipy`, `pandas`, `matplotlib`, and the optional solvers `swiglpk`, `highspy`, `gurobipy` (licence required).

```bash
cd random_lp_qp
python main.py --nv 50 --ng 40 --nb 30 --ne 2 --fillin-density 0.2 --infeasible --infeasibility-kind farkas_weak
```

The paper results were produced with
```bash
./run_benchmark.sh <core> 100 5
```
on an Intel Xeon W-2225 under Ubuntu 22.04, with the process pinned to one core (`taskset`), turbo boost disabled, and the `performance` governor.

### Result columns

`solver, method, nv, ng, nb, ne, fill_density, infeasibility_kind, seed, expected_feasible, feasible, status, iterations, setup_time, solve_time, runtime, repeats, max_violation`

Times are in seconds; `runtime = setup_time + solve_time`. `max_violation` is the violation of the original constraints by the returned point (`nan` if the solver returns no point).

## Infeasible QPs from MPC and overhead on feasible QPs

The QP experiments (infeasibility detection on condensed MPC problems compared with HPIPM, DAQP, Clarabel, and OSQP, and the overhead of the FLEX-E stage on feasible QPs) live in the `infeasible_bm` branch of the acados QP benchmark:
[acados/ocp_qp_benchmark @ infeasible_bm](https://github.com/acados/ocp_qp_benchmark/tree/infeasible_bm), folder `infeasibility_benchmark/`.

For archival, the results used in the paper are copied to `qp_results/`:

| File | Content |
|---|---|
| `qpbenchmark_results.csv` | 69 infeasible QPs solved by FLEX-E + dense HPIPM, dense HPIPM, OCP HPIPM, DAQP, Clarabel, and OSQP |
| `overhead_results.csv` | Runtime of dense HPIPM with and without the FLEX-E stage on feasible QPs |

## Figures and tables

`scripts/make_figures.py` generates the figures (`figures/*.pdf`) and tables (`tables/*.tex`) of the paper from `random_lp_qp/results/` and `qp_results/`:
```bash
python scripts/make_figures.py
```
It needs `numpy`, `pandas`, `matplotlib`, and a LaTeX installation with the `newtx` fonts.
