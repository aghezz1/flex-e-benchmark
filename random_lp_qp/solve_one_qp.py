"""
Generate one random convex QP and solve it with a solver of your choice.

Usage:
    python solve_one_qp.py                                   # default: acados_hpipm
    python solve_one_qp.py --solver acados_daqp
    python solve_one_qp.py --solver glpk
    python solve_one_qp.py --solver gurobi
    python solve_one_qp.py --solver highs
    python solve_one_qp.py --solver acados_hpipm --nv 50 --ng 30 --nb 20 --seed 3
    python solve_one_qp.py --infeasible --infeasibility-kind box_vs_general
"""

import argparse
import time

import numpy as np

from acados_template import AcadosOcpQpSolver, AcadosOcpQpOptions
from qp_generator import make_random_acados_ocp_qp
from main import SOLVER_REGISTRY, HAS_GLPK, HAS_GUROBI, HAS_HIGHS


def solve_with_acados(qp, qp_solver, simplex_max_iter, with_simplex, tol, simplex_print_level=2):
    opts = AcadosOcpQpOptions()
    opts.qp_solver = qp_solver
    opts.print_level = 0
    opts.warm_start = 0
    opts.tol_stat = tol
    opts.tol_eq = tol
    opts.tol_ineq = tol
    opts.tol_comp = tol
    is_daqp = qp_solver == "FULL_CONDENSING_DAQP"
    if not is_daqp:
        # the simplex feasibility LP is only wired into the dense HPIPM interface
        opts.with_simplex_feas_detect = with_simplex
        opts.simplex_max_iter = simplex_max_iter
        opts.simplex_print_level = simplex_print_level
    solver = AcadosOcpQpSolver(qp, opts=opts)

    t0 = time.perf_counter()
    status = solver.solve()
    wall_time = time.perf_counter() - t0

    sol = solver.get_iterate()
    x = np.asarray(sol.x[0], dtype=float) if status == 0 else None
    if is_daqp:
        # time_qp_solver_call: daqp_ldp only (excludes forming the LDP:
        # Cholesky of H, M = L^{-1} C^T, row normalization -> see time_tot)
        return {
            "status": int(status),
            "feasible": int(status) == 0,
            "runtime": solver.get_stats("time_qp_solver_call"),
            "runtime_tot": solver.get_stats("time_tot"),
            "wall_time": wall_time,
            "iterations": int(solver.get_stats("iter")),
            "x": x,
        }
    return {
        "status": int(status),
        "feasible": int(solver.get_stats("simplex_status")) == 0,
        "runtime": solver.get_stats("simplex_time"),
        "runtime_tot": solver.get_stats("time_tot"),
        "wall_time": wall_time,
        "iterations": int(solver.get_stats("simplex_iter")),
        "x": x,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate and solve one QP.")
    parser.add_argument("--solver", choices=sorted(SOLVER_REGISTRY) + ["all"], default="acados_hpipm",
                        help="QP solver to use (default: acados_hpipm); 'all' runs simplex and DAQP on the same QP")
    parser.add_argument("--simplex-print-level", type=int, default=2,
                        help="simplex print level (1: final report with profiling, 2: per-iteration)")
    parser.add_argument("--nv", type=int, default=200, help="number of variables")
    parser.add_argument("--ng", type=int, default=400, help="number of general constraints")
    parser.add_argument("--nb", type=int, default=100, help="number of box bounds")
    parser.add_argument("--ne", type=int, default=20, help="number of equality constraints")
    parser.add_argument("--seed", type=int, default=2, help="random seed")
    parser.add_argument("--infeasible", action="store_true", help="generate an infeasible QP")
    parser.add_argument("--infeasibility-kind", default="farkas",
                        choices=["box_vs_general", "general_pair", "farkas", "farkas_weak"],
                        help="kind of infeasibility to inject (with --infeasible)")
    parser.add_argument("--farkas-nrows", type=int, default=None,
                        help="number of conflicting rows for farkas / farkas_weak (default 8)")
    parser.add_argument("--farkas-delta-fraction", type=float, default=None,
                        help="fraction in (0, 1) of the row maxima given away by the lower bounds; "
                             "closer to 1 is harder (default 0.5 for farkas, 0.95 for farkas_weak)")
    parser.add_argument("--simplex-max-iter", type=int, default=2000,
                        help="max simplex iterations of the acados LP solver")
    parser.add_argument("--with-simplex", type=int, default=1,
                        help="use simplex feasiblity checker before solving for optimality")
    parser.add_argument("--tol", type=float, default=1e-6,
                        help="convergence tolerances (stat/eq/ineq/comp)")
    parser.add_argument("--fillin-density", type=float, default=0.2,
                        help="fill-in density of constraint matrix")
    args = parser.parse_args()

    if args.solver == "glpk" and not HAS_GLPK:
        raise SystemExit("swiglpk is not installed.")
    if args.solver == "gurobi" and not HAS_GUROBI:
        raise SystemExit("gurobipy is not installed.")
    if args.solver == "highs" and not HAS_HIGHS:
        raise SystemExit("highspy is not installed.")

    qp, data = make_random_acados_ocp_qp(
        nv=args.nv,
        ng=args.ng,
        nb=args.nb,
        ne=args.ne,
        feasible=not args.infeasible,
        infeasibility_kind=args.infeasibility_kind if args.infeasible else None,
        seed=args.seed,
        C_fill_density=args.fillin_density,
        farkas_nrows=args.farkas_nrows,
        farkas_delta_fraction=args.farkas_delta_fraction,
    )
    # breakpoint()
    print(f"Generated QP: nv={args.nv}, ng={args.ng}, nb={args.nb}, ne={args.ne}, "
          f"expected_feasible={data['feasible']}, seed={args.seed}")

    solvers = ["acados_hpipm", "acados_daqp"] if args.solver == "all" else [args.solver]
    for name in solvers:
        if name.startswith("acados"):
            qp_solver = "FULL_CONDENSING_HPIPM" if name == "acados_hpipm" else "FULL_CONDENSING_DAQP"
            result = solve_with_acados(qp, qp_solver=qp_solver,
                                       simplex_max_iter=args.simplex_max_iter,
                                       with_simplex=args.with_simplex,
                                       tol=args.tol,
                                       simplex_print_level=args.simplex_print_level)
        else:
            result = SOLVER_REGISTRY[name](qp, verbose=True, presolve=True)

        print(f"\nSolver: {name}")
        print(f"  status   : {result['status']}")
        print(f"  feasible : {result['feasible']}")
        print(f"  runtime  : {result['runtime'] * 1e3:.3f} ms")
        if "runtime_tot" in result:
            print(f"  time_tot : {result['runtime_tot'] * 1e3:.3f} ms (incl. condensing/interface)")
        print(f"  iters    : {result['iterations']}")
        if result.get("x") is not None:
            print(f"  solution : x[:5] = {result['x'][:5]}")


if __name__ == "__main__":
    main()
