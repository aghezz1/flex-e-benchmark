import argparse
import os
import csv
import time
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from acados_template import AcadosOcpQp, AcadosOcpQpSolver, AcadosOcpIterate, AcadosOcpQpOptions
from qp_generator import make_random_acados_ocp_qp

try:
    import gurobipy as gp
    from gurobipy import GRB
    HAS_GUROBI = True
except ImportError:
    HAS_GUROBI = False

try:
    import swiglpk as glp
    HAS_GLPK = True
except ImportError:
    HAS_GLPK = False

try:
    import highspy
    HAS_HIGHS = True
except ImportError:
    HAS_HIGHS = False

# Common tolerances for all solvers. FLEX-E uses these values by default
# (dense_lp_feasibility opts: tol_infeas = 1e-6, tol = 1e-7); the other solvers
# are set to the same values. Each solver still measures violations in its own
# way (absolute vs. relative, scaled vs. unscaled model).
PRIMAL_FEAS_TOL = 1e-6
DUAL_FEAS_TOL = 1e-7

# NOTE: create test cases in SQP example using:
    # id = 'xxx'
    # ocp_solver.dump_last_qp_to_json(filename=f'last_qp_{id}.json', overwrite=True)
    # ocp_solver.store_iterate(filename=f'sqp_sol_{id}.json', overwrite=True)


# =================== solution verification =====================

def verify_solution(qp: AcadosOcpQp, x: np.ndarray, tolerance: float = 1e-7, verbose: bool = True):
    """Report maximum active box and generic-bound violations for this dense QP."""
    x = np.asarray(x, dtype=float).reshape(-1)
    num_vars = int(qp.dims.nx[0])
    if int(qp.dims.nu[0]) != 0:
        raise ValueError("verify_solution expects the example's dense QP with no control variables.")
    if x.size != num_vars:
        raise ValueError(f"Expected a solution of length {num_vars}, got {x.size}.")

    idxb = np.asarray(qp.idxb[0], dtype=int)
    idxs_rev = np.asarray(qp.idxs_rev[0], dtype=int)
    lb = np.asarray(qp.lbx[0], dtype=float)
    ub = np.asarray(qp.ubx[0], dtype=float)
    lb_mask = (np.asarray(qp.lbx_mask[0], dtype=float) > 0.5) & (idxs_rev[:idxb.size] < 0)
    ub_mask = (np.asarray(qp.ubx_mask[0], dtype=float) > 0.5) & (idxs_rev[:idxb.size] < 0)

    if not (idxb.size == lb.size == ub.size == lb_mask.size == ub_mask.size):
        raise ValueError("Box-bound values, masks, and indices have inconsistent lengths.")
    if np.any(idxb < 0) or np.any(idxb >= num_vars):
        raise ValueError("A box-bound index is outside the solution vector.")

    lower_violation = np.zeros(num_vars)
    upper_violation = np.zeros(num_vars)
    lower_violation[idxb[lb_mask]] = np.maximum(
        lb[lb_mask] - x[idxb[lb_mask]], 0.0
    )
    upper_violation[idxb[ub_mask]] = np.maximum(
        x[idxb[ub_mask]] - ub[ub_mask], 0.0
    )

    C = np.asarray(qp.C[0], dtype=float)
    lg = np.asarray(qp.lg[0], dtype=float)
    ug = np.asarray(qp.ug[0], dtype=float)
    soft_general = idxs_rev[idxb.size:] >= 0
    lg_mask = (np.asarray(qp.lg_mask[0], dtype=float) > 0.5) & ~soft_general
    ug_mask = (np.asarray(qp.ug_mask[0], dtype=float) > 0.5) & ~soft_general
    if not (C.shape[0] == lg.size == ug.size == lg_mask.size == ug_mask.size):
        raise ValueError("Generic-bound values, masks, and rows have inconsistent lengths.")

    if np.all(np.isfinite(x)):
        generic_value = C @ x
        generic_lower_violation = np.where(
            lg_mask, np.maximum(lg - generic_value, 0.0), 0.0
        )
        generic_upper_violation = np.where(
            ug_mask, np.maximum(generic_value - ug, 0.0), 0.0
        )
        max_box_lower = float(np.max(lower_violation, initial=0.0))
        max_box_upper = float(np.max(upper_violation, initial=0.0))
        max_generic_lower = float(np.max(generic_lower_violation, initial=0.0))
        max_generic_upper = float(np.max(generic_upper_violation, initial=0.0))
    else:
        max_box_lower = float("inf")
        max_box_upper = float("inf")
        max_generic_lower = float("inf")
        max_generic_upper = float("inf")

    violations = {
        "box_lower": max_box_lower,
        "box_upper": max_box_upper,
        "generic_lower": max_generic_lower,
        "generic_upper": max_generic_upper,
    }
    feasible = max(violations.values()) <= tolerance
    if verbose:
        print(
            "Solution feasibility: "
            f"{'PASS' if feasible else 'FAIL'} (tol={tolerance:.1e}); "
            + ", ".join(f"{name}={value:.3e}" for name, value in violations.items())
        )
    return {"feasible": feasible, **violations}


def _expand_box_bounds(qp):
    """
    Expand indexed acados box bounds into full-variable lower/upper vectors.

    Bounds are active only where the acados mask is set and the bound is not
    softened (idxs_rev >= 0); inactive sides are returned as -inf / +inf,
    matching what the acados solvers see.
    """
    num_vars = int(qp.dims.nx[0])
    lbx = np.full(num_vars, -np.inf)
    ubx = np.full(num_vars, np.inf)
    idxb = np.asarray(qp.idxb[0], dtype=int)
    hard = np.asarray(qp.idxs_rev[0], dtype=int)[:idxb.size] < 0
    lb_on = (np.asarray(qp.lbx_mask[0], dtype=float) > 0.5) & hard
    ub_on = (np.asarray(qp.ubx_mask[0], dtype=float) > 0.5) & hard
    lbx[idxb[lb_on]] = np.asarray(qp.lbx[0], dtype=float)[lb_on]
    ubx[idxb[ub_on]] = np.asarray(qp.ubx[0], dtype=float)[ub_on]
    return lbx, ubx


def _lp_data(qp):
    """
    Feasibility LP seen by the acados solvers, for the external LP solvers:

        lbx <= x <= ubx,   lg <= C x <= ug

    with masked-off or softened sides set to -inf / +inf and rows without
    any active side dropped. Equalities have lg == ug.
    """
    lbx, ubx = _expand_box_bounds(qp)
    C = np.asarray(qp.C[0], dtype=float)
    nb = np.asarray(qp.idxb[0]).size
    hard = np.asarray(qp.idxs_rev[0], dtype=int)[nb:nb + C.shape[0]] < 0
    lg_on = (np.asarray(qp.lg_mask[0], dtype=float) > 0.5) & hard
    ug_on = (np.asarray(qp.ug_mask[0], dtype=float) > 0.5) & hard
    lg = np.where(lg_on, np.asarray(qp.lg[0], dtype=float), -np.inf)
    ug = np.where(ug_on, np.asarray(qp.ug[0], dtype=float), np.inf)
    keep = np.isfinite(lg) | np.isfinite(ug)
    return C[keep], lg[keep], ug[keep], lbx, ubx


# =================== timing conventions =====================
#
# Every solver reports two times, each the minimum over `repeats` cold solves:
#
#   setup_time: loading the LP into the solver from prepared arrays
#               (bulk API calls only; the conversion of the acados QP into
#               numpy / sparse arrays is harness work and is not timed).
#               For FLEX-E: building its Phase-I LP from the dense QP
#               (acados stat `simplex_setup_time`).
#   solve_time: the solve call (including presolve). For FLEX-E:
#               simplex_time - simplex_setup_time.
#
# runtime = setup_time + solve_time. All solvers run single-threaded.
#
# method = "primal": primal simplex enforced (as in the first benchmark).
# method = "auto":   solver defaults, i.e. the primal simplex is not enforced
#   Gurobi: Method = -1 (automatic),
#   HiGHS:  solver = "choose", default simplex strategy (dual),
#   GLPK:   has no automatic mode and defaults to the primal simplex, so
#           GLP_DUALP is used (dual simplex, switching to primal on failure).
#   FLEX-E has a single algorithm and ignores this option.

METHODS = ("primal", "auto")


def _min_times(samples):
    """samples: list of (setup, solve); minimum of each component."""
    return min(s for s, _ in samples), min(t for _, t in samples)


# =================== GLPK =====================

def _glpk_bound_type(lower, upper):
    """Return GLPK bound type and finite values."""
    has_lower = np.isfinite(lower)
    has_upper = np.isfinite(upper)

    if has_lower and has_upper:
        if lower == upper:
            return glp.GLP_FX, lower, upper
        return glp.GLP_DB, lower, upper

    if has_lower:
        return glp.GLP_LO, lower, 0.0

    if has_upper:
        return glp.GLP_UP, 0.0, upper

    return glp.GLP_FR, 0.0, 0.0


def solve_with_glpk(qp, presolve=True, method="primal", repeats=1, verbose=True):
    """
    Solve feasibility of

        lbx <= x <= ubx,   lg <= C x <= ug

    with the GLPK simplex method and a zero objective.
    """
    C, lg, ug, lbx, ubx = _lp_data(qp)
    num_constraints, num_vars = C.shape

    # prepared input (not timed): bound types and 1-based sparse triplets
    col_bnds = [_glpk_bound_type(lbx[j], ubx[j]) for j in range(num_vars)]
    row_bnds = [_glpk_bound_type(lg[i], ug[i]) for i in range(num_constraints)]
    ii, jj = np.nonzero(C)
    nnz = int(ii.size)
    ia = glp.intArray(nnz + 1)
    ja = glp.intArray(nnz + 1)
    ar = glp.doubleArray(nnz + 1)
    for k in range(nnz):
        ia[k + 1] = int(ii[k]) + 1
        ja[k + 1] = int(jj[k]) + 1
        ar[k + 1] = float(C[ii[k], jj[k]])

    smcp = glp.glp_smcp()
    glp.glp_init_smcp(smcp)
    smcp.msg_lev = glp.GLP_MSG_OFF
    smcp.meth = glp.GLP_PRIMAL if method == "primal" else glp.GLP_DUALP
    smcp.presolve = glp.GLP_ON if presolve else glp.GLP_OFF
    smcp.tol_bnd = PRIMAL_FEAS_TOL
    smcp.tol_dj = DUAL_FEAS_TOL

    samples = []
    result = None
    for rep in range(repeats):
        t0 = time.perf_counter()
        prob = glp.glp_create_prob()
        glp.glp_set_obj_dir(prob, glp.GLP_MIN)
        glp.glp_add_cols(prob, num_vars)
        for j, (bnd_type, lo, up) in enumerate(col_bnds):
            glp.glp_set_col_bnds(prob, j + 1, bnd_type, lo, up)
        glp.glp_add_rows(prob, num_constraints)
        for i, (bnd_type, lo, up) in enumerate(row_bnds):
            glp.glp_set_row_bnds(prob, i + 1, bnd_type, lo, up)
        glp.glp_load_matrix(prob, nnz, ia, ja, ar)
        t1 = time.perf_counter()
        ret = glp.glp_simplex(prob, smcp)
        t2 = time.perf_counter()
        samples.append((t1 - t0, t2 - t1))

        if rep == 0:
            status = glp.glp_get_status(prob)
            # GLP_OPT with zero objective: feasible. GLP_NOFEAS: infeasible.
            feasible = ret == 0 and status == glp.GLP_OPT
            x_sol = None
            if feasible:
                x_sol = np.array([glp.glp_get_col_prim(prob, j + 1) for j in range(num_vars)])
            result = {
                "solver": "glpk",
                "status": int(status),
                "feasible": feasible,
                "iterations": int(glp.glp_get_it_cnt(prob)),
                "x": x_sol,
            }
            if verbose:
                if feasible:
                    print("GLPK: feasible solution found.")
                elif status == glp.GLP_NOFEAS:
                    print("GLPK: infeasible.")
                else:
                    print(f"GLPK: no certified feasibility result (return={ret}, status={status}).")
        glp.glp_delete_prob(prob)

    result["setup_time"], result["solve_time"] = _min_times(samples)
    return result


# =================== Gurobi =====================

def _gurobi_blocks(C, lg, ug):
    """
    Split the rows into equality, >=, <= and range blocks as sparse matrices.
    A range row lg <= C_i x <= ug is written as C_i x - r_i = 0 with
    lg <= r_i <= ug, which is what Gurobi's addRange does internally.
    """
    import scipy.sparse as sp
    has_lo, has_up = np.isfinite(lg), np.isfinite(ug)
    eq = has_lo & has_up & (lg == ug)
    rng = has_lo & has_up & ~eq
    ge = has_lo & ~has_up
    le = has_up & ~has_lo
    blocks = {
        "eq": (sp.csr_matrix(C[eq]), lg[eq]),
        "ge": (sp.csr_matrix(C[ge]), lg[ge]),
        "le": (sp.csr_matrix(C[le]), ug[le]),
        "rng": (sp.csr_matrix(C[rng]), lg[rng], ug[rng]),
    }
    return blocks


def solve_with_gurobi(qp, presolve=True, method="primal", repeats=1, verbose=True):
    """Solve the feasibility LP with Gurobi (zero objective, one thread)."""
    import scipy.sparse as sp
    C, lg, ug, lbx, ubx = _lp_data(qp)
    num_vars = C.shape[1]
    blocks = _gurobi_blocks(C, lg, ug)
    lbx_g = np.where(np.isfinite(lbx), lbx, -GRB.INFINITY)
    ubx_g = np.where(np.isfinite(ubx), ubx, GRB.INFINITY)
    C_rng, lg_rng, ug_rng = blocks["rng"]
    n_rng = C_rng.shape[0]
    if n_rng > 0:
        A_rng = sp.hstack([C_rng, -sp.identity(n_rng, format="csr")], format="csr")

    env = gp.Env(params={"OutputFlag": 0})
    samples = []
    result = None
    for rep in range(repeats):
        t0 = time.perf_counter()
        model = gp.Model("FeasibilityProblem", env=env)
        model.Params.PreSolve = -1 if presolve else 0
        model.Params.Threads = 1
        model.Params.Method = 0 if method == "primal" else -1
        model.Params.FeasibilityTol = PRIMAL_FEAS_TOL
        model.Params.OptimalityTol = DUAL_FEAS_TOL
        x = model.addMVar(num_vars, lb=lbx_g, ub=ubx_g, name="x")
        for key, sense in (("eq", GRB.EQUAL), ("ge", GRB.GREATER_EQUAL), ("le", GRB.LESS_EQUAL)):
            A, b = blocks[key]
            if A.shape[0] > 0:
                model.addMConstr(A, x, sense, b)
        if n_rng > 0:
            r = model.addMVar(n_rng, lb=lg_rng, ub=ug_rng, name="r")
            model.addMConstr(A_rng, gp.hstack((x, r)), GRB.EQUAL, np.zeros(n_rng))
        model.update()
        t1 = time.perf_counter()
        model.optimize()
        t2 = time.perf_counter()
        samples.append((t1 - t0, t2 - t1))

        if rep == 0:
            feasible = model.status == GRB.OPTIMAL
            x_sol = np.asarray(x.X) if feasible else None
            result = {
                "solver": "gurobi",
                "status": int(model.status),
                "feasible": feasible,
                "iterations": int(model.IterCount),
                "x": x_sol,
            }
            if verbose:
                if feasible:
                    print("Gurobi: feasible solution found.")
                elif model.status == GRB.INFEASIBLE:
                    print("Gurobi: infeasible.")
                else:
                    print(f"Gurobi: no certified feasibility result (status={model.status}).")
        model.dispose()
    env.dispose()

    result["setup_time"], result["solve_time"] = _min_times(samples)
    return result


# =================== HiGHS =====================

def solve_with_highs(qp, presolve=True, method="primal", repeats=1, verbose=True):
    """Solve the feasibility LP with HiGHS (zero objective, one thread)."""
    import scipy.sparse as sp
    C, lg, ug, lbx, ubx = _lp_data(qp)
    num_constraints, num_vars = C.shape

    inf = highspy.kHighsInf
    lower = np.where(np.isfinite(lbx), lbx, -inf)
    upper = np.where(np.isfinite(ubx), ubx, inf)
    row_lower = np.where(np.isfinite(lg), lg, -inf)
    row_upper = np.where(np.isfinite(ug), ug, inf)
    C_csr = sp.csr_matrix(C)
    starts = C_csr.indptr[:-1].astype(np.int32)
    indices = C_csr.indices.astype(np.int32)
    values = C_csr.data.astype(float)
    nnz = int(C_csr.nnz)

    samples = []
    result = None
    for rep in range(repeats):
        t0 = time.perf_counter()
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("presolve", "on" if presolve else "off")
        h.setOptionValue("primal_feasibility_tolerance", PRIMAL_FEAS_TOL)
        h.setOptionValue("dual_feasibility_tolerance", DUAL_FEAS_TOL)
        if method == "primal":
            h.setOptionValue("solver", "simplex")
            h.setOptionValue("simplex_strategy", 4)  # primal simplex
        h.addVars(num_vars, lower, upper)
        h.addRows(num_constraints, row_lower, row_upper, nnz, starts, indices, values)
        t1 = time.perf_counter()
        h.run()
        t2 = time.perf_counter()
        samples.append((t1 - t0, t2 - t1))

        if rep == 0:
            model_status = h.getModelStatus()
            feasible = model_status == highspy.HighsModelStatus.kOptimal
            info = h.getInfo()
            x_sol = np.array(h.getSolution().col_value) if feasible else None
            result = {
                "solver": "highs",
                "status": int(model_status),
                "feasible": feasible,
                # simplex iterations, or IPM iterations if HiGHS chose IPM
                "iterations": int(info.simplex_iteration_count + max(info.ipm_iteration_count, 0)),
                "x": x_sol,
            }
            if verbose:
                if feasible:
                    print("HiGHS: feasible solution found.")
                elif model_status == highspy.HighsModelStatus.kInfeasible:
                    print("HiGHS: infeasible.")
                else:
                    print(f"HiGHS: no certified feasibility result (status={model_status}).")

    result["setup_time"], result["solve_time"] = _min_times(samples)
    return result


# =================== acados (simplex feasibility LP inside QP solver) =====================

def solve_with_acados(qp, qp_solver="FULL_CONDENSING_HPIPM", verbose=True, presolve=True,
                      method="primal", repeats=1):
    """
    Solve the QP with acados and `with_simplex_feas_detect = 1`, so the
    embedded simplex feasibility LP (FLEX-E) is exercised. Only the FLEX-E
    times are reported; `presolve` and `method` do not apply.
    """
    opts = AcadosOcpQpOptions()
    opts.iter_max = 100
    opts.print_level = 0
    opts.with_simplex_feas_detect = 1
    opts.simplex_max_iter = 5000
    opts.simplex_print_level = 0
    opts.warm_start = 0
    opts.qp_solver = qp_solver
    solver = AcadosOcpQpSolver(qp, opts=opts)

    samples = []
    result = None
    for rep in range(repeats):
        solver.solve()
        total = float(solver.get_stats("simplex_time"))
        setup = float(solver.get_stats("simplex_setup_time"))
        samples.append((setup, total - setup))
        if rep == 0:
            status = int(solver.get_stats("simplex_status"))
            result = {
                "solver": "flexe",
                "status": status,
                "feasible": status == 0,
                "iterations": int(solver.get_stats("simplex_iter")),
                "x": None,  # the iterate returned by acados is the QP solution
            }
            if verbose:
                print(f"FLEX-E ({qp_solver}): simplex status={status}.")

    result["setup_time"], result["solve_time"] = _min_times(samples)
    return result


# =================== benchmark harness =====================

SOLVER_REGISTRY = {
    "glpk": solve_with_glpk,
    "gurobi": solve_with_gurobi,
    "highs": solve_with_highs,
    "acados_hpipm": lambda qp, **kw: solve_with_acados(qp, qp_solver="FULL_CONDENSING_HPIPM", **kw),
    "acados_daqp": lambda qp, **kw: solve_with_acados(qp, qp_solver="FULL_CONDENSING_DAQP", **kw),
}

CSV_FIELDS = [
    "solver", "method", "nv", "ng", "nb", "ne", "fill_density", "infeasibility_kind", "seed",
    "expected_feasible", "feasible", "status", "iterations",
    "setup_time", "solve_time", "runtime", "repeats", "max_violation",
]


def run_single_benchmark(qp, data, solvers, tolerance=1e-7, verbose=True, seed=None, presolve=True,
                         method="primal", repeats=1):
    """Solve one QP with each requested solver and collect one result row per solver."""
    rows = []
    expected_feasible = bool(data["feasible"])
    dims = {
        "method": method,
        "nv": data["nv"],
        "ng": data["ng"],
        "nb": data["nb"],
        "ne": data["ne"],
        "fill_density": data.get("C_fill_density", ""),
        "infeasibility_kind": data["infeasibility_kind"] or "feasible",
        "seed": seed if seed is not None else data.get("seed", ""),
    }

    for solver_name in solvers:
        if solver_name not in SOLVER_REGISTRY:
            raise ValueError(f"Unknown solver '{solver_name}'. Available: {list(SOLVER_REGISTRY)}")
        if solver_name == "glpk" and not HAS_GLPK:
            print("Skipping GLPK: swiglpk not installed.")
            continue
        if solver_name == "gurobi" and not HAS_GUROBI:
            print("Skipping Gurobi: gurobipy not installed.")
            continue
        if solver_name == "highs" and not HAS_HIGHS:
            print("Skipping HiGHS: highspy not installed.")
            continue

        result = SOLVER_REGISTRY[solver_name](qp, verbose=verbose, presolve=presolve,
                                              method=method, repeats=repeats)

        max_violation = float("nan")
        if result["x"] is not None:
            verification = verify_solution(qp, result["x"], tolerance=tolerance, verbose=verbose)
            max_violation = max(verification["box_lower"], verification["box_upper"],
                                verification["generic_lower"], verification["generic_upper"])
            if expected_feasible and not verification["feasible"]:
                print(f"WARNING: {solver_name} returned a successful but infeasible solution.")

        row = {
            **dims,
            "expected_feasible": expected_feasible,
            "feasible": result["feasible"],
            "status": result["status"],
            "iterations": result["iterations"],
            "setup_time": result["setup_time"],
            "solve_time": result["solve_time"],
            "runtime": result["setup_time"] + result["solve_time"],
            "repeats": repeats,
            "max_violation": max_violation,
        }
        rows.append({"solver": result["solver"], **row})

    return rows


def run_benchmark(dimensions, infeasibility_kinds, seeds, solvers,
                  fill_density=0.1, tolerance=1e-7, csv_path=None, verbose=True, n_problems=None, presolve=True,
                  farkas_nrows=None, farkas_delta_fraction=None, method="primal", repeats=1):
    """
    Benchmark LP feasibility solvers over a grid of problem sizes and
    (in)feasibility kinds.

    dimensions: list of (nv, ng, nb, ne) tuples
    infeasibility_kinds: list of None (feasible) or infeasibility kind strings
    seeds: list of random seeds
    solvers: list of keys from SOLVER_REGISTRY
    farkas_nrows, farkas_delta_fraction: passed to the generator for the
        'farkas' / 'farkas_weak' kinds (None: generator defaults).
    n_problems: if set, run N different problems (N distinct seeds) for each
        (dimension, kind) configuration. Seeds are generated as
        seeds[0] + j for j in range(n_problems), so each problem differs.
        If None, the `seeds` list is used as-is.
    method: "primal" or "auto", see the timing conventions above.
    repeats: number of cold solves per instance and solver; the minimum
        setup and solve times are reported.
    """
    if n_problems is not None:
        if not seeds:
            raise ValueError("seeds must be non-empty when n_problems is given")
        effective_seeds = [seeds[0] + j for j in range(n_problems)]
    else:
        effective_seeds = seeds

    all_rows = []
    for (nv, ng, nb, ne) in dimensions:
        for kind in infeasibility_kinds:
            for seed in effective_seeds:
                qp, data = make_random_acados_ocp_qp(
                    nv=nv,
                    ng=ng,
                    nb=nb,
                    ne=ne,
                    infeasibility_kind=kind,
                    infeasibility_margin=1e-3,
                    C_fill_density=fill_density,
                    seed=seed,
                    farkas_nrows=farkas_nrows,
                    farkas_delta_fraction=farkas_delta_fraction,
                )
                label = kind if kind is not None else "feasible"
                if verbose:
                    print(f"\n=== nv={nv} ng={ng} nb={nb} kind={label} seed={seed} ===")

                rows = run_single_benchmark(qp, data, solvers, tolerance=tolerance, verbose=verbose, seed=seed,
                                            presolve=presolve, method=method, repeats=repeats)
                all_rows.extend(rows)

                if verbose:
                    print(f"\n{'solver':<10} {'feasible':>9} {'status':>7} {'iters':>7} "
                          f"{'setup [ms]':>11} {'solve [ms]':>11} {'max_viol':>10}")
                    for row in rows:
                        print(f"{row['solver']:<10} {str(row['feasible']):>9} {row['status']:>7} "
                              f"{row['iterations']:>7} {row['setup_time']*1e3:>11.3f} "
                              f"{row['solve_time']*1e3:>11.3f} {row['max_violation']:>10.3e}")

    if csv_path is not None:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(all_rows)
        if verbose:
            print(f"\nResults written to {csv_path}")

    return all_rows


# =================== performance profile =====================

def plot_runtime_performance_profile(csv_path="benchmark_results.csv",
                                     plot_path="runtime_performance_profile.png",
                                     tau_max=32.0, verbose=True):
    """
    Read the benchmark CSV and plot a Dolan-Moré style performance profile
    of the solver runtimes.

    For each problem (one row group per dimension/kind/seed), the runtime of
    each solver is compared to the fastest solver on that problem. The profile
    shows, for each performance ratio tau on the x-axis, the fraction of
    problems a solver solves within a factor tau of the best solver.

    The x-axis is logarithmic in base 2, with ticks at powers of 2
    (1x, 2x, 4x, 8x, ...).

    Solvers that fail to find a feasible solution on a problem are counted as
    unsolved (they never enter the profile curve).
    """
    df = pd.read_csv(csv_path)

    # only successful solves count as "solved" for the profile
    # df = df[df["feasible"] == True].copy()  # noqa: E712

    problem_cols = ["nv", "ng", "nb", "infeasibility_kind", "seed"]
    # the seed column is empty for feasible problems; fill it so grouping works
    df[problem_cols] = df[problem_cols].fillna("")
    df["best_runtime"] = df.groupby(problem_cols)["runtime"].transform("min")
    df["ratio"] = df["runtime"] / df["best_runtime"]

    solvers = sorted(df["solver"].unique())
    n_problems = df.groupby(problem_cols).ngroups

    # evaluate the profile on a log2-spaced grid up to tau_max
    n_points = 500
    taus = np.logspace(0.0, np.log2(tau_max), n_points, base=2.0)
    plt.figure(figsize=(8, 6))
    for solver in solvers:
        ratios = df.loc[df["solver"] == solver, "ratio"].to_numpy()
        # fraction of problems solved within factor tau (0 if never solved)
        fractions = [np.mean(ratios <= tau) if ratios.size else 0.0 for tau in taus]
        plt.step(taus, fractions, where="post", label=solver)

    plt.xscale("log", base=2)
    plt.xlabel(r"performance ratio $\tau$")
    plt.ylabel("fraction of problems solved")
    plt.title(f"Runtime performance profile ({n_problems} problems)")
    plt.xlim(1.0, tau_max)
    plt.ylim(0.0, 1.05)

    ax = plt.gca()
    from matplotlib.ticker import FixedLocator, NullFormatter
    major_ticks = [2.0**k for k in range(0, int(np.ceil(np.log2(tau_max))) + 1)]
    # minor grid lines at intermediate log2 positions (1/4 octave spacing)
    minor_ticks = [2.0**k for k in np.arange(0.0, np.ceil(np.log2(tau_max)), 0.25)]
    ax.xaxis.set_major_locator(FixedLocator(major_ticks))
    ax.xaxis.set_minor_locator(FixedLocator(minor_ticks))
    ax.xaxis.set_minor_formatter(NullFormatter())
    plt.xticks(major_ticks, [f"{t:g}$\\times$" for t in major_ticks])
    plt.grid(True, which="major", alpha=0.5)
    plt.grid(True, which="minor", alpha=0.25, linestyle="--")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    if verbose:
        print(f"\nPerformance profile written to {plot_path}")
    plt.close()


# =================== MAIN =====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate and solve benchmark of feasibility LP.")
    parser.add_argument("--nv", type=int, default=200, help="number of variables")
    parser.add_argument("--ng", type=int, default=400, help="number of general constraints")
    parser.add_argument("--nb", type=int, default=100, help="number of box bounds")
    parser.add_argument("--ne", type=int, default=20, help="number of equality constraints")
    parser.add_argument("--fillin-density", type=float, default=0.2, help="fill-in density of constraint matrix")
    parser.add_argument("--infeasible", action="store_true", help="generate an infeasible LP")
    parser.add_argument("--infeasibility-kind", default="farkas",
                        help="kind of infeasibility with --infeasible: 'farkas' (strongly infeasible), "
                             "'farkas_weak' (barely infeasible), or any other kind of qp_generator")
    parser.add_argument("--farkas-nrows", type=int, default=None,
                        help="number of conflicting rows for farkas / farkas_weak (default 8)")
    parser.add_argument("--farkas-delta-fraction", type=float, default=None,
                        help="fraction in (0, 1) of the row maxima given away by the lower bounds; "
                             "closer to 1 is harder (default 0.5 for farkas, 0.95 for farkas_weak)")
    parser.add_argument("--disable-presolve", action="store_true", help="disable presolve (if available)")
    parser.add_argument("--method", choices=METHODS, default="primal",
                        help="'primal': enforce the primal simplex; 'auto': solver defaults (see timing conventions)")
    parser.add_argument("--n-problems", type=int, default=100, help="number of random instances")
    parser.add_argument("--repeats", type=int, default=5,
                        help="cold solves per instance and solver; the minimum times are reported")
    parser.add_argument("--seed", type=int, default=42, help="seed of the first instance")
    parser.add_argument("--solvers", nargs="+", default=["acados_hpipm", "glpk", "gurobi", "highs"],
                        choices=list(SOLVER_REGISTRY), help="solvers to benchmark")
    parser.add_argument("--quiet", action="store_true", help="only print progress per configuration")
    args = parser.parse_args()

    dims = [args.nv, args.ng, args.nb, args.ne]
    infeasibility = None if not args.infeasible else args.infeasibility_kind
    kind_tag = f"_{infeasibility}" if args.infeasible and infeasibility != "farkas" else ""
    dims_field = "small" if args.nv < 60 else "medium"

    timestamp = datetime.now().strftime("%m-%d_%H-%M-%S")
    experiments_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments")
    os.makedirs(experiments_dir, exist_ok=True)
    tag = (f"{timestamp}_dims_{dims_field}_density_{args.fillin_density}_feasible_{not args.infeasible}{kind_tag}"
           f"_presolve_{not args.disable_presolve}_method_{args.method}")
    csv_path = os.path.join(experiments_dir, f"benchmark_results_{tag}.csv")

    results = run_benchmark(
        dimensions=[dims],
        infeasibility_kinds=[infeasibility],
        seeds=[args.seed],
        solvers=args.solvers,
        fill_density=args.fillin_density,
        csv_path=csv_path,
        n_problems=args.n_problems,
        method=args.method,
        repeats=args.repeats,
        verbose=not args.quiet,
        presolve=not args.disable_presolve,
        farkas_nrows=args.farkas_nrows,
        farkas_delta_fraction=args.farkas_delta_fraction,
    )

    plot_path = os.path.join(experiments_dir, f"runtime_performance_profile_{tag}.png")
    plot_runtime_performance_profile(csv_path=csv_path, plot_path=plot_path)
