"""Generate figures and LaTeX tables for the FLEX-E paper.

Usage (from the repository root):
    python scripts/make_figures.py

Inputs:  random_lp_qp/results/*.csv  (random LP benchmark)
         qp_results/*.csv            (ocp_qp_benchmark, branch infeasible_bm)
Outputs: figures/*.pdf, tables/*.tex
Requires a LaTeX installation with newtx (text.usetex).
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, LogLocator

ROOT = Path(__file__).resolve().parents[1]
LP_DATA, QP_DATA = ROOT / "random_lp_qp" / "results", ROOT / "qp_results"
FIG, TAB = ROOT / "figures", ROOT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

# ---------------------------------------------------------------- style
COL_W = 3.45  # IEEE conference column width [in] (252 pt = 3.5 in, small margin)
mpl.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{newtxtext}\usepackage{newtxmath}",
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "lines.linewidth": 1.2,
    "grid.linewidth": 0.4,
    "grid.color": "0.85",
    "legend.frameon": False,
    "legend.handlelength": 2.2,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.015,
})

# Fixed categorical order (colorblind-safe), plus line style for grayscale print.
# The color/style follows the solver in every figure.
STYLE = {
    "FLEX-E":               dict(color="#2a78d6", ls="-", zorder=5),
    "FLEX-E + dense HPIPM": dict(color="#2a78d6", ls="-", zorder=5),
    "GLPK":                 dict(color="#eb6834", ls="--"),
    "HiGHS":                dict(color="#1baf7a", ls="-."),
    "Gurobi":               dict(color="#8a5cc2", ls=":"),
    "DAQP":                 dict(color="#eb6834", ls="--"),
    "OSQP":                 dict(color="#1baf7a", ls="-."),
    "Clarabel":             dict(color="#8a5cc2", ls=":"),
    "dense HPIPM":          dict(color="0.35",    ls=":"),
    "OCP HPIPM":            dict(color="0.6",     ls=(0, (5, 1, 1, 1))),
}
FLEXE_TEX = r"\texttt{FLEX-E}"


def tex_label(name):
    return name.replace("FLEX-E", FLEXE_TEX)


# ---------------------------------------------------------------- helpers
def perf_profile(ax, runtimes: pd.DataFrame, solved: pd.DataFrame, tau_max):
    """Dolan-More profile. runtimes/solved: index = problem, columns = solver."""
    t = runtimes.where(solved)
    best = t.min(axis=1)
    taus = np.logspace(0, np.log2(tau_max), 600, base=2.0)
    for s in runtimes.columns:
        r = (t[s] / best).to_numpy()
        frac = [(r <= tau).mean() for tau in taus]
        ax.step(taus, frac, where="post", label=tex_label(s), **STYLE[s])
    ax.set_xscale("log", base=2)
    ax.set_xlim(1, tau_max)
    ax.set_ylim(0, 1.03)
    major = [2.0**k for k in range(0, int(np.log2(tau_max)) + 1, 2)]
    ax.xaxis.set_major_locator(FixedLocator(major))
    ax.xaxis.set_minor_locator(FixedLocator([2.0**k for k in np.arange(0, np.log2(tau_max), 1.0)]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels([f"{t:g}" for t in major])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(True, which="major")
    ax.set_axisbelow(True)


# ================================================================ LP benchmark
LP_NAMES = {"flexe": "FLEX-E", "glpk": "GLPK", "highs": "HiGHS", "gurobi": "Gurobi"}
LP_ORDER = ["FLEX-E", "GLPK", "HiGHS", "Gurobi"]


def load_lp():
    frames = []
    for f in sorted(LP_DATA.glob("*.csv")):
        df = pd.read_csv(f)
        df["size"] = "small" if df.nv.iloc[0] < 60 else "medium"
        if "method" not in df:  # first benchmark: primal simplex, runtime only
            df["method"] = "primal"
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["solver"] = df.solver.map(LP_NAMES)
    df["correct"] = df.feasible == df.expected_feasible
    df["pid"] = (df["size"] + "_" + df.fill_density.astype(str) + "_"
                 + df.infeasibility_kind + "_" + df.seed.astype(str))
    return df


def fig_lp_profiles(df, out="lp_profiles.pdf", time_col="runtime"):
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.55), sharey=True)
    for ax, feas, title in zip(axes, [True, False], ["feasible", "infeasible"]):
        d = df[df.expected_feasible == feas]
        rt = d.pivot(index="pid", columns="solver", values=time_col)[LP_ORDER]
        ok = d.pivot(index="pid", columns="solver", values="correct")[LP_ORDER].astype(bool)
        perf_profile(ax, rt, ok, tau_max=256)
        ax.set_title(f"{title} ({rt.shape[0]} LPs)", pad=3)
        ax.set_xlabel(r"performance ratio $\tau$")
    axes[0].set_ylabel(r"fraction of problems")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.53, 1.0),
               columnspacing=1.1, handletextpad=0.5, handlelength=1.6)
    fig.subplots_adjust(wspace=0.14)
    fig.savefig(FIG / out)
    plt.close(fig)


def fig_lp_profiles_grid(df, out="lp_profiles_grid.pdf", time_col="solve_time", tau_max=256):
    """2x2 grid (size x density); per panel one solid (feasible) and one
    dashed (infeasible) profile per solver. Color identifies the solver."""
    sizes, dens = ["small", "medium"], sorted(df.fill_density.unique())
    dims = df.groupby("size")[["nv", "ng"]].first()
    fig, axes = plt.subplots(2, 2, figsize=(COL_W, 2.75), sharey=True)
    for i, size in enumerate(sizes):
        for j, eta in enumerate(dens):
            ax = axes[i, j]
            for feas, ls in [(True, "-"), (False, "--")]:
                d = df[(df["size"] == size) & (df.fill_density == eta) & (df.expected_feasible == feas)]
                rt = d.pivot(index="pid", columns="solver", values=time_col)[LP_ORDER]
                ok = d.pivot(index="pid", columns="solver", values="correct")[LP_ORDER].astype(bool)
                t = rt.where(ok)
                best = t.min(axis=1)
                taus = np.logspace(0, np.log2(tau_max), 600, base=2.0)
                for s in LP_ORDER:
                    r = (t[s] / best).to_numpy()
                    frac = [(r <= tau).mean() for tau in taus]
                    st = STYLE[s]
                    ax.step(taus, frac, where="post", color=st["color"], ls=ls, lw=1.0, zorder=st.get("zorder", 2))
            ax.set_xscale("log", base=2)
            ax.set_xlim(1, tau_max)
            ax.set_ylim(0, 1.03)
            major = [2.0**k for k in range(0, int(np.log2(tau_max)) + 1, 2)]
            ax.xaxis.set_major_locator(FixedLocator(major))
            ax.xaxis.set_minor_locator(FixedLocator([2.0**k for k in np.arange(0, np.log2(tau_max), 1.0)]))
            ax.xaxis.set_minor_formatter(NullFormatter())
            # drop the last label in the left column (it collides with the right panel)
            ax.set_xticklabels([] if i == 0 else
                               [f"{t:g}" if (j == 1 or t < tau_max) else "" for t in major])
            ax.set_yticks([0, 0.5, 1.0])
            ax.grid(True, which="major")
            ax.set_axisbelow(True)
            nv, ng = dims.loc[size]
            ax.text(0.97, 0.05, rf"$n={nv}$, $\eta={eta:g}$", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=6.5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    for ax in axes[1]:
        ax.set_xlabel(r"performance ratio $\tau$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"fraction")
    from matplotlib.lines import Line2D
    # h = [Line2D([], [], color=STYLE[s]["color"], lw=1.5 if s == "FLEX-E" else 1.0) for s in LP_ORDER]
    h = [Line2D([], [], color=STYLE[s]["color"]) for s in LP_ORDER]
    l = [tex_label(s) for s in LP_ORDER]
    h += [Line2D([], [], color="0.3", ls="-", lw=1.0), Line2D([], [], color="0.3", ls="--", lw=1.0)]
    l += ["feas.", "infeas."]
    fig.subplots_adjust(wspace=0.08, hspace=0.12, top=0.9)
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.905),
               columnspacing=0.9, handletextpad=0.35, handlelength=1.2)
    fig.savefig(FIG / out)
    plt.close(fig)


def tab_lp(df, out="lp_runtimes.tex", time_col="runtime"):
    """Median time [ms] and median iterations per configuration."""
    g = df.groupby(["size", "fill_density", "expected_feasible", "solver"])
    med = g[time_col].median().mul(1e3).unstack("solver")[LP_ORDER]
    it = g.iterations.median().unstack("solver")[LP_ORDER]
    corr = g.correct.mean().unstack("solver")[LP_ORDER]
    if not (corr == 1.0).all().all():
        print(f"WARNING ({out}): misclassified instances (fraction correct):\n", corr.round(3))
    dims = df.groupby("size")[["nv", "ng", "nb", "ne"]].first()
    lines = []
    for size in ["small", "medium"]:
        nv, ng, nb, ne = dims.loc[size]
        first_size = True
        for dens in sorted(df.fill_density.unique()):
            for feas in [True, False]:
                m = med.loc[(size, dens, feas)]
                k = it.loc[(size, dens, feas)]
                best = m.idxmin()

                def cell(s):
                    v = m[s]
                    txt = f"{v:.2f}" if v < 10 else f"{v:.1f}"
                    txt = rf"\textbf{{{txt}}}" if s == best else txt
                    return f"{txt} ({k[s]:.0f})"
                sz = rf"\multirow{{4}}{{*}}{{\shortstack{{{nv}\\{ng}}}}}" if first_size else ""
                first_size = False
                lines.append(f"{sz} & {dens:g} & {'F' if feas else 'I'} & "
                             + " & ".join(cell(s) for s in LP_ORDER) + r" \\")
        lines.append(r"\midrule")
    lines = lines[:-1]
    body = "\n".join(lines)
    tex = (r"""\begin{tabular}{@{}ccc@{\hspace{4pt}}rrrr@{}}
\toprule
$n$/$n_g$ & $\eta$ & & \multicolumn{1}{c}{\flexe} & \multicolumn{1}{c}{GLPK} & \multicolumn{1}{c}{HiGHS} & \multicolumn{1}{c}{Gurobi} \\
\midrule
""" + body + "\n" + r"""\bottomrule
\end{tabular}
""")
    (TAB / out).write_text(tex)
    return med, it


# ================================================================ QP benchmark
QP_ORDER = ["FLEX-E + dense HPIPM", "DAQP", "Clarabel", "OSQP", "dense HPIPM", "OCP HPIPM"]
ACADOS_STATUS = {0: "success", 2: "max.\\ iter.", 3: "min.\\ step", 9: "infeasible"}


def load_qp(name):
    return pd.read_csv(QP_DATA / name)


def _ms_log_axis(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=100))
    axis.set_minor_formatter(NullFormatter())
    axis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))


def fig_qp(df_inf, df_feas):
    """(a) infeasible QPs certified within a time budget; (b) overhead on feasible QPs."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(COL_W, 1.62),
                                 gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.42))
    # (a) -- solvers that never certify infeasibility (HPIPM) are omitted, see table
    n = df_inf.problem.nunique()
    t_grid = np.logspace(-3, 3, 800)  # ms
    for s in ["FLEX-E + dense HPIPM", "DAQP", "Clarabel", "OSQP"]:
        d = df_inf[df_inf.solver_label == s]
        t = np.where(d.status == 9, 1e3 * d.runtime_fair, np.inf)
        frac = [(t <= x).sum() / n for x in t_grid]
        ax.step(t_grid, frac, where="post", label=tex_label(s).replace(" + dense HPIPM", ""), **STYLE[s])
    ax.set_xscale("log")
    ax.set_xlim(5e-3, 1e3)
    _ms_log_axis(ax.xaxis, [0.01, 0.1, 1, 10, 100, 1000])
    ax.set_ylim(0, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(r"time [ms]")
    ax.set_ylabel(r"fraction certified infeas.")
    ax.grid(True, which="major")
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, handlelength=1.4, columnspacing=0.6, handletextpad=0.4, borderaxespad=0.1, fontsize=6.5)
    ax.text(0.04, 0.95, r"(a) %d infeasible" % n, transform=ax.transAxes, ha="left", va="top", fontsize=7)

    # (b) overhead of the FLEX-E stage per problem family
    p = df_feas.pivot(index="problem", columns="solver_label", values="runtime_fair") * 1e3
    # QPs that dense HPIPM solves in under 30 us are dropped: at this scale the
    # timer resolution (1 us) is a visible fraction of the runtime.
    p = p[p["dense HPIPM"] >= 0.03]
    x, y = p["dense HPIPM"], p["FLEX-E + dense HPIPM"]
    group = (p.index.to_series()
             .str.extract(r"^(random_qp|quadrotor|qps|pend_idxs_rev_min|pendulum_sqp_qps)")[0]
             .replace({"pend_idxs_rev_min": "qps", "pendulum_sqp_qps": "qps"}))
    families = [("random_qp", "rand."), ("quadrotor", "quad."), ("qps", "pend.")]
    overhead = 100.0 * (y / x - 1.0)
    rng = np.random.default_rng(0)  # horizontal jitter of the points only
    for i, (g, _) in enumerate(families):
        o = overhead[group == g]
        bp = bx.boxplot(o, positions=[i], widths=0.5, patch_artist=True, showfliers=False)
        for b in bp["boxes"]:
            b.set(facecolor="white", edgecolor="black", linewidth=0.6)
        for k in ("whiskers", "caps"):
            for line in bp[k]:
                line.set(color="black", linewidth=0.6)
        for line in bp["medians"]:
            line.set(color="black", linewidth=1.2)
        bx.scatter(i + rng.uniform(-0.18, 0.18, len(o)), o, s=2, color="0.35", linewidths=0, zorder=4)
    bx.set_xticks(range(len(families)))
    bx.set_xticklabels([n for _, n in families], fontsize=6)
    bx.set_ylim(0, 25)
    bx.set_yticks(range(0, 26, 5))
    bx.set_ylabel(FLEXE_TEX + r" overhead [\%]")
    bx.grid(True, axis="y", which="major")
    bx.set_axisbelow(True)
    bx.text(0.05, 0.95, r"(b) %d feasible" % len(p), transform=bx.transAxes, ha="left", va="top", fontsize=7)
    fig.savefig(FIG / "qp_results.pdf")
    plt.close(fig)
    return y / x


def tab_qp_status(df):
    st = df.groupby(["solver_label", "status"]).size().unstack(fill_value=0)
    med = df.groupby("solver_label").runtime_fair.median() * 1e3
    det = df[df.status == 9].groupby("solver_label").runtime_fair.median() * 1e3
    n = df.problem.nunique()
    lines = []
    for s in QP_ORDER:
        r = st.loc[s]
        inf_ = r.get(9, 0)
        other = r.sum() - inf_ - r.get(2, 0) - r.get(3, 0)
        d = f"{det[s]:.2f}" if s in det else "--"
        name = s.replace("FLEX-E", r"\flexe")
        lines.append(f"{name} & {inf_} & {r.get(2, 0)} & {r.get(3, 0)} & {other} & {med[s]:.2f} \\\\")
    tex = (r"""\begin{tabular}{@{}lrrrrr@{}}
\toprule
solver & infeas. & max it. & min step & other & time [ms] \\
\midrule
""" + "\n".join(lines) + "\n" + r"""\bottomrule
\end{tabular}
""")
    (TAB / "qp_status.tex").write_text(tex)
    return st, med, n


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    lp = load_lp()
    has_split = "solve_time" in lp
    for method in sorted(lp.method.unique()):
        d = lp[lp.method == method]
        # the paper includes lp_profiles.pdf / lp_runtimes.tex: primal, setup + solve
        sfx = "" if method == "primal" else f"_{method}"
        variants = [("runtime", sfx)] + ([("solve_time", sfx + "_solve")] if has_split else [])
        for time_col, tag in variants:
            fig_lp_profiles(d, out=f"lp_profiles{tag}.pdf", time_col=time_col)
            med, it = tab_lp(d, out=f"lp_runtimes{tag}.tex", time_col=time_col)
            print(f"\n=== method={method}, time={time_col}: median [ms] (iterations)")
            print(med.round(3).astype(str) + " (" + it.round(0).astype(int).astype(str) + ")")
            print("speedup of FLEX-E vs best other (median):")
            print((med[["GLPK", "HiGHS", "Gurobi"]].min(axis=1) / med["FLEX-E"]).round(2))
    if has_split:
        # figure in the paper: auto method, solve time, 2x2 grid (size x density)
        fig_lp_profiles_grid(lp[lp.method == "auto"], out="lp_profiles_grid.pdf", time_col="solve_time")
        print("\nmedian setup time [ms] per method and solver:")
        print(lp.groupby(["method", "solver"]).setup_time.median().mul(1e3).unstack("solver")[LP_ORDER].round(3))

    qinf = load_qp("qpbenchmark_results.csv")
    st, qmed, n = tab_qp_status(qinf)
    print(f"\nInfeasible QPs: {n}\n", st, "\n", qmed.round(3))

    qov = load_qp("overhead_results.csv")
    ratio = fig_qp(qinf, qov)
    print("\nOverhead ratio FLEX-E+HPIPM / HPIPM:", ratio.describe().round(3).to_dict())
