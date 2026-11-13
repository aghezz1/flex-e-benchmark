import numpy as np

def _rand_psd(n, rng, reg=1e-8):
    A = rng.standard_normal((n, n))
    H = A.T @ A
    H += reg * np.eye(n)
    return 0.5 * (H + H.T)


def _box_linear_range(a, lbx, ubx):
    """
    Exact min/max of a @ x over lbx <= x <= ubx, where bounds may be
    infinite (free or one-sided variables). Zero coefficients are skipped
    so that infinite bounds do not produce NaNs.
    """
    pos = a > 0.0
    neg = a < 0.0
    lo = np.sum(a[pos] * lbx[pos]) + np.sum(a[neg] * ubx[neg])
    hi = np.sum(a[pos] * ubx[pos]) + np.sum(a[neg] * lbx[neg])
    return lo, hi

def _random_row_on_support(nv, support, rng):
    """
    Random row with nonzero entries only on the given support indices.
    """
    row = np.zeros(nv)
    row[support] = rng.uniform(-1.0, 1.0, size=support.size)
    return row


def _row_with_finite_box_range(nv, lbx_full, ubx_full, rng, need_lo=True, need_hi=True):
    """
    Random row a such that the required sides of the range of a @ x over
    the box are finite. Coefficients on variables with an infinite bound
    in the offending direction are zeroed out, so free and one-sided
    variables may still appear with a suitable sign.
    """
    lb_finite = np.isfinite(lbx_full)
    ub_finite = np.isfinite(ubx_full)

    if need_lo and need_hi:
        if not np.any(lb_finite & ub_finite):
            raise ValueError(
                "cannot generate a row with a finite two-sided box range: "
                "no variable has both finite bounds"
            )
    elif not np.any(lb_finite | ub_finite):
        raise ValueError(
            "cannot generate a row with a finite box range: "
            "all variables are free"
        )

    while True:
        a = rng.uniform(-1.0, 1.0, size=nv)
        if need_hi:
            a[(a > 0.0) & ~ub_finite] = 0.0
            a[(a < 0.0) & ~lb_finite] = 0.0
        if need_lo:
            a[(a > 0.0) & ~lb_finite] = 0.0
            a[(a < 0.0) & ~ub_finite] = 0.0
        if np.count_nonzero(a) > 0:
            return a

def _random_fill_mask(nrows, ncols, density, rng):
    """
    Random 0/1 mask with the given fill-in density: each entry is 1
    independently with probability `density`, so rows can have different
    numbers of nonzeros. All-zero rows are resampled to avoid degenerate
    constraints.
    """
    mask = (rng.random((nrows, ncols)) < density).astype(float)
    for i in range(nrows):
        while not mask[i].any():
            mask[i] = (rng.random(ncols) < density).astype(float)
    return mask

def generate_farkas_infeasible_rows(
    nv,
    nrows=8,
    lbx_full=None,
    ubx_full=None,
    rng=None,
    fill_density=None,
    infeasibility_margin=1e-2,
    max_attempts=100,
    delta_fraction=0.5,
):
    """
    Generate lower-bound rows C @ x >= lg that are jointly infeasible.

    Certificate:
        sum(C, axis=0) == 0
        sum(lg) > 0

    Every added row is individually feasible over the box.

    Each lower bound is lg_i = max_box(C_i @ x) - delta with
    delta = max(infeasibility_margin, delta_fraction * total_max / nrows),
    total_max = sum_i max_box(C_i @ x), so that the Farkas margin is

        sum(lg) = (1 - delta_fraction) * total_max.

    delta_fraction = 0.5 (default) gives strongly infeasible rows (the
    conflict is visible from almost any basis); delta_fraction -> 1 gives
    barely infeasible rows, where every row can be nearly reached and the
    conflict only appears when all nrows rows are combined. Requires
    0 < delta_fraction < 1.

    Requires at least one variable with finite lower and upper
    bounds and strictly positive width.

    Returns
    -------
    C_bad : (nrows, nv) ndarray
    lg_bad : (nrows,) ndarray
    ug_bad : (nrows,) ndarray
        +inf for every row.
    """
    if rng is None:
        rng = np.random.default_rng()

    if nrows < 2:
        raise ValueError("nrows must be at least 2")

    if not 0.0 < delta_fraction < 1.0:
        raise ValueError("delta_fraction must satisfy 0 < delta_fraction < 1")

    if lbx_full is None or ubx_full is None:
        raise ValueError("Provide full variable bounds")

    lbx_full = np.asarray(lbx_full, dtype=float)
    ubx_full = np.asarray(ubx_full, dtype=float)

    # Use only variables with finite, nonzero-width intervals.
    idx = np.flatnonzero(
        np.isfinite(lbx_full)
        & np.isfinite(ubx_full)
        & (ubx_full > lbx_full)
    )

    if idx.size == 0:
        raise ValueError(
            "Need at least one variable with finite, "
            "nonzero-width lower and upper bounds."
        )

    for _ in range(max_attempts):
        C_bad = np.zeros((nrows, nv))

        # Generate the first nrows-1 random rows.
        C0 = rng.uniform(-1.0, 1.0, size=(nrows - 1, idx.size))

        if fill_density is not None:
            mask = rng.random(C0.shape) < fill_density
            C0 *= mask

        # Avoid degenerate rows.
        if np.any(np.linalg.norm(C0, axis=1) < 1e-12):
            continue

        C_bad[:-1, idx] = C0

        # The final row cancels the sum of all preceding rows.
        C_bad[-1, idx] = -np.sum(C0, axis=0)

        if np.linalg.norm(C_bad[-1]) < 1e-12:
            continue

        # Compute the maximum of each row over the box:
        # max_x C_i @ x, subject to lbx <= x <= ubx.
        C_sub = C_bad[:, idx]
        lo = lbx_full[idx]
        hi = ubx_full[idx]

        row_max = (
            np.maximum(C_sub, 0.0) @ hi
            + np.minimum(C_sub, 0.0) @ lo
        )

        total_max = row_max.sum()

        # The sum of row maxima is positive for a nondegenerate
        # box in a direction represented by the generated rows.
        if not np.isfinite(total_max) or total_max <= 1e-12:
            continue

        # Each row remains individually feasible over the box,
        # while the sum of lower bounds is strictly positive.
        delta = max(
            infeasibility_margin,
            delta_fraction * total_max / nrows,
        )
        lg_bad = row_max - delta
        # ug_bad = np.full(nrows, np.inf)
        ug_bad = row_max + 10.0 * (1.0 + np.abs(row_max))

        # Numerical sanity checks.
        if np.sum(lg_bad) <= 0:
            continue

        if not np.allclose(
            np.sum(C_bad, axis=0), 0.0, atol=1e-12
        ):
            continue

        return C_bad, lg_bad, ug_bad

    raise RuntimeError(
        "Could not generate a certificate. Check the box "
        "widths, row sparsity, and numerical scaling."
    )


def generate_random_convex_dense_qp_data(
    nv,
    ng=0,
    nb=None,
    feasible=True,
    infeasibility_kind=None,
    infeasibility_margin=1e-3,
    seed=None,
    margin=0.5,
    C_fill_density=None,
    ne=0,
    one_sided_box=False,
    farkas_nrows=None,
    farkas_delta_fraction=None,
):
    """
    Generate a random convex dense QP:

        lbx <= x[idxb] <= ubx
        lg <= C x <= ug

    Parameters
    ----------
    feasible : bool
        Backward-compatible flag. If False and infeasibility_kind is None,
        uses "bad_row_bounds".

    C_fill_density : float | None
        Fill-in density of the constraint matrix C, in (0, 1].
        If None (default), C is fully dense. If set, a random 0/1 mask with
        the given density is generated and multiplied elementwise with C,
        so C has zero entries that can be exploited by sparse linear
        algebra. The mask entries are drawn independently, so individual
        rows can be denser or sparser than the average density. All-zero
        rows are resampled. Rows appended by the infeasibility kinds are
        always dense, since they need to be certified against the full box.

    ne : int
        Number of linear equality constraints. These are appended as
        additional rows of C with lg == ug, i.e. they are formulated with
        the same matrix C and NOT via the dynamics matrices A, b (which
        remain empty for the acados OCP-to-dense-QP formulation).
        The equality rows use the same sparsity pattern as the inequality
        rows and are satisfied by the reference point x_feas.

    one_sided_box : bool
        If True, each boxed variable gets only one of the two bounds
        (lower or upper, chosen at random), so the corresponding mask
        entry is 0. The infeasibility kinds respect the masks, i.e. the
        certified contradictions are computed against the actual box.

    infeasibility_kind : str | None
        None:
            Generate a feasible QP.

        "bad_box":
            Makes one box bound inconsistent: lbx[i] > ubx[i].
            This should be detected during QP/LP setup, without simplex.

        "bad_row_bounds":
            Makes one generic row inconsistent: lg[j] > ug[j].
            Also detectable before simplex.

        "box_vs_general":
            Appends one valid generic lower bound a @ x >= max_box(a @ x) + delta.
            Each bound is individually valid, but the generic constraint conflicts
            with the full box. Requires at least one variable with a finite
            upper bound.

        "general_pair":
            Appends two separate generic constraints:
                a @ x >= target + delta
                a @ x <= target
            The rows are individually valid but jointly infeasible.
            Requires at least one variable with both bounds finite.

        "near_parallel_general_pair":
            Similar to "general_pair", but uses nearly parallel rows:
                a @ x >= target + delta
                (a + eps*r) @ x <= target_2
            Useful for numerical/degeneracy tests. Requires at least one
            variable with both bounds finite.

        "equality_vs_box":
            Appends one equality row E @ x = f with f outside the exact
            range of E @ x over the box. The equality is individually
            consistent (f is finite) but conflicts with the box, so the
            infeasibility is only detectable by combining constraints.
            Requires ne > 0 and at least one variable with a finite
            upper bound.

        "equality_vs_general":
            Appends one equality row E @ x = f and one parallel generic
            inequality a @ x >= f + delta, where the equality restricts
            a @ x to a single value below the required lower bound. Both
            rows are individually consistent with the box, but jointly
            infeasible. Requires ne > 0, ng > 0 and at least one variable
            with both bounds finite.

        "equality_pair":
            Appends two equality rows E1 @ x = f1 and E2 @ x = f2 such
            that f2 - f1 exceeds the maximum of (E2 - E1) @ x over the
            box. Each equality is individually consistent, but jointly
            infeasible. Requires ne >= 2 and at least one variable with
            both bounds finite.

        "shifted_nonnegative_equality":
            Requires variables to be nonnegative and adds an equality
            forcing E @ x below its minimum over the nonnegative box.
            Requires nb == nv and idxb == np.arange(nv).

        "farkas":
            Appends farkas_nrows (default 8) rows C @ x >= lg, each feasible
            over the box, with sum(C, axis=0) = 0 and sum(lg) > 0
            (see generate_farkas_infeasible_rows). Strongly infeasible:
            farkas_delta_fraction defaults to 0.5.

        "farkas_weak":
            Same construction, barely infeasible: farkas_delta_fraction
            defaults to 0.95, i.e. sum(lg) is 5% of the sum of the row
            maxima over the box, and farkas_nrows defaults to 8. Larger
            farkas_nrows spreads the conflict over more rows.

    infeasibility_margin : float
        Positive certified contradiction margin delta.

    farkas_nrows : int | None
        Number of conflicting rows for "farkas" / "farkas_weak".

    farkas_delta_fraction : float | None
        Fraction in (0, 1) of the row maxima given away by the lower bounds
        for "farkas" / "farkas_weak"; values close to 1 are harder.

    Notes
    -----
    For meaningful Phase-I tests (infeasibility not detectable before
    solving, i.e. no empty row and no lb > ub within a single constraint),
    prefer:
        "box_vs_general"
        "general_pair"
        "near_parallel_general_pair"
        "equality_vs_box"
        "equality_vs_general"
        "equality_pair"
        "shifted_nonnegative_equality"

    The returned `feasible` field denotes the expected feasibility.
    """
    rng = np.random.default_rng(seed)

    if nb is None:
        nb = min(nv, max(1, nv // 4))

    if nb < 0 or nb > nv:
        raise ValueError("nb must satisfy 0 <= nb <= nv")

    if infeasibility_margin <= 0.0:
        raise ValueError("infeasibility_margin must be positive")

    if C_fill_density is not None and not (0.0 < C_fill_density <= 1.0):
        raise ValueError("C_fill_density must satisfy 0 < C_fill_density <= 1")

    if ne < 0:
        raise ValueError("ne must be non-negative")

    if infeasibility_kind is None and not feasible:
        # Preserve previous behavior for callers using feasible=False.
        infeasibility_kind = "bad_row_bounds" if ng > 0 else "bad_box"

    if infeasibility_kind is not None:
        feasible = False

    # ------------------------------------------------------------------
    # Cost
    # ------------------------------------------------------------------
    H = _rand_psd(nv, rng, reg=1e-6)
    g = rng.uniform(-1.0, 1.0, size=nv)

    # Known feasible reference point for the baseline problem.
    x_feas = rng.uniform(-1.0, 1.0, size=nv)

    # ------------------------------------------------------------------
    # Box constraints
    # ------------------------------------------------------------------
    if nb > 0:
        idxb = np.sort(rng.choice(nv, size=nb, replace=False)).astype(np.int32)

        lbx = x_feas[idxb] - margin * (1.0 + rng.random(nb))
        ubx = x_feas[idxb] + margin * (1.0 + rng.random(nb))

        lbx_mask = np.ones(nb)
        ubx_mask = np.ones(nb)

        if one_sided_box:
            # Keep only one bound per variable; the other side is ignored
            # via the mask. The stored bound value is kept for consistency
            # but is not active.
            one_sided = rng.random(nb) < 0.5
            ubx_mask[one_sided] = 0.0
            lbx_mask[~one_sided] = 0.0
    else:
        idxb = np.zeros((0,), dtype=np.int32)
        lbx = np.zeros((0,))
        ubx = np.zeros((0,))
        lbx_mask = np.zeros((0,))
        ubx_mask = np.zeros((0,))

    # ------------------------------------------------------------------
    # Generic constraints: baseline is feasible at x_feas.
    # ------------------------------------------------------------------
    if ng > 0:
        C = rng.uniform(-1.0, 1.0, size=(ng, nv))
        if C_fill_density is not None:
            C *= _random_fill_mask(ng, nv, C_fill_density, rng)
        Cx_feas = C @ x_feas

        lg = Cx_feas - margin * (1.0 + rng.random(ng))
        ug = Cx_feas + margin * (1.0 + rng.random(ng))

        lg_mask = np.ones(ng)
        ug_mask = np.ones(ng)
    else:
        C = np.zeros((0, nv))
        lg = np.zeros((0,))
        ug = np.zeros((0,))
        lg_mask = np.zeros((0,))
        ug_mask = np.zeros((0,))

    # ------------------------------------------------------------------
    # Linear equality constraints: appended as rows of C with lg == ug.
    # A and b stay empty (acados OCP-to-dense-QP formulation).
    # ------------------------------------------------------------------
    if ne > 0:
        C_eq = rng.uniform(-1.0, 1.0, size=(ne, nv))
        if C_fill_density is not None:
            C_eq *= _random_fill_mask(ne, nv, C_fill_density, rng)
        C_eq_x_feas = C_eq @ x_feas

        C = np.vstack((C, C_eq))
        lg = np.append(lg, C_eq_x_feas)
        ug = np.append(ug, C_eq_x_feas)  # lg == ug for equality rows

        lg_mask = np.append(lg_mask, np.ones(ne))
        ug_mask = np.append(ug_mask, np.ones(ne))

    # General equalities: A x = b.
    A = np.zeros((0, nv))
    b = np.zeros((0,))

    # Full lower/upper vectors with +/-inf for unbounded variables are
    # needed for analytically certified box-vs-generic tests. The masks
    # decide which bounds are actually active.
    lbx_full = np.full(nv, -np.inf)
    ubx_full = np.full(nv, np.inf)
    lbx_full[idxb] = np.where(lbx_mask > 0.5, lbx, -np.inf)
    ubx_full[idxb] = np.where(ubx_mask > 0.5, ubx, np.inf)

    # ------------------------------------------------------------------
    # Controlled infeasibility injection
    # ------------------------------------------------------------------
    if infeasibility_kind is None:
        pass

    elif infeasibility_kind == "bad_box":
        if nb == 0:
            raise ValueError("'bad_box' requires nb > 0")

        k = int(rng.integers(0, nb))
        idx = idxb[k]

        center = x_feas[idx]
        lbx[k] = center + infeasibility_margin
        ubx[k] = center - infeasibility_margin

    elif infeasibility_kind == "bad_row_bounds":
        if ng == 0:
            raise ValueError("'bad_row_bounds' requires ng > 0")

        j = int(rng.integers(0, ng))
        center = float(C[j] @ x_feas)

        lg[j] = center + infeasibility_margin
        ug[j] = center - infeasibility_margin

    elif infeasibility_kind == "box_vs_general":
        # Every x in the box satisfies a @ x <= hi.
        # This appended constraint requires a @ x >= hi + delta.
        a = _row_with_finite_box_range(nv, lbx_full, ubx_full, rng, need_lo=False)

        _, hi = _box_linear_range(a, lbx_full, ubx_full)

        C = np.vstack((C, a))
        lg = np.append(lg, hi + infeasibility_margin)
        ug = np.append(ug, 0.0)          # ignored: upper mask is zero
        lg_mask = np.append(lg_mask, 1.0)
        ug_mask = np.append(ug_mask, 0.0)

    elif infeasibility_kind == "general_pair":
        a = _row_with_finite_box_range(nv, lbx_full, ubx_full, rng)

        lo, hi = _box_linear_range(a, lbx_full, ubx_full)

        # Keep both individual inequalities feasible in the box.
        target = 0.5 * (lo + hi)

        # Two separate rows:
        #
        #   a @ x >= target + delta
        #   a @ x <= target
        #
        # They are jointly infeasible, while each row alone is box-feasible.
        C = np.vstack((C, a, a))

        lg = np.append(lg, [target + infeasibility_margin, 0.0])
        ug = np.append(ug, [0.0, target])

        lg_mask = np.append(lg_mask, [1.0, 0.0])
        ug_mask = np.append(ug_mask, [0.0, 1.0])

    elif infeasibility_kind == "near_parallel_general_pair":
        a = _row_with_finite_box_range(nv, lbx_full, ubx_full, rng)

        # b is close to a but not identical. The perturbation must not
        # reintroduce coefficients on variables where a was zeroed to keep
        # the box range finite, so it is restricted to the support of a.
        perturbation = rng.standard_normal(nv)
        perturbation[a == 0.0] = 0.0
        perturbation /= np.linalg.norm(perturbation)
        b = a + 1e-4 * perturbation

        lo_a, hi_a = _box_linear_range(a, lbx_full, ubx_full)
        lo_b, hi_b = _box_linear_range(b, lbx_full, ubx_full)

        # Use a point near the center of the box range. Each bound is
        # individually achievable. The two rows are made inconsistent by
        # using their values at x_feas as the reference.
        a_ref = float(a @ x_feas)
        b_ref = float(b @ x_feas)

        # Ensure the requested lower/upper sides remain individually
        # box-feasible despite x_feas possibly not being centered.
        lower = min(a_ref, hi_a - 2.0 * infeasibility_margin)
        upper = max(b_ref, lo_b + 2.0 * infeasibility_margin)

        # This pair is intentionally close to parallel. It is not
        # analytically guaranteed contradictory for arbitrary a/b, so make
        # it explicitly contradictory by using the same direction if needed.
        #
        # For a guaranteed test with near-parallel rows, use b == a.
        # Here we use b == a + small perturbation only to stress numerics.
        #
        # Guaranteed contradiction is obtained by choosing lower > a target
        # and an upper bound on the same `a` direction:
        #
        # a @ x >= target + delta
        # a @ x <= target
        #
        # The nearly parallel row is appended as an additional harmless row.
        target = 0.5 * (lo_a + hi_a)

        C = np.vstack((C, a, a, b))

        lg = np.append(
            lg,
            [
                target + infeasibility_margin,
                0.0,
                lo_b,
            ],
        )
        ug = np.append(
            ug,
            [
                0.0,
                target,
                hi_b,
            ],
        )

        lg_mask = np.append(lg_mask, [1.0, 0.0, 1.0])
        ug_mask = np.append(ug_mask, [0.0, 1.0, 1.0])

    elif infeasibility_kind == "shifted_nonnegative_equality":
        if nb != nv or not np.array_equal(np.sort(idxb), np.arange(nv)):
            raise ValueError(
                "'shifted_nonnegative_equality' requires nb == nv and "
                "idxb == np.arange(nv)."
            )

        # Positive coefficients ensure E @ y >= 0 for y >= 0.
        # Require E @ (lbx + y) = E @ lbx - margin,
        # i.e. E @ y = -margin: impossible.
        E = rng.uniform(0.1, 1.0, size=(1, nv))
        f = (E @ lbx_full).item() - infeasibility_margin

        C = np.vstack((C, E))
        lg = np.append(lg, f)
        ug = np.append(ug, f)
        lg_mask = np.append(lg_mask, 1.0)
        ug_mask = np.append(ug_mask, 1.0)

    elif infeasibility_kind == "equality_vs_box":
        if ne == 0:
            raise ValueError("'equality_vs_box' requires ne > 0")

        # Equality row E with finite box range on both sides.
        E = _row_with_finite_box_range(nv, lbx_full, ubx_full, rng)

        lo, hi = _box_linear_range(E, lbx_full, ubx_full)

        # f outside the achievable range, but finite: the equality is
        # individually consistent, yet conflicts with the box.
        f = hi + infeasibility_margin

        C = np.vstack((C, E))
        lg = np.append(lg, f)
        ug = np.append(ug, f)
        lg_mask = np.append(lg_mask, 1.0)
        ug_mask = np.append(ug_mask, 1.0)

    elif infeasibility_kind == "equality_vs_general":
        if ne == 0:
            raise ValueError("'equality_vs_general' requires ne > 0")
        if ng == 0:
            raise ValueError("'equality_vs_general' requires ng > 0")

        # Equality row E and a parallel inequality row a = scale * E, so
        # the equality pins a @ x to scale * value. The pair is infeasible
        # whenever scale * value < value + delta, which is guaranteed by
        # choosing the scale on the correct side of 1 for the sign of
        # value.
        E = _row_with_finite_box_range(nv, lbx_full, ubx_full, rng)

        lo_a, hi_a = _box_linear_range(E, lbx_full, ubx_full)

        # The equality value is chosen inside the box range of a @ x, so
        # the equality alone is box-consistent. The inequality
        # a @ x >= value + delta is then impossible, since the equality
        # fixes a @ x exactly. The value is chosen so that the inequality
        # alone remains box-feasible whenever delta is small.
        value = max(lo_a, hi_a - infeasibility_margin - 0.25 * (hi_a - lo_a))

        if value > 0.0:
            scale = rng.uniform(0.5, 1.0)
        elif value < 0.0:
            scale = rng.uniform(1.0, 2.0)
        else:
            scale = rng.uniform(0.5, 2.0)
        a = scale * E

        C = np.vstack((C, E, a))
        lg = np.append(lg, [value, value + infeasibility_margin])
        ug = np.append(ug, [value, 0.0])
        lg_mask = np.append(lg_mask, [1.0, 1.0])
        ug_mask = np.append(ug_mask, [1.0, 0.0])

    elif infeasibility_kind == "equality_pair":
        if ne < 2:
            raise ValueError("'equality_pair' requires ne >= 2")

        # Two equality rows E1 = a and E2 = a + b. Over a box, the range
        # of a linear form is [min, max] with max = sum of per-variable
        # maxima, so:
        #   range(a)     = [lo_a, hi_a]
        #   range(a + b) = [lo_a + lo_b, hi_a + hi_b]
        # Each equality is individually consistent with the box, but
        # jointly they require b @ x = f2 - f1 > hi_b, which is impossible.
        a = _row_with_finite_box_range(nv, lbx_full, ubx_full, rng)
        b = _row_with_finite_box_range(nv, lbx_full, ubx_full, rng)

        lo_a, hi_a = _box_linear_range(a, lbx_full, ubx_full)
        _, hi_b = _box_linear_range(b, lbx_full, ubx_full)

        f1 = 0.5 * (lo_a + hi_a)
        f2 = hi_a + hi_b

        C = np.vstack((C, a, a + b))
        lg = np.append(lg, [f1, f2])
        ug = np.append(ug, [f1, f2])
        lg_mask = np.append(lg_mask, [1.0, 1.0])
        ug_mask = np.append(ug_mask, [1.0, 1.0])

    elif infeasibility_kind in ("farkas", "farkas_weak"):
        weak = infeasibility_kind == "farkas_weak"
        C_bad, lg_bad, ug_bad = generate_farkas_infeasible_rows(
            nv=nv,
            nrows=farkas_nrows if farkas_nrows is not None else 8,
            lbx_full=lbx_full,
            ubx_full=ubx_full,
            rng=rng,
            fill_density=C_fill_density,
            infeasibility_margin=infeasibility_margin,
            delta_fraction=(farkas_delta_fraction if farkas_delta_fraction is not None
                            else (0.95 if weak else 0.5)),
        )

        C = np.vstack((C, C_bad))
        lg = np.append(lg, lg_bad)
        ug = np.append(ug, ug_bad)

        lg_mask = np.append(lg_mask, np.ones(C_bad.shape[0]))
        ug_mask = np.append(ug_mask, np.zeros(C_bad.shape[0]))

    else:
        raise ValueError(
            f"Unsupported infeasibility_kind={infeasibility_kind!r}. "
            "Use None, 'bad_box', 'bad_row_bounds', 'box_vs_general', "
            "'general_pair', 'near_parallel_general_pair', "
            "'equality_vs_box', 'equality_vs_general', 'equality_pair', "
            "'shifted_nonnegative_equality', 'farkas' or 'farkas_weak'."
        )

    return {
        "nv": nv,
        "ng": C.shape[0],
        "nb": nb,
        "H": H,
        "g": g,
        "idxb": idxb,
        "lbx": lbx,
        "ubx": ubx,
        "lbx_mask": lbx_mask,
        "ubx_mask": ubx_mask,
        "ne": ne,
        "A": A,
        "b": b,
        "C": C,
        "C_fill_density": C_fill_density,
        "lg": lg,
        "ug": ug,
        "lg_mask": lg_mask,
        "ug_mask": ug_mask,
        "x_feas": x_feas,
        "feasible": infeasibility_kind is None,
        "infeasibility_kind": infeasibility_kind,
        "infeasibility_margin": infeasibility_margin,
    }

def _set_stage_list(qp, field, value, stage=0):
    """
    Try to populate AcadosOcpQp stage lists.
    Fallback to name-mangled private members if needed.
    """
    # Preferred: a public set() method if available
    if hasattr(qp, "set"):
        try:
            qp.set(field, stage, value)
            return
        except TypeError:
            try:
                qp.set(field, value)
                return
            except Exception:
                pass

    # Fallback: internal name-mangled stage list
    mangled = f"_AcadosOcpQp__{field}_list"
    if hasattr(qp, mangled):
        getattr(qp, mangled)[stage] = value
        return

    raise AttributeError(f"Could not set field '{field}' on AcadosOcpQp.")


def populate_acados_ocp_qp_from_data(qp, data):
    """
    Fill an AcadosOcpQp instance with N=0 (dense QP hack):
      - x_0 holds the dense variable vector
      - nu = 0
      - only stage 0 is used
    """
    nv = data["nv"]
    ng = data["ng"]
    nb = data["nb"]

    # Stage 0 cost
    _set_stage_list(qp, "Q", data["H"], 0)
    _set_stage_list(qp, "q", data["g"], 0)

    # Empty u-related cost fields
    _set_stage_list(qp, "R", np.zeros((0, 0)), 0)
    _set_stage_list(qp, "S", np.zeros((0, nv)), 0)
    _set_stage_list(qp, "r", np.zeros((0,)), 0)

    # Bounds on x only
    _set_stage_list(qp, "idxb", data["idxb"], 0)
    _set_stage_list(qp, "lbx", data["lbx"], 0)
    _set_stage_list(qp, "ubx", data["ubx"], 0)
    _set_stage_list(qp, "lbx_mask", data["lbx_mask"], 0)
    _set_stage_list(qp, "ubx_mask", data["ubx_mask"], 0)

    # No u bounds
    _set_stage_list(qp, "lbu", np.zeros((0,)), 0)
    _set_stage_list(qp, "ubu", np.zeros((0,)), 0)
    _set_stage_list(qp, "lbu_mask", np.zeros((0,)), 0)
    _set_stage_list(qp, "ubu_mask", np.zeros((0,)), 0)

    # General inequalities
    _set_stage_list(qp, "C", data["C"], 0)
    _set_stage_list(qp, "D", np.zeros((ng, 0)), 0)
    _set_stage_list(qp, "lg", data["lg"], 0)
    _set_stage_list(qp, "ug", data["ug"], 0)
    _set_stage_list(qp, "lg_mask", data["lg_mask"], 0)
    _set_stage_list(qp, "ug_mask", data["ug_mask"], 0)

    # No slacks
    _set_stage_list(qp, "idxs_rev", -np.ones((data["idxb"].shape[0]+data["C"].shape[0],), dtype=np.int32), 0)
    _set_stage_list(qp, "lls", np.zeros((0,)), 0)
    _set_stage_list(qp, "lus", np.zeros((0,)), 0)
    _set_stage_list(qp, "lls_mask", np.zeros((0,)), 0)
    _set_stage_list(qp, "lus_mask", np.zeros((0,)), 0)
    _set_stage_list(qp, "idxe", np.zeros((0,), dtype=np.int32), 0)  # idxe contains the index bounds on x which corresponds to equality constraints

    return qp



def make_random_acados_ocp_qp(
    nv,
    ng=0,
    nb=None,
    feasible=True,
    infeasibility_kind=None,
    infeasibility_margin=1e-3,
    seed=None,
    margin=0.5,
    C_fill_density=None,
    ne=0,
    one_sided_box=False,
    farkas_nrows=None,
    farkas_delta_fraction=None,
):
    data = generate_random_convex_dense_qp_data(
        nv=nv,
        ng=ng,
        nb=nb,
        feasible=feasible,
        infeasibility_kind=infeasibility_kind,
        infeasibility_margin=infeasibility_margin,
        seed=seed,
        margin=margin,
        C_fill_density=C_fill_density,
        ne=ne,
        one_sided_box=one_sided_box,
        farkas_nrows=farkas_nrows,
        farkas_delta_fraction=farkas_delta_fraction,
    )

    from acados_template import AcadosOcpQp

    qp = AcadosOcpQp(0)
    populate_acados_ocp_qp_from_data(qp, data)
    qp.make_consistent()
    return qp, data


if __name__ == "__main__":
    # Feasible baseline, including a partial box and free variables.
    qp, data = make_random_acados_ocp_qp(
        nv=25,
        ng=12,
        nb=6,
        ne=3,
        seed=1,
    )

    # Generic constraint incompatible with the box (partial box).
    qp, data = make_random_acados_ocp_qp(
        nv=25,
        ng=12,
        nb=6,
        ne=3,
        infeasibility_kind="box_vs_general",
        infeasibility_margin=1e-3,
        seed=2,
    )

    # Two distinct generic constraints that are individually valid,
    # but jointly infeasible (partial box).
    qp, data = make_random_acados_ocp_qp(
        nv=25,
        ng=12,
        nb=6,
        ne=3,
        infeasibility_kind="general_pair",
        infeasibility_margin=1e-3,
        seed=3,
    )

    # Nearly parallel rows (partial box).
    qp, data = make_random_acados_ocp_qp(
        nv=25,
        ng=12,
        nb=6,
        ne=3,
        infeasibility_kind="near_parallel_general_pair",
        infeasibility_margin=1e-3,
        seed=4,
    )

    # Equality conflicting with the box.
    qp, data = make_random_acados_ocp_qp(
        nv=25,
        ng=12,
        nb=6,
        ne=3,
        infeasibility_kind="equality_vs_box",
        infeasibility_margin=1e-3,
        seed=5,
    )

    # Equality pinning a linear form below a required lower bound.
    qp, data = make_random_acados_ocp_qp(
        nv=25,
        ng=12,
        nb=6,
        ne=3,
        infeasibility_kind="equality_vs_general",
        infeasibility_margin=1e-3,
        seed=6,
    )

    # Two equalities that are individually consistent but jointly
    # infeasible.
    qp, data = make_random_acados_ocp_qp(
        nv=25,
        ng=12,
        nb=6,
        ne=3,
        infeasibility_kind="equality_pair",
        infeasibility_margin=1e-3,
        seed=7,
    )

    # Requires variables to be positive and have an equality constraint that to be negative
    qp, data = make_random_acados_ocp_qp(
        nv=25,
        ng=12,
        nb=25,
        infeasibility_kind="shifted_nonnegative_equality",
        infeasibility_margin=1.0,
        seed=42,
    )

    # Tolerance sweep.
    for delta in [1e-2, 1e-4, 1e-6, 1e-8]:
        qp, data = make_random_acados_ocp_qp(
            nv=25,
            ng=12,
            nb=6,
            ne=3,
            infeasibility_kind="box_vs_general",
            infeasibility_margin=delta,
            seed=4,
            )

    # One-sided box bounds: each boxed variable has only one active bound.
    qp, data = make_random_acados_ocp_qp(
        nv=25,
        ng=12,
        nb=10,
        ne=3,
        infeasibility_kind="box_vs_general",
        infeasibility_margin=1e-3,
        seed=8,
        one_sided_box=True,
    )

    qp, data = make_random_acados_ocp_qp(
        nv=25,
        ng=12,
        nb=10,
        ne=3,
        seed=9,
        one_sided_box=True,
    )
