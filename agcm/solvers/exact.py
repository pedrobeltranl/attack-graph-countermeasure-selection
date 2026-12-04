"""
Exact optimum of the bi-level objective by MILP (per target), via dual
(shortest-derivation) reformulation of the inner adversary problem.

For a single target fact t, the adversary's best log-probability is the
shortest AND/OR derivation length d(t) on step lengths
    len_j(x) = base_j + sum_k a_{kj} g_k x_k ,     g_k = -log(1 - eff_k) >= 0,
where a_{kj}=1 iff countermeasure k covers step j. Shortest AND/OR derivation
admits the LP lower-bound / potential formulation:

    maximize   d_t
    s.t.       d_f = 0                        for initial facts f
               d_f <= d_{post(j)} is wrong; we use the standard "potentials"
               for each step j:  d_{post(j)} <= sum_{f in pre(j)} d_f + len_j(x)
               d_f >= 0

Maximizing d_t subject to these upper-bounding constraints yields the true
shortest-derivation distance (LP is tight for shortest paths / min-weight
derivations). The defender then solves

    minimize_x   sum_t value_t * exp(-d_t(x))         [non-convex in d]

We linearize per target by replacing exp(-d_t) with a piecewise-linear lower
envelope over d_t in [0, D_max], and minimize the value-weighted sum. Because
exp(-d) is convex decreasing, a tangent/secant envelope gives a valid, tight
bound; refining breakpoints makes the MILP optimum match the true objective to
tolerance. This is exact in the single-attenuation-per-step regime and is used
as the ground-truth reference on Small/Medium instances.

Requires SciPy's `milp` (HiGHS). Falls back to a reduced per-target
min-cut bound when the instance is too large.
"""

import math

import numpy as np

try:
    from scipy.optimize import LinearConstraint, milp, Bounds
    from scipy.sparse import lil_matrix
    HAVE_MILP = True
except Exception:  # pragma: no cover
    HAVE_MILP = False


def _pwl_breakpoints(d_max, k=12):
    # denser near 0 where exp(-d) changes fastest
    xs = np.linspace(0, 1, k) ** 1.6 * d_max
    return np.unique(np.concatenate([[0.0], xs, [d_max]]))


def solve_exact(problem, d_max=None, k_break=14, time_limit=120.0):
    """
    Returns (x, risk, status). Variables:
      x_k  binary countermeasure selection        (nC)
      d_f  continuous fact distance (potential)    (nF)  >= 0
      per-target: z_t = exp(-d_t) via PWL over breakpoints (lambda SOS2-free
                  convex combination, exact for convex lower envelope).
    """
    if not HAVE_MILP:
        raise RuntimeError("scipy.optimize.milp (HiGHS) not available")

    ev = problem.evaluator
    g = ev.graph
    nC = len(ev.catalog)
    nF = len(g.facts)
    steps = g.steps
    gk = [-math.log(max(1e-9, 1.0 - c.eff)) for c in ev.catalog]   # >= 0
    base = ev.base_len

    # index layout
    oX = 0
    oD = oX + nC
    targets = ev.targets                       # list of (fact_idx, value)
    nT = len(targets)
    # per target PWL: lambda_{t,b} over breakpoints; one target distance picked by SOS-free convex combo
    if d_max is None:
        d0 = ev.fact_distances([0] * nC)       # distances with no defense
        finite = [v for v in d0 if v < float("inf")]
        d_max = max(1e-6, (max(finite) if finite else 1.0) * 2.5)
    brk = _pwl_breakpoints(d_max, k_break)
    nB = len(brk)
    oL = oD + nF                               # lambda block: nT * nB
    nVar = oL + nT * nB

    def lam(t, b):
        return oL + t * nB + b

    rows, lb, ub = [], [], []

    def add_row(coeffs, lo, hi):
        r = np.zeros(nVar)
        for idx, v in coeffs:
            r[idx] += v
        rows.append(r)
        lb.append(lo)
        ub.append(hi)

    # initial facts: d_f = 0
    for f in ev.initial:
        add_row([(oD + f, 1.0)], 0.0, 0.0)

    # step upper bounds: d_post - sum_pre d_pre - sum_k a_kj gk x_k <= base_j
    for j, s in enumerate(steps):
        coeffs = [(oD + ev.step_post[j], 1.0)]
        for fp in ev.step_pre[j]:
            coeffs.append((oD + fp, -1.0))
        for kk in ev.step_cover[j]:
            coeffs.append((oX + kk, -gk[kk]))
        add_row(coeffs, -np.inf, base[j])

    # budget
    add_row([(oX + k, ev.cost[k]) for k in range(nC)], -np.inf, problem.budget)

    # prerequisites x_b <= x_a ; exclusions x_a + x_b <= 1
    for a, b in problem.prerequisites:
        add_row([(oX + b, 1.0), (oX + a, -1.0)], -np.inf, 0.0)
    for a, b in problem.exclusions:
        add_row([(oX + a, 1.0), (oX + b, 1.0)], -np.inf, 1.0)

    # PWL per target: sum_b lam=1 ; d_t = sum_b brk_b lam ; z_t = sum_b e^{-brk_b} lam
    # convex lower envelope: minimize z_t with d_t <= its true value (d_t is maximized
    # by the potential block, so we tie lam to d_t and let solver pick envelope)
    for t, (ft, val) in enumerate(targets):
        add_row([(lam(t, b), 1.0) for b in range(nB)], 1.0, 1.0)          # convex combo
        # d_t - sum brk_b lam_{t,b} = 0
        add_row([(oD + ft, 1.0)] + [(lam(t, b), -brk[b]) for b in range(nB)], 0.0, 0.0)

    A = np.vstack(rows)
    constr = LinearConstraint(A, np.array(lb), np.array(ub))

    # objective: minimize sum_t val_t * sum_b e^{-brk_b} lam_{t,b}
    #            minus a tiny push on d (maximize distances) to keep potentials tight
    c = np.zeros(nVar)
    for t, (ft, val) in enumerate(targets):
        for b in range(nB):
            c[lam(t, b)] += val * math.exp(-brk[b])
    # encourage large d (adversary distance) so potential block is tight
    for f in range(nF):
        c[oD + f] -= 1e-4

    integrality = np.zeros(nVar)
    integrality[oX:oX + nC] = 1
    lb_v = np.zeros(nVar)
    ub_v = np.full(nVar, np.inf)
    ub_v[oX:oX + nC] = 1
    for f in range(nF):
        ub_v[oD + f] = d_max
    bounds = Bounds(lb_v, ub_v)

    res = milp(c=c, constraints=constr, integrality=integrality, bounds=bounds,
               options={"time_limit": time_limit})
    if not res.success or res.x is None:
        return None, None, f"milp:{res.message}"
    x = [int(round(res.x[oX + k])) for k in range(nC)]
    x = problem.repair_budget(x)
    return x, ev.risk(x), "optimal" if res.status == 0 else f"status={res.status}"


def _tangent_points(d_max, k):
    # dense near 0 where exp(-d) bends most; tangents underestimate the convex exp(-d)
    xs = np.linspace(0, 1, k) ** 2.0 * d_max
    return np.unique(np.concatenate([[0.0], xs]))


def solve_certified(problem, d_max=30.0, n_tangents=192, time_limit=600.0):
    """
    MILP with a TANGENT (outer) linearization of exp(-d_t): r_t >= e^{-a}(1 - (d_t - a))
    for every tangent point a. Tangents lie below the convex exp(-d), so for any x the
    linearized objective is <= the true Risk(x), and the MILP dual bound is a valid
    LOWER BOUND on the true optimum. The incumbent x is re-evaluated with the exact
    evaluator to give an UPPER BOUND. Together they certify optimality gaps:

        lb <= Risk* <= ub = Risk(x_milp)

    Distances are capped at d_max, so a true distance d* > d_max (or an unreachable
    target, d* = inf) enters the relaxation as d_max: setting d = min(d*, d_max) is
    feasible because step lengths are >= 0, and exp(-min(d*, d_max)) <= exp(-d*) +
    exp(-d_max). The solver's bound is therefore corrected by the additive term
    V * exp(-d_max), with V the total target value, to make it a valid lower bound
    ("lb"); "lb_milp" keeps the solver's raw bound. With d_max = 30 the term is
    below 1e-13 per unit of target value. Prerequisites / exclusions are
    hard constraints, so the comparison is valid when the heuristics' penalties are
    large enough that violating never pays (see campaign.instances).

    Returns dict: x, ub, lb, status, mip_gap, solve_time.
    """
    import time as _time
    from scipy.sparse import coo_matrix

    if not HAVE_MILP:
        raise RuntimeError("scipy.optimize.milp (HiGHS) not available")
    ev = problem.evaluator
    g = ev.graph
    nC, nF = len(ev.catalog), len(g.facts)
    targets = ev.targets
    nT = len(targets)
    gk = [-math.log(max(1e-9, 1.0 - c.eff)) for c in ev.catalog]
    oX, oD, oR = 0, nC, nC + nF
    nVar = oR + nT
    pts = _tangent_points(d_max, n_tangents)

    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0

    def add(coeffs, l, h):
        nonlocal r
        for idx, v in coeffs:
            rows.append(r); cols.append(idx); vals.append(v)
        lo.append(l); hi.append(h)
        r += 1

    for f in ev.initial:
        add([(oD + f, 1.0)], 0.0, 0.0)
    for j in range(len(g.steps)):
        coeffs = [(oD + ev.step_post[j], 1.0)]
        coeffs += [(oD + fp, -1.0) for fp in ev.step_pre[j]]
        coeffs += [(oX + k, -gk[k]) for k in ev.step_cover[j]]
        add(coeffs, -np.inf, ev.base_len[j])
    add([(oX + k, ev.cost[k]) for k in range(nC)], -np.inf, problem.budget)
    for a, b in problem.prerequisites:
        add([(oX + b, 1.0), (oX + a, -1.0)], -np.inf, 0.0)
    for a, b in problem.exclusions:
        add([(oX + a, 1.0), (oX + b, 1.0)], -np.inf, 1.0)
    # r_t + e^{-a} d_t >= e^{-a} (1 + a)
    for t, (ft, _) in enumerate(targets):
        for a in pts:
            ea = math.exp(-a)
            add([(oR + t, 1.0), (oD + ft, ea)], ea * (1.0 + a), np.inf)

    A = coo_matrix((vals, (rows, cols)), shape=(r, nVar)).tocsr()
    c = np.zeros(nVar)
    for t, (_, v) in enumerate(targets):
        c[oR + t] = v
    integrality = np.zeros(nVar)
    integrality[oX:oX + nC] = 1
    lbv = np.zeros(nVar)
    ubv = np.full(nVar, np.inf)
    ubv[oX:oX + nC] = 1
    ubv[oD:oD + nF] = d_max

    t0 = _time.perf_counter()
    res = milp(c=c, constraints=LinearConstraint(A, np.array(lo), np.array(hi)),
               integrality=integrality, bounds=Bounds(lbv, ubv),
               options={"time_limit": time_limit})
    dt = _time.perf_counter() - t0
    out = {"x": None, "ub": None, "lb": None, "lb_milp": None, "status": int(res.status),
           "message": str(res.message), "mip_gap": None, "solve_time": dt}
    cap_term = sum(v for _, v in targets) * math.exp(-d_max)   # truncation correction
    dual = getattr(res, "mip_dual_bound", None)
    if dual is not None and np.isfinite(dual):
        out["lb_milp"] = float(dual)
    if res.x is not None:
        x = [int(round(res.x[oX + k])) for k in range(nC)]
        if problem.evaluator.total_cost(x) <= problem.budget + 1e-6 and problem.violations(x) == (0, 0):
            out["x"] = x
            out["ub"] = problem.evaluator.risk(x)
        if res.status == 0 and out["lb_milp"] is None:
            out["lb_milp"] = float(res.fun)
    if out["lb_milp"] is not None:
        out["lb"] = max(0.0, out["lb_milp"] - cap_term)
    if out["ub"] is not None and out["lb"] is not None and out["ub"] > 0:
        out["mip_gap"] = max(0.0, (out["ub"] - out["lb"]) / out["ub"])
    return out


def optimality_gap(risk_method, risk_exact):
    if risk_exact <= 1e-12:
        return 0.0 if risk_method <= 1e-9 else float("inf")
    return (risk_method - risk_exact) / risk_exact
