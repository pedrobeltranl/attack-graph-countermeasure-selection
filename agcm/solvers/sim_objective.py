"""
Optimizing the simulated risk directly (black-box objective).

The certified MILP needs the best-path risk, which is linearizable. The risk an
opportunistic attacker actually causes (any successful path counts) is not, but
a metaheuristic only needs to evaluate portfolios. SimulatedProblem swaps
Problem.risk for the mean compromise of a CommonRandomSimulator, so every solver
runs unchanged on the simulated objective.

All methods get the same number of distinct objective evaluations. When a
solver exhausts it, the search stops and the best budget-feasible portfolio
evaluated so far is returned (constraint penalties are part of the objective, as
in the model experiments).

Two-fidelity search: `SimulatedProblem.surrogate` is the best-path risk of the
evaluator (with the same penalties), an order of magnitude cheaper than the
simulator and well correlated with it. It never counts as an evaluation; methods
may use it to decide which portfolios are worth simulating.
"""

import math
import random
import time

import numpy as np

from agcm.solvers.heuristics import Problem, SOLVERS, DETERMINISTIC, _register_hybrid_plus, solve_ga_evals


SURROGATE_CACHE = 200000


class EvalBudgetExhausted(Exception):
    pass


class EvalPool:
    """Memoized simulated risk with an evaluation budget; can be shared by
    several problems on the same instance (e.g. one per budget level)."""

    def __init__(self, simulator, max_evals, deadline=None):
        self.simulator = simulator
        self.max_evals = max_evals
        self.deadline = deadline      # optional wall-clock limit (time.perf_counter())
        self.cache = {}
        self.n = 0

    def value(self, x):
        key = tuple(x)
        val = self.cache.get(key)
        if val is None:
            if self.n >= self.max_evals or (self.deadline is not None and time.perf_counter() >= self.deadline):
                raise EvalBudgetExhausted
            val = self.simulator.run(list(x))
            self.cache[key] = val
            self.n += 1
        return val


class SimulatedProblem(Problem):
    @classmethod
    def from_problem(cls, problem, simulator=None, max_evals=None, pool=None, budget=None):
        p = cls(problem.evaluator, problem.budget if budget is None else budget,
                problem.prerequisites, problem.exclusions, problem.lam_pre, problem.lam_exc)
        p.pool = pool if pool is not None else EvalPool(simulator, max_evals)
        p.best = (math.inf, None)
        p.trace = []          # (evaluations used, seconds, objective, portfolio) at each improvement
        p.t0 = time.perf_counter()
        p._sur = {}
        return p

    # the evaluation counter lives in the (possibly shared) pool
    @property
    def n_evals(self):
        return self.pool.n if hasattr(self, "pool") else 0

    @n_evals.setter
    def n_evals(self, v):
        if hasattr(self, "pool"):
            self.pool.n = v

    @property
    def max_evals(self):
        return self.pool.max_evals

    @max_evals.setter
    def max_evals(self, v):
        self.pool.max_evals = v

    def risk(self, x):
        return self.pool.value(x)

    def surrogate(self, x):
        """Best-path risk plus constraint penalties (cheap, not counted)."""
        key = tuple(x)
        val = self._sur.get(key)
        if val is None:
            vp, ve = self.violations(x)
            val = self.evaluator.risk(list(x)) + self.lam_pre * vp + self.lam_exc * ve
            if len(self._sur) >= SURROGATE_CACHE:
                self._sur.clear()     # bounded memory; the surrogate is cheap to recompute
            self._sur[key] = val
        return val

    def surrogate_batch(self, xs):
        """surrogate() for many portfolios, the missing ones in one vectorized call."""
        keys = [tuple(x) for x in xs]
        todo = [i for i, k in enumerate(keys) if k not in self._sur]
        if todo:
            if len(self._sur) + len(todo) >= SURROGATE_CACHE:
                self._sur.clear()          # bounded memory: recompute the whole batch
                todo = list(range(len(keys)))
            vals = self.evaluator.risk_batch([xs[i] for i in todo])
            for i, v in zip(todo, vals):
                vp, ve = self.violations(xs[i])
                self._sur[keys[i]] = float(v) + self.lam_pre * vp + self.lam_exc * ve
        return [self._sur[k] for k in keys]

    def objective(self, x):
        val = super().objective(x)
        if val < self.best[0] and self.feasible_cost(x):
            self.best = (val, list(x))
            self.trace.append((self.n_evals, time.perf_counter() - self.t0, val, list(x)))
        return val

    def reset_counter(self):
        self.pool.cache = {}
        self.pool.n = 0
        self.best = (math.inf, None)
        self.trace = []     # the clock (t0) keeps running from the problem's creation


class RobustSimulator:
    """Worst case over K scenarios of the step success probabilities.

    The CVSS/EPSS-derived weights are estimates; each scenario multiplies every
    step probability by independent log-normal noise. run(x) is the largest
    mean compromise over the scenarios, so a portfolio is only as good as its
    worst plausible world.
    """

    def __init__(self, graph, catalog, n_runs=2000, seed=0, k=5, sigma=0.25):
        from agcm.simulation.montecarlo import CommonRandomSimulator
        self.sims = []
        for s in range(k):
            sim = CommonRandomSimulator(graph, catalog, n_runs=n_runs, seed=seed * 1000 + s)
            rng = np.random.default_rng(seed * 1000 + 500 + s)
            noise = np.exp(rng.normal(0.0, sigma, len(sim.base.base_p)))
            sim.base.base_p = [min(1.0, p * f) for p, f in zip(sim.base.base_p, noise)]
            self.sims.append(sim)

    def run(self, x):
        return max(s.run(x) for s in self.sims)


def _hybrid_plus_within_budget(problem, seed, reserve=0.2):
    """AIS-GA+ whose closing affinity/deep maturation always fits in the budget.

    The evolutionary phase runs on (1 - reserve) of the evaluations; the final
    maturation that AIS-GA+ applies to its best antibody then runs on the rest,
    so a budget cut never skips it.
    """
    from agcm.solvers.hybrid_plus import affinity_maturation, deep_maturation, solve_hybrid_plus
    total = problem.max_evals
    problem.max_evals = int((1 - reserve) * total)
    try:
        solve_hybrid_plus(problem, seed=seed)
    except EvalBudgetExhausted:
        pass
    problem.max_evals = total
    x = problem.best[1]
    try:
        x, _ = affinity_maturation(problem, x, max_passes=10)
        x, _ = deep_maturation(problem, x)
    except EvalBudgetExhausted:
        pass
    return problem.best[1], problem.best[0]


def solve_ils(problem, seed=0, kick=(2, 4), start=None, mature=None):
    """Iterated local search: Greedy+LS, then perturb-and-mature until the budget ends.

    The equal-compute control for local search: the same maturation operators
    as AIS-GA+, restarted from random 2-4 bit kicks of the incumbent, accepting
    only improvements. `start`/`mature` let it share the seeding and the
    two-fidelity maturation of AIS-GA+ 2F, as that variant's control.
    """
    from agcm.solvers.hybrid_plus import affinity_maturation, deep_maturation, _repair
    from agcm.solvers.heuristics import solve_greedy_ls
    rng = random.Random(seed)
    if mature is None:
        def mature(y):
            y, _ = affinity_maturation(problem, y)
            return deep_maturation(problem, y)
        best, best_obj = solve_greedy_ls(problem) if start is None else mature(_repair(problem, start, True))
    else:
        best, best_obj = mature(_repair(problem, start, True))
    while True:
        y = list(best)
        for i in rng.sample(range(problem.n), rng.randint(*kick)):
            y[i] ^= 1
        y, oy = mature(_repair(problem, y, True))
        if oy < best_obj - 1e-12:
            best, best_obj = y, oy


def two_fidelity_start(problem, milp_x):
    """Better (on the simulated objective) of the MILP best-path optimum and the
    greedy-incremental portfolio, both cheap to obtain."""
    from agcm.solvers.heuristics import solve_greedy_incremental
    cands = [solve_greedy_incremental(problem)[0]]
    if milp_x is not None:
        cands.append(list(milp_x))
    return min(cands, key=problem.objective)


def run_sim_solver(name, problem, seed=0, milp_x=None):
    """Run `name` on a SimulatedProblem within its evaluation budget -> (x, obj, evals).

    `milp_x` (the best-path MILP optimum) seeds the two-fidelity variants."""
    from agcm.solvers.hybrid_plus import screened_maturation, solve_clonal_memory
    if name not in SOLVERS:
        _register_hybrid_plus()
    problem.reset_counter()
    mature_2f = lambda y: screened_maturation(problem, y)
    try:
        if name == "Hybrid AIS-GA+":
            x, obj = _hybrid_plus_within_budget(problem, seed)
        elif name == "AIS-GA+ 2F":
            seeds = [] if milp_x is None else [list(milp_x)]
            x, obj = solve_clonal_memory(problem, seed=seed, seeds=seeds, mature=mature_2f)
        elif name == "ILS 2F":
            x, obj = solve_ils(problem, seed=seed, start=two_fidelity_start(problem, milp_x), mature=mature_2f)
        elif name.startswith("AIS-GA+ memory"):
            x, obj = solve_clonal_memory(problem, seed=seed, diversity="-diversity" not in name)
        elif name == "ILS":
            x, obj = solve_ils(problem, seed=seed)   # runs until the budget is exhausted
        elif name == "Standard GA":
            # restarts until the budget is spent, as the equal-compute control
            x, obj = solve_ga_evals(problem, problem.max_evals, seed=seed)
        elif name in DETERMINISTIC:
            x, obj = SOLVERS[name](problem)[:2]
        else:
            x, obj = SOLVERS[name](problem, seed=seed)[:2]
    except EvalBudgetExhausted:
        x, obj = None, math.inf
    if problem.best[1] is not None and problem.best[0] < obj:
        obj, x = problem.best
    if x is None:
        # budget spent before any feasible portfolio was scored: no defence
        x = [0] * problem.n
    return x, obj, problem.n_evals


def solve_front(method, base_problem, fracs, simulator, max_evals, seed=0, milp_xs=None, front_kwargs=None,
                time_budget=None):
    """Optimize every budget level of the risk-cost front with one shared budget.

    method "AIS-GA+ front":      solve_budget_front (one population over all levels),
                                 screened maturation; "AIS-GA+ front full" uses
                                 the full affinity/deep maturation instead.
    method "ILS front":          independent plain ILS per level, each on an equal
                                 share of the evaluations (the control).
    method "ILS 2F front":       same, with the MILP seed and screened maturation.
    `front_kwargs` are passed to solve_budget_front (ablations, sensitivity).
    `time_budget` (seconds, ILS fronts only) replaces the evaluation shares by
    equal wall-time shares per level: the equal-wall-time control.
    Returns [(x, obj)] per level, best found within the budget.
    """
    from agcm.solvers.hybrid_plus import screened_maturation, solve_budget_front
    pool = EvalPool(simulator, max_evals)
    probs = [SimulatedProblem.from_problem(base_problem, pool=pool,
                                           budget=base_problem.evaluator.budget_from_fraction(f))
             for f in fracs]
    milp_xs = milp_xs or [None] * len(fracs)
    if method in ("AIS-GA+ front", "AIS-GA+ front full"):
        # A wall-time cap also bounds the AIS front: the shared pool stops
        # serving evaluations past the deadline, so the search unwinds. Used to
        # keep small/low-budget instances (where per-iteration cost grows) from
        # running far longer than the evaluation budget would suggest.
        if time_budget is not None:
            pool.deadline = time.perf_counter() + time_budget
        try:
            solve_budget_front(probs, seed=seed, seeds=milp_xs, screened=method == "AIS-GA+ front",
                               **(front_kwargs or {}))
        except EvalBudgetExhausted:
            pass
    elif method == "ILS front (warm)":
        # sequential warm start (robustness control of Section 6.3): each level starts from the best
        # portfolio of the previous, smaller level, repaired to its own budget
        share = max_evals // len(fracs)
        prev = None
        for k, p in enumerate(probs):
            pool.max_evals = min(max_evals, pool.n + share) if k < len(fracs) - 1 else max_evals
            try:
                solve_ils(p, seed=seed, start=prev)
            except EvalBudgetExhausted:
                pass
            prev = p.best[1]
    elif method in ("ILS 2F front", "ILS front"):
        share = max_evals // len(fracs)
        t0 = time.perf_counter()
        for k, p in enumerate(probs):
            if time_budget is None:
                pool.max_evals = min(max_evals, pool.n + share) if k < len(fracs) - 1 else max_evals
            else:
                # Wall-time sharing: time, not the eval count, bounds each level,
                # so lift the eval cap (otherwise the first level exhausts the
                # shared pool and the rest get an empty plan).
                pool.max_evals = float("inf")
                pool.deadline = t0 + time_budget * (k + 1) / len(fracs)
            try:
                if method == "ILS front":
                    solve_ils(p, seed=seed)
                else:
                    solve_ils(p, seed=seed, start=two_fidelity_start(p, milp_xs[k]),
                              mature=lambda y, p=p: screened_maturation(p, y))
            except EvalBudgetExhausted:
                pass
    else:
        raise ValueError(method)
    return [(p.best[1] if p.best[1] is not None else [0] * p.n, p.best[0]) for p in probs]
