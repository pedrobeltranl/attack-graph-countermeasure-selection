"""
Deterministic baselines and stochastic search over the bi-level objective.

All solvers minimize Evaluator.risk(x) subject to a budget and (optionally)
prerequisite / exclusion constraints handled by a penalty. They share the
Problem wrapper so the MILP and the metaheuristics see the same objective.
"""

import math
import random
import time
from dataclasses import dataclass, field


@dataclass
class Problem:
    evaluator: object
    budget: float
    prerequisites: list = field(default_factory=list)   # (a, b): b needs a
    exclusions: list = field(default_factory=list)      # (a, b): not both
    lam_pre: float = 7.0
    lam_exc: float = 4.0

    def __post_init__(self):
        self.n = len(self.evaluator.catalog)
        self.cost = self.evaluator.cost
        self._risk_cache = {}
        self.n_evals = 0          # distinct risk evaluations = compute-budget unit

    def feasible_cost(self, x):
        return self.evaluator.total_cost(x) <= self.budget + 1e-9

    def violations(self, x):
        vp = sum(1 for a, b in self.prerequisites if x[b] and not x[a])
        ve = sum(1 for a, b in self.exclusions if x[a] and x[b])
        return vp, ve

    def risk(self, x):
        """Memoized Evaluator.risk; every cache miss counts as one evaluation."""
        key = tuple(x)
        val = self._risk_cache.get(key)
        if val is None:
            val = self.evaluator.risk(x)
            self._risk_cache[key] = val
            self.n_evals += 1
        return val

    def reset_counter(self):
        """Fresh cache and counter, so each solver run is charged for its own evaluations."""
        self._risk_cache = {}
        self.n_evals = 0

    def objective(self, x):
        """Penalized operational objective (budget enforced separately by repair)."""
        vp, ve = self.violations(x)
        return self.risk(x) + self.lam_pre * vp + self.lam_exc * ve

    def repair_budget(self, x):
        x = list(x)
        while self.evaluator.total_cost(x) > self.budget + 1e-9:
            sel = [k for k in range(self.n) if x[k]]
            if not sel:
                break
            # drop the selected item with the worst risk-reduction per cost
            base = self.risk(x)
            worst, worst_ratio = None, math.inf
            for k in sel:
                x[k] = 0
                gain = base - self.risk(x)   # risk added back by removing k
                x[k] = 1
                ratio = gain / (self.cost[k] + 1e-9)
                if ratio < worst_ratio:
                    worst_ratio, worst = ratio, k
            x[worst] = 0
        return x


# --------------------------------------------------------------------------
def solve_random(problem, n_attempts=200, seed=0):
    rng = random.Random(seed)
    n = problem.n
    best, best_obj = [0] * n, problem.objective([0] * n)
    for _ in range(n_attempts):
        x = [1 if rng.random() < 0.5 else 0 for _ in range(n)]
        x = problem.repair_budget(x)
        o = problem.objective(x)
        if o < best_obj:
            best, best_obj = x, o
    return best, best_obj


def solve_greedy_incremental(problem):
    """Add the step that most reduces the penalized objective, until none helps."""
    n = problem.n
    x = [0] * n
    cur = problem.objective(x)
    while True:
        best_k, best_obj = None, cur
        for k in range(n):
            if x[k] or problem.evaluator.total_cost(x) + problem.cost[k] > problem.budget + 1e-9:
                continue
            x[k] = 1
            o = problem.objective(x)
            x[k] = 0
            if o < best_obj - 1e-12:
                best_obj, best_k = o, k
        if best_k is None:
            break
        x[best_k] = 1
        cur = best_obj
    return x, cur


def solve_greedy_roi(problem):
    """Sort by eff/cost, add while budget allows (article-1 style baseline)."""
    ev = problem.evaluator
    order = sorted(range(problem.n), key=lambda k: ev.catalog[k].eff / (problem.cost[k] + 1e-9), reverse=True)
    x = [0] * problem.n
    for k in order:
        if ev.total_cost(x) + problem.cost[k] <= problem.budget + 1e-9:
            x[k] = 1
    x = problem.repair_budget(x)
    return x, problem.objective(x)


def _bitflip(x, rate, rng):
    return [1 - g if rng.random() < rate else g for g in x]


def solve_ga(problem, pop=50, gens=200, cx=0.8, mut=0.1, tour=3, seed=0, record=False):
    rng = random.Random(seed)
    n = problem.n

    def make():
        return problem.repair_budget([1 if rng.random() < 0.3 else 0 for _ in range(n)])

    population = [make() for _ in range(pop)]
    fit = [problem.objective(ind) for ind in population]
    best_i = min(range(pop), key=lambda i: fit[i])
    best, best_obj = population[best_i][:], fit[best_i]
    history = [best_obj]

    for _ in range(gens):
        new = [best[:]]                     # elitism
        while len(new) < pop:
            def pick():
                cand = rng.sample(range(pop), tour)
                return population[min(cand, key=lambda i: fit[i])]
            p1, p2 = pick(), pick()
            if rng.random() < cx:
                mask = [rng.random() < 0.5 for _ in range(n)]
                c1 = [p1[i] if mask[i] else p2[i] for i in range(n)]
                c2 = [p2[i] if mask[i] else p1[i] for i in range(n)]
            else:
                c1, c2 = p1[:], p2[:]
            for c in (c1, c2):
                if len(new) >= pop:
                    break
                new.append(problem.repair_budget(_bitflip(c, mut, rng)))
        population = new
        fit = [problem.objective(ind) for ind in population]
        gi = min(range(pop), key=lambda i: fit[i])
        if fit[gi] < best_obj:
            best, best_obj = population[gi][:], fit[gi]
        history.append(best_obj)
    return (best, best_obj, history) if record else (best, best_obj)


def solve_ais(problem, pop=20, gens=200, clones=20, mut=0.05, seed=0, record=False):
    """Clonal-selection search with affinity-proportional hypermutation."""
    rng = random.Random(seed)
    n = problem.n
    population = [problem.repair_budget([1 if rng.random() < 0.3 else 0 for _ in range(n)]) for _ in range(pop)]
    fit = [problem.objective(ind) for ind in population]
    order = sorted(range(pop), key=lambda i: fit[i])
    best, best_obj = population[order[0]][:], fit[order[0]]
    history = [best_obj]

    for _ in range(gens):
        ranked = sorted(zip(fit, population), key=lambda t: t[0])
        fmax = ranked[-1][0] + 1e-9
        fmin = ranked[0][0]
        offspring = []
        for rank, (f, ind) in enumerate(ranked):
            norm = (f - fmin) / (fmax - fmin + 1e-9)        # 0 best .. 1 worst
            rate = mut * (0.5 + 1.5 * norm)                 # worse -> stronger mutation
            for _ in range(clones):
                offspring.append(problem.repair_budget(_bitflip(ind, rate, rng)))
        pool = population + offspring
        pf = [problem.objective(ind) for ind in pool]
        keep = sorted(range(len(pool)), key=lambda i: pf[i])[:pop]
        population = [pool[i] for i in keep]
        fit = [pf[i] for i in keep]
        if fit[0] < best_obj:
            best, best_obj = population[0][:], fit[0]
        history.append(best_obj)
    return (best, best_obj, history) if record else (best, best_obj)


def solve_hybrid(problem, pop=50, gens=200, clones=20, mut=0.05, cx=0.8, tour=3,
                 elite=2, switch=10, seed=0, record=False):
    """Phase-switching AIS (clonal) / GA (recombination) every `switch` gens."""
    rng = random.Random(seed)
    n = problem.n
    population = [problem.repair_budget([1 if rng.random() < 0.3 else 0 for _ in range(n)]) for _ in range(pop)]
    fit = [problem.objective(ind) for ind in population]
    bi = min(range(pop), key=lambda i: fit[i])
    best, best_obj = population[bi][:], fit[bi]
    history = [best_obj]

    for g in range(gens):
        ais_phase = ((g // switch) % 2 == 0)
        ranked = sorted(range(pop), key=lambda i: fit[i])
        elites = [population[i][:] for i in ranked[:elite]]
        if ais_phase:
            pool = [population[i][:] for i in ranked[:elite]]
            fmax = fit[ranked[-1]] + 1e-9
            fmin = fit[ranked[0]]
            for i in ranked[:max(2, pop // 3)]:
                norm = (fit[i] - fmin) / (fmax - fmin + 1e-9)
                rate = mut * (0.5 + 1.5 * norm)
                for _ in range(clones):
                    pool.append(problem.repair_budget(_bitflip(population[i], rate, rng)))
            pf = [problem.objective(ind) for ind in pool]
            keep = sorted(range(len(pool)), key=lambda i: pf[i])[:pop]
            population = [pool[i] for i in keep]
            fit = [pf[i] for i in keep]
        else:
            new = elites[:]
            while len(new) < pop:
                def pick():
                    cand = rng.sample(range(pop), tour)
                    return population[min(cand, key=lambda i: fit[i])]
                p1, p2 = pick(), pick()
                if rng.random() < cx:
                    mask = [rng.random() < 0.5 for _ in range(n)]
                    c1 = [p1[i] if mask[i] else p2[i] for i in range(n)]
                    c2 = [p2[i] if mask[i] else p1[i] for i in range(n)]
                else:
                    c1, c2 = p1[:], p2[:]
                for c in (c1, c2):
                    if len(new) >= pop:
                        break
                    new.append(problem.repair_budget(_bitflip(c, mut, rng)))
            population = new
            fit = [problem.objective(ind) for ind in population]
        gi = min(range(pop), key=lambda i: fit[i])
        if fit[gi] < best_obj:
            best, best_obj = population[gi][:], fit[gi]
        history.append(best_obj)
    return (best, best_obj, history) if record else (best, best_obj)


SOLVERS = {
    "Random": solve_random,
    "Greedy ROI": solve_greedy_roi,
    "Greedy Incremental": solve_greedy_incremental,
    "Standard GA": solve_ga,
    "Standard AIS": solve_ais,
    "Hybrid AIS-GA": solve_hybrid,
}
DETERMINISTIC = {"Greedy ROI", "Greedy Incremental"}


def solve_ga_timed(problem, time_budget, seed=0):
    """GA with independent restarts until `time_budget` seconds are spent (equal-time control)."""
    t0 = time.perf_counter()
    best, best_obj, r = None, math.inf, 0
    while True:
        x, o = solve_ga(problem, seed=seed * 1000 + r)
        if o < best_obj:
            best, best_obj = x, o
        r += 1
        if time.perf_counter() - t0 >= time_budget:
            break
    return best, best_obj


def solve_ga_evals(problem, max_evals, seed=0):
    """GA with independent restarts until `max_evals` distinct evaluations are spent
    (equal-compute control, robust to wall-clock noise on shared servers)."""
    start = problem.n_evals
    best, best_obj, r = None, math.inf, 0
    while True:
        x, o = solve_ga(problem, seed=seed * 1000 + r)
        if o < best_obj:
            best, best_obj = x, o
        r += 1
        if problem.n_evals - start >= max_evals or r > 500:
            break
    return best, best_obj


def solve_greedy_ls(problem):
    """Greedy Incremental followed by the same local search used in Hybrid AIS-GA+."""
    from agcm.solvers.hybrid_plus import affinity_maturation, deep_maturation
    x, _ = solve_greedy_incremental(problem)
    x, _ = affinity_maturation(problem, x, max_passes=10)
    return deep_maturation(problem, x)


def _register_hybrid_plus():
    from agcm.solvers.hybrid_plus import solve_hybrid_plus
    SOLVERS["Hybrid AIS-GA+"] = solve_hybrid_plus
    SOLVERS["Greedy+LS"] = solve_greedy_ls
    DETERMINISTIC.add("Greedy+LS")
    # ablations: drop one component at a time
    SOLVERS["AIS-GA+ -ls"] = lambda p, seed=0, **kw: solve_hybrid_plus(p, seed=seed, ls=False, **kw)
    SOLVERS["AIS-GA+ -crepair"] = lambda p, seed=0, **kw: solve_hybrid_plus(p, seed=seed, crepair=False, **kw)
    SOLVERS["AIS-GA+ -memory"] = lambda p, seed=0, **kw: solve_hybrid_plus(p, seed=seed, memory=False, **kw)
    SOLVERS["AIS-GA+ -diversity"] = lambda p, seed=0, **kw: solve_hybrid_plus(p, seed=seed, diversity=False, **kw)
    # simplified variant: only the immune components (diversity + memory)
    SOLVERS["AIS-GA+ core"] = lambda p, seed=0, **kw: solve_hybrid_plus(p, seed=seed, ls=False, crepair=False, **kw)


RECORDABLE = {"Standard GA", "Standard AIS", "Hybrid AIS-GA", "Hybrid AIS-GA+", "AIS-GA+ core"}


def run_solver(name, problem, seed=0, timed=True, record=False):
    """Run one solver with a fresh evaluation cache; reports time and evaluations used.
    With record=True, stochastic solvers also return their best-so-far history."""
    if name not in SOLVERS:
        _register_hybrid_plus()
    problem.reset_counter()
    t0 = time.perf_counter()
    if name in DETERMINISTIC:
        out = SOLVERS[name](problem)
    elif record and name in RECORDABLE:
        out = SOLVERS[name](problem, seed=seed, record=True)
    else:
        out = SOLVERS[name](problem, seed=seed)
    x, obj = out[0], out[1]
    dt = time.perf_counter() - t0
    res = {"name": name, "x": x, "obj": obj, "risk": problem.evaluator.risk(x),
           "cost": problem.evaluator.total_cost(x), "time": dt, "evals": problem.n_evals,
           "violations": problem.violations(x), "n_selected": sum(x)}
    if record and len(out) > 2:
        res["history"] = list(out[2])
    return res
