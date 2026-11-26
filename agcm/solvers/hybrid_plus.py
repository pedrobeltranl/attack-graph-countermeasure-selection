"""
Hybrid AIS-GA+ : the article-1 phase-switching AIS/GA extended with three
immune-inspired components, each switchable for ablation.

  affinity maturation (ls)   periodic first-improvement local search on the
                             elite antibodies over flip (add/drop one control)
                             and swap (drop one, add one) moves; the immune
                             analogue of somatic hypermutation followed by
                             selection of improved clones.
  constraint-aware repair    after budget repair, exclusions are resolved by
  (crepair)                  dropping the member whose removal hurts least, and
                             missing prerequisites are added when affordable or
                             the dependent control is dropped otherwise; the
                             penalty term stays as a safety net.
  immune memory (memory)     the initial repertoire is seeded with constructive
                             solutions (incremental and ROI greedy), so search
                             starts from known-good antibodies instead of only
                             random ones.

With all three switched off this reduces to the plain Hybrid AIS-GA.
"""

import random

from agcm.solvers.heuristics import _bitflip, solve_greedy_incremental, solve_greedy_roi


def _repair_constraints(problem, x):
    x = list(x)
    for a, b in problem.exclusions:
        if x[a] and x[b]:
            xa = list(x); xa[a] = 0
            xb = list(x); xb[b] = 0
            x = xa if problem.objective(xa) <= problem.objective(xb) else xb
    ev = problem.evaluator
    for a, b in problem.prerequisites:
        if x[b] and not x[a]:
            if ev.total_cost(x) + problem.cost[a] <= problem.budget + 1e-9:
                xa = list(x); xa[a] = 1
                xd = list(x); xd[b] = 0
                x = xa if problem.objective(xa) <= problem.objective(xd) else xd
            else:
                x[b] = 0
    return x


def _repair(problem, x, crepair):
    x = problem.repair_budget(x)
    if crepair:
        x = _repair_constraints(problem, x)
    return x


def affinity_maturation(problem, x, max_passes=4):
    """First-improvement local search over flip and swap moves (budget-feasible)."""
    ev = problem.evaluator
    x = list(x)
    cur = problem.objective(x)
    n = problem.n
    for _ in range(max_passes):
        improved = False
        # flip moves
        for k in range(n):
            y = list(x)
            y[k] = 1 - y[k]
            if ev.total_cost(y) > problem.budget + 1e-9:
                continue
            o = problem.objective(y)
            if o < cur - 1e-12:
                x, cur, improved = y, o, True
        # swap moves
        sel = [k for k in range(n) if x[k]]
        uns = [k for k in range(n) if not x[k]]
        base_cost = ev.total_cost(x)
        for i in sel:
            for j in uns:
                if base_cost - problem.cost[i] + problem.cost[j] > problem.budget + 1e-9:
                    continue
                y = list(x)
                y[i], y[j] = 0, 1
                o = problem.objective(y)
                if o < cur - 1e-12:
                    x, cur, improved = y, o, True
                    break
            if improved:
                break
        if not improved:
            break
    return x, cur


def deep_maturation(problem, x):
    """Two-bit moves (drop 2 / add 1, drop 1 / add 2) for tight-budget plateaus."""
    ev = problem.evaluator
    x = list(x)
    cur = problem.objective(x)
    improved = True
    while improved:
        improved = False
        sel = [k for k in range(problem.n) if x[k]]
        uns = [k for k in range(problem.n) if not x[k]]
        c0 = ev.total_cost(x)
        moves = []
        for a in range(len(sel)):
            for b in range(a + 1, len(sel)):
                for j in uns:
                    moves.append(((sel[a], sel[b]), (j,)))
        for i in sel:
            for a in range(len(uns)):
                for b in range(a + 1, len(uns)):
                    moves.append(((i,), (uns[a], uns[b])))
        for drop, add in moves:
            c = c0 - sum(problem.cost[k] for k in drop) + sum(problem.cost[k] for k in add)
            if c > problem.budget + 1e-9:
                continue
            y = list(x)
            for k in drop:
                y[k] = 0
            for k in add:
                y[k] = 1
            o = problem.objective(y)
            if o < cur - 1e-12:
                x, cur, improved = y, o, True
                break
    return x, cur


def _suppress(problem, population, fit, rng, crepair, radius=1):
    """aiNet-style network suppression: drop antibodies within `radius` Hamming
    of a better one, refilling with fresh random antibodies."""
    order = sorted(range(len(population)), key=lambda i: fit[i])
    kept, kept_fit = [], []
    for i in order:
        xi = population[i]
        if any(sum(a != b for a, b in zip(xi, xk)) <= radius for xk in kept):
            continue
        kept.append(xi)
        kept_fit.append(fit[i])
    while len(kept) < len(population):
        y = _repair(problem, [1 if rng.random() < 0.3 else 0 for _ in range(problem.n)], crepair)
        kept.append(y)
        kept_fit.append(problem.objective(y))
    return kept, kept_fit


def solve_hybrid_plus(problem, pop=50, gens=200, clones=20, mut=0.05, cx=0.8, tour=3,
                      elite=2, switch=10, ls_every=10, ls_elite=2, seed=0, record=False,
                      ls=True, crepair=True, memory=True, diversity=True,
                      editing_frac=0.2, stagnation=15):
    rng = random.Random(seed)
    n = problem.n

    population = []
    if memory:
        population.append(_repair(problem, solve_greedy_incremental(problem)[0], crepair))
        population.append(_repair(problem, solve_greedy_roi(problem)[0], crepair))
    while len(population) < pop:
        population.append(_repair(problem, [1 if rng.random() < 0.3 else 0 for _ in range(n)], crepair))
    fit = [problem.objective(ind) for ind in population]
    bi = min(range(pop), key=lambda i: fit[i])
    best, best_obj = population[bi][:], fit[bi]
    history = [best_obj]
    since_improve = 0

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
                    pool.append(_repair(problem, _bitflip(population[i], rate, rng), crepair))
            pf = [problem.objective(ind) for ind in pool]
            keep = sorted(range(len(pool)), key=lambda i: pf[i])[:pop]
            population = [pool[i] for i in keep]
            fit = [pf[i] for i in keep]
            if diversity:
                # receptor editing: replace the worst fraction with fresh antibodies
                n_edit = int(editing_frac * pop)
                for i in sorted(range(pop), key=lambda i: fit[i])[pop - n_edit:]:
                    population[i] = _repair(problem, [1 if rng.random() < 0.3 else 0 for _ in range(n)], crepair)
                    fit[i] = problem.objective(population[i])
                population, fit = _suppress(problem, population, fit, rng, crepair)
        else:
            new = elites[:]
            while len(new) < pop:
                c1i = rng.sample(range(pop), tour)
                c2i = rng.sample(range(pop), tour)
                p1 = population[min(c1i, key=lambda i: fit[i])]
                p2 = population[min(c2i, key=lambda i: fit[i])]
                if rng.random() < cx:
                    mask = [rng.random() < 0.5 for _ in range(n)]
                    c1 = [p1[i] if mask[i] else p2[i] for i in range(n)]
                    c2 = [p2[i] if mask[i] else p1[i] for i in range(n)]
                else:
                    c1, c2 = p1[:], p2[:]
                for c in (c1, c2):
                    if len(new) >= pop:
                        break
                    new.append(_repair(problem, _bitflip(c, mut, rng), crepair))
            population = new
            fit = [problem.objective(ind) for ind in population]

        if ls and (g + 1) % ls_every == 0:
            ranked = sorted(range(pop), key=lambda i: fit[i])
            for i in ranked[:ls_elite]:
                population[i], fit[i] = affinity_maturation(problem, population[i])

        gi = min(range(pop), key=lambda i: fit[i])
        if fit[gi] < best_obj - 1e-12:
            best, best_obj = population[gi][:], fit[gi]
            since_improve = 0
        else:
            since_improve += 1
        # stagnation: deep maturation of the best antibody, re-injected as memory
        if ls and since_improve >= stagnation:
            y, oy = deep_maturation(problem, best)
            if oy < best_obj - 1e-12:
                best, best_obj = y, oy
                worst = max(range(pop), key=lambda i: fit[i])
                population[worst], fit[worst] = y[:], oy
            since_improve = 0
        history.append(best_obj)

    if ls:
        best, best_obj = affinity_maturation(problem, best, max_passes=10)
        best, best_obj = deep_maturation(problem, best)
    return (best, best_obj, history) if record else (best, best_obj)


def _surrogates(problem, xs):
    """Surrogate values for many portfolios, batched when the problem supports it."""
    if hasattr(problem, "surrogate_batch"):
        return problem.surrogate_batch(xs)
    return [problem.surrogate(x) for x in xs]


def _rank_by_surrogate(problem, xs):
    """xs sorted by surrogate value (stable: ties keep their order)."""
    vals = _surrogates(problem, xs)
    return [xs[i] for i in sorted(range(len(xs)), key=vals.__getitem__)]


def _repair_cheap(problem, x):
    """Budget and constraint repair driven by problem.surrogate (no true evaluations):
    the same rules as repair_budget/_repair_constraints, with the surrogate deciding."""
    x = list(x)
    ev, s = problem.evaluator, problem.surrogate
    while ev.total_cost(x) > problem.budget + 1e-9:
        sel = [k for k in range(problem.n) if x[k]]
        drops = []
        for k in sel:
            y = list(x)
            y[k] = 0
            drops.append(y)
        vals = _surrogates(problem, [x] + drops)
        ratios = [(v - vals[0]) / max(problem.cost[k], 1e-9) for k, v in zip(sel, vals[1:])]
        x[sel[min(range(len(sel)), key=ratios.__getitem__)]] = 0
    for a, b in problem.exclusions:
        if x[a] and x[b]:
            xa = list(x); xa[a] = 0
            xb = list(x); xb[b] = 0
            x = xa if s(xa) <= s(xb) else xb
    for a, b in problem.prerequisites:
        if x[b] and not x[a]:
            if ev.total_cost(x) + problem.cost[a] <= problem.budget + 1e-9:
                xa = list(x); xa[a] = 1
                xd = list(x); xd[b] = 0
                x = xa if s(xa) <= s(xd) else xd
            else:
                x[b] = 0
    return x


def screened_maturation(problem, x, top_k=8, n_two=500, seed=0):
    """Two-fidelity affinity maturation (needs problem.surrogate).

    Same moves as affinity/deep maturation (flip, swap, then 2-bit moves), but
    each pass ranks every feasible move by the cheap best-path surrogate and
    simulates only the `top_k` most promising; the best improving one is taken.
    2-bit moves are tried (a random sample of `n_two`) only when no 1-bit move
    improves.
    """
    rng = random.Random(seed)
    x = list(x)
    cur = problem.objective(x)

    def best_of(moves):
        c0 = problem.evaluator.total_cost(x)
        ys = []
        for drop, add in moves:
            if c0 - sum(problem.cost[k] for k in drop) + sum(problem.cost[k] for k in add) > problem.budget + 1e-9:
                continue
            y = list(x)
            for k in drop:
                y[k] = 0
            for k in add:
                y[k] = 1
            ys.append(y)
        ys = _rank_by_surrogate(problem, ys)
        found = None
        for y in ys[:top_k]:
            o = problem.objective(y)
            if o < cur - 1e-12 and (found is None or o < found[1]):
                found = (y, o)
        return found

    while True:
        sel = [k for k in range(problem.n) if x[k]]
        uns = [k for k in range(problem.n) if not x[k]]
        found = best_of([((k,), ()) for k in sel] + [((), (k,)) for k in uns]
                        + [((i,), (j,)) for i in sel for j in uns])
        if found is None:
            two = ([((sel[a], sel[b]), (j,)) for a in range(len(sel)) for b in range(a + 1, len(sel)) for j in uns]
                   + [((i,), (uns[a], uns[b])) for i in sel for a in range(len(uns)) for b in range(a + 1, len(uns))])
            found = best_of(rng.sample(two, n_two) if len(two) > n_two else two)
        if found is None:
            return x, cur
        x, cur = found


def solve_clonal_memory(problem, n_mem=4, kick=(2, 4), radius=2, cx=0.2, diversity=True,
                        seed=0, max_iter=10**9, seeds=(), mature=None, n_clones=10):
    """AIS-GA+ (memory): clonal selection on a small repertoire of memory cells.

    For black-box objectives where a random population wastes evaluations, the
    immune search works directly on matured memory cells (CLONALG):

      clonal expansion   cells are cloned with probability proportional to
                         their affinity rank;
      hypermutation      a clone gets a random kick of a few bits, larger for
                         worse cells (inversely proportional to affinity), or,
                         with probability `cx`, uniform crossover with another
                         cell (the GA operator of the hybrid);
      maturation         the clone is repaired and matured with the same
                         affinity/deep maturation as AIS-GA+, and replaces its
                         parent only if it improves it;
      suppression        (diversity) aiNet network suppression: of two cells
                         within `radius` Hamming of each other the worse is
                         removed and replaced by receptor editing (a fresh
                         random antibody, matured).

    The first cell is the Greedy+LS antibody (immune memory seeding). With
    n_mem=1 and cx=0 this reduces to iterated local search. The search runs
    until the evaluation budget of the problem is exhausted or `max_iter`.

    Two-fidelity mode (`mature` given, e.g. screened_maturation, and a problem
    with a `surrogate`): memory is also seeded with `seeds` (e.g. the best-path
    MILP optimum), and clonal expansion produces `n_clones` hypermutated clones
    whose affinity is first estimated with the surrogate; only the most
    promising clone is matured on the true objective.
    """
    from agcm.solvers.heuristics import solve_greedy_incremental, solve_greedy_ls
    rng = random.Random(seed)
    n = problem.n
    two_fidelity = mature is not None

    if two_fidelity:
        inner = mature

        def mature(y):
            return inner(_repair(problem, y, True))
    else:
        def mature(y):
            y, _ = affinity_maturation(problem, _repair(problem, y, True))
            return deep_maturation(problem, y)

    def edit():
        return mature([1 if rng.random() < 0.3 else 0 for _ in range(n)])

    if two_fidelity:
        cells = [mature(solve_greedy_incremental(problem)[0])] + [mature(list(s)) for s in seeds]
    else:
        cells = [solve_greedy_ls(problem)]
    while len(cells) < n_mem:
        cells.append(edit())

    for _ in range(max_iter):
        cells.sort(key=lambda c: c[1])
        i = rng.choices(range(len(cells)), weights=[1.0 / (r + 1) for r in range(len(cells))])[0]
        x, ox = cells[i]
        if len(cells) > 1 and rng.random() < cx:
            p = cells[rng.choice([j for j in range(len(cells)) if j != i])][0]
            child = [x[k] if rng.random() < 0.5 else p[k] for k in range(n)]
        else:
            def clone():
                c = list(x)
                for k in rng.sample(range(n), min(n, rng.randint(*kick) + i)):
                    c[k] ^= 1
                return c
            if two_fidelity:
                child = _rank_by_surrogate(problem, [_repair_cheap(problem, clone()) for _ in range(n_clones)])[0]
            else:
                child = clone()
        y, oy = mature(child)
        if oy < ox - 1e-12:
            cells[i] = (y, oy)
        if diversity:
            cells.sort(key=lambda c: c[1])
            kept = []
            for c in cells:
                if any(sum(a != b for a, b in zip(c[0], k[0])) <= radius for k in kept):
                    continue
                kept.append(c)
            while len(kept) < n_mem:
                kept.append(edit())
            cells = kept
    best = min(cells, key=lambda c: c[1])
    return best[0], best[1]


def solve_budget_front(problems, seed=0, seeds=None, kick=(2, 4), p_transfer=0.5, n_clones=10,
                       screened=True, stall=20000):
    """AIS-GA+ front: one memory cell per budget level, sharing what they learn.

    `problems` are SimulatedProblems of the same instance at increasing budgets
    sharing one evaluation pool. Each level keeps a memory cell; a clone for
    level k comes either from its own cell (hypermutation) or, with probability
    `p_transfer`, from a neighbouring level's cell (k-1 or k+1), cut down or
    grown to level k's budget by maturation: good defences at nearby budgets
    share most of their controls, so one population transfers that structure
    across the whole risk-cost front. Clones are screened on the surrogate and
    matured with screened_maturation, or with the full affinity/deep maturation
    when `screened` is False. Runs until the shared budget is exhausted;
    each problem keeps its own best (problem.best).
    """
    from agcm.solvers.heuristics import solve_greedy_incremental
    rng = random.Random(seed)
    n, L = problems[0].n, len(problems)
    seeds = seeds or [None] * L

    def mature(k, y):
        y = _repair_cheap(problems[k], y)
        if screened:
            return screened_maturation(problems[k], y, seed=rng.randrange(10**9))
        y, _ = affinity_maturation(problems[k], _repair(problems[k], y, True))
        return deep_maturation(problems[k], y)

    cells = []
    for k, p in enumerate(problems):
        starts = [solve_greedy_incremental(p)[0]] + ([list(seeds[k])] if seeds[k] is not None else [])
        # unmatured start: maturation happens in the loop, spread over all levels
        fitted = [_repair(p, y, True) for y in starts]
        cells.append(min(((y, p.objective(y)) for y in fitted), key=lambda c: c[1]))

    pool, seen, idle = problems[0].pool, problems[0].pool.n, 0
    while idle < stall:
        # safeguard: stop if no new portfolio has been evaluated for `stall`
        # iterations (everything cached), instead of looping forever
        idle = idle + 1 if pool.n == seen else 0
        seen = pool.n
        k = rng.randrange(L)
        x, ox = cells[k]
        nb = [j for j in (k - 1, k + 1) if 0 <= j < L]
        if nb and rng.random() < p_transfer:
            # transfer: the neighbour's cell, fitted to this level once, then hypermutated
            base = _repair_cheap(problems[k], cells[rng.choice(nb)][0])
        else:
            base = x
        # the unmutated base competes with n_clones - 1 hypermutated clones; with
        # a single clone (no surrogate screening) that clone is always mutated
        clones = [list(base)] if n_clones > 1 else []
        while len(clones) < n_clones:
            c = list(base)
            for i in rng.sample(range(n), rng.randint(*kick)):
                c[i] ^= 1
            clones.append(c)
        child = _rank_by_surrogate(problems[k], [_repair_cheap(problems[k], c) for c in clones])[0]
        y, oy = mature(k, child)
        if oy < ox - 1e-12:
            cells[k] = (y, oy)
