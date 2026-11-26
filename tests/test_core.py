"""Core invariants: graph, evaluator vs brute force, MILP vs brute force, solvers."""

import itertools
import math
import random

import numpy as np
import pytest

from agcm import graph as G
from agcm.compile_graph import scenario_graph
from agcm.countermeasures import build_catalog, select_relevant
from agcm.evaluate import Evaluator
from agcm.profiles import sample_profile
from agcm.simulation.montecarlo import Simulator
from agcm.solvers.exact import solve_exact
from agcm.solvers.heuristics import Problem, run_solver, SOLVERS


def brute_distances(graph, L):
    d = {f: math.inf for f in graph.facts}
    for f in graph.initial:
        d[f] = 0.0
    for _ in range(len(graph.facts) + 2):
        for j, s in enumerate(graph.steps):
            if all(d[p] < math.inf for p in s.pre):
                cand = sum(d[p] for p in s.pre) + L[j]
                if cand < d[s.post]:
                    d[s.post] = cand
    return d


@pytest.mark.parametrize("seed", range(20))
def test_evaluator_matches_bruteforce(seed):
    g = G.random_layered(random.Random(seed).randint(2, 6),
                         random.Random(seed).randint(2, 5), seed=seed, and_prob=0.45)
    ev = Evaluator(g, [])
    ref = brute_distances(g, ev.base_len)
    got = ev.fact_distances([0] * 0)
    for f in g.facts:
        a = min(ref[f], 1e18)
        b = min(got[ev.fidx[f]], 1e18)
        assert abs(a - b) < 1e-6


def test_graph_roundtrip():
    g = G.random_layered(5, 4, seed=1)
    assert G.from_dict(G.to_dict(g)).summary() == g.summary()


def test_graph_validation_rejects_bad():
    with pytest.raises(ValueError):
        G.Graph(["a"], [G.Step("s", ["a"], "missing", 0.5)], ["a"], {})


def test_risk_monotone_in_coverage():
    g = scenario_graph("S", seed=1)
    cat = select_relevant(build_catalog(), g)
    ev = Evaluator(g, cat)
    base = ev.risk([0] * len(cat))
    full = ev.risk([1] * len(cat))
    assert full <= base + 1e-12
    assert base > full  # non-trivial instance


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_milp_matches_bruteforce(seed):
    g = scenario_graph("S", seed=seed)
    cat = select_relevant(build_catalog(), g)
    ev = Evaluator(g, cat)
    n = len(cat)
    prof = sample_profile(cat, seed, 0.15)
    p = Problem(ev, budget=ev.budget_from_fraction(0.15),
                prerequisites=prof.prerequisites, exclusions=prof.exclusions)
    feasible = [list(c) for c in itertools.product([0, 1], repeat=n)
                if ev.total_cost(list(c)) <= p.budget + 1e-9]
    true_opt = min(p.objective(x) for x in feasible)
    xe, re, st = solve_exact(p, k_break=24)
    assert xe is not None
    assert abs(p.objective(xe) - true_opt) <= 1e-4 + 1e-3 * abs(true_opt)


def test_greedy_can_be_suboptimal():
    """At tight budget + constraints, Greedy is strictly above the optimum somewhere."""
    worst = 0.0
    for seed in range(6):
        g = scenario_graph("S", seed=seed)
        cat = select_relevant(build_catalog(), g)
        ev = Evaluator(g, cat)
        # explicit tight structural constraints (as in the paper's stress regime)
        p = Problem(ev, budget=ev.budget_from_fraction(0.12),
                    prerequisites=[(0, 5), (2, 7)], exclusions=[(1, 9)])
        xe, _, _ = solve_exact(p, k_break=24)
        rg = run_solver("Greedy Incremental", p, seed=seed)
        worst = max(worst, rg["obj"] - p.objective(xe))
    assert worst > 1e-3


def test_all_solvers_feasible():
    g = scenario_graph("S", seed=1)
    cat = select_relevant(build_catalog(), g)
    ev = Evaluator(g, cat)
    p = Problem(ev, budget=ev.budget_from_fraction(0.2))
    for name in SOLVERS:
        r = run_solver(name, p, seed=1)
        assert r["cost"] <= p.budget + 1e-6


def test_simulator_dynamic_range():
    g = scenario_graph("S", seed=1)
    cat = select_relevant(build_catalog(), g)
    sim = Simulator(g, cat)
    no_def = sim.run([0] * len(cat), n_runs=200, seed=1).sim_risk
    all_def = sim.run([1] * len(cat), n_runs=200, seed=1).sim_risk
    assert no_def > all_def
    assert no_def > 0.0


def test_simulator_correlates_with_prediction():
    g = scenario_graph("M", seed=3)
    cat = select_relevant(build_catalog(), g)
    ev = Evaluator(g, cat)
    sim = Simulator(g, cat, detection=False)
    rng = random.Random(0)
    p = Problem(ev, budget=ev.budget_from_fraction(0.3))
    pred, simr = [], []
    for _ in range(30):
        x = p.repair_budget([1 if rng.random() < rng.uniform(0, 0.7) else 0 for _ in range(len(cat))])
        pred.append(ev.risk(x))
        simr.append(sim.run(x, n_runs=200, seed=7).sim_risk)
    from scipy.stats import spearmanr
    assert spearmanr(pred, simr).correlation > 0.6
