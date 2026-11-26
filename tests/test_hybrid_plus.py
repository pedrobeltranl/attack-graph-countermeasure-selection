"""Hybrid AIS-GA+ invariants: feasibility, never worse than its memory seed, ablation hooks."""

import pytest

from agcm.complexity import make_complex_instance
from agcm.solvers.heuristics import run_solver
from agcm.solvers.hybrid_plus import affinity_maturation, deep_maturation, solve_hybrid_plus


@pytest.mark.parametrize("level", [0.0, 0.5, 1.0])
def test_hybrid_plus_feasible(level):
    _, _, p, _ = make_complex_instance(level, seed=3)
    r = run_solver("Hybrid AIS-GA+", p, seed=3)
    assert r["cost"] <= p.budget + 1e-6


def test_hybrid_plus_not_worse_than_greedy():
    # memory seeding includes the greedy solution, so the result can only be as good or better
    for seed in range(3):
        _, _, p, _ = make_complex_instance(0.75, seed=seed)
        g = run_solver("Greedy Incremental", p)
        h = run_solver("Hybrid AIS-GA+", p, seed=seed)
        assert h["obj"] <= g["obj"] + 1e-9


def test_local_search_monotone():
    _, _, p, _ = make_complex_instance(0.75, seed=1)
    x0 = run_solver("Greedy Incremental", p)["x"]
    o0 = p.objective(x0)
    x1, o1 = affinity_maturation(p, x0)
    x2, o2 = deep_maturation(p, x1)
    assert o1 <= o0 + 1e-12 and o2 <= o1 + 1e-12
    assert p.evaluator.total_cost(x2) <= p.budget + 1e-6


@pytest.mark.parametrize("name", ["AIS-GA+ -ls", "AIS-GA+ -crepair", "AIS-GA+ -memory", "AIS-GA+ -diversity"])
def test_ablations_run(name):
    _, _, p, _ = make_complex_instance(0.5, seed=2)
    r = run_solver(name, p, seed=2)
    assert r["cost"] <= p.budget + 1e-6
