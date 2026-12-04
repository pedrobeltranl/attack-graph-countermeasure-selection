"""
The certified lower bound of the MILP remains valid when true distances exceed
the cap d_max or a target is unreachable (Section 4.3): lb <= exact optimum <= ub.
"""
import itertools
import math

from agcm import graph as G
from agcm.countermeasures import Countermeasure
from agcm.evaluate import Evaluator
from agcm.solvers.exact import solve_certified
from agcm.solvers.heuristics import Problem


def make(steps, targets):
    facts = sorted({"s"} | {f for st in steps for f in [*st.pre, st.post]} | set(targets))
    return G.Graph(facts=facts, steps=steps, initial=["s"], targets=targets)


def exact_optimum(problem):
    best = math.inf
    for x in itertools.product([0, 1], repeat=problem.n):
        x = list(x)
        if problem.evaluator.total_cost(x) <= problem.budget + 1e-12:
            best = min(best, problem.evaluator.risk(x))
    return best


def check(graph, catalog, budget_frac, d_max):
    ev = Evaluator(graph, catalog)
    p = Problem(ev, budget=ev.budget_from_fraction(budget_frac))
    out = solve_certified(p, d_max=d_max, n_tangents=64, time_limit=60)
    opt = exact_optimum(p)
    assert out["lb"] is not None and out["ub"] is not None
    assert out["lb"] <= opt + 1e-12 <= out["ub"] + 2e-12
    return out, opt


def test_long_distance_beyond_cap():
    # true distance -ln(1e-3)*2 ~ 13.8 > d_max = 5: the raw bound may overshoot, the corrected one may not
    steps = [G.Step("a", ["s"], "a", 1e-3, tags=("T1",)), G.Step("b", ["a"], "t", 1e-3, tags=("T2",))]
    cat = [Countermeasure("c1", "c1", "Harden", 1.0, 0.5, tags=("T1",))]
    out, opt = check(make(steps, {"t": 1.0}), cat, 0.0, d_max=5.0)
    assert out["lb_milp"] > opt            # the cap alone would not certify
    assert out["lb"] <= opt


def test_unreachable_target():
    steps = [G.Step("a", ["s"], "a", 0.5, tags=("T1",))]
    cat = [Countermeasure("c1", "c1", "Harden", 1.0, 0.5, tags=("T1",))]
    check(make(steps, {"a": 1.0, "u": 1.0}), cat, 1.0, d_max=30.0)


def test_short_distances_unchanged():
    steps = [G.Step("a", ["s"], "t", 0.5, tags=("T1",)), G.Step("b", ["s"], "t", 0.4, tags=("T2",))]
    cat = [Countermeasure("c1", "c1", "Harden", 1.0, 0.7, tags=("T1",)),
           Countermeasure("c2", "c2", "Harden", 1.0, 0.7, tags=("T2",))]
    out, opt = check(make(steps, {"t": 1.0}), cat, 0.5, d_max=30.0)
    assert abs(out["lb"] - out["lb_milp"]) < 1e-12
