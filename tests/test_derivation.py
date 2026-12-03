"""
Semantics of the best-path recurrence (Equation 4) on hand-built AND/OR graphs,
checked against exhaustive enumeration of every step outcome.

- With disjoint sub-derivations the recurrence equals the exact probability of
  the best derivation.
- When two preconditions of an AND step share an earlier step, the recurrence
  counts that step twice (the documented underestimation of Section 4.2).
"""
import itertools
import math

from agcm import graph as G
from agcm.evaluate import Evaluator


def reach_prob(graph, target):
    """Exact probability that `target` is derived, enumerating all step outcomes."""
    steps = graph.steps
    total = 0.0
    for outcome in itertools.product([0, 1], repeat=len(steps)):
        w = math.prod(s.p if o else 1 - s.p for s, o in zip(steps, outcome))
        have = set(graph.initial)
        grown = True
        while grown:
            grown = False
            for s, o in zip(steps, outcome):
                if o and s.post not in have and all(q in have for q in s.pre):
                    have.add(s.post)
                    grown = True
        total += w * (target in have)
    return total


def best_path(graph):
    return Evaluator(graph, []).risk([])


def make(steps, targets):
    facts = sorted({"s"} | {f for st in steps for f in [*st.pre, st.post]})
    return G.Graph(facts=facts, steps=steps, initial=["s"], targets=targets)


def test_single_chain_is_exact():
    g = make([G.Step("a", ["s"], "a", 0.5), G.Step("b", ["a"], "b", 0.4)], {"b": 1.0})
    assert math.isclose(best_path(g), 0.2)
    assert math.isclose(reach_prob(g, "b"), 0.2)


def test_disjoint_and_is_exact():
    # t needs a AND b, reached through different steps
    g = make([G.Step("a", ["s"], "a", 0.5), G.Step("b", ["s"], "b", 0.5),
              G.Step("t", ["a", "b"], "t", 0.5)], {"t": 1.0})
    assert math.isclose(best_path(g), 0.125)
    assert math.isclose(reach_prob(g, "t"), 0.125)


def test_shared_prerequisite_is_counted_twice():
    # A -> a; B needs a -> b; C needs a AND b -> t: step A is shared
    g = make([G.Step("A", ["s"], "a", 0.5), G.Step("B", ["a"], "b", 0.5),
              G.Step("C", ["a", "b"], "t", 0.5)], {"t": 1.0})
    assert math.isclose(reach_prob(g, "t"), 0.125)
    assert math.isclose(best_path(g), 0.0625)     # documented underestimation


def test_or_takes_the_most_probable_route():
    # two parallel routes: best path counts the best one, exact counts at least one
    g = make([G.Step("r1", ["s"], "t", 0.2), G.Step("r2", ["s"], "t", 0.2)], {"t": 1.0})
    assert math.isclose(best_path(g), 0.2)
    assert math.isclose(reach_prob(g, "t"), 0.36)
