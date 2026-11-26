"""Campaign wiring: instance specs build, tasks enumerate/dedupe, bounds are valid."""

import json

import pytest

from campaign.config import experiments
from campaign.instances import PERTURBATIONS, build, instance_id, penalty_for
from campaign.run import _enumerate_tasks, execute, task_key


@pytest.mark.parametrize("spec", [
    {"kind": "complex", "level": 0.75, "seed": 100},
    {"kind": "complex", "level": 1.0, "seed": 101, "perturb": "eff_low"},
    {"kind": "real", "size": "S", "seed": 400, "budget_frac": 0.12},
    {"kind": "real", "size": "S", "seed": 401, "budget_frac": 0.15, "profile": "grounded"},
    {"kind": "real", "size": "S", "seed": 402, "budget_frac": 0.15, "perturb": "ac_low"},
])
def test_build_instance(spec):
    p, meta = build(spec)
    assert p.n > 0 and p.budget > 0
    assert p.lam_pre == p.lam_exc == meta["penalty"]
    assert meta["id"] == instance_id(spec)


def test_penalty_dominates_violation():
    """A constraint violation must never be cheaper than the whole risk range."""
    p, _ = build({"kind": "real", "size": "S", "seed": 400, "budget_frac": 0.12})
    worst = p.evaluator.risk([0] * p.n)
    assert p.lam_pre >= worst


def test_perturbations_change_the_instance():
    base, _ = build({"kind": "real", "size": "S", "seed": 400, "budget_frac": 0.15})
    low, _ = build({"kind": "real", "size": "S", "seed": 400, "budget_frac": 0.15, "perturb": "eff_low"})
    assert [c.eff for c in low.evaluator.catalog] != [c.eff for c in base.evaluator.catalog]
    assert set(PERTURBATIONS) >= {"nominal", "eff_low", "ac_high"}


def test_task_enumeration_is_unique_and_complete():
    exps = experiments("smoke")
    tasks = _enumerate_tasks(exps)
    keys = [task_key(t) for t in tasks]
    assert len(keys) == len(set(keys)), "duplicate task keys"
    assert {t["exp"] for t in tasks} == set(exps)
    for exp, cfg in exps.items():
        kinds = {t["kind"] for t in tasks if t["exp"] == exp}
        if cfg.get("reference"):
            assert "reference" in kinds
        if cfg.get("validate"):
            assert "validate" in kinds


def test_shards_partition_tasks():
    tasks = _enumerate_tasks(experiments("smoke"))
    shards = [[t for i, t in enumerate(tasks) if i % 3 == s] for s in range(3)]
    assert sum(len(s) for s in shards) == len(tasks)
    assert {task_key(t) for s in shards for t in s} == {task_key(t) for t in tasks}


def test_execute_solve_and_reference_roundtrip():
    spec = {"kind": "complex", "level": 0.5, "seed": 100}
    solve = execute({"exp": "T", "kind": "solve", "method": "Hybrid AIS-GA+", "run": 0,
                     "instance_id": instance_id(spec), "spec": spec,
                     "params": {"record": True, "equal_compute": True}})
    assert solve["ok"], solve.get("error")
    assert solve["result"]["evals"] > 0 and "history" in solve["result"]
    assert "ga_equal_evals_obj" in solve["result"]
    json.dumps(solve)  # must be serialisable for the jsonl log

    ref = execute({"exp": "T", "kind": "reference", "method": "-", "run": 0,
                   "instance_id": instance_id(spec), "spec": spec,
                   "params": {"time_limit": 60}})
    assert ref["ok"], ref.get("error")
    lb, ub = ref["result"]["lb"], ref["result"]["ub"]
    assert lb is not None and ub is not None and lb <= ub + 1e-9
    # the heuristic solution cannot beat the certified lower bound
    assert solve["result"]["obj"] >= lb - 1e-9


def test_execute_reports_failures_without_raising():
    bad = execute({"exp": "T", "kind": "solve", "method": "NoSuchSolver", "run": 0,
                   "instance_id": "x", "spec": {"kind": "complex", "level": 0.5, "seed": 100},
                   "params": {}})
    assert bad["ok"] is False and "error" in bad
