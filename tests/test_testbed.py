"""Testbed pipeline: lab -> model, isolation of the generated lab, plans, results (all offline)."""

import copy
import json

import pytest

from testbed.compose import IsolationError, check_isolation, generate
from testbed.deploy import action, allowed_flows, plan, ruleset
from testbed.lab import build_problem, build_scenario, example_scan, load_lab
from testbed.plan import run
from testbed.results import report


@pytest.fixture(scope="module")
def lab():
    return load_lab()


@pytest.fixture(scope="module")
def problem(lab):
    return build_problem(build_scenario(lab, example_scan(lab), "example"), budget_frac=0.15)


def test_lab_compiles_to_the_model(lab, problem):
    sc = build_scenario(lab, example_scan(lab), "example")
    assert len(sc.hosts) == len(lab["hosts"]) and sc.meta["scan"] == "example"
    assert problem.n > 0 and len(problem.evaluator.graph.steps) > 0
    assert all(c.zones for c in problem.evaluator.catalog)          # per-zone deployment


def test_unknown_scan_entries_are_rejected(lab):
    with pytest.raises(ValueError):
        build_scenario(lab, {"not-a-host": ["CVE-2021-44228"]})
    with pytest.raises(ValueError):
        build_scenario(lab, {lab["hosts"][0]["name"]: ["CVE-0000-0000"]})


def test_generated_lab_is_isolated(lab):
    compose = generate(lab)
    assert all(n["internal"] for n in compose["networks"].values())
    for name, svc in compose["services"].items():
        assert "ports" not in svc and not svc.get("privileged")


@pytest.mark.parametrize("breach", [
    lambda c: c["networks"]["lab"].update(internal=False),
    lambda c: c["services"]["web_server-0"].update(ports=["8080:80"]),
    lambda c: c["services"]["web_server-0"].update(network_mode="host"),
    lambda c: c["services"]["web_server-0"].update(privileged=True),
    # NET_ADMIN is now allowed, but any other capability is still a breach.
    lambda c: c["services"]["web_server-0"].update(cap_add=["SYS_ADMIN"]),
    lambda c: c["services"]["web_server-0"]["networks"].update(outside={}),
    # A sidecar may share a lab service's stack, but not an outside container.
    lambda c: c["services"]["web_server-0-route"].update(network_mode="service:not_a_lab_service"),
    lambda c: c["services"]["web_server-0-route"].update(network_mode="container:something"),
])
def test_isolation_breaches_are_refused(lab, breach):
    compose = copy.deepcopy(generate(lab))
    breach(compose)
    with pytest.raises(IsolationError):
        check_isolation(compose)


def test_net_admin_and_route_sidecars_are_allowed(lab):
    # The generated lab uses NET_ADMIN (router) and service-scoped network_mode
    # (route sidecars); it must pass isolation as-is.
    compose = generate(lab)
    check_isolation(compose)
    assert compose["services"]["web_server-0-route"]["network_mode"] == "service:web_server-0"
    assert compose["services"]["web_server-0-route"]["cap_add"] == ["NET_ADMIN"]


def test_every_control_maps_to_a_zoned_action(problem):
    for cm in problem.evaluator.catalog:
        a = action(cm)
        assert a["zone"] in cm.zones and a["kind"]


def test_ruleset_default_drop_and_segmentation(lab):
    base = ruleset(lab)
    assert "policy drop" in base
    assert base.count(" accept  #") == len(allowed_flows(lab))
    seg = allowed_flows(lab, segmented=("data",))
    assert all(src in ("data", "mgmt") for src, dst in seg if dst == "data")
    assert ("mgmt", "data") in seg and ("servers", "data") not in seg


def test_plan_end_to_end(lab, tmp_path):
    meta = run(lab, example_scan(lab), "example", (0.08, 0.15), ["milp", "ils", "ais"], 300, tmp_path)
    assert len(meta["plans"]) == 6
    p = json.loads(open(meta["plans"][-1]["plan"]).read())
    assert p["prediction"]["sim_compromise"] >= 0 and p["firewall"].startswith("flush ruleset")
    check_isolation(generate(lab, p))                     # the deployed lab stays isolated


def test_results_report(problem, lab):
    targets = {"database-0": 1.0, "domain_controller-0": 1.0}
    index = {"lab": lab["name"], "scan": "example", "targets": targets,
             "none": {"sim_compromise": 1.8},
             "plans": [{"method": m, "budget_frac": 0.15, "sim_compromise": s}
                       for m, s in (("milp", 0.9), ("ils", 0.5), ("ais", 0.4))]}
    runs = {("none", 0.0): [{"compromised": ["database-0", "domain_controller-0"]}] * 5,
            ("milp", 0.15): [{"compromised": ["database-0"]}, {"compromised": []}] * 5,
            ("ils", 0.15): [{"compromised": []}] * 9 + [{"compromised": ["database-0"]}],
            ("ais", 0.15): [{"compromised": []}] * 10}
    rep = report(index, runs)
    assert rep["plans"]["none@0.0"]["compromise"] == 2.0
    assert rep["plans"]["milp@0.15"]["compromise"] == 0.5
    assert rep["rank_agreement"]["spearman"] == pytest.approx(1.0)
    assert rep["vs_milp"]["ais@0.15"]["diff"] < 0



def test_emulate_reaches_and_segmentation_blocks(lab, monkeypatch):
    from testbed.hooks import emulate as em
    from testbed import deploy

    monkeypatch.setattr(em, "agent", lambda project: "AGENT")
    monkeypatch.setattr(em, "monitored", lambda project, host: False)
    monkeypatch.setattr(em, "port_open", lambda cid, addr, port: True)
    sure = {"p_exploit": 1.0, "p_detect": 0.0, "avoid_monitored": False, "skip_monitored": 0.0}

    open_comp, _ = em.emulate("p", lab, seed=3, attacker=sure)
    # both crown jewels fall when every reachable exploit succeeds
    assert "database-0" in open_comp and "management_server-0" in open_comp
    # workstations expose no vulnerable service, so they never fall
    assert not any(h.startswith("workstation") for h in open_comp)

    # with no reachable flow at all the attacker stays in its own zone
    monkeypatch.setattr(em, "allowed_flows", lambda lab, segmented=(): [])
    seg_comp, _ = em.emulate("p", lab, seed=3, attacker=sure)
    assert seg_comp == []                    # nothing reachable from the adversary zone


def test_lab_catalog_is_enforceable(lab):
    # the lab only plans controls it can deploy (no Evict/Restore/Model/Deceive)
    from testbed.lab import build_problem, build_scenario, example_scan, LAB_TACTICS
    from testbed.deploy import action
    p = build_problem(build_scenario(lab, example_scan(lab), "example"), budget_frac=0.15)
    assert p.evaluator.catalog
    assert {c.tactic for c in p.evaluator.catalog} <= set(LAB_TACTICS)
    assert {action(c)["kind"] for c in p.evaluator.catalog} <= {"segment", "harden", "filter", "monitor"}
