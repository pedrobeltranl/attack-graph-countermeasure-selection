"""
Optimize the lab network and write one deployment plan per (method, budget level).

Methods, as in the campaign: the best-path MILP optimum per level ("milp"),
plain ILS per level ("ils", ILS front) and AIS-GA+ front ("ais"), the last two
on the simulated multi-path risk with one shared evaluation budget. Each plan
also stores the simulator's prediction for that portfolio (held-out draws), so
testbed.results can compare prediction and emulation.

    python -m testbed.plan --out testbed/out                     # example scan
    python -m testbed.plan --scan scan.csv --out testbed/out     # real scan of the lab
"""

import argparse
import json
from pathlib import Path

from agcm.simulation.montecarlo import CommonRandomSimulator
from agcm.solvers.exact import solve_certified
from agcm.solvers.sim_objective import solve_front
from testbed.deploy import plan, write
from testbed.lab import LAB, build_problem, build_scenario, example_scan, load_lab, load_scan

LEVELS = (0.08, 0.15, 0.25)
FRONT_METHOD = {"ils": "ILS front", "ais": "AIS-GA+ front"}


def prediction(sim, x):
    o = sim.outcomes(x)
    return {"sim_compromise": float(o.mean()), "sim_se": float(o.std() / len(o) ** 0.5)}


def run(lab, scan, scan_kind, levels, methods, evals, out, seed=0, n_clones=10):
    scenario = build_scenario(lab, scan, scan_kind)
    problem = build_problem(scenario, budget_frac=levels[0])
    ev = problem.evaluator
    held = CommonRandomSimulator(ev.graph, ev.catalog, n_runs=10000, seed=202)
    milps = []
    for f in levels:
        problem.budget = ev.budget_from_fraction(f)
        # A good deployable plan is enough for the lab (the paper's certified
        # bounds come from the campaign, not here); cap each level so the fine
        # low-budget levels, where the MILP gap is slow to close, don't run for
        # an hour each.
        # bigger labs need a longer cap: on the 42-host topology the graph is an
        # order of magnitude larger and 300 s leaves a visible gap
        milps.append(solve_certified(problem, time_limit=300 if len(lab["hosts"]) <= 20 else 900)["x"])
    portfolios = {}
    if "milp" in methods:
        portfolios["milp"] = milps
    for m in methods:
        if m in FRONT_METHOD:
            opt = CommonRandomSimulator(ev.graph, ev.catalog, n_runs=2000, seed=101)
            kw = {"n_clones": n_clones} if m == "ais" else None
            # Equal evaluation budget for every method (a fair comparison, as in
            # the campaign). `evals` is kept small for the lab so the AIS front's
            # per-iteration growth on this small instance stays bounded.
            portfolios[m] = [x for x, _ in solve_front(FRONT_METHOD[m], problem, list(levels), opt, evals,
                                                       seed=seed, milp_xs=milps, front_kwargs=kw)]
    index = []
    for m, xs in portfolios.items():
        for f, x in zip(levels, xs):
            problem.budget = ev.budget_from_fraction(f)
            p = plan(problem, x, m, f, lab, prediction(held, x))
            path = Path(out) / m / f"{f:.2f}.json"
            write(p, path)
            index.append({"method": m, "budget_frac": f, "plan": str(path), **p["prediction"]})
    meta = {"lab": lab["name"], "scan": scan_kind, "scenario": scenario.meta, "levels": list(levels),
            "evals": evals, "n_clones": n_clones, "none": prediction(held, [0] * problem.n),
            "targets": {h.name: h.value for h in scenario.hosts if h.value > 0}, "plans": index}
    (Path(out) / "index.json").write_text(json.dumps(meta, indent=2))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", default=str(LAB))
    ap.add_argument("--scan", default=None, help="CSV host,cve from a scan of the running lab")
    ap.add_argument("--levels", type=float, nargs="+", default=list(LEVELS))
    ap.add_argument("--methods", nargs="+", default=["milp", "ils", "ais"], choices=["milp", "ils", "ais"])
    ap.add_argument("--evals", type=int, default=100000)
    ap.add_argument("--n-clones", type=int, default=10, help="AIS-GA+ front clones (1 = no screening)")
    ap.add_argument("--out", default="testbed/out")
    args = ap.parse_args()
    lab = load_lab(args.lab)
    scan, kind = (load_scan(args.scan), "scan") if args.scan else (example_scan(lab), "example")
    meta = run(lab, scan, kind, args.levels, args.methods, args.evals, args.out, n_clones=args.n_clones)
    for e in meta["plans"]:
        print(f"{e['method']:5s} {e['budget_frac']:.2f}  predicted compromise {e['sim_compromise']:.3f}"
              f"  -> {e['plan']}")


if __name__ == "__main__":
    main()
