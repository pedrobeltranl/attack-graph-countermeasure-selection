"""
Do the E10 / E12 conclusions depend on the attacker we optimized against?

Re-scores the portfolios already found in E10 (one per task) or E12 (one per
budget level; a method's score is the mean over its levels, as in E12) with no
re-optimization, under attackers that differ from the exhaustive one every
method optimized against:

  perturbed  exhaustive attacker, but every step success probability multiplied
             by log-normal noise (sigma 0.25): the modeled CVSS/EPSS weights are
             only estimates;
  bounded    small effort budget (10% of the steps), picking frontier steps with
             probability ~ p^3: a noisy-rational attacker with partial knowledge;
  detection  exhaustive attacker who is stopped when a Detect/Isolate/Evict
             control covering the attempted step fires.

Each stochastic method is summarised per instance by the median of its runs,
as in analyze.py; paired Wilcoxon tests with Holm correction.

Usage:
    python -m campaign.reeval --workers 31                 # E10, all three attackers
    python -m campaign.reeval --exp E12 --workers 31       # E12 fronts, perturbed + detection
"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np

from campaign.analyze import TIE, holm

RESULTS = Path(__file__).resolve().parent / "results" / "full"
MILP = "MILP (best-path)"
SETUP = {"E10": {"proposed": "Hybrid AIS-GA+", "attackers": ("perturbed", "bounded", "detection")},
         "E12": {"proposed": "AIS-GA+ front", "attackers": ("perturbed", "detection")}}
SPEC_KEYS = ("kind", "size", "seed", "budget_frac", "profile", "deploy", "n_pre", "n_exc", "perturb")


def score(args):
    """All attackers' scores for every portfolio of one instance."""
    import random
    from campaign.instances import build
    from agcm.simulation.montecarlo import BoundedSimulator, CommonRandomSimulator, Simulator
    iid, spec, portfolios, attackers = args
    problem, _ = build(spec)
    ev = problem.evaluator
    pert = CommonRandomSimulator(ev.graph, ev.catalog, n_runs=10000, seed=303)
    rng = random.Random(spec["seed"])
    pert.base.base_p = [min(1.0, p * float(np.exp(rng.gauss(0.0, 0.25)))) for p in pert.base.base_p]
    bounded = BoundedSimulator(ev.graph, ev.catalog, effort_budget=max(10, len(ev.graph.steps) // 10))
    detect = Simulator(ev.graph, ev.catalog, detection=True)
    score_one = {"perturbed": lambda x: pert.run(x),
                 "bounded": lambda x: bounded.run(x, n_runs=2000, seed=404).sim_risk,
                 "detection": lambda x: detect.run(x, n_runs=2000, seed=505).sim_risk}
    out = []
    for method, run, xs in portfolios:          # xs: one portfolio, or one per budget level
        out.append({"instance_id": iid, "method": method, "run": run,
                    **{a: float(np.mean([score_one[a](x) for x in xs])) for a in attackers}})
    return out


def paired(per_inst, pairs):
    """One-sided paired Wilcoxon that `a` leaves less compromise than `b`, Holm-corrected.
    W/T/L counts instances where `a` is better / equal / worse."""
    from scipy.stats import wilcoxon
    res = {}
    for a_m, b_m in pairs:
        both = [(v[a_m], v[b_m]) for v in per_inst.values() if a_m in v and b_m in v]
        a, b = np.array([p[0] for p in both]), np.array([p[1] for p in both])
        d = b - a
        w, l = int(np.sum(d > TIE)), int(np.sum(d < -TIE))
        p = 1.0 if w + l == 0 else float(wilcoxon(b, a, alternative="greater").pvalue)
        res[f"{a_m} vs {b_m}"] = {"n": len(both), "wins": w, "ties": len(both) - w - l, "losses": l, "p": p}
    return holm(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=31)
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--exp", default="E10", choices=sorted(SETUP))
    args = ap.parse_args()
    results = Path(args.results)
    proposed, attackers = SETUP[args.exp]["proposed"], SETUP[args.exp]["attackers"]
    tag = args.exp.lower()

    inst = {}
    port = defaultdict(list)
    for f in sorted(results.glob("tasks_shard*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("ok") and r["exp"] == args.exp and r["kind"] == "solve":
                inst[r["instance_id"]] = {k: r["meta"][k] for k in SPEC_KEYS if k in r["meta"]}
                res = r["result"]
                port[r["instance_id"]].append((r["method"], r["run"], res["xs"] if "xs" in res else [res["x"]]))

    out_file = results / f"reeval_{tag}.jsonl"
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for chunk in pool.map(score, [(i, inst[i], port[i], attackers) for i in inst]):
            rows.extend(chunk)
    out_file.write_text("".join(json.dumps(r) + "\n" for r in rows))

    methods = sorted({r["method"] for r in rows})
    report = {}
    for att in attackers:
        runs = defaultdict(lambda: defaultdict(list))
        for r in rows:
            runs[r["instance_id"]][r["method"]].append(r[att])
        per_inst = {i: {m: median(v) for m, v in d.items()} for i, d in runs.items()}
        report[att] = {
            "mean": {m: float(np.mean([v[m] for v in per_inst.values() if m in v])) for m in methods},
            "vs_milp": paired(per_inst, [(m, MILP) for m in methods if m != MILP]),
            "vs_proposed": paired(per_inst, [(proposed, m) for m in methods if m != proposed]),
        }
        print(f"\n=== attacker: {att}  (n={len(per_inst)} instances)")
        for m in methods:
            print(f"   {m:18s} mean compromise={report[att]['mean'][m]:.4f}")
        for ref in ("vs_milp", "vs_proposed"):
            for m, v in report[att][ref].items():
                print(f"   {m:40s} W/T/L={v['wins']}/{v['ties']}/{v['losses']} p_holm={v['p_holm']:.3g}")
    (results / f"reeval_{tag}_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out_file} and {results / f'reeval_{tag}_report.json'}")


if __name__ == "__main__":
    main()
