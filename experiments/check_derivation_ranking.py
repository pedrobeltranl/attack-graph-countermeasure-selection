"""
Does the double counting of shared prerequisites in Equation (4) change which
portfolio is preferred, and not only the aggregate risk?

For each of the 60 E10 instances (real data, per-zone deployment), every
portfolio found in E10 plus 30 random feasible portfolios of the same budget is
scored twice: with the recurrence of Equation (4), and with the exact
probability of the same best derivation (each distinct step counted once).
Reported per instance: Spearman correlation between both scores, whether both
pick the same best portfolio, and the share of portfolio pairs they order
differently. Results: campaign/results/full/derivation_ranking.json

    python -m experiments.check_derivation_ranking --workers 31
"""
import argparse
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from statistics import mean, median

from scipy.stats import spearmanr

SPEC_KEYS = ("kind", "size", "seed", "budget_frac", "profile", "deploy", "n_pre", "n_exc", "perturb")


def both_risks(graph, p):
    steps = graph.steps
    L = [-math.log(max(q, 1e-300)) for q in p]
    d = {f: math.inf for f in graph.facts}
    best = {}
    for f in graph.initial:
        d[f] = 0.0
    changed = True
    while changed:
        changed = False
        for j, s in enumerate(steps):
            v = L[j] + sum(d[q] for q in s.pre)
            if v < d[s.post] - 1e-12:
                d[s.post], best[s.post], changed = v, j, True

    def used(f, acc, seen):
        if f in graph.initial or f not in best or f in seen:
            return acc
        seen.add(f)
        j = best[f]
        acc.add(j)
        for q in steps[j].pre:
            used(q, acc, seen)
        return acc
    rec = exact = 0.0
    for t, v in graph.targets.items():
        if d[t] == math.inf:
            continue
        rec += v * math.exp(-d[t])
        exact += v * math.prod(p[j] for j in used(t, set(), set()))
    return rec, exact


def one(args):
    from campaign.instances import build
    from campaign.run import _random_portfolios
    from agcm.simulation.montecarlo import CommonRandomSimulator
    iid, spec, xs = args
    problem, _ = build(spec)
    ev = problem.evaluator
    base = CommonRandomSimulator(ev.graph, ev.catalog, n_runs=64, seed=0).base
    xs = xs + _random_portfolios(problem, 30, random.Random(spec["seed"]))
    sc = [both_risks(ev.graph, base.step_success_p(x)) for x in xs]
    rec, exa = [r for r, _ in sc], [e for _, e in sc]
    pairs = [(i, k) for i, k in combinations(range(len(xs)), 2) if abs(rec[i] - rec[k]) > 1e-12]
    disc = sum((rec[i] - rec[k]) * (exa[i] - exa[k]) < 0 for i, k in pairs)
    return {"instance_id": iid, "n_portfolios": len(xs),
            "spearman": float(spearmanr(rec, exa).statistic),
            "same_best": min(range(len(xs)), key=rec.__getitem__) == min(range(len(xs)), key=exa.__getitem__),
            "discordant_pairs": disc / max(1, len(pairs)),
            "max_rel_gap": max((e - r) / r for r, e in sc if r > 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=31)
    args = ap.parse_args()
    inst, port = {}, {}
    for line in open("campaign/results/full/tasks_shard0.jsonl"):
        if '"E10"' not in line:
            continue
        r = json.loads(line)
        if r.get("ok") and r["exp"] == "E10" and r["kind"] == "solve":
            inst[r["instance_id"]] = {k: r["meta"][k] for k in SPEC_KEYS if k in r["meta"]}
            port.setdefault(r["instance_id"], []).append(r["result"]["x"])
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, [(i, inst[i], port[i]) for i in sorted(inst)]))
    summary = {"instances": len(rows),
               "spearman_mean": mean(r["spearman"] for r in rows),
               "spearman_min": min(r["spearman"] for r in rows),
               "same_best_share": mean(r["same_best"] for r in rows),
               "discordant_pairs_mean": mean(r["discordant_pairs"] for r in rows),
               "discordant_pairs_max": max(r["discordant_pairs"] for r in rows),
               "max_rel_gap_median": median(r["max_rel_gap"] for r in rows),
               "rows": rows}
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    json.dump(summary, open("campaign/results/full/derivation_ranking.json", "w"), indent=2)


if __name__ == "__main__":
    main()
