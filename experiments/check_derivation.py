"""
How far is the best-path recurrence (Eq. 4) from the exact probability of the
best derivation when AND steps share prerequisites?

Eq. (4) adds the lengths of all preconditions of an AND step, so a step that
supports two preconditions is counted twice. For every target of every instance
this script rebuilds the best derivation chosen by the recurrence, takes the
SET of steps it uses, and compares the recurrence value e^{-d_t} with the exact
probability that all those distinct steps succeed (product over the set).
It also reports how often the duplication happens.

    python -m experiments.check_derivation
"""
import math
import json
from statistics import mean, median
from campaign.instances import build

def analyse(spec):
    pr, _ = build(spec)
    g = pr.evaluator.graph
    steps = g.steps
    L = [-math.log(max(s.p, 1e-300)) for s in steps]
    d = {f: math.inf for f in g.facts}
    best = {}
    for f in g.initial:
        d[f] = 0.0
    changed = True
    while changed:
        changed = False
        for j, s in enumerate(steps):
            v = L[j] + sum(d[p] for p in s.pre)
            if v < d[s.post] - 1e-12:
                d[s.post], best[s.post], changed = v, j, True
    def used(f, acc):
        if f in g.initial or f not in best:
            return acc
        j = best[f]
        acc.append(j)
        for p in steps[j].pre:
            used(p, acc)
        return acc
    out = []
    for t, v in g.targets.items():
        if d[t] == math.inf:
            continue
        lst = used(t, [])
        exact = math.prod(steps[j].p for j in set(lst))
        out.append({"value": v, "rec": math.exp(-d[t]), "exact": exact, "dup": len(lst) - len(set(lst))})
    return out

def main():
    rows = []
    for size in ("S", "M", "L"):
        for seed in range(900, 920):
            for deploy in (None, "zone"):
                spec = {"kind": "real", "size": size, "seed": seed, "budget_frac": 0.15,
                        "profile": "sampled", "perturb": "nominal"}
                if deploy:
                    spec.update(deploy="zone", n_pre=6, n_exc=4)
                for r in analyse(spec):
                    r["size"] = size
                    rows.append(r)
    dup = [r for r in rows if r["dup"] > 0]
    ratio = [r["exact"] / r["rec"] for r in rows]
    rec_risk = sum(r["value"] * r["rec"] for r in rows)
    exact_risk = sum(r["value"] * r["exact"] for r in rows)
    summary = {"targets": len(rows), "with_duplication": len(dup),
               "share_duplication": len(dup) / len(rows),
               "ratio_mean": mean(ratio), "ratio_median": median(ratio), "ratio_max": max(ratio),
               "aggregate_underestimation": exact_risk / rec_risk}
    for size in ("S", "M", "L"):
        rs = [r for r in rows if r["size"] == size]
        summary[f"share_dup_{size}"] = sum(r["dup"] > 0 for r in rs) / len(rs)
    print(json.dumps(summary, indent=2))
    json.dump(summary, open("campaign/results/full/derivation_check.json", "w"), indent=2)

if __name__ == "__main__":
    main()
