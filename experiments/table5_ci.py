"""
95% bootstrap confidence intervals of the mean certified gap (Table 5).

Same convention as campaign/analyze.py: per instance, each stochastic method is
its median run; gap = max(0, (R_BP - LB) / LB). The interval is the percentile
bootstrap over instances (10,000 resamples, seed 0).

    python -m experiments.table5_ci
"""
import json
from pathlib import Path

import numpy as np

from campaign.analyze import load, organise, summarise, _gap

FAMILIES = {"Synthetic": "E1", "Scaled": "E3", "Real-data": "E4"}


def boot(x, n=10000, seed=0):
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    data = organise(load("full"))
    out = {}
    for fam, exp in FAMILIES.items():
        entries = [e for g in summarise(data[exp], []).values() for e in g]
        methods = sorted({m for e in entries for m in e["per_method"]})
        out[fam] = {}
        for m in methods:
            gaps = [max(0.0, _gap(e["per_method"][m], e["lb"])) for e in entries
                    if m in e["per_method"] and _gap(e["per_method"][m], e["lb"]) is not None]
            lo, hi = boot(gaps)
            out[fam][m] = {"n": len(gaps), "mean": 100 * float(np.mean(gaps)), "ci": [100 * lo, 100 * hi]}
            print(f"{fam:9s} {m:24s} n={len(gaps):3d} gap={100*np.mean(gaps):7.2f}%  CI [{100*lo:.2f}, {100*hi:.2f}]")
    Path("campaign/results/full/table5_ci.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
