"""
Emulation outcomes -> observed compromise per deployed portfolio, vs prediction.

The adversary emulation is run by the operators inside the isolated lab with
their emulation framework; this module only reads its outcomes, one JSON line
per adversary run against one deployed plan:

    {"method": "ais", "budget_frac": 0.15, "run": 0,
     "compromised": ["database-0"], "detected": false}

(`method` "none" = the lab with no controls). For every plan it reports the
value-weighted compromise (same measure as the simulator), the probability that
any crown jewel falls and the detection rate, with bootstrap 95% CIs; the rank
agreement between predicted and observed compromise over all plans; and, per
budget level, each method's difference to the MILP best-path optimum.

    python -m testbed.results --plans testbed/out --outcomes outcomes.jsonl
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr


def load_outcomes(path):
    runs = defaultdict(list)
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            runs[(r["method"], round(float(r.get("budget_frac", 0.0)), 4))].append(r)
    return runs


def boot_ci(v, n=4000, seed=0):
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    means = rng.choice(v, (n, len(v)), replace=True).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summarise(runs, targets):
    out = {}
    for key, rs in runs.items():
        comp = [sum(targets.get(h, 0.0) for h in set(r["compromised"])) for r in rs]
        anyj = [float(any(targets.get(h, 0.0) > 0 for h in r["compromised"])) for r in rs]
        det = [float(bool(r.get("detected"))) for r in rs]
        out[key] = {"n_runs": len(rs), "compromise": float(np.mean(comp)), "compromise_ci": boot_ci(comp),
                    "p_any_crown_jewel": float(np.mean(anyj)), "detect_rate": float(np.mean(det)),
                    "_values": comp}
    return out


def report(index, runs):
    targets = index["targets"]
    obs = summarise(runs, targets)
    pred = {(p["method"], round(p["budget_frac"], 4)): p["sim_compromise"] for p in index["plans"]}
    pred[("none", 0.0)] = index["none"]["sim_compromise"]
    both = [k for k in obs if k in pred]
    agree = None
    if len(both) >= 3:
        p, o = [pred[k] for k in both], [obs[k]["compromise"] for k in both]
        agree = {"n_plans": len(both), "spearman": float(spearmanr(p, o).correlation),
                 "kendall": float(kendalltau(p, o).correlation)}
    vs_milp = {}
    for (m, f), s in obs.items():
        base = obs.get(("milp", f))
        if m in ("milp", "none") or base is None:
            continue
        a, b = np.array(s["_values"]), np.array(base["_values"])
        rng = np.random.default_rng(0)
        diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(4000)]
        vs_milp[f"{m}@{f}"] = {"diff": float(a.mean() - b.mean()),
                               "ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
    plans = {f"{m}@{f}": {k: v for k, v in s.items() if k != "_values"} | {"predicted": pred.get((m, f))}
             for (m, f), s in sorted(obs.items())}
    return {"lab": index["lab"], "scan": index["scan"], "plans": plans,
            "rank_agreement": agree, "vs_milp": vs_milp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", default="testbed/out", help="directory written by testbed.plan")
    ap.add_argument("--outcomes", required=True, help="JSON lines exported from the emulation runs")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    index = json.loads((Path(args.plans) / "index.json").read_text())
    rep = report(index, load_outcomes(args.outcomes))
    out = Path(args.out or Path(args.plans) / "emulation_report.json")
    out.write_text(json.dumps(rep, indent=2))
    for k, v in rep["plans"].items():
        print(f"{k:12s} runs={v['n_runs']:3d} observed={v['compromise']:.3f} "
              f"CI={v['compromise_ci'][0]:.3f}-{v['compromise_ci'][1]:.3f} predicted={v['predicted']}")
    print("rank agreement:", rep["rank_agreement"])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
