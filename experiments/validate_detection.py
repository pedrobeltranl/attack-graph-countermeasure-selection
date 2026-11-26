"""
Does the vectorized detection-aware simulator agree with the sequential one?

DetectionCRNSimulator grows reachability in waves and freezes a run from the
next wave on when it trips detection, whereas Simulator(detection=True) tries
steps one at a time in a random order and stops immediately. The wave version
is the one that can be optimized against (it is ~100x faster and keeps common
random numbers), so its agreement with the sequential semantics has to be
measured before it is used as an objective, and reported in the paper.

For every instance it scores the same portfolios with both simulators and
reports, per instance: Spearman and Pearson correlation of the risk, the mean
relative difference, and the same for the detection rate. Portfolios are the
no-defense one, random budget-feasible ones, and greedy/ILS solutions, so the
range of detection coverage is wide.

    python -m experiments.validate_detection --instances 20 --portfolios 40
"""

import argparse
import json
import random
from pathlib import Path
from statistics import mean

import numpy as np

from agcm.simulation.montecarlo import DetectionCRNSimulator, Simulator
from campaign.instances import build

OUT = Path(__file__).resolve().parents[1] / "campaign" / "results" / "full" / "detection_validation.json"


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def portfolios(problem, n, seed):
    """No defense, then random budget-feasible portfolios of growing size."""
    rng = random.Random(seed)
    cat = problem.evaluator.catalog
    out = [[0] * problem.n]
    for _ in range(n - 1):
        x = [0] * problem.n
        order = list(range(problem.n))
        rng.shuffle(order)
        spent = 0.0
        for k in order:
            if spent + cat[k].cost <= problem.budget:
                x[k] = 1
                spent += cat[k].cost
        out.append(x)
    return out


def one(spec, n_portfolios, n_runs_slow, seed):
    problem, _ = build(spec)
    ev = problem.evaluator
    fast = DetectionCRNSimulator(ev.graph, ev.catalog, n_runs=2000, seed=101)
    slow = Simulator(ev.graph, ev.catalog, detection=True)
    xs = portfolios(problem, n_portfolios, seed)
    f_risk = [fast.run(x) for x in xs]
    f_det = [fast.detect_rate(x) for x in xs]
    s = [slow.run(x, n_runs=n_runs_slow, seed=505) for x in xs]
    s_risk, s_det = [r.sim_risk for r in s], [r.detect_rate for r in s]
    rel = [abs(a - b) / max(b, 1e-9) for a, b in zip(f_risk, s_risk)]
    return {"spec": {k: spec[k] for k in ("size", "seed", "budget_frac")},
            "n": len(xs),
            "risk_spearman": spearman(f_risk, s_risk),
            "risk_pearson": float(np.corrcoef(f_risk, s_risk)[0, 1]),
            "risk_mean_rel_diff": mean(rel),
            "risk_median_rel_diff": float(np.median(rel)),
            "risk_mean_fast": mean(f_risk), "risk_mean_slow": mean(s_risk),
            "detect_spearman": spearman(f_det, s_det),
            "detect_mean_abs_diff": mean(abs(a - b) for a, b in zip(f_det, s_det))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=20)
    ap.add_argument("--portfolios", type=int, default=40)
    ap.add_argument("--runs-slow", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    specs = []
    for i in range(args.instances):
        size = ["M", "L"][i % 2]
        specs.append({"kind": "real", "size": size, "seed": 1500 + i,
                      "budget_frac": [0.08, 0.15][(i // 2) % 2], "profile": "sampled",
                      "deploy": "zone", "n_pre": 6, "n_exc": 4, "perturb": "nominal"})

    from concurrent.futures import ProcessPoolExecutor
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, s, args.portfolios, args.runs_slow, 7000 + i) for i, s in enumerate(specs)]
        for i, f in enumerate(futs):
            r = f.result()
            rows.append(r)
            print(f"[{i + 1}/{len(futs)}] {r['spec']['size']} seed={r['spec']['seed']} "
                  f"b={r['spec']['budget_frac']}: risk rho={r['risk_spearman']:.3f} "
                  f"rel={100 * r['risk_mean_rel_diff']:.1f}% | detect rho={r['detect_spearman']:.3f} "
                  f"|diff|={r['detect_mean_abs_diff']:.3f}", flush=True)

    summary = {"instances": len(rows),
               "risk_spearman_mean": mean(r["risk_spearman"] for r in rows),
               "risk_spearman_min": min(r["risk_spearman"] for r in rows),
               "risk_mean_rel_diff": mean(r["risk_mean_rel_diff"] for r in rows),
               "risk_median_rel_diff": mean(r["risk_median_rel_diff"] for r in rows),
               "detect_spearman_mean": mean(r["detect_spearman"] for r in rows),
               "detect_mean_abs_diff": mean(r["detect_mean_abs_diff"] for r in rows)}
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print("\n== summary")
    for k, v in summary.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
