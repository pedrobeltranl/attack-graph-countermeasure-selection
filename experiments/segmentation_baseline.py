"""
Segmentation baselines (Section 6.2): is the multi-path advantage just
"segment the valuable zones"?

On the E10 instances (real KEV, per-zone), a segmentation-only heuristic picks
zone segmentation controls greedily by simulated gain per cost (optimization
draws, seed 101) while the budget and the operational relations allow it. Two
variants:
  seg-only   only segmentation controls;
  seg+greedy segmentation first, then the leftover budget filled by the same
             greedy over every control.
Every portfolio is scored on the E10 held-out draws (10,000 runs, seed 202) and
compared offline with E10's MILP and AIS-GA+ results (median over runs).

    python -m experiments.segmentation_baseline --workers 31
"""

import argparse
import json
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

OUT = Path("campaign/results/full/segmentation_baseline.jsonl")
E10_RESULTS = Path("campaign/results/full/tasks_shard0.jsonl")


def _greedy(problem, sim, x, allowed):
    """Add, among `allowed`, the control with the largest simulated gain per cost
    that keeps the portfolio feasible, until nothing improves."""
    ev = problem.evaluator
    cur = sim.run(x)
    while True:
        best = None
        for k in allowed:
            if x[k]:
                continue
            y = list(x)
            y[k] = 1
            if not problem.feasible_cost(y) or problem.violations(y) != (0, 0):
                continue
            gain = (cur - sim.run(y)) / max(ev.catalog[k].cost, 1e-9)
            if gain > 1e-12 and (best is None or gain > best[0]):
                best = (gain, k)
        if best is None:
            return x
        x[best[1]] = 1
        cur = sim.run(x)


def one(spec):
    from campaign.instances import build, instance_id
    from agcm.simulation.montecarlo import CommonRandomSimulator
    problem, _ = build(spec)
    ev = problem.evaluator
    opt = CommonRandomSimulator(ev.graph, ev.catalog, n_runs=2000, seed=101)
    held = CommonRandomSimulator(ev.graph, ev.catalog, n_runs=10000, seed=202)
    seg = [k for k, c in enumerate(ev.catalog) if c.id.startswith("D3-NTF*")]
    xs = _greedy(problem, opt, [0] * problem.n, seg)
    xsg = _greedy(problem, opt, list(xs), range(problem.n))
    return {"instance_id": instance_id(spec), "n_seg_available": len(seg),
            "seg_only": held.run(xs), "seg_only_n": sum(xs),
            "seg_greedy": held.run(xsg), "seg_greedy_n": sum(xsg),
            "none": held.run([0] * problem.n)}


def summarize():
    rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
    e10 = defaultdict(lambda: defaultdict(list))
    for l in E10_RESULTS.read_text().splitlines():
        if '"E10"' not in l:
            continue
        r = json.loads(l)
        if r.get("exp") == "E10" and r.get("ok") and r["kind"] == "solve":
            e10[r["instance_id"]][r["method"]].append(r["result"]["obj"])
    from scipy.stats import wilcoxon
    pairs = {"MILP (best-path)": [], "Hybrid AIS-GA+": []}
    seg, segg = [], []
    for r in rows:
        m = e10.get(r["instance_id"])
        if not m:
            continue
        seg.append(r["seg_only"])
        segg.append(r["seg_greedy"])
        for k in pairs:
            pairs[k].append(statistics.median(m[k]))
    print(f"instances matched with E10: {len(seg)}")
    for name, v in (("seg-only", seg), ("seg+greedy", segg)):
        print(f"{name:11s} mean held-out {statistics.mean(v):.3f}")
    for k, v in pairs.items():
        print(f"{k:17s} mean held-out {statistics.mean(v):.3f}")
    a = pairs["Hybrid AIS-GA+"]
    for name, v in (("seg-only", seg), ("seg+greedy", segg)):
        w = sum(x < y - 1e-9 for x, y in zip(a, v))
        lo = sum(x > y + 1e-9 for x, y in zip(a, v))
        p = wilcoxon(a, v, alternative="less").pvalue
        print(f"AIS-GA+ vs {name}: W/T/L {w}/{len(a) - w - lo}/{lo}, "
              f"mean rel. diff {statistics.mean((x - y) / y for x, y in zip(a, v) if y):+.1%}, p={p:.2g}")
    m = pairs["MILP (best-path)"]
    for name, v in (("seg-only", seg), ("seg+greedy", segg)):
        w = sum(x < y - 1e-9 for x, y in zip(v, m))
        print(f"{name} beats the MILP on {w}/{len(v)} instances")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=31)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if not args.summary:
        from campaign.config import experiments
        specs = experiments("full")["E10"]["instances"]
        done = set()
        if OUT.exists():
            done = {json.loads(l)["instance_id"] for l in OUT.read_text().splitlines() if l.strip()}
        from campaign.instances import instance_id
        todo = [s for s in specs if instance_id(s) not in done]
        print(f"D5: {len(specs)} instances, {len(todo)} to do", flush=True)
        with ProcessPoolExecutor(args.workers) as pool, open(OUT, "a") as fh:
            for i, r in enumerate(pool.map(one, todo), 1):
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                print(f"  {i}/{len(todo)}", flush=True)
    summarize()


if __name__ == "__main__":
    main()
