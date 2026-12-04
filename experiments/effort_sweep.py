"""
Attacker-effort sweep (Section 6.2): from an opportunistic to a persistent attacker.

Re-scores the E10 portfolios (best-path reference, ILS and AIS-GA+; no
re-optimization) with the bounded attacker of campaign/reeval.py at several
effort budgets. The effort unit is the number of attempted steps: the attacker
picks enabled frontier steps with probability ~ p^3 and stops when it has
attempted `fraction * |steps|` of them. Each portfolio is scored on 2,000 runs
(seed 404, independent of the optimization draws, seed 101), as the other
re-evaluations under alternative attackers; p-values are one-sided paired
Wilcoxon tests, Holm-corrected over the five effort levels. fraction=0.10 is the bounded attacker
already reported; larger fractions approach the persistent attacker.

Each stochastic method is summarised per instance by the median of its runs,
as in campaign/analyze.py. Results: campaign/results/full/effort_sweep.jsonl.

    python -m experiments.effort_sweep --workers 31            # run
    python -m experiments.effort_sweep --summary               # summary only
"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median

FRACTIONS = (0.05, 0.10, 0.25, 0.50, 1.00)
METHODS = ("MILP (best-path)", "ILS", "Hybrid AIS-GA+")
RESULTS = Path("campaign/results/full")
OUT = RESULTS / "effort_sweep.jsonl"
SPEC_KEYS = ("kind", "size", "seed", "budget_frac", "profile", "deploy", "n_pre", "n_exc", "perturb")


def score(args):
    from campaign.instances import build
    from agcm.simulation.montecarlo import BoundedSimulator
    iid, spec, portfolios = args
    problem, _ = build(spec)
    ev = problem.evaluator
    n_steps = len(ev.graph.steps)
    rows = []
    for frac in FRACTIONS:
        sim = BoundedSimulator(ev.graph, ev.catalog, effort_budget=max(10, int(frac * n_steps)))
        none = sim.run([0] * problem.n, n_runs=2000, seed=404).sim_risk
        for method, run, x in portfolios:
            rows.append({"instance_id": iid, "fraction": frac, "method": method, "run": run,
                         "risk": sim.run(x, n_runs=2000, seed=404).sim_risk, "none": none})
    return rows


def load_portfolios():
    inst, port = {}, defaultdict(list)
    for line in (RESULTS / "tasks_shard0.jsonl").read_text().splitlines():
        if '"E10"' not in line:
            continue
        r = json.loads(line)
        if r.get("ok") and r["exp"] == "E10" and r["kind"] == "solve" and r["method"] in METHODS:
            inst[r["instance_id"]] = {k: r["meta"][k] for k in SPEC_KEYS if k in r["meta"]}
            port[r["instance_id"]].append((r["method"], r["run"], r["result"]["x"]))
    return inst, port


def summary():
    from scipy.stats import wilcoxon
    rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
    agg = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    none = defaultdict(dict)
    for r in rows:
        agg[r["fraction"]][r["instance_id"]][r["method"]].append(r["risk"])
        none[r["fraction"]][r["instance_id"]] = r["none"]
    out = []
    raw = {}
    print(f"{'effort':>6} {'none':>7} {'MILP':>7} {'ILS':>7} {'AIS':>7} {'red.AIS':>8} {'W/T/L':>9} {'p':>9}")
    for f in sorted(agg):
        per = {i: {m: median(v) for m, v in d.items()} for i, d in agg[f].items()}
        ids = [i for i, d in per.items() if all(m in d for m in METHODS)]
        m_ = {m: mean(per[i][m] for i in ids) for m in METHODS}
        a = [per[i]["Hybrid AIS-GA+"] for i in ids]
        b = [per[i]["MILP (best-path)"] for i in ids]
        w = sum(x < y - 1e-9 for x, y in zip(a, b))
        lo = sum(x > y + 1e-9 for x, y in zip(a, b))
        p = float(wilcoxon(b, a, alternative="greater").pvalue) if w + lo else 1.0
        red = 1 - m_["Hybrid AIS-GA+"] / m_["MILP (best-path)"] if m_["MILP (best-path)"] else 0.0
        nn = mean(none[f][i] for i in ids)
        print(f"{f:6.2f} {nn:7.3f} {m_['MILP (best-path)']:7.3f} {m_['ILS']:7.3f} {m_['Hybrid AIS-GA+']:7.3f} "
              f"{red:8.1%} {w:>3}/{len(ids)-w-lo}/{lo} {p:9.2g}")
        out.append({"fraction": f, "n": len(ids), "none": nn, "mean": m_, "reduction_vs_milp": red,
                    "wtl": [w, len(ids) - w - lo, lo], "p": p})
        raw[f] = p
    # Holm correction over the five effort levels (one planned family)
    order = sorted(raw, key=raw.get)
    adj, run = {}, 0.0
    for k, f in enumerate(order):
        run = max(run, min(1.0, (len(order) - k) * raw[f]))
        adj[f] = run
    for r in out:
        r["p_holm"] = adj[r["fraction"]]
        print(f"   effort {r['fraction']:.2f}: p_holm = {r['p_holm']:.2g}")
    (RESULTS / "effort_sweep_summary.json").write_text(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=31)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="only the first N instances (smoke test)")
    args = ap.parse_args()
    if not args.summary:
        inst, port = load_portfolios()
        ids = sorted(inst)[: args.limit] if args.limit else sorted(inst)
        out = OUT if not args.limit else OUT.with_suffix(".smoke.jsonl")
        with ProcessPoolExecutor(args.workers) as pool, open(out, "w") as fh:
            for i, chunk in enumerate(pool.map(score, [(k, inst[k], port[k]) for k in ids]), 1):
                fh.write("".join(json.dumps(r) + "\n" for r in chunk))
                fh.flush()
                print(f"  {i}/{len(ids)}", flush=True)
        if args.limit:
            return
    summary()


if __name__ == "__main__":
    main()
