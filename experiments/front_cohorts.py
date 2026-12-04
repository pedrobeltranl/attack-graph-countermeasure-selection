"""
Per-level comparison of AIS-GA+ front against ILS per level at equal evaluations,
separately for the two front cohorts and pooled (Table 9).

  E12: AIS-GA+ front as first designed (n_c = 10 clones, screened with the best-path risk)
  E14: AIS-GA+ front as adopted (n_c = 1, no screening)

Both compare against plain ILS per level with the same 100,000 evaluations, on
disjoint instances (seeds 1000-1014 and 1200-1214, sizes M and L).

    python -m experiments.front_cohorts
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from campaign.analyze import TIE, holm

RESULTS = Path("campaign/results/full")
COHORTS = {"E12 (n_c=10, screened)": ("E12", "AIS-GA+ front", "ILS front"),
           "E14 (n_c=1, adopted)": ("E14", "AIS-GA+ front -screening", "ILS front")}


def load():
    data = {}
    for line in (RESULTS / "tasks_shard0.jsonl").read_text().splitlines():
        if '"E12"' not in line and '"E14"' not in line:
            continue
        r = json.loads(line)
        if r.get("ok") and r["exp"] in ("E12", "E14") and r["kind"] == "solve":
            data.setdefault(r["exp"], {}).setdefault(r["instance_id"], {})[r["method"]] = r["result"]
    return data


def table(pairs, levels):
    rows, res = [], {}
    for k, lv in enumerate(levels):
        a = np.array([p[0][k] for p in pairs]); b = np.array([p[1][k] for p in pairs])
        d = b - a
        w, l = int(np.sum(d > TIE)), int(np.sum(d < -TIE))
        p = 1.0 if w + l == 0 else float(wilcoxon(b, a, alternative="greater").pvalue)
        # Table 9 reports the relative difference of the mean compromise (ratio of
        # means); the mean of per-instance relative differences, used by Table 8 and
        # Figure 6(b), is kept as rel_per_instance
        rel = float(a.mean() / b.mean() - 1.0)
        res[lv] = {"wins": w, "ties": len(a) - w - l, "losses": l, "p": p}
        rows.append({"level": lv, "ais": float(a.mean()), "ils": float(b.mean()),
                     "abs": float((a - b).mean()), "rel": rel,
                     "rel_per_instance": float(np.mean((a - b) / b))})
    res = holm(res)
    for r in rows:
        r.update(res[r["level"]])
    return rows


def main():
    data = load()
    report = {}
    pooled = []
    levels = None
    for name, (exp, ais, ils) in COHORTS.items():
        pairs = []
        for iid, m in data[exp].items():
            if ais in m and ils in m:
                pairs.append((m[ais]["held"], m[ils]["held"]))
                levels = m[ais]["levels"]
        pooled += pairs
        report[name] = table(pairs, levels)
        report[name + " n"] = len(pairs)
    report["pooled"] = table(pooled, levels)
    report["pooled n"] = len(pooled)
    for name in list(COHORTS) + ["pooled"]:
        print(f"\n== {name} (n={report[name + ' n']})")
        print(f"{'level':>6} {'AIS':>7} {'ILS':>7} {'abs':>8} {'rel':>8} {'W/T/L':>9} {'p_holm':>9}")
        for r in report[name]:
            print(f"{r['level']:6.2f} {r['ais']:7.3f} {r['ils']:7.3f} {r['abs']:+8.3f} {r['rel']:+8.1%} "
                  f"{r['wins']:>3}/{r['ties']}/{r['losses']} {r['p_holm']:9.2g}")
    (RESULTS / "front_cohorts.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
