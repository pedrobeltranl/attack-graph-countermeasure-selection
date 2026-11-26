"""
Summary of the robustness checks E16-E18 (Sections 6.2-6.4).

    python -m experiments.robustness_summary
"""

import json
import statistics
from collections import defaultdict
from pathlib import Path

from scipy.stats import wilcoxon

FULL = Path("campaign/results/full")
P = "Hybrid AIS-GA+"


def load(path, exps):
    d = defaultdict(lambda: defaultdict(list))
    for l in path.read_text().splitlines():
        if not l.strip() or not any(f'"{e}"' in l for e in exps):
            continue
        r = json.loads(l)
        if r.get("ok") and r["exp"] in exps and r["kind"] == "solve":
            d[(r["exp"], r["instance_id"])][r["method"]].append(r["result"])
    return d


def compare(label, a, b):
    a, b = list(a), list(b)
    if not a:
        print(f"{label}: no data")
        return
    w = sum(x < y - 1e-9 for x, y in zip(a, b))
    lo = sum(x > y + 1e-9 for x, y in zip(a, b))
    try:
        p = wilcoxon(a, b, alternative="less").pvalue
    except ValueError:
        p = float("nan")
    red = statistics.mean((y - x) / y for x, y in zip(a, b) if y)
    print(f"{label}: n={len(a)} mean {statistics.mean(a):.4f} vs {statistics.mean(b):.4f}, "
          f"reduction {red:+.1%}, W/T/L {w}/{len(a) - w - lo}/{lo}, p={p:.2g}")


def main():
    d = load(FULL / "robustness" / "tasks_shard0.jsonl", {"E16", "E17", "E18"})
    med = lambda rs: statistics.median(r["obj"] for r in rs)

    print("== D2 (E16): alternative probability models, AIS-GA+ / ILS vs MILP")
    for pert in ("epss_none", "epss_raw"):
        rows = [m for (e, iid), m in d.items() if e == "E16" and f"perturb={pert}" in iid
                and P in m and "MILP (best-path)" in m and "ILS" in m]
        compare(f"  {pert:9s} AIS-GA+ vs MILP", (med(m[P]) for m in rows),
                (med(m["MILP (best-path)"]) for m in rows))
        compare(f"  {pert:9s} ILS     vs MILP", (med(m["ILS"]) for m in rows),
                (med(m["MILP (best-path)"]) for m in rows))

    print("== D4 (E18): kappa=0.10, Detect controls do not attenuate")
    rows = [m for (e, _), m in d.items() if e == "E18" and P in m and "MILP (best-path)" in m]
    compare("  AIS-GA+ vs MILP", (med(m[P]) for m in rows), (med(m["MILP (best-path)"]) for m in rows))
    compare("  ILS     vs MILP", (med(m["ILS"]) for m in rows if "ILS" in m),
            (med(m["MILP (best-path)"]) for m in rows if "ILS" in m))
    dr = [statistics.mean(r["detect_rate"] for r in m[P]) for m in rows if P in m]
    dm = [statistics.mean(r["detect_rate"] for r in m["MILP (best-path)"]) for m in rows]
    if dr:
        print(f"  detection rate AIS-GA+ {statistics.mean(dr):.0%}, MILP {statistics.mean(dm):.0%}")

    print("== D3 (E17): AIS-GA+ front -screening vs warm-started ILS front (E14 instances)")
    e14 = load(FULL / "tasks_shard0.jsonl", {"E14"})
    a, b, c, per = [], [], [], defaultdict(lambda: [[], []])
    for (e, iid), m in d.items():
        if e != "E17" or "ILS front (warm)" not in m:
            continue
        ref = e14.get(("E14", iid), {})
        if "AIS-GA+ front -screening" not in ref or "ILS front" not in ref:
            continue
        w = m["ILS front (warm)"][0]
        s = ref["AIS-GA+ front -screening"][0]
        a.append(s["obj"])
        b.append(w["obj"])
        c.append(ref["ILS front"][0]["obj"])
        for lv, hs, hw in zip(w["levels"], s["held"], w["held"]):
            per[lv][0].append(hs)
            per[lv][1].append(hw)
    compare("  AIS-GA+ front vs ILS warm", a, b)
    compare("  ILS warm vs ILS cold     ", b, c)
    for lv in sorted(per):
        compare(f"    level {lv:.2f} AIS vs warm", *per[lv])


if __name__ == "__main__":
    main()
