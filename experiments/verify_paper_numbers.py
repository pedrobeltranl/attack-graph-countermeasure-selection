"""
Recompute the headline numbers of the article from the raw per-execution
records and compare them with the values printed in the article.

Every check prints OK or MISMATCH with the recomputed value, so a discrepancy
can be traced to its source. Aggregation conventions follow the captions:
Table 7 averages per-instance reductions; Tables 9 and 10 use the ratio of
mean compromise. Stochastic methods are summarised per instance by the median
of their runs, as in campaign/analyze.py.

    python -m experiments.verify_paper_numbers
"""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

FULL = Path("campaign/results/full")
TOL = 0.0006            # numbers are printed with 3 significant digits
CHECKS = []


def check(name, got, expected, tol=TOL):
    ok = abs(got - expected) <= tol * max(1.0, abs(expected))
    CHECKS.append(ok)
    print(f"{'OK      ' if ok else 'MISMATCH'} {name}: recomputed {got:.4f}, article {expected:.4f}")


def check_eq(name, got, expected):
    ok = got == expected
    CHECKS.append(ok)
    print(f"{'OK      ' if ok else 'MISMATCH'} {name}: recomputed {got}, article {expected}")


def load(exps, path=FULL / "tasks_shard0.jsonl"):
    d = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for line in open(path):
        r = json.loads(line)
        if r.get("ok") and r["exp"] in exps and r["kind"] == "solve":
            d[r["exp"]][r["instance_id"]][r["method"]].append(r["result"])
    return d


def wtl(a, b, tie=1e-9):
    w = sum(x < y - tie for x, y in zip(a, b))
    lo = sum(x > y + tie for x, y in zip(a, b))
    return f"{w}/{len(a) - w - lo}/{lo}"


def main():
    rows = [json.loads(l) for l in open(FULL / "tasks_shard0.jsonl")]
    check_eq("executions (Section 5.1)", sum(1 for r in rows if r.get("ok")), 22860)
    check_eq("distinct instances (Section 5.1)", len({r["instance_id"] for r in rows if r.get("ok")}), 1190)

    ref = [r["result"] for r in rows if r.get("ok") and r["kind"] == "reference"]
    check_eq("certified instances (Section 4.3)", len(ref), 690)
    check_eq("instances with solver gap > 0.2%", sum(r["mip_gap"] > 0.002 for r in ref), 2)
    check_eq("instances with lb > ub", sum(r["lb"] > r["ub"] + 1e-9 for r in ref), 0)

    d = load({"E10", "E15"})
    med = lambda rs: median(x["obj"] for x in rs)
    e10 = d["E10"]
    milp = [med(e10[i]["MILP (best-path)"]) for i in e10]
    none = [e10[i]["MILP (best-path)"][0]["sim_none"] for i in e10]
    for m, red_none, red_milp in (("MILP (best-path)", 0.730, None), ("Hybrid AIS-GA+", 0.865, 0.505),
                                  ("ILS", 0.869, 0.524), ("Greedy+LS", 0.861, 0.483), ("Standard GA", 0.609, -0.727)):
        v = [med(e10[i][m]) for i in e10]
        check(f"Table 7 {m}: reduction vs no defense", mean(1 - x / y for x, y in zip(v, none)), red_none)
        if red_milp is not None:
            check(f"Table 7 {m}: reduction vs MILP", mean(1 - x / y for x, y in zip(v, milp)), red_milp)
    ais = [med(e10[i]["Hybrid AIS-GA+"]) for i in e10]
    check_eq("Table 7 AIS-GA+ vs MILP W/T/L", wtl(ais, milp), "60/0/0")

    # the instance id does not include kappa, so group by the kappa stored in each record
    e15 = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for i, m in d["E15"].items():
        for meth, rs in m.items():
            for x in rs:
                e15[round(x["detect_scale"], 2)][i][meth].append(x)
    for k, red, w in ((0.03, 0.729, "40/0/0"), (0.10, 0.942, "36/0/4"), (0.30, 0.993, "29/2/9")):
        a = [med(e15[k][i]["Hybrid AIS-GA+"]) for i in e15[k]]
        b = [med(e15[k][i]["MILP (best-path)"]) for i in e15[k]]
        check(f"Table 10 kappa={k}: reduction of mean compromise", 1 - mean(a) / mean(b), red)
        check_eq(f"Table 10 kappa={k}: W/T/L", wtl(a, b), w)

    fc = json.loads((FULL / "front_cohorts.json").read_text())
    for r, rel in zip(fc["pooled"], (-0.004, -0.009, -0.010, -0.032, -0.059, -0.081, -0.179, -0.284)):
        check(f"Table 9 level {r['level']:.2f}: relative difference of means", r["ais"] / r["ils"] - 1, rel, tol=0.006)

    eff = {r["fraction"]: r for r in json.loads((FULL / "effort_sweep_summary.json").read_text())}
    for f, red, w in ((0.25, 0.72, "44/4/12"), (0.50, 0.86, "60/0/0"), (1.00, 0.51, "60/0/0")):
        check(f"Section 6.2 effort {f:.2f}: reduction of mean compromise", eff[f]["reduction_vs_milp"], red, tol=0.01)
        check_eq(f"Section 6.2 effort {f:.2f}: W/T/L", "/".join(map(str, eff[f]["wtl"])), w)
    check_eq("Section 6.2 effort 0.25: p_holm < 2e-4", eff[0.25]["p_holm"] < 2e-4, True)
    check_eq("Section 6.2 efforts 0.05/0.10: p_holm = 1", eff[0.05]["p_holm"] == 1.0 and eff[0.10]["p_holm"] == 1.0, True)

    der = json.loads((FULL / "derivation_check.json").read_text())
    check("Section 4.2 share of targets with double counting", der["share_duplication"], 0.283, tol=0.002)
    check("Section 4.2 aggregate underestimation", der["aggregate_underestimation"] - 1, 0.024, tol=0.05)

    print(f"\n{sum(CHECKS)}/{len(CHECKS)} checks OK")


if __name__ == "__main__":
    main()
