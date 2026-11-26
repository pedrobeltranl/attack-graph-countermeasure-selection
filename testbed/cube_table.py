"""
Build the AIS-GA+ real-environment validation table from the cube runs.

For every (topology, budget, attacker) cell it reports the mean number of hosts
the emulated attacker compromises when AIS-GA+'s plan is deployed, next to the
no-defence baseline, plus the reduction. Reads testbed/runs_cube/<topo>/
outcomes_<attacker>.jsonl (written by testbed.run_lab).

    python -m testbed.cube_table --runs testbed/runs_cube
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

TOPO_ORDER = ["small", "medium", "large", "xlarge"]   # xlarge = 42 hosts
ATK_ORDER = ["aggressive", "standard", "stealthy"]


def load(runs):
    # cell[(topo, attacker, method, level)] = [n_compromised per run]
    cell = defaultdict(list)
    det = defaultdict(list)
    for topo_dir in Path(runs).glob("*"):
        if not topo_dir.is_dir():
            continue
        topo = topo_dir.name
        for f in topo_dir.glob("outcomes_*.jsonl"):
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                atk = r.get("attacker", f.stem.replace("outcomes_", ""))
                key = (topo, atk, r["method"], round(float(r.get("budget_frac", 0.0)), 4))
                cell[key].append(len(r["compromised"]))
                det[key].append(bool(r.get("detected")))
    return cell, det


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="testbed/runs_cube")
    args = ap.parse_args()
    cell, det = load(args.runs)

    topos = [t for t in TOPO_ORDER if any(k[0] == t for k in cell)]
    atks = [a for a in ATK_ORDER if any(k[1] == a for k in cell)]
    levels = sorted({k[3] for k in cell if k[2] == "ais"})

    print("AIS-GA+ real-environment validation (mean hosts compromised; lower is better)\n")
    header = f"{'topology':9} {'attacker':11} {'budget':7} {'none':>6} {'AIS':>6} {'reduction':>10} {'detect':>7}"
    print(header)
    print("-" * len(header))
    for topo in topos:
        for atk in atks:
            base = mean(cell.get((topo, atk, "none", 0.0), []))
            for lv in levels:
                ais = mean(cell.get((topo, atk, "ais", lv), []))
                red = (1 - ais / base) * 100 if base else float("nan")
                dr = mean([1.0 if d else 0.0 for d in det.get((topo, atk, "ais", lv), [])]) * 100
                print(f"{topo:9} {atk:11} {lv:<7.2f} {base:6.2f} {ais:6.2f} {red:9.1f}% {dr:6.0f}%")
    print("\n(none = no defence baseline; reduction = how much AIS-GA+'s deployed plan")
    print(" cuts real compromise; detect = share of runs where the attacker tripped")
    print(" a monitored host.)")


if __name__ == "__main__":
    main()
