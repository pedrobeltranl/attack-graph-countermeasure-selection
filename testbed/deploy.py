"""
Portfolio -> deployment plan for the lab.

Every selected control of the per-zone catalog becomes one deployable action
in its zone. The network ones are enforced by the lab router: the baseline
ruleset accepts exactly the lab's allowed inter-zone flows and drops the rest;
"Network Segmentation @ z" removes every inbound flow into z except from z
itself and from the management zone (the model attenuates all reach steps
into z; the lab keeps the administrative path open, an assumption stated in
testbed/README.md). The host-level ones (harden, filter, monitor, respond,
...) are named profiles that the operators apply with their own tooling; the
plan says which profile, where, and which D3FEND techniques it stands for.
"""

import json

from testbed.lab import zone_subnet

MGMT = "mgmt"
KIND = {"Harden": "harden", "Isolate": "filter", "Detect": "monitor", "Evict": "respond",
        "Restore": "restore", "Model": "inventory", "Deceive": "deceive"}


def action(cm):
    zone = cm.zones[0] if cm.zones else None
    if "NET" in cm.tags:
        return {"kind": "segment", "zone": zone}
    return {"kind": KIND.get(cm.tactic, cm.tactic.lower()), "zone": zone,
            "profile": cm.id.split("@")[0], "d3fend": list(cm.d3fend)}


def plan(problem, x, method, budget_frac, lab, prediction=None):
    cat = problem.evaluator.catalog
    chosen = [k for k in range(len(x)) if x[k]]
    controls = [{"id": cat[k].id, "label": cat[k].label, "tactic": cat[k].tactic, "cost": cat[k].cost,
                 "action": action(cat[k])} for k in chosen]
    segmented = sorted({c["action"]["zone"] for c in controls if c["action"]["kind"] == "segment"})
    return {"lab": lab["name"], "method": method, "budget_frac": budget_frac,
            "cost": round(sum(cat[k].cost for k in chosen), 4), "x": list(x),
            "controls": controls, "segmented_zones": segmented,
            "firewall": ruleset(lab, segmented), "prediction": prediction}


def allowed_flows(lab, segmented=()):
    flows = []
    for src, dst in lab["flows"]:
        if src == dst:
            continue                    # same-zone traffic stays on the zone bridge
        if dst in segmented and src not in (dst, MGMT):
            continue
        flows.append((src, dst))
    return flows


def ruleset(lab, segmented=()):
    """nftables ruleset for the lab router: allowed flows only, everything else dropped."""
    lines = ["flush ruleset", "table inet lab {", "  chain forward {",
             "    type filter hook forward priority 0; policy drop;",
             "    ct state established,related accept"]
    for src, dst in allowed_flows(lab, segmented):
        lines.append(f"    ip saddr {zone_subnet(lab, src)} ip daddr {zone_subnet(lab, dst)} accept"
                     f"  # {src} -> {dst}")
    lines += ["  }", "}"]
    return "\n".join(lines) + "\n"


def write(plan_dict, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan_dict, indent=2))
    path.with_suffix(".nft").write_text(plan_dict["firewall"])
