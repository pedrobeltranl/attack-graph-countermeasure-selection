"""
Lab description -> the model's Scenario, attack graph and Problem.

A lab (testbed/lab.json) lists zones, allowed inter-zone flows and hosts with
the same roles as agcm.scenario; zone, domain membership and crown-jewel value
come from agcm.scenario.ROLES unless a host overrides them. The vulnerabilities
are not invented here: they come from a scan of the running lab, exported as a
CSV with columns `host,cve`, and their CVSS/EPSS attributes are taken from
data/cve_catalog.json. When no scan exists yet, `example_scan` draws CVEs per
role from the catalog (as the scenario generator does) so the pipeline can be
exercised end to end; such results are flagged `scan = "example"`.
"""

import csv
import json
import random
from pathlib import Path

from agcm.compile_graph import compile_graph
from agcm.countermeasures import build_catalog, select_relevant, zone_catalog
from agcm.evaluate import Evaluator
from agcm.profiles import grounded_profile
from agcm.scenario import ROLES, Host, Scenario, Vuln, _matches, load_catalog
from agcm.solvers.heuristics import Problem
from campaign.instances import _fill_step_zones, penalty_for

LAB = Path(__file__).resolve().parent / "lab.json"


def load_lab(path=LAB):
    lab = json.loads(Path(path).read_text())
    known = set(lab["zones"])
    for h in lab["hosts"]:
        if h["role"] not in ROLES:
            raise ValueError(f"host {h['name']}: unknown role {h['role']}")
        zone = h.get("zone", ROLES[h["role"]][0])
        if zone not in known:
            raise ValueError(f"host {h['name']}: zone {zone} not in lab zones")
    for src, dst in lab["flows"]:
        if src not in known or dst not in known:
            raise ValueError(f"flow {src}->{dst} uses an unknown zone")
    return lab


def zone_subnet(lab, zone):
    """Deterministic private /24 per zone, shared by compose.py and deploy.py."""
    return f"10.66.{lab['zones'].index(zone) + 1}.0/24"


def host_address(lab, host_name):
    hosts = [h["name"] for h in lab["hosts"]]
    zone = host_zone(lab, host_name)
    same = [n for n in hosts if host_zone(lab, n) == zone]
    return zone_subnet(lab, zone).replace(".0/24", f".{10 + same.index(host_name)}")


def host_zone(lab, host_name):
    h = next(h for h in lab["hosts"] if h["name"] == host_name)
    return h.get("zone", ROLES[h["role"]][0])


def load_scan(path):
    """CSV with columns host,cve (one row per finding) -> {host: [cve, ...]}."""
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            out.setdefault(row["host"].strip(), []).append(row["cve"].strip())
    return out


def example_scan(lab, seed=0, per_host=(1, 2)):
    """Placeholder findings drawn from the catalog by role (no real scan yet)."""
    catalog, _ = load_catalog()
    rng = random.Random(seed)
    out = {}
    for h in lab["hosts"]:
        pool = [c for c in catalog if c["AV"] != "PHYSICAL" and _matches(c, ROLES[h["role"]][3])]
        k = min(rng.randint(*per_host), len(pool))
        out[h["name"]] = [c["id"] for c in rng.sample(pool, k)]
    return out


def build_scenario(lab, scan, scan_kind="scan"):
    catalog, source = load_catalog()
    by_id = {c["id"]: c for c in catalog}
    names = {h["name"] for h in lab["hosts"]}
    unknown_hosts = sorted(set(scan) - names)
    if unknown_hosts:
        raise ValueError(f"scan lists hosts not in the lab: {unknown_hosts}")
    missing = sorted({cve for cves in scan.values() for cve in cves if cve not in by_id})
    if missing:
        raise ValueError(f"CVEs not in data/cve_catalog.json (refresh it or drop them): {missing}")
    hosts = []
    for h in lab["hosts"]:
        zone, member, value, _ = ROLES[h["role"]]
        host = Host(h["name"], h["role"], h.get("zone", zone), h.get("domain_member", member),
                    h.get("value", value))
        for cve in scan.get(h["name"], []):
            c = by_id[cve]
            host.vulns.append(Vuln(cve=cve, AV=c["AV"], AC=c["AC"], PR=c["PR"], UI=c["UI"], S=c["S"],
                                   C=c["C"], I=c["I"], A=c["A"], epss=float(c.get("epss") or 0.0),
                                   base_score=float(c["base_score"])))
        hosts.append(host)
    flows = {tuple(f) for f in lab["flows"]}
    meta = {"lab": lab["name"], "catalog": source, "scan": scan_kind,
            "n_hosts": len(hosts), "n_vulns": sum(len(h.vulns) for h in hosts)}
    return Scenario(hosts=hosts, flows=flows, meta=meta)


# Defensive tactics with an executable counterpart in the lab: segmentation (an
# Isolate control on network-access steps) becomes a router rule, Harden and
# Isolate become host nftables rules, Detect marks the host as monitored. Evict,
# Restore, Model and Deceive have no counterpart, so the lab never selects them.
LAB_TACTICS = ("Harden", "Isolate", "Detect")


def build_problem(scenario, budget_frac=0.15, profile="grounded"):
    """Same pipeline as the campaign's per-zone real instances (campaign.instances),
    restricted to the controls the lab can actually enforce (LAB_TACTICS)."""
    g = compile_graph(scenario)
    _fill_step_zones(g)
    cat = zone_catalog(select_relevant(build_catalog(), g), g)
    cat = [c for c in cat if c.tactic in LAB_TACTICS]
    ev = Evaluator(g, cat)
    pr = grounded_profile(cat, budget_fraction=budget_frac) if profile == "grounded" else None
    p = Problem(ev, budget=ev.budget_from_fraction(budget_frac),
                prerequisites=pr.prerequisites if pr else [], exclusions=pr.exclusions if pr else [])
    p.lam_pre = p.lam_exc = penalty_for(ev)
    return p
