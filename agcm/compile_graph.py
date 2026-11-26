"""
Compile a Scenario into the abstract Graph of agcm.graph.

The mapping is a deterministic rewrite of CVSS attributes into graph edges,
following the standard reachability semantics used by attack-graph tools:

  state facts   s:<host>:user | s:<host>:root   (control level over a host)
                hold:<zone>                      (a controlled host in a zone)
                net:<host>                        (host is network-reachable)
                k:user | k:admin                  (reusable domain credentials)
  initial fact  start                             (attacker root position)

CVSS attribute -> edge:
  AV in {NETWORK, ADJACENT}, PR=NONE, UI=NONE : net(h)            -> s(h,lvl)
  AV in {NETWORK, ADJACENT}, PR in {LOW,HIGH} : net(h)+k(..)      -> s(h,lvl)
  UI=REQUIRED on a user endpoint              : start             -> s(h,user)
  AV=LOCAL                                     : s(h,user)         -> s(h,root)
  lvl = root iff C=I=A=HIGH else user.

Edge weight p = ac_factor(AC) * (0.5 + 0.5*epss), with the user-interaction and
credential-step weights taken from `weights` (all assumptions, varied in the
sensitivity study). Values below p_min are dropped so the graph stays sparse.
"""

from agcm import graph as G
from agcm.scenario import generate_scenario

DEFAULT_WEIGHTS = {
    "ac": {"LOW": 0.9, "HIGH": 0.5},
    "ui_endpoint": 0.3,     # user-endpoint client-side step
    "endpoint_primitive": 0.05,
    "cred_from_host": 0.9,  # reuse credentials found on a controlled domain host
    "cred_primitive": 0.02, # per endpoint: obtain reusable user credential
    "cred_admin": {"endpoint": 0.3, "default": 0.6},  # escalate to admin credential
    "lateral_admin": 0.9,
    "lateral_user": 0.7,
    "p_min": 0.02,
}


def _lvl(v):
    return "root" if (v.C == v.I == v.A == "HIGH") else "user"


def _w(v, weights):
    # epss_mode (robustness check of the probability model, Section 6.2):
    #   "floor" (default) ac * (0.5 + 0.5*epss); "none" ignores EPSS; "raw" ac * epss
    mode = weights.get("epss_mode", "floor")
    ac = weights["ac"].get(v.AC, 0.7)
    if mode == "none":
        return ac
    if mode == "raw":
        return ac * v.epss
    return ac * (0.5 + 0.5 * v.epss)


def compile_graph(scenario, weights=None):
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    hosts = scenario.hosts
    endpoints = {h.name for h in hosts if h.role == "workstation"}

    facts = {"start", "k:user", "k:admin"}
    for h in hosts:
        facts |= {f"s:{h.name}:user", f"s:{h.name}:root", f"net:{h.name}", f"hold:{h.zone}"}
    steps = []
    add = steps.append

    for h in hosts:
        su, sr = f"s:{h.name}:user", f"s:{h.name}:root"
        add(G.Step(f"imply:{h.name}", [sr], su, 1.0, host=h.name, kind="imply"))
        add(G.Step(f"hold:{h.name}", [su], f"hold:{h.zone}", 1.0, host=h.name, zone=h.zone, kind="imply"))

        # network reachability from any zone the firewall policy permits
        for (src, dst) in sorted(scenario.flows):
            if dst != h.zone:
                continue
            pre = "start" if src == "internet" else f"hold:{src}"
            add(G.Step(f"reach:{src}->{h.name}", [pre], f"net:{h.name}", 1.0,
                       tags=("NET",), host=h.name, zone=h.zone, src_zone=src, kind="reach"))

        for v in h.vulns:
            p = _w(v, w)
            lvl = _lvl(v)
            post = f"s:{h.name}:{lvl}"
            if v.UI == "REQUIRED":
                if h.role == "workstation":
                    add(G.Step(f"ui:{v.cve}@{h.name}", ["start"], f"s:{h.name}:user",
                               max(w["p_min"], w["ui_endpoint"] * p),
                               tags=("T1566", "T1203"), host=h.name, ref=v.cve, kind="edge"))
                continue
            if v.AV == "LOCAL":
                if p >= w["p_min"]:
                    add(G.Step(f"esc:{v.cve}@{h.name}", [f"s:{h.name}:user"], f"s:{h.name}:root", p,
                               tags=("T1068",), host=h.name, ref=v.cve, kind="edge"))
                continue
            tags = ("T1190",) if h.zone == "dmz" else ("T1210",)
            pre = [f"net:{h.name}"]
            if v.PR == "LOW":
                pre.append("k:user")
            elif v.PR == "HIGH":
                pre.append("k:admin")
            if p >= w["p_min"]:
                add(G.Step(f"rce:{v.cve}@{h.name}", pre, post, p, tags=tags, host=h.name, ref=v.cve, kind="edge"))

        # reusable-credential acquisition and admin escalation on domain hosts
        if h.domain_member:
            add(G.Step(f"getk:{h.name}", [f"s:{h.name}:user"], "k:user", w["cred_from_host"],
                       tags=("T1003",), host=h.name, kind="edge"))
            pk = w["cred_admin"]["endpoint"] if h.role == "workstation" else w["cred_admin"]["default"]
            add(G.Step(f"getka:{h.name}", [f"s:{h.name}:root"], "k:admin", pk,
                       tags=("T1003",), host=h.name, kind="edge"))

    # primitive endpoint steps: no-CVE initial access against user endpoints
    for h in hosts:
        if h.name in endpoints:
            add(G.Step(f"prim:{h.name}", ["start"], f"s:{h.name}:user", w["endpoint_primitive"],
                       tags=("T1566",), host=h.name, kind="edge"))
            add(G.Step(f"primk:{h.name}", ["start"], "k:user", w["cred_primitive"],
                       tags=("T1566",), host=h.name, kind="edge"))

    # lateral movement with valid credentials to any reachable domain host
    for h in hosts:
        if not h.domain_member:
            continue
        add(G.Step(f"lat-a:{h.name}", [f"net:{h.name}", "k:admin"], f"s:{h.name}:root", w["lateral_admin"],
                   tags=("T1021",), host=h.name, kind="edge"))
        add(G.Step(f"lat-u:{h.name}", [f"net:{h.name}", "k:user"], f"s:{h.name}:user", w["lateral_user"],
                   tags=("T1021",), host=h.name, kind="edge"))

    targets = {}
    for h in hosts:
        if h.value > 0:
            targets[f"s:{h.name}:root"] = h.value

    facts = sorted(facts)
    meta = {**scenario.meta, "weights": {k: v for k, v in w.items() if k != "ac"}}
    g = G.Graph(facts, steps, ["start"], targets, meta)
    return g


def scenario_graph(size="M", seed=0, weights=None):
    return compile_graph(generate_scenario(size=size, seed=seed), weights=weights)
