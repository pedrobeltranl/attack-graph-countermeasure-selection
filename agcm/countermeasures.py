"""
Countermeasure catalog and coverage against graph steps.

Each countermeasure is a D3FEND-aligned control with a cost, an effectiveness
in [0, 1), and a scope: the set of ATT&CK tags and/or zones whose steps it
reduces. When a countermeasure c covers a step s, selecting c multiplies the
step weight p_s by (1 - eff_c); several covering countermeasures compound
multiplicatively. A step weight therefore becomes

    p_s(x) = p_s * prod_{c covers s, x_c=1} (1 - eff_c)

which is exactly the residual-attenuation form of article 1, lifted from the
asset level to the attack-step level.

The catalog is derived from data/d3fend_mapping.json: D3FEND techniques are
grouped into deployable controls by tactic, and each control covers the ATT&CK
tags it is mapped to. Cost and effectiveness are modeled parameters (varied in
the sensitivity analysis), assigned per D3FEND tactic.
"""

import json
from dataclasses import dataclass, field

from agcm.knowledge.fetch import D3FEND_MAPPING

# per-D3FEND-tactic default effectiveness and relative cost (assumptions)
TACTIC_PROFILE = {
    "Harden":  {"eff": 0.70, "cost": 2.5},
    "Isolate": {"eff": 0.60, "cost": 2.0},
    "Detect":  {"eff": 0.35, "cost": 1.2},
    "Deceive": {"eff": 0.25, "cost": 1.0},
    "Evict":   {"eff": 0.50, "cost": 1.5},
    "Restore": {"eff": 0.20, "cost": 1.8},
    "Model":   {"eff": 0.15, "cost": 0.8},
}
# network-access ("NET") steps can be cut by segmentation / firewalling
SEGMENTATION = {"id": "D3-NTF*", "label": "Network Segmentation", "tactic": "Isolate",
                "eff": 0.85, "cost": 3.0, "tags": ("NET",)}


@dataclass
class Countermeasure:
    id: str
    label: str
    tactic: str
    cost: float
    eff: float
    tags: tuple = ()          # ATT&CK tags whose steps it covers
    zones: tuple = ()         # if set, restricts coverage to these zones
    d3fend: tuple = ()        # underlying D3FEND technique ids


def build_catalog(mapping_path=D3FEND_MAPPING, max_per_technique=None):
    """One deployable control per (ATT&CK technique, D3FEND tactic) group."""
    data = json.loads(open(mapping_path).read())["mapping"]
    groups = {}   # (tag, tactic) -> list of (d3fend_id, label)
    for tag, defs in data.items():
        for did, info in defs.items():
            tactic = info.get("tactic") or "Detect"
            groups.setdefault((tag, tactic), []).append((did, info["label"]))

    cms, seen = [], {}
    for (tag, tactic), members in sorted(groups.items()):
        prof = TACTIC_PROFILE.get(tactic, TACTIC_PROFILE["Detect"])
        rep_id = sorted(m[0] for m in members)[0]
        key = (rep_id, tactic)
        if key in seen:
            seen[key].tags = tuple(sorted(set(seen[key].tags) | {tag}))
            continue
        cm = Countermeasure(
            id=f"{rep_id}|{tactic}", label=f"{tactic}: {sorted(members)[0][1]}",
            tactic=tactic, cost=prof["cost"], eff=prof["eff"], tags=(tag,),
            d3fend=tuple(sorted(m[0] for m in members)),
        )
        seen[key] = cm
        cms.append(cm)

    cms.append(Countermeasure(SEGMENTATION["id"], SEGMENTATION["label"], SEGMENTATION["tactic"],
                              SEGMENTATION["cost"], SEGMENTATION["eff"], SEGMENTATION["tags"]))
    cms.sort(key=lambda c: c.id)
    return cms


def covers(cm, step):
    if cm.zones and step.zone not in cm.zones:
        return False
    return bool(set(cm.tags) & set(step.tags))


def coverage_matrix(catalog, graph):
    """Boolean matrix M[k][j] = countermeasure k covers step j (as list of sets)."""
    cover_steps = [set() for _ in catalog]           # k -> set of step indices
    step_cover = [[] for _ in graph.steps]           # j -> list of cm indices
    for k, cm in enumerate(catalog):
        for j, s in enumerate(graph.steps):
            if covers(cm, s):
                cover_steps[k].add(j)
                step_cover[j].append(k)
    return cover_steps, step_cover


def select_relevant(catalog, graph):
    """Keep only countermeasures that cover at least one step of this graph."""
    cover_steps, _ = coverage_matrix(catalog, graph)
    return [cm for cm, cov in zip(catalog, cover_steps) if cov]


def zone_catalog(catalog, graph):
    """Per-zone deployment: one copy of each control per network zone it covers.

    A network-wide control (e.g. an EDR policy) is in practice rolled out per
    segment, at a cost that grows with the segment. Each copy covers only the
    steps whose target host is in its zone, and costs base_cost * sqrt(h_z / h),
    with h_z the hosts in zone z and h the mean hosts per zone (a modeled
    assumption, varied like the other cost parameters).
    """
    hosts = {}
    for s in graph.steps:
        if s.zone is not None and s.host is not None:
            hosts.setdefault(s.zone, set()).add(s.host)
    if not hosts:
        return list(catalog)
    mean_h = sum(len(h) for h in hosts.values()) / len(hosts)
    out = []
    for cm in catalog:
        for z in sorted(hosts):
            zc = Countermeasure(
                id=f"{cm.id}@{z}", label=f"{cm.label} @ {z}", tactic=cm.tactic,
                cost=cm.cost * (len(hosts[z]) / mean_h) ** 0.5, eff=cm.eff,
                tags=cm.tags, zones=(z,), d3fend=cm.d3fend)
            if any(covers(zc, s) for s in graph.steps):
                out.append(zc)
    return out
