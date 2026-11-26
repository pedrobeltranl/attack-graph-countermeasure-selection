"""
Build a Problem from a declarative instance spec (one dict per instance).

Spec kinds:
  {"kind": "complex", "level": 0.75, "seed": 7, "n_targets": 6, "paths_per_tgt": 8}
      parametric instance from agcm.complexity (compositional difficulty).
  {"kind": "real", "size": "M", "seed": 7, "budget_frac": 0.12,
   "profile": "sampled"|"grounded"|"none", "perturb": "eff_low"}
      scenario compiled from the real KEV/EPSS/D3FEND data.

Both kinds accept an optional "perturb" naming an entry of PERTURBATIONS, used
by the sensitivity experiment to re-generate the instance under modified modeled
parameters (graph weights, countermeasure effectiveness, costs).

Penalty scaling: prerequisite/exclusion penalties are set to
`max(7, 1.5 * total target value)` so that violating a constraint can never pay
off. The certified MILP enforces the same relations as hard constraints, so the
heuristics and the reference solve the same problem.
"""

import copy

from agcm.complexity import make_complex_instance
from agcm.compile_graph import compile_graph
from agcm.countermeasures import build_catalog, select_relevant, zone_catalog
from agcm.evaluate import Evaluator
from agcm.profiles import grounded_profile, sample_profile
from agcm.scenario import generate_scenario
from agcm.solvers.heuristics import Problem

# modeled-parameter perturbations for the sensitivity experiment
PERTURBATIONS = {
    "nominal": {},
    "ac_low": {"weights": {"ac": {"LOW": 0.72, "HIGH": 0.40}}},
    "ac_high": {"weights": {"ac": {"LOW": 0.99, "HIGH": 0.60}}},
    "ui_low": {"weights": {"ui_endpoint": 0.15}},
    "ui_high": {"weights": {"ui_endpoint": 0.45}},
    "lateral_low": {"weights": {"lateral_admin": 0.70, "lateral_user": 0.50}},
    "eff_low": {"eff_scale": 0.80},
    "eff_high": {"eff_scale": 1.20},
    "cost_low": {"cost_scale": 0.80},
    "cost_high": {"cost_scale": 1.20},
    # alternative exploit-probability models (robustness check of Section 6.2)
    "epss_none": {"weights": {"epss_mode": "none"}},
    "epss_raw": {"weights": {"epss_mode": "raw"}},
}


def penalty_for(evaluator, floor=7.0, factor=1.5):
    """Penalty large enough that a constraint violation never beats feasibility."""
    total_value = sum(v for _, v in evaluator.targets)
    return max(floor, factor * total_value)


def _apply_cm_perturbation(catalog, pert):
    if not pert:
        return catalog
    eff_s, cost_s = pert.get("eff_scale"), pert.get("cost_scale")
    if eff_s is None and cost_s is None:
        return catalog
    out = []
    for cm in catalog:
        c = copy.copy(cm)
        if eff_s is not None:
            c.eff = min(0.98, max(0.01, c.eff * eff_s))
        if cost_s is not None:
            c.cost = max(0.01, c.cost * cost_s)
        out.append(c)
    return out


def _fill_step_zones(graph):
    """Give every host-bound step the zone of its host (CVE edges carry only the host)."""
    host_zone = {s.host: s.zone for s in graph.steps if s.host and s.zone}
    for s in graph.steps:
        if s.zone is None and s.host in host_zone:
            s.zone = host_zone[s.host]


def build(spec):
    """Return (problem, meta). meta records everything needed to reproduce."""
    spec = dict(spec)
    pert_name = spec.get("perturb", "nominal")
    pert = PERTURBATIONS.get(pert_name, {})

    if spec["kind"] == "complex":
        g, cat, p, prof = make_complex_instance(
            spec["level"], seed=spec["seed"],
            n_targets=spec.get("n_targets", 6),
            paths_per_tgt=spec.get("paths_per_tgt", 8),
        )
        if pert:
            cat = _apply_cm_perturbation(cat, pert)
            ev = Evaluator(g, cat)
            p = Problem(ev, budget=ev.budget_from_fraction(prof["budget_frac"]),
                        prerequisites=p.prerequisites, exclusions=p.exclusions)
        meta = {**prof, **spec}
    elif spec["kind"] == "real":
        scen = generate_scenario(size=spec["size"], seed=spec["seed"])
        g = compile_graph(scen, weights=pert.get("weights"))
        cat = select_relevant(build_catalog(), g)
        if spec.get("deploy") == "zone":
            _fill_step_zones(g)
            cat = zone_catalog(cat, g)
        cat = _apply_cm_perturbation(cat, pert)
        ev = Evaluator(g, cat)
        prof_kind = spec.get("profile", "sampled")
        bf = spec.get("budget_frac", 0.15)
        if prof_kind == "sampled":
            pr = sample_profile(cat, seed=spec["seed"], budget_fraction=bf,
                                n_pre=spec.get("n_pre", 3), n_exc=spec.get("n_exc", 2))
        elif prof_kind == "grounded":
            pr = grounded_profile(cat, budget_fraction=bf)
        else:
            pr = None
        p = Problem(ev, budget=ev.budget_from_fraction(bf),
                    prerequisites=pr.prerequisites if pr else [],
                    exclusions=pr.exclusions if pr else [])
        meta = {**spec, "n_cms": len(cat), "n_steps": len(g.steps),
                "n_targets": len(g.targets), "catalog": scen.meta.get("catalog"),
                "profile_name": pr.name if pr else "none"}
    else:
        raise ValueError(f"unknown instance kind {spec['kind']}")

    lam = penalty_for(p.evaluator)
    p.lam_pre = p.lam_exc = lam
    meta["penalty"] = lam
    meta["perturb"] = pert_name
    meta["id"] = instance_id(spec)
    return p, meta


def instance_id(spec):
    keys = ("kind", "level", "size", "seed", "n_targets", "paths_per_tgt",
            "budget_frac", "profile", "perturb", "scale", "deploy", "n_pre", "n_exc")
    return "|".join(f"{k}={spec[k]}" for k in keys if k in spec)
