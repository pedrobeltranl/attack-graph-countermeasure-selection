"""
Declarative definition of the experimental campaign (single source of truth).

Each experiment lists instance specs, methods, repetitions and (optionally) a
certified reference and a Monte-Carlo validation. campaign/run.py expands this
into independent tasks; campaign/analyze.py aggregates the results.

Seeds start at 100 and are disjoint per experiment, and disjoint from every seed
used while developing the algorithm (0-19), so all reported numbers come from
instances never seen during design.

Profiles: "smoke" exercises every code path on a few tasks (local validation);
"full" is the server campaign.
"""

PROPOSED = "Hybrid AIS-GA+"
CORE = "AIS-GA+ core"

MAIN_METHODS = ["Random", "Greedy ROI", "Greedy Incremental", "Greedy+LS",
                "Standard GA", "Standard AIS", "Hybrid AIS-GA", PROPOSED, CORE]
LARGE_METHODS = ["Greedy Incremental", "Greedy+LS", "Standard GA", "Standard AIS",
                 "Hybrid AIS-GA", PROPOSED, CORE]
ABLATION_METHODS = [PROPOSED, CORE, "AIS-GA+ -ls", "AIS-GA+ -crepair",
                    "AIS-GA+ -memory", "AIS-GA+ -diversity", "Hybrid AIS-GA"]

SENSITIVITY = ["nominal", "ac_low", "ac_high", "ui_low", "ui_high",
               "lateral_low", "eff_low", "eff_high", "cost_low", "cost_high"]


def _complex(levels, seeds, n_targets=6, paths_per_tgt=8, scale=None, perturb=None):
    out = []
    for lv in levels:
        for s in seeds:
            spec = {"kind": "complex", "level": lv, "seed": s,
                    "n_targets": n_targets, "paths_per_tgt": paths_per_tgt}
            if scale:
                spec["scale"] = scale
            if perturb:
                spec["perturb"] = perturb
            out.append(spec)
    return out


def _real(sizes, seeds, budgets, profile="sampled", perturb=None):
    out = []
    for size in sizes:
        for s in seeds:
            for b in budgets:
                spec = {"kind": "real", "size": size, "seed": s,
                        "budget_frac": b, "profile": profile}
                if perturb:
                    spec["perturb"] = perturb
                out.append(spec)
    return out


def experiments(profile="full"):
    full = profile == "full"
    S = (lambda a, n: list(range(a, a + n))) if full else (lambda a, n: list(range(a, a + 2)))
    runs = 5 if full else 2
    E = {}

    # --- E1: main claim -----------------------------------------------------
    E["E1"] = {
        "desc": "Gap to the certified optimum across the compositional complexity level",
        "instances": _complex([0.0, 0.25, 0.5, 0.75, 1.0] if full else [0.5, 1.0], S(100, 30)),
        "methods": MAIN_METHODS,
        "runs": runs,
        "reference": {"time_limit": 600 if full else 60},
        "equal_compute": [PROPOSED],
        "group_by": ["level"],
    }

    # --- E2: ablation (more seeds, to reach statistical power) --------------
    E["E2"] = {
        "desc": "Ablation of the AIS-GA+ components on the complex levels",
        "instances": _complex([0.5, 0.75, 1.0] if full else [1.0], S(200, 50)),
        "methods": ABLATION_METHODS,
        "runs": 3 if full else 1,
        "reference": {"time_limit": 600 if full else 60},
        "group_by": ["level"],
    }

    # --- E3: scale, where the MILP no longer certifies ----------------------
    scales = {"L": (12, 12), "XL": (20, 16), "XXL": (30, 20), "XXXL": (40, 30)} if full \
        else {"L": (12, 12)}
    E["E3"] = {
        "desc": "Large instances: certified bounds with a time-limited MILP",
        "instances": [spec for name, (nt, pp) in scales.items()
                      for spec in _complex([0.75, 1.0] if full else [1.0], S(300, 15),
                                           n_targets=nt, paths_per_tgt=pp, scale=name)],
        "methods": LARGE_METHODS,
        "runs": runs,
        "reference": {"time_limit": 1800 if full else 60},
        "equal_compute": [PROPOSED],
        "group_by": ["scale", "level"],
    }

    # --- E4: real data ------------------------------------------------------
    E["E4"] = {
        "desc": "Scenarios from real KEV CVEs / EPSS / ATT&CK-D3FEND, operational profiles",
        "instances": (_real(["S", "M", "L", "XL"] if full else ["S"], S(400, 15),
                            [0.12, 0.2] if full else [0.12])
                      + _real(["M"], S(430, 10), [0.15], profile="grounded")),
        "methods": LARGE_METHODS,
        "runs": runs,
        "reference": {"time_limit": 1800 if full else 60},
        "equal_compute": [PROPOSED],
        "group_by": ["size", "budget_frac", "profile"],
    }

    # --- E5: independent Monte-Carlo validation -----------------------------
    # Per instance: method portfolios + empty + random (same budget) + neighbours
    # of the proposed portfolio, so fidelity is measured within each instance.
    E["E5"] = {
        "desc": "Independent Monte-Carlo attacker on the selected portfolios",
        "instances": _real(["M", "L"] if full else ["S"], S(500, 15), [0.12, 0.2] if full else [0.12]),
        "methods": [],
        "validate": {"methods": ["Greedy Incremental", "Greedy+LS", "Standard GA",
                                 "Hybrid AIS-GA", PROPOSED],
                     "anchor": PROPOSED,
                     "n_random": 20 if full else 5, "n_neighbours": 20 if full else 5,
                     "n_runs": 400 if full else 100, "seed": 0},
        "group_by": ["size", "budget_frac"],
    }

    # --- E8: does the model advantage survive an independent attacker? ------
    # Pre-registered: the complex regimes where the model predicts a gap
    # (E1 levels 0.75/1.0, E3 scales L/XL), fresh seeds, every portfolio
    # simulated with the same common random numbers, paired tests on the
    # simulated compromise. Reported whatever the outcome.
    # Extended (declared before running) from 15/10/10 to 30 seeds per group,
    # every group alike, with seed ranges disjoint from the first batch.
    e8_seeds = ({None: S(800, 30), "L": S(830, 10) + S(860, 20), "XL": S(850, 10) + S(880, 20)}
                if full else {None: S(800, 2), "L": S(830, 2)})
    E["E8"] = {
        "desc": "Simulated compromise (common random numbers) on the complex regimes",
        "instances": (_complex([0.75, 1.0] if full else [1.0], e8_seeds[None])
                      + [spec for name, (nt, pp) in ({"L": (12, 12), "XL": (20, 16)} if full
                                                     else {"L": (12, 12)}).items()
                         for spec in _complex([0.75, 1.0] if full else [1.0], e8_seeds[name],
                                              n_targets=nt, paths_per_tgt=pp, scale=name)]),
        "methods": ["Greedy Incremental", "Greedy+LS", "Standard GA", "Hybrid AIS-GA", PROPOSED],
        "runs": 3 if full else 1,
        "equal_compute": [PROPOSED],
        "simulate": {"n_runs": 10000 if full else 1000, "seed": 1},
        "group_by": ["scale", "level"],
    }

    # --- E9: real KEV data at higher complexity -----------------------------
    # Same real scenarios as E4, but controls are deployed per network zone
    # (zone_catalog: ~60 decisions instead of ~18), with more operational
    # dependencies and tight budgets. Certified MILP reference + simulated
    # compromise with common random numbers. Design fixed before running.
    E["E9"] = {
        "desc": "Real KEV scenarios with per-zone deployment and operational dependencies",
        "instances": [dict(spec, deploy="zone", n_pre=6, n_exc=4)
                      for spec in _real(["M", "L"] if full else ["S"], S(900, 15),
                                        [0.08, 0.15] if full else [0.08])],
        "methods": ["Greedy Incremental", "Greedy+LS", "Standard GA", "Hybrid AIS-GA", PROPOSED],
        "runs": 3 if full else 1,
        "reference": {"time_limit": 1800 if full else 60},
        "equal_compute": [PROPOSED],
        "simulate": {"n_runs": 10000 if full else 1000, "seed": 1},
        "group_by": ["size", "budget_frac"],
    }

    # --- E10: optimizing the simulated (multi-path) risk --------------------
    # The MILP solves the best-path model exactly, but on real networks its
    # optimum is a weak defence against an attacker who exploits any path.
    # Here every method except the MILP optimizes the simulated risk with the
    # same number of evaluations (opt draws), and all portfolios are scored on
    # held-out draws. ILS (iterated Greedy+LS) and GA are the equal-compute
    # controls. Design fixed on development seeds 1-3; fresh seeds here.
    E["E10"] = {
        "desc": "Optimizing simulated multi-path risk vs the exact best-path optimum (real KEV, per-zone)",
        "instances": [dict(spec, deploy="zone", n_pre=6, n_exc=4)
                      for spec in _real(["M", "L"] if full else ["S"], S(950, 15),
                                        [0.08, 0.15] if full else [0.08])],
        "methods": ["MILP (best-path)", "Greedy+LS", "ILS", "Standard GA", PROPOSED],
        "runs": 3 if full else 1,
        "sim_objective": {"budget": 300000 if full else 2000, "opt_runs": 2000, "opt_seed": 101,
                          "eval_runs": 10000 if full else 2000, "eval_seed": 202,
                          "milp_time_limit": 1800 if full else 60},
        "group_by": ["size", "budget_frac"],
    }

    # --- E11: same quality with fewer simulations? (confirmatory) ----------
    # Development seeds 6-8 suggested AIS-GA+ 2F (immune memory seeded with the
    # best-path MILP optimum, surrogate-screened clonal expansion and
    # maturation) reaches the final quality of ILS with ~5x fewer simulated
    # evaluations. Pre-registered endpoints, fixed before running:
    #   (1) held-out risk of the best portfolio found within 10,000 evaluations;
    #   (2) evaluations needed to reach the held-out risk ILS attains with the
    #       full 50,000-evaluation budget.
    # ILS 2F (same seed, same screened maturation) is the control for the
    # immune components. Fresh seeds 980-994.
    E["E11"] = {
        "desc": "Anytime: quality vs simulated evaluations (real KEV, per-zone)",
        "instances": [dict(spec, deploy="zone", n_pre=6, n_exc=4)
                      for spec in _real(["M", "L"] if full else ["S"], S(980, 15),
                                        [0.08, 0.15] if full else [0.08])],
        "methods": ["MILP (best-path)", "Greedy+LS", "ILS", "ILS 2F", "AIS-GA+ 2F"],
        "runs": 3 if full else 1,
        "sim_objective": {"budget": 50000 if full else 3000, "opt_runs": 2000, "opt_seed": 101,
                          "eval_runs": 10000 if full else 2000, "eval_seed": 202,
                          "milp_time_limit": 1800 if full else 60,
                          "checkpoints": [1000, 2500, 5000, 7500, 10000, 15000, 20000, 30000, 50000]
                          if full else [500, 1000, 2000, 3000]},
        "anytime": {"proposed": "AIS-GA+ 2F", "at": 10000 if full else 1000, "target": "ILS"},
        "group_by": ["size", "budget_frac"],
    }

    # --- E12: the risk-cost front with one shared budget (confirmatory) -----
    # Development seeds 6-8: one AIS-GA+ population over 8 budget levels
    # (transfer between neighbouring levels, surrogate-screened clones and
    # maturation) left less held-out risk than independent ILS per level on 6/6
    # instances (-3.5%), mostly at the larger budgets. Pre-registered:
    #   primary    mean held-out risk over the 8 levels, AIS-GA+ front vs plain
    #              ILS per level, both with 100,000 simulated evaluations;
    #   secondary  vs ILS 2F per level; vs plain ILS given 8x the evaluations
    #              (about the same wall time as AIS-GA+ front); per level.
    # Fresh seeds 1000-1014.
    # Added after the run: "AIS-GA+ front (fast)" is the same algorithm with the
    # surrogate evaluated in float32 batches (~2x less wall time), re-run on the
    # same instances only to re-measure wall time and check the quality is unchanged.
    E["E12"] = {
        "desc": "Risk-cost front: one population over 8 budget levels vs ILS per level",
        "instances": [dict(spec, deploy="zone", n_pre=6, n_exc=4)
                      for spec in _real(["M", "L"] if full else ["S"], S(1000, 15), [0.15])],
        "methods": ["MILP (best-path)", "ILS front", "ILS 2F front", "ILS front (equal time)",
                    "AIS-GA+ front", "AIS-GA+ front (fast)"],
        "runs": 1,
        "proposed": "AIS-GA+ front",
        "front": {"levels": [0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25],
                  "budget": 100000 if full else 4000, "equal_time_factor": 8,
                  "opt_runs": 2000, "opt_seed": 101, "eval_runs": 10000 if full else 2000,
                  "eval_seed": 202, "milp_time_limit": 1800 if full else 60, "control": "ILS front"},
        "group_by": ["size"],
    }

    # --- E13: ablation and sensitivity of AIS-GA+ front (confirmatory) -----
    # Design fixed before running; fresh seeds 1100-1109, sizes M and L.
    # A (ablation, 100k evaluations, 8 levels): full AIS-GA+ front vs the same
    #   without level-to-level transfer, without surrogate clone screening, and
    #   without MILP seeding. Hypothesis: transfer (the shared population) is
    #   what beats per-level ILS.
    # B (sensitivity): AIS-GA+ front vs ILS front at 50k and 200k evaluations,
    #   with 4 and with 16 levels, and AIS-GA+ front with p_transfer 0.25/0.75
    #   and 5/20 clones vs ILS front (100k, 8 levels).
    # Every comparison below is paired, one-sided, Holm-corrected within its family.
    L4 = [0.04, 0.08, 0.15, 0.25]
    L16 = [0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.15, 0.17, 0.19, 0.21, 0.23, 0.25]
    A, I = "AIS-GA+ front", "ILS front"
    variants = {
        "AIS-GA+ front -transfer": {"method": A, "kwargs": {"p_transfer": 0.0}},
        "AIS-GA+ front -screening": {"method": A, "kwargs": {"n_clones": 1}},
        "AIS-GA+ front -milp": {"method": A, "milp_seed": False},
        "AIS-GA+ front @50k": {"method": A, "budget_factor": 0.5},
        "ILS front @50k": {"method": I, "budget_factor": 0.5},
        "AIS-GA+ front @200k": {"method": A, "budget_factor": 2},
        "ILS front @200k": {"method": I, "budget_factor": 2},
        "AIS-GA+ front 4L": {"method": A, "levels": L4},
        "ILS front 4L": {"method": I, "levels": L4},
        "AIS-GA+ front 16L": {"method": A, "levels": L16},
        "ILS front 16L": {"method": I, "levels": L16},
        "AIS-GA+ front pt0.25": {"method": A, "kwargs": {"p_transfer": 0.25}},
        "AIS-GA+ front pt0.75": {"method": A, "kwargs": {"p_transfer": 0.75}},
        "AIS-GA+ front c5": {"method": A, "kwargs": {"n_clones": 5}},
        "AIS-GA+ front c20": {"method": A, "kwargs": {"n_clones": 20}},
    }
    E["E13"] = {
        "desc": "Ablation and sensitivity of AIS-GA+ front (risk-cost front)",
        "instances": [dict(spec, deploy="zone", n_pre=6, n_exc=4)
                      for spec in _real(["M", "L"] if full else ["S"], S(1100, 10), [0.15])],
        "methods": [A, I] + list(variants),
        "runs": 1,
        "proposed": None,
        "front": {"levels": [0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25],
                  "budget": 100000 if full else 3000, "equal_time_factor": 8,
                  "opt_runs": 2000, "opt_seed": 101, "eval_runs": 10000 if full else 2000,
                  "eval_seed": 202, "milp_time_limit": 1800 if full else 60, "control": I,
                  "variants": variants},
        "comparisons": {
            "A ablation": [(A, "AIS-GA+ front -transfer"), (A, "AIS-GA+ front -screening"),
                           (A, "AIS-GA+ front -milp"), (A, I)],
            "B budget": [("AIS-GA+ front @50k", "ILS front @50k"), (A, I),
                         ("AIS-GA+ front @200k", "ILS front @200k")],
            "B levels": [("AIS-GA+ front 4L", "ILS front 4L"), (A, I), ("AIS-GA+ front 16L", "ILS front 16L")],
            "B parameters": [("AIS-GA+ front pt0.25", I), ("AIS-GA+ front pt0.75", I),
                             ("AIS-GA+ front c5", I), ("AIS-GA+ front c20", I)],
        },
        "group_by": ["size"],
    }

    # --- E14: AIS-GA+ front without clone screening, equal wall time --------
    # E13 found (post hoc) that dropping surrogate clone screening (n_clones=1)
    # makes AIS-GA+ front 2-3.5x faster and better. Confirmatory, fixed before
    # running, fresh seeds 1200-1214:
    #   primary    mean held-out risk over 8 levels, AIS-GA+ front -screening
    #              vs plain ILS per level given the SAME WALL TIME (run right
    #              after it in the same process, MILP time excluded);
    #   secondary  vs plain ILS per level with the same 100,000 evaluations.
    E["E14"] = {
        "desc": "AIS-GA+ front without clone screening vs ILS at equal wall time",
        "instances": [dict(spec, deploy="zone", n_pre=6, n_exc=4)
                      for spec in _real(["M", "L"] if full else ["S"], S(1200, 15), [0.15])],
        "methods": ["ILS front", "AIS-GA+ front -screening"],
        "runs": 1,
        "proposed": None,
        "front": {"levels": [0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25],
                  "budget": 100000 if full else 3000, "equal_time_factor": 8,
                  "opt_runs": 2000, "opt_seed": 101, "eval_runs": 10000 if full else 2000,
                  "eval_seed": 202, "milp_time_limit": 1800 if full else 60, "control": "ILS front",
                  "variants": {"AIS-GA+ front -screening": {"method": "AIS-GA+ front",
                                                            "kwargs": {"n_clones": 1},
                                                            "equal_time_pair": True}}},
        "comparisons": {
            "primary (equal wall time)": [("AIS-GA+ front -screening", "ILS front (equal time)")],
            "secondary (equal evaluations)": [("AIS-GA+ front -screening", "ILS front")],
        },
        "group_by": ["size"],
    }

    # --- E6: sensitivity to modeled parameters ------------------------------
    E["E6"] = {
        "desc": "Sensitivity of the ranking to modeled parameters (weights, eff, cost)",
        "instances": [spec for pert in (SENSITIVITY if full else ["nominal", "eff_low"])
                      for spec in _real(["M"], S(600, 8), [0.15], perturb=pert)],
        "methods": ["Greedy Incremental", "Greedy+LS", "Standard GA", "Hybrid AIS-GA", PROPOSED],
        "runs": 3 if full else 1,
        "reference": {"time_limit": 600 if full else 60},
        "group_by": ["perturb"],
    }

    # --- E15: robustness to the strength of the detector --------------------
    # E10 showed that optimizing the multi-path risk beats the exact best-path
    # optimum against an attacker who exploits every path and ignores detection.
    # A reviewer may object that a real attacker stops when detected. The model
    # already has a detection-aware attacker, but its nominal weights
    # (DETECT_TACTICS: 0.4/0.3/0.5 per covered step) describe a near-perfect
    # detector: one cheap zone-wide control then drives the risk to zero and
    # every strategy ties, which is exactly what the paper reports. So the
    # question is not "which attacker" but "how strong a detector", and
    # detect_scale sweeps it: 0 is E10's attacker, 1 the near-perfect detector.
    # Each cell optimizes and scores against the same attacker; held-out draws.
    # Pre-registered endpoint: the reduction of held-out compromise of AIS-GA+
    # over the MILP optimum, as a function of detect_scale.
    E["E15"] = {
        "desc": "Robustness of the multi-path advantage to the strength of the detector",
        "instances": [dict(spec, deploy="zone", n_pre=6, n_exc=4, detect_scale=sc)
                      for sc in ([0.03, 0.10, 0.30] if full else [0.10])
                      for spec in _real(["M", "L"] if full else ["S"], S(1500, 10),
                                        [0.08, 0.15] if full else [0.08])],
        "methods": ["MILP (best-path)", "ILS", PROPOSED],
        "runs": 3 if full else 1,
        "sim_objective": {"budget": 50000 if full else 2000, "opt_runs": 2000, "opt_seed": 101,
                          "eval_runs": 10000 if full else 2000, "eval_seed": 202,
                          "milp_time_limit": 1800 if full else 60},
        "comparisons": {
            "multi-path optimization vs the best-path optimum": [
                (PROPOSED, "MILP (best-path)"), ("ILS", "MILP (best-path)")],
        },
        "group_by": ["detect_scale", "size"],
    }

    # --- E16-E18: robustness checks reported in Sections 6.2-6.4 ---------------
    # E16 (D2): alternative exploit-probability models. Does the multi-path
    #   advantage over the best-path optimum survive ignoring EPSS ("none") or
    #   using it raw, without the 0.5 floor ("raw")?
    E["E16"] = {
        "desc": "Multi-path advantage under alternative probability models",
        "instances": [dict(spec, deploy="zone", n_pre=6, n_exc=4)
                      for pert in (["epss_none", "epss_raw"] if full else ["epss_none"])
                      for spec in _real(["M", "L"] if full else ["S"], S(1700, 5),
                                        [0.08, 0.15] if full else [0.08], perturb=pert)],
        "methods": ["MILP (best-path)", "ILS", PROPOSED],
        "runs": 1,
        "sim_objective": {"budget": 100000 if full else 2000, "opt_runs": 2000, "opt_seed": 101,
                          "eval_runs": 10000 if full else 2000, "eval_seed": 202,
                          "milp_time_limit": 1800 if full else 60},
        "group_by": ["perturb", "size"],
    }
    # E17 (D3): ILS per level with a sequential warm start, on the E14 instances
    #   (same specs -> same instance ids), compared offline with E14's
    #   "AIS-GA+ front -screening" and "ILS front".
    E["E17"] = {
        "desc": "Warm-started sequential ILS front on the E14 instances",
        "instances": [dict(spec, deploy="zone", n_pre=6, n_exc=4)
                      for spec in _real(["M", "L"] if full else ["S"], S(1200, 15), [0.15])],
        "methods": ["ILS front (warm)"],
        "runs": 1,
        "front": {"levels": [0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25],
                  "budget": 100000 if full else 3000, "opt_runs": 2000, "opt_seed": 101,
                  "eval_runs": 10000 if full else 2000, "eval_seed": 202,
                  "milp_time_limit": 1800 if full else 60},
        "group_by": ["size"],
    }
    # E18 (D4): E15 at kappa=0.10 but Detect controls do not attenuate steps,
    #   they only stop the attacker.
    E["E18"] = {
        "desc": "Detector sweep point without detection attenuation",
        "instances": [dict(spec, deploy="zone", n_pre=6, n_exc=4, detect_scale=0.10)
                      for spec in _real(["M", "L"] if full else ["S"], S(1500, 10),
                                        [0.08, 0.15] if full else [0.08])],
        "methods": ["MILP (best-path)", "ILS", PROPOSED],
        "runs": 1,
        "sim_objective": {"budget": 50000 if full else 2000, "opt_runs": 2000, "opt_seed": 101,
                          "eval_runs": 10000 if full else 2000, "eval_seed": 202,
                          "milp_time_limit": 1800 if full else 60, "detect_attenuates": False},
        "group_by": ["size"],
    }

    # --- E7: anytime / convergence behaviour --------------------------------
    E["E7"] = {
        "desc": "Convergence: best-so-far objective per generation",
        "instances": _complex([0.75, 1.0] if full else [1.0], S(700, 10)),
        "methods": ["Standard GA", "Standard AIS", "Hybrid AIS-GA", PROPOSED, CORE],
        "runs": 10 if full else 1,
        "record": True,
        "group_by": ["level"],
    }
    return E
