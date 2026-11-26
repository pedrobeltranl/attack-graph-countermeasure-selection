"""
Aggregate campaign results into the tables and statistics of the paper.

For every instance we form two reference points:
  certified lb/ub   from the MILP (solve_certified); `ub` is a feasible solution
                    and `lb` a valid lower bound, so gaps against `lb` are
                    conservative and valid even when the MILP times out;
  best known        the best objective found by any method or by the MILP.

Reported per experiment and group:
  mean/max gap to the certified lower bound and to the best known solution,
  fraction of instances where a method attains the best known value,
  mean time and evaluations,
  Friedman test over methods (are the methods different at all?) with mean ranks,
  pairwise Wilcoxon of the proposed method vs each competitor (one-sided), with
  Holm correction, rank-biserial effect size and a bootstrap CI.

Stochastic methods are summarised per instance by their median run before the
paired tests, so each instance contributes one observation.

Usage:
    python -m campaign.analyze --profile smoke
    python -m campaign.analyze --profile full --out paper/tables
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

RESULTS = Path(__file__).resolve().parent / "results"
PROPOSED = "Hybrid AIS-GA+"
EQUAL = "GA (equal evals)"
TIE = 1e-9


def load(profile, outdir=None):
    d = Path(outdir) if outdir else RESULTS / profile
    rows = []
    for f in sorted(d.glob("tasks_shard*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def organise(rows):
    """-> exp -> instance_id -> {'meta','reference','validate','methods':{m:[obj...]}}"""
    data = defaultdict(lambda: defaultdict(lambda: {"methods": defaultdict(list), "runs": defaultdict(list)}))
    for r in rows:
        if not r.get("ok"):
            continue
        node = data[r["exp"]][r["instance_id"]]
        node["meta"] = r.get("meta", {})
        if r["kind"] == "reference":
            node["reference"] = r["result"]
        elif r["kind"] == "validate":
            node["validate"] = r["result"]
        elif r["kind"] == "solve":
            node["methods"][r["method"]].append(r["result"]["obj"])
            node["runs"][r["method"]].append(r["result"])
            # equal-compute control, run inside the proposed method's task
            if "ga_equal_evals_obj" in r["result"]:
                node["methods"][EQUAL].append(r["result"]["ga_equal_evals_obj"])
                node["runs"][EQUAL].append({"obj": r["result"]["ga_equal_evals_obj"],
                                            "evals": r["result"].get("evals")})
            # controls run inside this task (e.g. the equal-wall-time ILS of E14)
            for cm, val in r["result"].get("companions", {}).items():
                node["methods"][cm].append(val)
                node["runs"][cm].append({"obj": val})
            # independent simulated compromise (E8)
            if "sim" in r["result"]:
                node.setdefault("sim", defaultdict(list))[r["method"]].append(r["result"]["sim"])
                node["sim_none"] = r["result"]["sim_none"]
                if "sim_ga_equal_evals" in r["result"]:
                    node["sim"][EQUAL].append(r["result"]["sim_ga_equal_evals"])
    return data


def _gap(v, ref):
    if ref is None or not math.isfinite(ref) or ref <= TIE:
        return None
    return (v - ref) / ref


def summarise(exp_data, group_by):
    groups = defaultdict(list)
    for iid, node in exp_data.items():
        if not node["methods"]:
            continue
        meta = node.get("meta", {})
        key = tuple(meta.get(g) for g in group_by) if group_by else ("all",)
        ref = node.get("reference") or {}
        lb, ub = ref.get("lb"), ref.get("ub")
        per_method = {m: median(v) for m, v in node["methods"].items()}
        cands = list(per_method.values()) + ([ub] if ub is not None else [])
        best = min(cands) if cands else None
        groups[key].append({"iid": iid, "meta": meta, "lb": lb, "ub": ub, "best": best,
                            "per_method": per_method, "runs": node["runs"]})
    return groups


def method_table(entries, methods):
    out = {}
    for m in methods:
        gl, gb, wins, times, evals, objs = [], [], 0, [], [], 0
        for e in entries:
            if m not in e["per_method"]:
                continue
            v = e["per_method"][m]
            objs += 1
            g1, g2 = _gap(v, e["lb"]), _gap(v, e["best"])
            if g1 is not None:
                gl.append(max(0.0, g1))
            if g2 is not None:
                gb.append(max(0.0, g2))
            wins += int(e["best"] is not None and v <= e["best"] + 1e-9)
            for r in e["runs"].get(m, []):
                if r.get("time") is not None:
                    times.append(r["time"])
                if r.get("evals") is not None:
                    evals.append(r["evals"])
        if not objs:
            continue
        out[m] = {"n": objs,
                  "mean_gap_lb": float(np.mean(gl)) if gl else None,
                  "max_gap_lb": float(np.max(gl)) if gl else None,
                  "mean_gap_best": float(np.mean(gb)) if gb else None,
                  "frac_best": wins / objs,
                  "mean_time": float(np.nanmean(times)) if times else None,
                  "mean_evals": float(np.nanmean(evals)) if evals else None}
    return out


def rank_biserial(diff):
    d = diff[np.abs(diff) > TIE]
    if len(d) == 0:
        return 0.0
    ranks = rankdata(np.abs(d), method="average")
    pos, neg = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((pos - neg) / (pos + neg))


def boot_ci(diff, n=4000, seed=0):
    if len(diff) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    means = [rng.choice(diff, len(diff), replace=True).mean() for _ in range(n)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def holm(d):
    items = sorted(d.items(), key=lambda kv: kv[1]["p"])
    run = 0.0
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (len(items) - i) * v["p"]))
        v["p_holm"] = run
    return d


def paired_stats(entries, methods, reference=PROPOSED):
    common = [e for e in entries if reference in e["per_method"]]
    res = {}
    for m in methods:
        if m == reference:
            continue
        pairs = [(e["per_method"][m], e["per_method"][reference]) for e in common if m in e["per_method"]]
        if len(pairs) < 3:
            continue
        a = np.array([p[0] for p in pairs])
        b = np.array([p[1] for p in pairs])
        diff = a - b
        wins = int(np.sum(diff > TIE)); losses = int(np.sum(diff < -TIE))
        p = 1.0 if wins + losses == 0 else float(
            wilcoxon(a, b, alternative="greater", zero_method="wilcox").pvalue)
        res[m] = {"n": len(pairs), "wins": wins, "ties": len(pairs) - wins - losses,
                  "losses": losses, "p": p, "rank_biserial": rank_biserial(diff),
                  "mean_diff": float(diff.mean()), "ci95": boot_ci(diff)}
    return holm(res)


def friedman(entries, methods):
    common = [e for e in entries if all(m in e["per_method"] for m in methods)]
    if len(common) < 3 or len(methods) < 3:
        return None
    mat = np.array([[e["per_method"][m] for m in methods] for e in common])
    # all-tied rows carry no rank information and make the statistic undefined
    if np.allclose(mat.max(axis=1) - mat.min(axis=1), 0.0):
        return None
    try:
        with np.errstate(invalid="ignore", divide="ignore"):
            stat, p = friedmanchisquare(*[mat[:, i] for i in range(mat.shape[1])])
    except ValueError:
        return None
    if not (math.isfinite(stat) and math.isfinite(p)):
        return None
    # average ranks for ties (argsort would break them by column order); values
    # within TIE of each other count as tied
    ranks = np.apply_along_axis(lambda r: rankdata(np.round(r / TIE) * TIE, method="average"), 1, mat)
    return {"n": len(common), "stat": float(stat), "p": float(p),
            "mean_ranks": {m: float(ranks[:, i].mean()) for i, m in enumerate(methods)}}


def convergence(exp_data, thresholds=(0.05, 0.01, 0.0)):
    """Anytime behaviour: generations to come within `t` of each instance's best."""
    per_method = defaultdict(lambda: defaultdict(list))
    curves = defaultdict(list)
    for node in exp_data.values():
        hist = {m: [r["history"] for r in runs if "history" in r]
                for m, runs in node["runs"].items()}
        hist = {m: h for m, h in hist.items() if h}
        if not hist:
            continue
        best = min(min(c[-1] for c in h) for h in hist.values())
        for m, h in hist.items():
            for c in h:
                curves[m].append(c)
                for t in thresholds:
                    tgt = best * (1.0 + t) + 1e-12
                    hit = next((i for i, v in enumerate(c) if v <= tgt), None)
                    per_method[m][t].append(hit if hit is not None else len(c))
    if not per_method:
        return None
    out = {}
    for m, d in per_method.items():
        L = min(len(c) for c in curves[m])
        mean_curve = np.mean(np.array([c[:L] for c in curves[m]]), axis=0)
        out[m] = {"gens_to_target": {str(t): float(np.mean(v)) for t, v in d.items()},
                  "n_runs": len(curves[m]),
                  "mean_curve": [float(v) for v in mean_curve[::max(1, L // 50)]]}
    return out


def validation(vals):
    """Fidelity of predicted risk to the independent simulator (E5).

    Pooled correlation mostly reflects instance size, so the headline numbers
    are within-instance: Spearman over all simulated portfolios of an instance,
    Spearman among neighbours of the proposed portfolio (fidelity near the
    optimum), risk reduction vs. no defence and vs. random portfolios at the
    same budget, and the sign agreement of every pair of method portfolios
    whose predicted risks differ.
    """
    from scipy.stats import spearmanr

    def rho(a, b):
        if len(a) < 3 or np.ptp(a) <= TIE or np.ptp(b) <= TIE:
            return None
        r = spearmanr(a, b).correlation
        return None if math.isnan(r) else float(r)

    within, near, beats_nb, red_none, red_rand = [], [], [], [], []
    conc = disc = 0
    pooled_p, pooled_s = [], []
    for v in vals:
        meth = v["methods"]
        port = list(meth.values()) + [v["none"]] + v.get("random", []) + v.get("neighbours", [])
        r = rho([p["predicted_risk"] for p in port], [p["sim_attack"] for p in port])
        if r is not None:
            within.append(r)
        if PROPOSED in meth:
            s0 = meth[PROPOSED]["sim_attack"]
            nb = v.get("neighbours", [])
            if nb:
                r = rho([p["predicted_risk"] for p in nb], [p["sim_attack"] for p in nb])
                if r is not None:
                    near.append(r)
                beats_nb.append(float(np.mean([p["sim_attack"] >= s0 for p in nb])))
            if v["none"]["sim_attack"] > 0:
                red_none.append(1 - s0 / v["none"]["sim_attack"])
            rnd = [p["sim_attack"] for p in v.get("random", [])]
            if rnd and np.mean(rnd) > 0:
                red_rand.append(1 - s0 / np.mean(rnd))
        ms = list(meth)
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                a, b = meth[ms[i]], meth[ms[j]]
                dp = a["predicted_risk"] - b["predicted_risk"]
                if abs(dp) <= TIE:
                    continue
                ds = a["sim_attack"] - b["sim_attack"]
                conc += int(dp * ds > 0)
                disc += int(dp * ds < 0)
        for p in meth.values():
            pooled_p.append(p["predicted_risk"])
            pooled_s.append(p["sim_attack"])

    stat = lambda xs: None if not xs else {"mean": float(np.mean(xs)), "median": float(np.median(xs)),
                                           "min": float(np.min(xs)), "n": len(xs)}
    methods = list(vals[0]["methods"]) if vals else []
    return {
        "n": len(vals),
        "within_instance_spearman": stat(within),
        "neighbourhood_spearman": stat(near),
        "frac_neighbours_not_better": stat(beats_nb),
        "reduction_vs_none": stat(red_none),
        "reduction_vs_random": stat(red_rand),
        "method_pairs": {"concordant": conc, "discordant": disc},
        "pooled_spearman_methods": rho(pooled_p, pooled_s),
        "per_method": {m: {"mean_sim_attack": float(np.mean([v["methods"][m]["sim_attack"] for v in vals])),
                           "mean_sim_with_detection": float(np.mean(
                               [v["methods"][m]["sim_with_detection"] for v in vals])),
                           "mean_detect_rate": float(np.mean([v["methods"][m]["detect_rate"] for v in vals]))}
                       for m in methods},
    }


def simulated(entries, methods, min_rel_gap=0.01):
    """Paired comparison on simulated compromise (E8), same tests as the model.

    Also reports the reduction vs. no defence and, for every pair of method
    portfolios whose predicted objective differs by more than `min_rel_gap`,
    whether the simulator agrees on which one is better.
    """
    ents = [{"per_method": e["sim"], "model": e["model"], "none": e["none"]} for e in entries]
    conc = disc = 0
    for e in ents:
        ms = [m for m in methods if m in e["per_method"] and m in e["model"]]
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                a, b = e["model"][ms[i]], e["model"][ms[j]]
                if abs(a - b) <= min_rel_gap * max(min(a, b), TIE):
                    continue
                ds = e["per_method"][ms[i]] - e["per_method"][ms[j]]
                conc += int((a - b) * ds > 0)
                disc += int((a - b) * ds < 0)
    return {
        "n_instances": len(ents),
        "mean_sim": {m: float(np.mean([e["per_method"][m] for e in ents if m in e["per_method"]]))
                     for m in methods},
        "reduction_vs_none": {m: float(np.mean([1 - e["per_method"][m] / e["none"]
                                                for e in ents if m in e["per_method"] and e["none"] > 0]))
                              for m in methods},
        "friedman": friedman(ents, methods),
        "paired_vs_proposed": paired_stats(ents, methods),
        "model_sim_pairs": {"concordant": conc, "discordant": disc, "min_rel_gap": min_rel_gap},
    }


def front_levels(exp_data, methods, ref, control):
    """Risk-cost front (E12): mean held-out risk per budget level and the
    sign of ref vs control at each level (per instance, median over runs)."""
    per = defaultdict(lambda: defaultdict(list))
    levels = None
    for node in exp_data.values():
        meds = {}
        for m, rs in node["runs"].items():
            if rs and "held" in rs[0]:
                levels = rs[0]["levels"]
                meds[m] = [median(r["held"][i] for r in rs) for i in range(len(levels))]
        for m, v in meds.items():
            per[m]["levels"].append(v)
        if ref in meds and control in meds:
            per["_wtl"]["pairs"].append([(a, b) for a, b in zip(meds[ref], meds[control])])
    if levels is None:
        return None
    out = {"levels": levels,
           "mean": {m: [float(np.mean([v[i] for v in per[m]["levels"]])) for i in range(len(levels))]
                    for m in methods if per[m]["levels"]}}
    wtl = []
    for i in range(len(levels)):
        ps = [pp[i] for pp in per["_wtl"]["pairs"]]
        wtl.append([sum(a < b - TIE for a, b in ps), sum(abs(a - b) <= TIE for a, b in ps),
                    sum(a > b + TIE for a, b in ps)])
    out["wtl_ref_vs_control"] = wtl
    out["ref"], out["control"] = ref, control
    return out


def comparisons(exp_data, families):
    """Pre-registered paired comparisons (a better than b), Holm within each family.
    Per instance each method is its median run's objective (lower is better)."""
    from scipy.stats import wilcoxon
    per = []
    for node in exp_data.values():
        per.append({m: median(v) for m, v in node["methods"].items()})
    out = {}
    for fam, pairs in families.items():
        res = {}
        for a, b in pairs:
            both = [(e[a], e[b]) for e in per if a in e and b in e]
            if len(both) < 3:
                continue
            x, y = np.array([p[0] for p in both]), np.array([p[1] for p in both])
            d = y - x
            w, l = int(np.sum(d > TIE)), int(np.sum(d < -TIE))
            p = 1.0 if w + l == 0 else float(wilcoxon(y, x, alternative="greater").pvalue)
            res[f"{a} vs {b}"] = {"n": len(both), "wins": w, "ties": len(both) - w - l, "losses": l, "p": p,
                                 "mean_rel_diff": float(np.mean((x - y) / np.maximum(y, TIE)))}
        out[fam] = holm(res)
    return out


def anytime(exp_data, methods, conf):
    """Pre-registered anytime endpoints (E11).

    (1) held-out risk of the best portfolio within `at` evaluations (methods
        that stop earlier keep their final portfolio; the MILP has no budget);
    (2) evaluations to reach the target method's final held-out risk, per run
        at checkpoint resolution (None if never reached), median over runs.
    Both summarised per instance by the median over runs, paired Wilcoxon of
    the proposed method vs each other method, Holm-corrected.
    """
    at, prop, tgt_m = conf["at"], conf["proposed"], conf["target"]
    entries_at, entries_ev, reached = [], [], defaultdict(lambda: [0, 0])
    big = 10 ** 9
    for node in exp_data.values():
        runs = node["runs"]
        if tgt_m not in runs:
            continue
        target = median(r["obj"] for r in runs[tgt_m])
        pm_at, pm_ev = {}, {}
        for m, rs in runs.items():
            vals, evs = [], []
            for r in rs:
                cps = r.get("checkpoints")
                if cps is None:                       # MILP: no evaluation budget
                    vals.append(r["obj"])
                    continue
                upto = [c for c in cps if c["evals"] <= at]
                vals.append(upto[-1]["held"] if upto else r["obj"])
                hit = next((c["evals"] for c in cps if c["held"] <= target + TIE), None)
                evs.append(hit if hit is not None else big)
                reached[m][0] += hit is not None
                reached[m][1] += 1
            pm_at[m] = median(vals)
            if evs:
                pm_ev[m] = median(evs)
        entries_at.append({"per_method": pm_at})
        entries_ev.append({"per_method": pm_ev})
    ev_methods = [m for m in methods if m != "MILP (best-path)"]
    return {
        "at": at, "target": tgt_m,
        "mean_held_at": {m: float(np.mean([e["per_method"][m] for e in entries_at if m in e["per_method"]]))
                         for m in methods},
        "paired_at": paired_stats(entries_at, methods, reference=prop),
        "median_evals_to_target": {m: float(np.median([e["per_method"][m] for e in entries_ev
                                                       if m in e["per_method"]])) for m in ev_methods},
        "frac_runs_reaching_target": {m: reached[m][0] / max(1, reached[m][1]) for m in ev_methods},
        "paired_evals": paired_stats(entries_ev, ev_methods, reference=prop),
    }


def latex_table(name, group_by, groups, methods):
    lines = [f"% {name}", r"\begin{tabular}{l" + "r" * 5 + "}", r"\toprule",
             r"Group & Method & gap$_{lb}$ & \%best & time (s) & evals \\", r"\midrule"]
    for key, entries in sorted(groups.items(), key=lambda kv: str(kv[0])):
        tab = method_table(entries, methods)
        label = ", ".join(f"{g}={v}" for g, v in zip(group_by or ["all"], key))
        for i, (m, v) in enumerate(tab.items()):
            g = "--" if v["mean_gap_lb"] is None else f"{100*v['mean_gap_lb']:.1f}\\%"
            t = "--" if v["mean_time"] is None else f"{v['mean_time']:.1f}"
            ev = "--" if v["mean_evals"] is None else f"{v['mean_evals']:.0f}"
            lines.append(f"{label if i == 0 else ''} & {m} & {g} & {100*v['frac_best']:.0f}\\% & {t} & {ev} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    ap.add_argument("--results", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from campaign.config import experiments
    cfg = experiments(args.profile)
    rows = load(args.profile, args.results)
    if not rows:
        print("no results found")
        return
    n_err = sum(1 for r in rows if not r.get("ok"))
    data = organise(rows)
    outdir = Path(args.out) if args.out else (RESULTS / args.profile)
    outdir.mkdir(parents=True, exist_ok=True)

    report = {"n_tasks": len(rows), "n_errors": n_err, "experiments": {}}
    tex = []
    for exp, exp_data in sorted(data.items()):
        conf = cfg.get(exp, {})
        methods = [m for m in conf.get("methods", []) if m]
        if conf.get("equal_compute"):
            methods.append(EQUAL)
        group_by = conf.get("group_by", [])
        groups = summarise(exp_data, group_by)
        ref = conf.get("proposed", PROPOSED)
        block = {"desc": conf.get("desc", ""), "groups": {}}
        for key, entries in groups.items():
            k = ",".join(str(x) for x in key)
            block["groups"][k] = {
                "n_instances": len(entries),
                "methods": method_table(entries, methods),
                "friedman": friedman(entries, methods),
                "paired_vs_proposed": paired_stats(entries, methods, reference=ref) if ref in methods else {},
            }
        # pooled across groups
        allentries = [e for es in groups.values() for e in es]
        if methods:
            block["pooled"] = {"n_instances": len(allentries),
                               "methods": method_table(allentries, methods),
                               "friedman": friedman(allentries, methods),
                               "paired_vs_proposed": paired_stats(allentries, methods, reference=ref)
                               if ref in methods else {}}
            tex.append(latex_table(f"{exp}: {conf.get('desc','')}", group_by, groups, methods))
        # held-out simulated risk (E10): reduction vs no defence and vs the MILP optimum
        if conf.get("sim_objective"):
            red = defaultdict(lambda: {"none": [], "milp": []})
            for node in exp_data.values():
                runs = node["runs"]
                if not runs:
                    continue
                none = next(iter(runs.values()))[0]["sim_none"]
                milp = median(node["methods"]["MILP (best-path)"]) if "MILP (best-path)" in node["methods"] else None
                for m, v in node["methods"].items():
                    red[m]["none"].append(1 - median(v) / none)
                    if milp:
                        red[m]["milp"].append(1 - median(v) / milp)
            block["held_out"] = {m: {"reduction_vs_none": float(np.mean(r["none"])),
                                     "reduction_vs_milp": float(np.mean(r["milp"])) if r["milp"] else None}
                                 for m, r in red.items()}
        if conf.get("comparisons"):
            block["comparisons"] = comparisons(exp_data, conf["comparisons"])
        if conf.get("front") and not conf.get("comparisons"):
            block["front_levels"] = front_levels(exp_data, methods, ref, conf["front"]["control"])
        if conf.get("anytime"):
            block["anytime"] = anytime(exp_data, methods, conf["anytime"])
        # convergence experiment: evaluations needed to reach a target quality
        conv = convergence(exp_data)
        if conv:
            block["convergence"] = conv
        # validation experiment
        if conf.get("simulate"):
            sgroups = defaultdict(list)
            for node in exp_data.values():
                if "sim" not in node:
                    continue
                meta = node.get("meta", {})
                sgroups[tuple(meta.get(g) for g in group_by)].append({
                    "sim": {m: median(v) for m, v in node["sim"].items()},
                    "model": {m: median(v) for m, v in node["methods"].items()},
                    "none": node["sim_none"]})
            block["simulated"] = simulated([e for es in sgroups.values() for e in es], methods)
            block["simulated_groups"] = {",".join(str(x) for x in k): simulated(es, methods)
                                         for k, es in sorted(sgroups.items(), key=str)}
        vgroups = defaultdict(list)
        for n in exp_data.values():
            if "methods" in n.get("validate", {}):
                meta = n.get("meta", {})
                vgroups[tuple(meta.get(g) for g in group_by) if group_by else ("all",)].append(n["validate"])
        if vgroups:
            block["validation"] = validation([v for vs in vgroups.values() for v in vs])
            block["validation_groups"] = {",".join(str(x) for x in k): validation(vs)
                                          for k, vs in sorted(vgroups.items(), key=str)}
        report["experiments"][exp] = block

    (outdir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    (outdir / "tables.tex").write_text("\n\n".join(tex))

    print(f"tasks={len(rows)} errors={n_err}")
    for exp, block in report["experiments"].items():
        print(f"\n=== {exp}: {block['desc']}")
        pooled = block.get("pooled")
        if pooled:
            for m, v in pooled["methods"].items():
                g = "--" if v["mean_gap_lb"] is None else f"{100*v['mean_gap_lb']:6.2f}%"
                t = "    --" if v["mean_time"] is None else f"{v['mean_time']:6.2f}s"
                print(f"   {m:22s} gap_lb={g}  best={100*v['frac_best']:5.1f}%  t={t}")
            fr = pooled.get("friedman")
            if fr:
                print(f"   Friedman p={fr['p']:.3g} ranks=" +
                      ", ".join(f"{k}:{v:.2f}" for k, v in sorted(fr["mean_ranks"].items(), key=lambda kv: kv[1])))
            for m, v in pooled.get("paired_vs_proposed", {}).items():
                print(f"   vs {m:20s} W/T/L={v['wins']}/{v['ties']}/{v['losses']} "
                      f"p_holm={v['p_holm']:.3g} rb={v['rank_biserial']:.2f}")
        if "convergence" in block:
            print("   convergence (mean generations to reach best+x%):")
            for m, v in sorted(block["convergence"].items(), key=lambda kv: kv[1]["gens_to_target"]["0.0"]):
                g = v["gens_to_target"]
                print(f"     {m:22s} +5%:{g['0.05']:6.1f}  +1%:{g['0.01']:6.1f}  best:{g['0.0']:6.1f}")
        if block.get("comparisons"):
            for fam, res in block["comparisons"].items():
                print(f"   {fam}:")
                for k, v in res.items():
                    print(f"     {k:46s} W/T/L={v['wins']}/{v['ties']}/{v['losses']} "
                          f"mean diff={100*v['mean_rel_diff']:+.2f}% p_holm={v['p_holm']:.3g}")
        if block.get("front_levels"):
            f = block["front_levels"]
            print(f"   front: mean held-out risk per budget level; W/T/L {f['ref']} vs {f['control']}")
            print("     level   " + "  ".join(f"{m[:16]:>16s}" for m in f["mean"]) + "   W/T/L")
            for i, lv in enumerate(f["levels"]):
                print(f"     {lv:5.2f}   " + "  ".join(f"{f['mean'][m][i]:16.4f}" for m in f["mean"])
                      + "   {}/{}/{}".format(*f["wtl_ref_vs_control"][i]))
        if "anytime" in block:
            a = block["anytime"]
            print(f"   anytime: held-out risk within {a['at']} evaluations")
            for m, v in a["mean_held_at"].items():
                print(f"     {m:22s} {v:.4f}")
            for m, v in a["paired_at"].items():
                print(f"     vs {m:20s} W/T/L={v['wins']}/{v['ties']}/{v['losses']} p_holm={v['p_holm']:.3g}")
            print(f"   anytime: evaluations to reach the final held-out risk of {a['target']}")
            for m, v in a["median_evals_to_target"].items():
                print(f"     {m:22s} median={v:,.0f}  runs reaching={100*a['frac_runs_reaching_target'][m]:.0f}%")
            for m, v in a["paired_evals"].items():
                print(f"     vs {m:20s} W/T/L={v['wins']}/{v['ties']}/{v['losses']} p_holm={v['p_holm']:.3g}")
        if "held_out" in block:
            print("   held-out simulated risk (obj above), mean reduction:")
            for m, r in block["held_out"].items():
                vm = "--" if r["reduction_vs_milp"] is None else f"{100*r['reduction_vs_milp']:+6.1f}%"
                print(f"     {m:22s} vs none {100*r['reduction_vs_none']:5.1f}%   vs MILP optimum {vm}")
        if "simulated" in block:
            for k, s in [("pooled", block["simulated"])] + list(block["simulated_groups"].items()):
                print(f"   simulated compromise [{k}] n={s['n_instances']}")
                for m in s["mean_sim"]:
                    print(f"     {m:22s} sim={s['mean_sim'][m]:.4f}  reduction_vs_none={100*s['reduction_vs_none'][m]:5.1f}%")
                for m, v in s["paired_vs_proposed"].items():
                    print(f"     vs {m:20s} W/T/L={v['wins']}/{v['ties']}/{v['losses']} "
                          f"p_holm={v['p_holm']:.3g} rb={v['rank_biserial']:.2f}")
                mp = s["model_sim_pairs"]
                print(f"     model-vs-sim pairs (model gap>{100*mp['min_rel_gap']:.0f}%) "
                      f"concordant/discordant = {mp['concordant']}/{mp['discordant']}")
        if "validation" in block:
            f = lambda s: "--" if s is None else f"{s['mean']:+.2f} (median {s['median']:+.2f}, min {s['min']:+.2f})"
            for k, v in [("pooled", block["validation"])] + list(block["validation_groups"].items()):
                print(f"   validation [{k}] n={v['n']}")
                print(f"     within-instance spearman   {f(v['within_instance_spearman'])}")
                print(f"     neighbourhood spearman     {f(v['neighbourhood_spearman'])}")
                print(f"     neighbours not better      {f(v['frac_neighbours_not_better'])}")
                print(f"     reduction vs none          {f(v['reduction_vs_none'])}")
                print(f"     reduction vs random        {f(v['reduction_vs_random'])}")
                mp = v["method_pairs"]
                print(f"     method pairs concordant/discordant = {mp['concordant']}/{mp['discordant']}"
                      f"  pooled spearman (methods) = {v['pooled_spearman_methods']}")
            for m, s in block["validation"]["per_method"].items():
                print(f"     {m:22s} sim_attack={s['mean_sim_attack']:.4f} "
                      f"sim_detect={s['mean_sim_with_detection']:.4f} detect={s['mean_detect_rate']:.2f}")
    print(f"\nwrote {outdir/'report.json'} and {outdir/'tables.tex'}")


if __name__ == "__main__":
    main()
