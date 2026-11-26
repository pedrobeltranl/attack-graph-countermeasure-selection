"""
Campaign runner: parallel, resumable, shardable.

Every unit of work is one task = (experiment, instance, method, run). Tasks are
independent, so they are distributed over a process pool and, optionally, over
several machines with --shard/--nshards. Each worker appends one JSON line per
finished task; restarting skips tasks already present, so an interrupted or
killed run resumes without losing work.

Reference solutions (certified MILP bounds) and Monte-Carlo validation are
computed once per instance, as separate task kinds, so they are not repeated per
method or per run.

Usage:
    python -m campaign.run --profile smoke                 # local validation
    python -m campaign.run --profile full --workers 32     # server
    python -m campaign.run --profile full --only E1 E3     # subset
    python -m campaign.run --profile full --shard 0 --nshards 4
    python -m campaign.run --profile full --dry-run        # count tasks only
"""

import argparse
import json
import os
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def task_key(t):
    return "::".join(str(t[k]) for k in ("exp", "instance_id", "kind", "method", "run"))


def _enumerate_tasks(experiments, only=None):
    from campaign.instances import instance_id
    tasks = []
    for exp, cfg in experiments.items():
        if only and exp not in only:
            continue
        for spec in cfg["instances"]:
            iid = instance_id(spec)
            if cfg.get("reference"):
                tasks.append({"exp": exp, "kind": "reference", "method": "-", "run": 0,
                              "instance_id": iid, "spec": spec,
                              "params": cfg["reference"]})
            for m in cfg.get("methods", []):
                runs = 1 if m in ("Greedy ROI", "Greedy Incremental", "Greedy+LS", "MILP (best-path)") and cfg.get(
                    "deterministic_once", True) else cfg.get("runs", 1)
                for r in range(runs):
                    tasks.append({"exp": exp, "kind": "solve", "method": m, "run": r,
                                  "instance_id": iid, "spec": spec,
                                  "params": {"record": bool(cfg.get("record")),
                                             "equal_compute": m in cfg.get("equal_compute", []),
                                             "simulate": cfg.get("simulate"),
                                             # detect_scale is a property of the instance
                                             # (which attacker it is solved against), so it
                                             # travels in the spec and is merged in here
                                             "sim_objective": (
                                                 dict(cfg["sim_objective"],
                                                      detect_scale=spec["detect_scale"])
                                                 if cfg.get("sim_objective") and "detect_scale" in spec
                                                 else cfg.get("sim_objective")),
                                             "front": cfg.get("front")}})
            if cfg.get("validate"):
                tasks.append({"exp": exp, "kind": "validate", "method": "-", "run": 0,
                              "instance_id": iid, "spec": spec,
                              "params": cfg["validate"]})
    return tasks


def _run_reference(problem, params):
    from agcm.solvers.exact import solve_certified
    r = solve_certified(problem, time_limit=params.get("time_limit", 600),
                        n_tangents=params.get("n_tangents", 192))
    r.pop("x", None) if params.get("drop_x") else None
    return r


def _run_solve(problem, method, seed, params):
    from agcm.solvers.heuristics import run_solver, solve_ga_evals
    res = run_solver(method, problem, seed=seed, record=params.get("record", False))
    out = {k: res[k] for k in ("obj", "risk", "cost", "time", "evals", "n_selected")}
    out["violations"] = list(res["violations"])
    out["x"] = res["x"]
    if "history" in res:
        out["history"] = res["history"]
    # equal-compute control: a GA given the same number of evaluations
    xg = None
    if params.get("equal_compute"):
        problem.reset_counter()
        xg, og = solve_ga_evals(problem, res["evals"], seed=seed)
        out["ga_equal_evals_obj"] = og
    # independent attacker; draws depend only on the instance and the seed, so
    # every portfolio of an instance faces the same attacker luck
    if params.get("simulate"):
        from agcm.simulation.montecarlo import CommonRandomSimulator
        ev = problem.evaluator
        sim = CommonRandomSimulator(ev.graph, ev.catalog, n_runs=params["simulate"]["n_runs"],
                                    seed=params["simulate"]["seed"])
        for key, x in (("sim", res["x"]), ("sim_none", [0] * problem.n), ("sim_ga_equal_evals", xg)):
            if x is not None:
                o = sim.outcomes(x)
                out[key] = float(o.mean())
                out[key + "_se"] = float(o.std() / len(o) ** 0.5)
        if xg is not None:
            out["ga_equal_evals_risk"] = ev.risk(xg)
    return out


def _run_solve_sim(problem, method, seed, cfg):
    """Optimize the simulated risk (or take the best-path MILP optimum) and score the
    portfolio on held-out attacker draws that no method saw while optimizing."""
    import time
    from agcm.simulation.montecarlo import CommonRandomSimulator, DetectionCRNSimulator
    from agcm.solvers.sim_objective import SimulatedProblem, run_sim_solver
    ev = problem.evaluator
    t0 = time.perf_counter()

    # detect_scale sweeps how much a deployed Detect/Isolate/Evict control
    # actually trips on a covered step: 0 is the plain multi-path attacker
    # (CommonRandomSimulator), 1 the near-perfect detector of DETECT_TACTICS.
    # Both optimization and held-out scoring use the same attacker.
    scale = cfg.get("detect_scale", 0.0)

    def make_sim(n_runs, seed):
        if not scale:
            return CommonRandomSimulator(ev.graph, ev.catalog, n_runs=n_runs, seed=seed)
        return DetectionCRNSimulator(ev.graph, ev.catalog, n_runs=n_runs, seed=seed, detect_scale=scale,
                                     detect_attenuates=cfg.get("detect_attenuates", True))
    if method == "MILP (best-path)":
        from agcm.solvers.exact import solve_certified
        x, opt_obj, evals = solve_certified(problem, time_limit=cfg.get("milp_time_limit", 1800))["x"], None, 0
    else:
        milp_x = None
        if method.endswith("2F"):
            # two-fidelity methods are seeded with the best-path optimum; its
            # solve time is part of their wall time
            from agcm.solvers.exact import solve_certified
            milp_x = solve_certified(problem, time_limit=cfg.get("milp_time_limit", 1800))["x"]
        opt = make_sim(cfg["opt_runs"], cfg["opt_seed"])
        sp = SimulatedProblem.from_problem(problem, opt, cfg["budget"])
        sp.t0 = t0
        x, opt_obj, evals = run_sim_solver(method, sp, seed=seed, milp_x=milp_x)
    dt = time.perf_counter() - t0
    held = make_sim(cfg["eval_runs"], cfg["eval_seed"])
    o = held.outcomes(x)
    vp, ve = problem.violations(x)
    out = {"obj": float(o.mean()), "obj_se": float(o.std() / len(o) ** 0.5),
           "sim_none": held.run([0] * problem.n), "opt_obj": opt_obj,
           "risk": ev.risk(x), "cost": ev.total_cost(x), "time": dt, "evals": evals,
           "n_selected": sum(x), "violations": [vp, ve], "x": x,
           "detect_scale": scale}
    if scale:
        out["detect_rate"] = held.detect_rate(x)
    # anytime curve: best portfolio found within each evaluation budget, scored held-out
    if cfg.get("checkpoints") and method != "MILP (best-path)":
        cps = []
        for c in cfg["checkpoints"]:
            upto = [tr for tr in sp.trace if tr[0] <= c]
            if upto:
                _, secs, _, xc = upto[-1]
                cps.append({"evals": c, "held": held.run(xc), "seconds": secs})
        out["checkpoints"] = cps
    return out


def _run_front(problem, method, seed, cfg):
    """Risk-cost front: one portfolio per budget level, all levels optimized with
    one shared evaluation budget; every portfolio scored on held-out draws.
    obj = mean held-out risk over the levels (the area under the front)."""
    import time
    from agcm.simulation.montecarlo import CommonRandomSimulator
    from agcm.solvers.exact import solve_certified
    from agcm.solvers.sim_objective import solve_front
    ev = problem.evaluator
    # a variant (ablation / sensitivity) overrides the base method, budget,
    # levels, MILP seeding or AIS-GA+ front parameters
    v = cfg.get("variants", {}).get(method, {})
    name, budget = v.get("method", method), cfg["budget"] * v.get("budget_factor", 1)
    levels = v.get("levels", cfg["levels"])
    if method == "AIS-GA+ front (fast)":
        # same algorithm, batched float32 surrogate (timing re-measurement)
        name = "AIS-GA+ front"
    if method.endswith("(equal time)"):
        name, budget = method.replace(" (equal time)", ""), cfg["budget"] * cfg["equal_time_factor"]
    t0 = time.perf_counter()
    milps = []
    for f in levels:
        problem.budget = ev.budget_from_fraction(f)
        milps.append(solve_certified(problem, time_limit=cfg.get("milp_time_limit", 1800))["x"])
    if method == "MILP (best-path)":
        xs = milps
    else:
        opt = CommonRandomSimulator(ev.graph, ev.catalog, n_runs=cfg["opt_runs"], seed=cfg["opt_seed"])
        ts = time.perf_counter()
        xs = [x for x, _ in solve_front(name, problem, levels, opt, budget, seed=seed,
                                        milp_xs=milps if v.get("milp_seed", True) else None,
                                        front_kwargs=v.get("kwargs"))]
        t_solve = time.perf_counter() - ts
    dt = time.perf_counter() - t0
    held = CommonRandomSimulator(ev.graph, ev.catalog, n_runs=cfg["eval_runs"], seed=cfg["eval_seed"])
    h = [held.run(x) for x in xs]
    out = {"obj": float(sum(h) / len(h)), "held": h, "levels": levels, "time": dt,
           "evals": None if method == "MILP (best-path)" else budget,
           "sim_none": held.run([0] * problem.n), "xs": xs}
    if v.get("equal_time_pair"):
        # equal-wall-time control, run right after in the same process: plain ILS
        # per level given exactly the time this method needed (MILP time excluded)
        opt = CommonRandomSimulator(ev.graph, ev.catalog, n_runs=cfg["opt_runs"], seed=cfg["opt_seed"])
        ts = time.perf_counter()
        ys = [x for x, _ in solve_front("ILS front", problem, levels, opt, 10 ** 12, seed=seed,
                                        time_budget=t_solve)]
        hy = [held.run(x) for x in ys]
        out["solve_time"] = t_solve
        out["companions"] = {"ILS front (equal time)": float(sum(hy) / len(hy))}
        out["companion_detail"] = {"ILS front (equal time)": {"held": hy, "xs": ys,
                                                              "time": time.perf_counter() - ts}}
    return out


def _feasible(problem, x):
    return problem.feasible_cost(x) and problem.violations(x) == (0, 0)


def _random_portfolios(problem, k, rng, tries=200):
    """Feasible random portfolios that fill the budget in a random order."""
    out = []
    for _ in range(k * tries):
        if len(out) == k:
            break
        x, c = [0] * problem.n, 0.0
        order = list(range(problem.n))
        rng.shuffle(order)
        for i in order:
            if c + problem.cost[i] <= problem.budget + 1e-9:
                x[i] = 1
                c += problem.cost[i]
        if _feasible(problem, x):
            out.append(x)
    return out


def _neighbours(problem, x0, k, rng, tries=2000):
    """Distinct feasible portfolios at 1-2 bit flips from x0."""
    seen, out = {tuple(x0)}, []
    for _ in range(tries):
        if len(out) == k:
            break
        x = list(x0)
        for i in rng.sample(range(problem.n), min(problem.n, rng.choice((1, 2)))):
            x[i] ^= 1
        if tuple(x) not in seen and _feasible(problem, x):
            seen.add(tuple(x))
            out.append(x)
    return out


def _run_validate(problem, spec, params):
    """Independent Monte-Carlo check of predicted risk (attack channel).

    Simulates, per instance, the portfolios chosen by each method, the empty
    portfolio, feasible random portfolios at the same budget and feasible
    neighbours of the proposed method's portfolio, so that fidelity can be
    measured within each instance and near the optimum, not only pooled.
    """
    import random
    from agcm.simulation.montecarlo import Simulator
    from agcm.solvers.heuristics import run_solver
    ev = problem.evaluator
    n_runs = params.get("n_runs", 400)
    rng = random.Random(spec["seed"])
    sim_a = Simulator(ev.graph, ev.catalog, detection=False)
    sim_d = Simulator(ev.graph, ev.catalog, detection=True)

    def sim(x, detection=False):
        r = sim_a.run(x, n_runs=n_runs, seed=7)
        rec = {"predicted_risk": ev.risk(x), "sim_attack": r.sim_risk,
               "mean_dwell": r.mean_dwell, "n_selected": sum(x)}
        if detection:
            d = sim_d.run(x, n_runs=n_runs, seed=7)
            rec.update(sim_with_detection=d.sim_risk, detect_rate=d.detect_rate)
        return rec

    out = {"methods": {}, "none": sim([0] * problem.n, detection=True)}
    proposed_x = None
    for m in params.get("methods", []):
        r = run_solver(m, problem, seed=params.get("seed", 0))
        out["methods"][m] = sim(r["x"], detection=True)
        if m == params.get("anchor"):
            proposed_x = r["x"]
    out["random"] = [sim(x) for x in _random_portfolios(problem, params.get("n_random", 20), rng)]
    if proposed_x is not None:
        out["neighbours"] = [sim(x) for x in _neighbours(problem, proposed_x,
                                                          params.get("n_neighbours", 20), rng)]
    return out


def execute(task):
    from campaign.instances import build
    t0 = time.perf_counter()
    rec = {k: task[k] for k in ("exp", "kind", "method", "run", "instance_id")}
    try:
        problem, meta = build(task["spec"])
        rec["meta"] = meta
        if task["kind"] == "reference":
            rec["result"] = _run_reference(problem, task["params"])
        elif task["kind"] == "solve" and task["params"].get("front"):
            rec["result"] = _run_front(problem, task["method"], task["run"], task["params"]["front"])
        elif task["kind"] == "solve" and task["params"].get("sim_objective"):
            rec["result"] = _run_solve_sim(problem, task["method"], task["run"],
                                           task["params"]["sim_objective"])
        elif task["kind"] == "solve":
            rec["result"] = _run_solve(problem, task["method"], task["run"], task["params"])
        elif task["kind"] == "validate":
            rec["result"] = _run_validate(problem, task["spec"], task["params"])
        rec["ok"] = True
    except Exception:
        rec["ok"] = False
        rec["error"] = traceback.format_exc(limit=6)
    rec["wall"] = time.perf_counter() - t0
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke", choices=["smoke", "full"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    from campaign.config import experiments
    exps = experiments(args.profile)
    tasks = _enumerate_tasks(exps, args.only)
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]

    outdir = Path(args.out) if args.out else RESULTS / args.profile
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / f"tasks_shard{args.shard}.jsonl"

    done = set()
    for f in outdir.glob("tasks_shard*.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                    if r.get("ok"):
                        done.add(task_key(r))
                except json.JSONDecodeError:
                    continue
    todo = [t for t in tasks if task_key(t) not in done]

    print(f"profile={args.profile} shard={args.shard}/{args.nshards} "
          f"tasks={len(tasks)} done={len(tasks)-len(todo)} todo={len(todo)} workers={args.workers}")
    if args.dry_run:
        from collections import Counter
        for exp, n in sorted(Counter(t["exp"] for t in tasks).items()):
            kinds = Counter(t["kind"] for t in tasks if t["exp"] == exp)
            print(f"  {exp}: {n} tasks ({dict(kinds)}) - {exps[exp]['desc']}")
        return

    (outdir / "env.json").write_text(json.dumps({
        "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "cpu_count": os.cpu_count(), "profile": args.profile,
        "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))

    t0, n_ok, n_err = time.perf_counter(), 0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool, open(outfile, "a") as fh:
        futures = {pool.submit(execute, t): t for t in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            n_ok += bool(rec.get("ok"))
            n_err += not rec.get("ok")
            if i % 20 == 0 or i == len(todo):
                el = time.perf_counter() - t0
                eta = el / i * (len(todo) - i)
                print(f"  {i}/{len(todo)} ok={n_ok} err={n_err} elapsed={el/60:.1f}m eta={eta/60:.1f}m",
                      flush=True)
    print(f"done: ok={n_ok} err={n_err} -> {outfile}")
    if n_err:
        print("NOTE: failed tasks are recorded with ok=false; rerun to retry them.")


if __name__ == "__main__":
    main()
