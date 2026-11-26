"""
Run the lab validation end to end (scan -> plan -> deploy -> emulate -> results).

Stages, each resumable (existing outputs are kept and skipped):

  1. preflight   docker reachable, approval recorded, real images configured,
                 the three operator hooks set, generated labs isolated.
                 Nothing else runs unless every check passes.
  2. scan        bring up the baseline lab, run the scan hook -> runs/scan.csv,
                 tear the lab down.
  3. plan        python -m testbed.plan on the scan -> runs/plans/...
  4. emulate     for every plan (and "none"): N times bring up a fresh lab with
                 the plan's router ruleset, apply the plan's host profiles,
                 run the emulation hook (one outcome line), tear the lab down.
  5. results     testbed.results -> runs/plans/emulation_report.json

The scan, profile and emulation steps are the operators' commands (lab_config
hooks, see hook_contracts there); this module only orchestrates the isolated
lab around them.

    python -m testbed.run_lab --check     # preflight only
    python -m testbed.run_lab             # everything
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from testbed.compose import generate
from testbed.lab import LAB, load_lab

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "lab_config.json"
RUNS = HERE / "runs"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def preflight(lab, cfg):
    problems = []
    try:
        subprocess.run(["docker", "info"], check=True, capture_output=True, timeout=60)
    except Exception as e:
        problems.append(f"docker daemon not reachable ({e.__class__.__name__})")
    if not cfg.get("approved_by") or not cfg.get("approval_date"):
        problems.append("approval not recorded (approved_by / approval_date in lab_config.json)")
    images = [h["image"] for h in lab["hosts"]] + [lab["router_image"], lab["adversary_agent_image"]]
    if any(i.startswith("APPROVED_") for i in images):
        problems.append("lab.json still has APPROVED_* image placeholders")
    for hook in ("scan_cmd", "apply_profiles_cmd", "emulation_cmd"):
        if not cfg["hooks"].get(hook):
            problems.append(f"hook {hook} not configured")
        elif "{lab}" not in cfg["hooks"][hook]:
            # without it the hook would silently load the default (medium) topology
            problems.append(f"hook {hook} does not receive the lab topology ({{lab}})")
    try:
        generate(lab)                       # raises if the lab would not be isolated
    except Exception as e:
        problems.append(f"generated lab is not isolated: {e}")
    return problems


def hook(cfg, name, **kw):
    cmd = cfg["hooks"][name].format(**{k: shlex.quote(str(v)) for k, v in kw.items()})
    log(f"hook {name}: {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def compose(project, path, *args):
    subprocess.run(["docker", "compose", "-p", project, "-f", str(path), *args], check=True)


def boot_timeout(lab, per_host=12, floor=240):
    """How long to wait for every vulnerable service to answer.

    Scales with the lab: on the 42-host topology ~84 containers start at once
    and the JVM services (Tomcat, Jenkins) are the last to listen, so a fixed
    240 s would time out and silently emulate against a half-booted lab."""
    return max(floor, per_host * len(lab["hosts"]))


def up(project, path, settle, lab=None, timeout=None):
    """Bring the lab up and wait until every vulnerable service is listening.

    `settle` lets the route sidecars finish; then, if `lab` is given, the router
    is polled until all vulnerable ports answer (JVM services can take a while
    when many hosts start at once), so neither the scan nor an emulation run
    starts against a service that is still booting."""
    compose(project, path, "up", "-d", "--force-recreate", "--renew-anon-volumes", "--remove-orphans")
    time.sleep(settle)
    if lab is None:
        return
    if timeout is None:
        timeout = boot_timeout(lab)
    from testbed.hooks.scan import open_targets, vulnerable_targets
    targets = vulnerable_targets(lab)
    want = {(a, p) for _, a, p in targets}
    t0 = time.time()
    while True:
        got = open_targets(project, lab, targets)
        if want <= got:
            return
        if time.time() - t0 > timeout:
            missing = sorted(h for h, a, p in targets if (a, p) not in got)
            log(f"WARNING: services not listening after {timeout}s: {missing}")
            return
        time.sleep(5)


def down(project, path):
    compose(project, path, "down", "-v", "--remove-orphans")


def write_compose(lab, plan, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(generate(lab, plan), indent=2))
    return path


def done_runs(outcomes):
    if not outcomes.exists():
        return set()
    out = set()
    for line in outcomes.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out.add((r["method"], round(float(r.get("budget_frac", 0.0)), 4), int(r["run"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", default=str(LAB))
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--runs", default=str(RUNS), help="run directory (scan/plans/outcomes)")
    ap.add_argument("--check", action="store_true", help="preflight only")
    args = ap.parse_args()
    lab, cfg = load_lab(args.lab), json.loads(Path(args.config).read_text())
    runs = Path(args.runs)

    problems = preflight(lab, cfg)
    if problems:
        log("preflight FAILED, lab validation not started:")
        for p in problems:
            log(f"  - {p}")
        sys.exit(3)
    log("preflight OK")
    if args.check:
        return

    project, settle = cfg["compose_project"], cfg["settle_seconds"]
    runs.mkdir(parents=True, exist_ok=True)

    # 2. scan the baseline lab
    scan = runs / "scan.csv"
    if not scan.exists():
        base = write_compose(lab, None, runs / "baseline" / "docker-compose.yml")
        up(project, base, settle, lab)
        try:
            hook(cfg, "scan_cmd", project=project, lab=args.lab, out=scan)
        finally:
            down(project, base)
    log(f"scan: {scan}")

    # 3. plans from the scanned lab
    plans_dir = runs / "plans"
    if not (plans_dir / "index.json").exists():
        subprocess.run([sys.executable, "-m", "testbed.plan", "--lab", args.lab, "--scan", str(scan),
                        "--levels", *map(str, cfg["levels"]), "--methods", *cfg["methods"],
                        "--evals", str(cfg["evals"]), "--n-clones", str(cfg["n_clones"]),
                        "--out", str(plans_dir)], check=True)
    index = json.loads((plans_dir / "index.json").read_text())

    # 4. deploy and emulate, N fresh labs per plan. One outcomes file per attacker
    # profile, so the cube's runs don't collide in the done-set.
    attacker = os.environ.get("LAB_ATTACKER", "standard")
    outcomes = runs / f"outcomes_{attacker}.jsonl"
    done = done_runs(outcomes)
    todo = [("none", 0.0, None)] + [(p["method"], p["budget_frac"], p["plan"]) for p in index["plans"]]
    for method, level, plan_path in todo:
        plan = json.loads(Path(plan_path).read_text()) if plan_path else None
        path = write_compose(lab, plan, runs / "deploy" / f"{method}_{level:.2f}" / "docker-compose.yml")
        n_runs = int(os.environ.get("LAB_RUNS_OVERRIDE", cfg["runs_per_plan"]))
        for run in range(n_runs):
            if (method, round(level, 4), run) in done:
                continue
            log(f"{method} @ {level:.2f}  run {run + 1}/{n_runs}")
            up(project, path, settle, lab)
            try:
                if plan_path:
                    hook(cfg, "apply_profiles_cmd", project=project, lab=args.lab, plan=plan_path)
                hook(cfg, "emulation_cmd", project=project, lab=args.lab, out=outcomes, method=method, level=level, run=run)
            finally:
                down(project, path)

    # 5. compare with the simulator
    subprocess.run([sys.executable, "-m", "testbed.results", "--plans", str(plans_dir),
                    "--outcomes", str(outcomes)], check=True)
    log("lab validation finished")


if __name__ == "__main__":
    main()
