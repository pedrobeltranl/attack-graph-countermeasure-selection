"""
Emulation hook: run one contained adversary against the deployed lab.

A forward-chaining reachability attacker, run from the adversary-agent container
and bounded to the lab. It is independent of the optimizer's objective: it does
not read the model's weights, only what the deployed lab actually exposes.

  - The attacker holds a set of controlled zones, initially {internet}.
  - A host falls when, from a zone the attacker holds and the router allows into
    the host's zone, the host's vulnerable port is open (checked live with Nmap)
    AND a Bernoulli(p_exploit) succeeds. Hardened/filtered hosts no longer expose
    the port, so they resist; segmentation removes the allowed path.
  - Controlling a host grants its zone, which may open new hosts (lateral move).
    Iterated to a fixpoint; each run reshuffles order and success draws.
  - Touching a monitored host raises detection with probability p_detect.

Writes one JSON line: {method, budget_frac, run, compromised:[hosts], detected}.
Crown-jewel hosts are those with value in the model (database, domain
controller, ...); `compromised` lists every controlled host, and testbed.results
weights them by value.

    python -m testbed.hooks.emulate --project agcm-lab \
        --method ais --level 0.15 --run 0 --out runs/outcomes.jsonl
"""

import argparse
import json
import random
import subprocess
from pathlib import Path

from testbed.deploy import allowed_flows
from testbed.hooks.image_cves import IMAGE_CVES
from testbed.lab import host_address, host_zone, load_lab

P_EXPLOIT = 0.8      # success of a reachable, unpatched exploit attempt
P_DETECT = 0.6       # detection when touching a monitored host

# Attacker profiles for the validation table. Each sets how likely an exploit
# succeeds, how likely a monitored host raises detection, and `avoid_monitored`:
# a stealthy attacker skips a monitored host (with prob `skip_monitored`) to stay
# undetected, trading reach for stealth.
ATTACKERS = {
    "aggressive": {"p_exploit": 0.95, "p_detect": 0.6, "avoid_monitored": False, "skip_monitored": 0.0},
    "standard":   {"p_exploit": 0.80, "p_detect": 0.6, "avoid_monitored": False, "skip_monitored": 0.0},
    "stealthy":   {"p_exploit": 0.70, "p_detect": 0.8, "avoid_monitored": True,  "skip_monitored": 0.8},
}


def attacker_profile():
    import os
    name = os.environ.get("LAB_ATTACKER", "standard")
    return name, ATTACKERS.get(name, ATTACKERS["standard"])


def agent(project):
    out = subprocess.run(
        ["docker", "ps", "-q",
         "--filter", f"label=com.docker.compose.project={project}",
         "--filter", "label=com.docker.compose.service=adversary-agent"],
        capture_output=True, text=True, check=True).stdout.strip()
    if not out:
        raise RuntimeError("adversary-agent not running")
    return out.splitlines()[0]


def port_open(cid, addr, port):
    """
    Is `port` open on `addr`, as seen from the container `cid` (the pivot)?

    The agent image has Nmap; the host images used as pivots for lateral movement
    do not, but almost all have bash (/dev/tcp) and some have nc. Try Nmap first,
    then a bash TCP connect, then nc -- whichever the pivot has. A real connection
    attempt also means the router's live ruleset decides reachability from that
    source zone, which is the point of scanning from the pivot.
    """
    probe = (
        f"if command -v nmap >/dev/null 2>&1; then "
        f"  nmap -Pn -p {port} --open --host-timeout 20s {addr} | grep -q '{port}/tcp open' && echo OPEN; "
        f"elif command -v bash >/dev/null 2>&1; then "
        f"  bash -c 'timeout 5 bash -c \"exec 3<>/dev/tcp/{addr}/{port}\" 2>/dev/null && echo OPEN'; "
        f"elif command -v nc >/dev/null 2>&1; then "
        f"  nc -z -w5 {addr} {port} >/dev/null 2>&1 && echo OPEN; "
        f"fi")
    r = subprocess.run(["docker", "exec", cid, "sh", "-c", probe],
                       capture_output=True, text=True)
    return "OPEN" in r.stdout


def container_of(project, service):
    out = subprocess.run(
        ["docker", "ps", "-q",
         "--filter", f"label=com.docker.compose.project={project}",
         "--filter", f"label=com.docker.compose.service={service}"],
        capture_output=True, text=True, check=True).stdout.strip().splitlines()
    return out[0] if out else None


def monitored(project, host):
    cid = subprocess.run(
        ["docker", "ps", "-q",
         "--filter", f"label=com.docker.compose.project={project}",
         "--filter", f"label=com.docker.compose.service={host}"],
        capture_output=True, text=True, check=True).stdout.strip().splitlines()
    if not cid:
        return False
    r = subprocess.run(["docker", "exec", cid[0], "sh", "-c", "test -f /lab/monitored && echo yes"],
                       capture_output=True, text=True)
    return "yes" in r.stdout


def emulate(project, lab, seed, attacker=None):
    rng = random.Random(seed)
    prof = attacker or ATTACKERS["standard"]
    p_exploit = prof["p_exploit"]
    p_detect = prof["p_detect"]
    avoid_monitored = prof.get("avoid_monitored", False)
    skip_monitored = prof.get("skip_monitored", 0.0)
    agent_cid = agent(project)
    adv_zone = lab["adversary_zone"]
    flows = allowed_flows(lab, segmented=())  # router already enforces segmentation; we respect the lab's live rules
    # the attacker only needs which zones can reach which, as the deployed router allows
    reach = {}
    for src, dst in flows:
        reach.setdefault(src, set()).add(dst)

    # A pivot per held zone: the container the attacker scans FROM in that zone.
    # internet is the agent; an internal zone is pivotable once a host there
    # falls, so lateral movement is checked through the firewall from the right
    # source zone -- not always from the agent in internet.
    pivots = {adv_zone: agent_cid}
    held_zones = {adv_zone}
    compromised, detected = set(), False
    hosts = [h for h in lab["hosts"] if h["image"] in IMAGE_CVES]
    changed = True
    while changed:
        changed = False
        for h in rng.sample(hosts, len(hosts)):
            if h["name"] in compromised:
                continue
            hz = host_zone(lab, h["name"])
            # A held zone that may reach hz (same zone, or an allowed flow) and
            # from which we actually have a pivot container to scan.
            src_zone = next((z for z in held_zones
                             if (hz == z or hz in reach.get(z, ())) and z in pivots), None)
            if src_zone is None:
                continue
            port = IMAGE_CVES[h["image"]]["port"]
            if not port_open(pivots[src_zone], host_address(lab, h["name"]), port):
                continue                       # hardened/filtered: resists
            is_monitored = monitored(project, h["name"])
            # A stealthy attacker skips a monitored host to stay undetected,
            # trading reach for stealth.
            if is_monitored and avoid_monitored and rng.random() < skip_monitored:
                continue
            if is_monitored and rng.random() < p_detect:
                detected = True
            if rng.random() < p_exploit:
                compromised.add(h["name"])
                held_zones.add(hz)
                # This host becomes the pivot for its zone (first one wins).
                pivots.setdefault(hz, container_of(project, h["name"]))
                changed = True
    return sorted(compromised), detected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--level", type=float, required=True)
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lab", default=None)
    args = ap.parse_args()
    lab = load_lab(args.lab) if args.lab else load_lab()
    atk_name, atk = attacker_profile()
    comp, det = emulate(args.project, lab, seed=hash((atk_name, args.method, args.level, args.run)) & 0xffffffff,
                        attacker=atk)
    rec = {"method": args.method, "budget_frac": args.level, "run": args.run,
           "attacker": atk_name, "compromised": comp, "detected": det}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(f"{args.method}@{args.level} run {args.run}: {len(comp)} hosts compromised, detected={det}")


if __name__ == "__main__":
    main()
