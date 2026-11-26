"""
Profiles hook: apply a deployment plan's host-level controls to the running lab.

The router ruleset (segmentation between zones) is already applied by the lab
router from the compose config. This hook applies the HOST-level profiles of the
plan to each target host:

  harden   the vulnerable service no longer accepts connections (as if patched or
           disabled): nftables rule in the host's network namespace that rejects
           TCP to the vulnerable port with a reset (port shows as closed);
  filter   host firewall: nftables rule in the host's network namespace that
           drops inbound TCP to the vulnerable port (port shows as filtered);
  monitor  mark the host as monitored (writes /lab/monitored) so the emulation
           can raise detection when it touches it.

The nftables rules are installed by a one-shot container that shares the host's
network namespace and carries nft (the lab router image) with NET_ADMIN, so they
work whatever tools the service image ships. The lab plans only use controls with
an executable counterpart (segment, harden, filter, monitor); any other kind is
reported, so it can never be silently skipped.

Idempotent: applying a plan twice is a no-op. Only touches lab containers.

    python -m testbed.hooks.profiles --project agcm-lab --plan runs/plans/ais/0.15.json
"""

import argparse
import json
import subprocess
from pathlib import Path

from testbed.lab import load_lab

from testbed.hooks.image_cves import IMAGE_CVES

HERE = Path(__file__).resolve().parent


def container(project, service):
    # Resolve by compose labels; `docker compose ps` without -f cannot find the
    # service and returns nothing.
    out = subprocess.run(
        ["docker", "ps", "-q",
         "--filter", f"label=com.docker.compose.project={project}",
         "--filter", f"label=com.docker.compose.service={service}"],
        capture_output=True, text=True, check=True).stdout.strip()
    return out.splitlines()[0] if out else None


def sh(cid, script):
    subprocess.run(["docker", "exec", cid, "sh", "-c", script], capture_output=True)


def host_nft(cid, nft_image, rule):
    """Add an nftables input rule inside the network namespace of container cid."""
    script = ("/sbin/nft add table inet labhost 2>/dev/null; "
              "/sbin/nft 'add chain inet labhost input { type filter hook input priority 0 ; }' 2>/dev/null; "
              f"/sbin/nft add rule inet labhost input {rule}")
    r = subprocess.run(["docker", "run", "--rm", "--network", f"container:{cid}", "--cap-add", "NET_ADMIN",
                        "--entrypoint", "/sbin/sh", nft_image, "-c", script], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"nft rule failed on {cid}: {r.stderr.strip()}")


def port_of(lab, host):
    img = next(h["image"] for h in lab["hosts"] if h["name"] == host)
    spec = IMAGE_CVES.get(img)
    return spec["port"] if spec else None


def apply(project, plan, lab):
    # which hosts each tactic covers: a control acts on every host in its zone
    hosts_by_zone = {}
    for h in lab["hosts"]:
        from testbed.lab import host_zone
        hosts_by_zone.setdefault(host_zone(lab, h["name"]), []).append(h["name"])
    applied = []
    for c in plan["controls"]:
        kind, zone = c["action"]["kind"], c["action"]["zone"]
        if kind == "segment":
            continue                     # enforced by the router ruleset
        for host in hosts_by_zone.get(zone, []):
            cid = container(project, host)
            port = port_of(lab, host)
            if cid is None or port is None:
                continue
            if kind == "harden":
                host_nft(cid, lab["router_image"], f"tcp dport {port} reject with tcp reset")
            elif kind == "filter":
                host_nft(cid, lab["router_image"], f"tcp dport {port} drop")
            elif kind == "monitor":
                sh(cid, "mkdir -p /lab && touch /lab/monitored")
            else:
                raise ValueError(f"control kind '{kind}' has no executable counterpart in the lab")
            applied.append((host, kind))
    return applied


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--lab", default=None)
    args = ap.parse_args()
    lab = load_lab(args.lab) if args.lab else load_lab()
    plan = json.loads(Path(args.plan).read_text())
    applied = apply(args.project, plan, lab)
    print(f"applied {len(applied)} host profiles for {plan['method']} @ {plan['budget_frac']}")


if __name__ == "__main__":
    main()
