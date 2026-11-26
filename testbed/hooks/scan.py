"""
Scan hook: the defender's internal vulnerability scan of the running lab -> host,cve CSV.

The scan runs Nmap from inside the network namespace of the lab router, which is
attached to every zone, i.e. the vantage point of an internal (defender-side)
vulnerability scanner rather than the attacker's position. Every lab host is
probed on the port of its vulnerable service, and each host whose port is open is
mapped to the CVEs its pinned image carries (testbed/hooks/image_cves.json). The
scan therefore reflects what is actually deployed and listening. It runs entirely
inside the isolated lab.

`open_targets` is shared with testbed.run_lab, which uses it to wait until every
vulnerable service is listening before scanning or attacking.

    python -m testbed.hooks.scan --project agcm-lab --out runs/scan.csv
"""

import argparse
import csv
import subprocess
from pathlib import Path

from testbed.lab import host_address, load_lab

from testbed.hooks.image_cves import IMAGE_CVES


def service_container(project, service):
    out = subprocess.run(
        ["docker", "ps", "-q",
         "--filter", f"label=com.docker.compose.project={project}",
         "--filter", f"label=com.docker.compose.service={service}"],
        capture_output=True, text=True, check=True).stdout.strip()
    if not out:
        raise RuntimeError(f"{service} container not running")
    return out.splitlines()[0]


def vulnerable_targets(lab):
    """[(host, address, port)] for every host whose image exposes a vulnerable service."""
    out = []
    for h in lab["hosts"]:
        spec = IMAGE_CVES.get(h["image"])
        if spec:
            out.append((h["name"], host_address(lab, h["name"]), spec["port"]))
    return out


def open_targets(project, lab, targets=None):
    """Set of (address, port) that are open, seen from the router's network namespace."""
    targets = targets if targets is not None else vulnerable_targets(lab)
    if not targets:
        return set()
    router = service_container(project, "router")
    ports = ",".join(sorted({str(p) for _, _, p in targets}))
    addrs = sorted({a for _, a, _ in targets})
    r = subprocess.run(["docker", "run", "--rm", "--network", f"container:{router}",
                        lab["adversary_agent_image"], "-Pn", "-n", "-p", ports, "--open",
                        "-oG", "-", *addrs], capture_output=True, text=True)
    found = set()
    for line in r.stdout.splitlines():
        if not line.startswith("Host:") or "Ports:" not in line:
            continue
        addr = line.split()[1]
        for entry in line.split("Ports:")[1].split(","):
            fields = entry.strip().split("/")
            if len(fields) > 1 and fields[1] == "open":
                found.add((addr, int(fields[0])))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--lab", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lab = load_lab(args.lab) if args.lab else load_lab()

    targets = vulnerable_targets(lab)
    open_now = open_targets(args.project, lab, targets)
    rows = []
    for host, addr, port in targets:
        if (addr, port) in open_now:
            for cve in IMAGE_CVES[next(h["image"] for h in lab["hosts"] if h["name"] == host)]["cves"]:
                rows.append({"host": host, "cve": cve})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["host", "cve"])
        w.writeheader()
        w.writerows(rows)
    print(f"scan: {len(rows)} findings on {len({r['host'] for r in rows})} of {len(targets)} vulnerable hosts -> {out}")


if __name__ == "__main__":
    main()
