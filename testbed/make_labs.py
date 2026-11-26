"""
Generate the three lab topologies for the AIS validation table (small / medium /
large), all sharing the medium lab's zones and inter-zone flows so only the host
count changes. The medium lab is the existing testbed/lab.json. Each host keeps a
role whose image carries a documented CVE (testbed/hooks/image_cves.json).

    python -m testbed.make_labs      # writes lab_small.json and lab_large.json
"""

import copy
import json
from pathlib import Path

from testbed.lab import LAB, load_lab

HERE = Path(__file__).resolve().parent

# image per role. Every vulnerable image carries a KEV CVE of that exact product
# and version (testbed/hooks/image_cves.json). The DMZ portals (web, webmail and
# VPN) are emulated with Apache HTTP Server; workstations expose no vulnerable
# service (KEV has no OpenSSH CVE and client-side exploitation is not emulated).
ROLE_IMAGE = {
    "vpn_gateway": "httpd:2.4.49",              # CVE-2021-41773
    "web_server": "httpd:2.4.49",               # CVE-2021-41773
    "mail_server": "httpd:2.4.50",              # CVE-2021-42013
    "workstation": "linuxserver/openssh-server:latest",
    "file_server": "vulhub/samba:4.6.3",        # CVE-2017-7494
    "app_server": "vulhub/tomcat:8.0",          # CVE-2020-1938 (AJP)
    "database": "vulhub/redis:5.0.7",           # CVE-2022-0543
    "management_server": "vulhub/jenkins:2.441",  # CVE-2024-23897
}

# how many of each role per topology; zones/flows are inherited from the base lab
COUNTS = {
    "small": {"vpn_gateway": 1, "web_server": 1, "mail_server": 1, "workstation": 1,
              "file_server": 1, "app_server": 1, "database": 1, "management_server": 1},     # 8
    "medium": {"vpn_gateway": 1, "web_server": 1, "mail_server": 1, "workstation": 4,
               "file_server": 1, "app_server": 1, "database": 1, "management_server": 1},    # 11
    "large": {"vpn_gateway": 1, "web_server": 3, "mail_server": 1, "workstation": 6,
              "file_server": 2, "app_server": 3, "database": 2, "management_server": 2},     # 20
    # xlarge answers the "topologies are small (8-20 hosts)" limitation. Same
    # zones, flows and images (no new CVE, so the image approval still holds);
    # only the host count grows. Each host also brings a route sidecar, so this
    # lab is ~84 containers: check the host's resources before deploying it.
    "xlarge": {"vpn_gateway": 2, "web_server": 6, "mail_server": 2, "workstation": 14,
               "file_server": 4, "app_server": 6, "database": 4, "management_server": 4},    # 42
}

ENV = {}


def build(name, counts):
    base = load_lab(LAB)
    lab = copy.deepcopy(base)
    lab["name"] = f"agcm-lab-{name}"
    lab["description"] = f"{name} variant of the zoned enterprise lab (same zones/flows, {sum(counts.values())} hosts)."
    hosts = []
    for role, n in counts.items():
        for i in range(n):
            h = {"name": f"{role}-{i}", "role": role, "image": ROLE_IMAGE[role]}
            if ROLE_IMAGE[role] in ENV:
                h["env"] = dict(ENV[ROLE_IMAGE[role]])
            hosts.append(h)
    lab["hosts"] = hosts
    return lab


def main():
    # build every topology from the current base first, then write them, so the
    # medium lab (written to lab.json, which is also the base) is built from the
    # same zones/flows as the others
    labs = {name: build(name, counts) for name, counts in COUNTS.items()}
    for name, lab in labs.items():
        out = HERE / ("lab.json" if name == "medium" else f"lab_{name}.json")
        out.write_text(json.dumps(lab, indent=2))
        print(f"wrote {out} ({len(lab['hosts'])} hosts)")


if __name__ == "__main__":
    main()
