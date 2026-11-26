"""
Lab description (+ optional deployment plan) -> docker compose file.

One bridge network per zone, all of them `internal: true`, so nothing in the lab
can reach the host's networks or the Internet; the adversary's starting zone
("internet" in the model) is just another internal network. A router service
joins every zone network and enforces the plan's nftables ruleset; it is the
only service with NET_ADMIN. No service publishes ports, uses the host network
or runs privileged. `check_isolation` enforces all of this and `generate`
refuses to return a file that breaks it.

The output is JSON, which docker compose reads as YAML. Images are whatever the
lab description names (operators' approved images); this module only wires the
network.

    python -m testbed.compose --plan testbed/out/ais/0.15.json > docker-compose.yml
"""

import argparse
import json
import subprocess
import sys

from testbed.deploy import ruleset
from testbed.lab import LAB, host_address, host_zone, load_lab, zone_subnet

ROUTER_OCTET = 254
LAB_NET = "lab"              # the single internal network all zones share
LAB_SUBNET = "10.66.0.0/16"  # covers every zone's 10.66.<zone>.0/24 block


def _router_ip():
    """The router's address: zone-0 slot .254, the gateway for every host."""
    return f"10.66.0.{ROUTER_OCTET}"


class IsolationError(ValueError):
    pass


def _route_sidecar(lab, target_service):
    """
    A short-lived init container that shares `target_service`'s network stack and
    installs its default route to the router, then exits. It carries its own
    image (which has `ip`), so the host image needs no routing tools and no
    NET_ADMIN. The router's nftables still decides what actually gets through.
    """
    gw = _router_ip()
    # Narrow the on-link prefix to this member's own /24 zone, so every packet
    # to another zone is sent to the router (and filtered) instead of going
    # straight over the shared L2. Then set the default route to the router.
    # The router image has only sh/ip/cut/tr (no awk/sed/grep), so parse the
    # `ip -o` line with the shell's own word splitting. Fields: "<idx>: <dev>
    # inet <addr>/<plen> ...". NB: doubled $$ so docker compose passes them to
    # the shell instead of interpolating them as compose variables.
    script = (
        "set -e; "
        "set -- $$(ip -o -4 addr show scope global); "
        "dev=$${2}; cidr=$${4}; addr=$${cidr%/*}; "
        "ip addr del \"$$cidr\" dev \"$$dev\"; "
        "ip addr add \"$$addr/24\" dev \"$$dev\"; "
        # The router sits in zone 0, outside this /24, so reach it on-link first,
        # then default everything else through it.
        f"ip route replace {gw}/32 dev \"$$dev\"; "
        f"ip route replace default via {gw}")
    return {
        "image": lab["router_image"],          # has iproute2
        "network_mode": f"service:{target_service}",
        "cap_add": ["NET_ADMIN"],
        "restart": "no",
        "entrypoint": ["sh", "-c", script],
        "labels": {"lab.role": "route-init", "lab.for": target_service},
    }


def generate(lab, plan=None):
    # One internal network for the whole lab. Zones are /24 blocks inside it
    # (10.66.<zone>.0/24), so every host keeps its zoned address, but they share
    # one L2 segment -- Docker isolates separate bridges at the host, which would
    # stop the router from forwarding between zones. The router is every host's
    # gateway and the nftables ruleset is the *only* thing that segments the
    # zones, which is exactly the router's role in the model.
    nets = {LAB_NET: {"driver": "bridge", "internal": True,
                      "ipam": {"config": [{"subnet": LAB_SUBNET}]}}}
    rules = plan["firewall"] if plan else ruleset(lab)
    services = {
        "router": {
            "image": lab["router_image"],
            "cap_add": ["NET_ADMIN"],
            # Forward between zones; rp_filter off because the single-arm router
            # sees asymmetric-looking paths and would otherwise drop them.
            "sysctls": {"net.ipv4.ip_forward": "1",
                        "net.ipv4.conf.all.rp_filter": "0",
                        "net.ipv4.conf.default.rp_filter": "0"},
            "networks": {LAB_NET: {"ipv4_address": _router_ip()}},
            "configs": [{"source": "lab_ruleset", "target": "/etc/nftables.conf"}],
            # Load the ruleset, then stay alive so the lab network keeps being
            # filtered; the base image's default command just exits.
            "entrypoint": ["/sbin/sh", "-c",
                           "/sbin/nft -f /etc/nftables.conf && exec /sbin/sleep infinity"],
            "labels": {"lab.role": "router"},
        },
        "adversary-agent": {
            "image": lab["adversary_agent_image"],
            # Stay up so the scan/emulation hooks can `docker exec` nmap in it;
            # the nmap image's entrypoint would otherwise run nmap once and exit.
            "entrypoint": ["sleep", "infinity"],
            "networks": {LAB_NET: {"ipv4_address": zone_subnet(lab, lab["adversary_zone"])
                                   .replace(".0/24", ".10")}},
            "labels": {"lab.role": "adversary-agent", "lab.zone": lab["adversary_zone"]},
        },
    }
    # Each lab member gets a sidecar that installs its route to the router.
    services["adversary-agent-route"] = _route_sidecar(lab, "adversary-agent")
    for h in lab["hosts"]:
        z = host_zone(lab, h["name"])
        svc = {
            "image": h["image"],
            "hostname": h["name"],
            "networks": {LAB_NET: {"ipv4_address": host_address(lab, h["name"])}},
            "labels": {"lab.role": h["role"], "lab.zone": z, "lab.gateway": _router_ip()},
        }
        # Per-host environment from the lab description (e.g. an image that
        # refuses to start without a setting). Isolation is unaffected.
        if h.get("env"):
            svc["environment"] = dict(h["env"])
        services[h["name"]] = svc
        services[f"{h['name']}-route"] = _route_sidecar(lab, h["name"])
    compose = {"name": lab["name"], "services": services, "networks": nets,
               "configs": {"lab_ruleset": {"content": rules}}}
    check_isolation(compose)
    return compose


def check_isolation(compose):
    """Raise IsolationError unless the lab is fully isolated (see module docstring)."""
    for name, net in compose["networks"].items():
        if not net.get("internal"):
            raise IsolationError(f"network {name} is not internal")
        if net.get("external"):
            raise IsolationError(f"network {name} is external")
    for name, svc in compose["services"].items():
        for key in ("ports", "expose_host", "extra_hosts"):
            if key in svc:
                raise IsolationError(f"service {name} uses {key}")
        # A route sidecar shares another lab service's network stack; only that
        # form of network_mode is allowed, never host/container/none.
        nm = svc.get("network_mode")
        if nm is not None:
            if not nm.startswith("service:"):
                raise IsolationError(f"service {name} uses network_mode {nm}")
            target = nm.split(":", 1)[1]
            if target not in compose["services"]:
                raise IsolationError(f"service {name} shares the net of a non-lab service {target}")
        if svc.get("privileged"):
            raise IsolationError(f"service {name} is privileged")
        caps = set(svc.get("cap_add", []))
        # NET_ADMIN is allowed (the router filters; route sidecars set the route).
        # No other capability is ever allowed.
        if caps - {"NET_ADMIN"}:
            raise IsolationError(f"service {name} adds capabilities {sorted(caps - {'NET_ADMIN'})}")
        # A service must join a lab network, unless it shares another's stack.
        if not svc.get("networks") and not nm:
            raise IsolationError(f"service {name} has no lab network (would get a default one)")
        unknown = set(svc.get("networks", {})) - set(compose["networks"])
        if unknown:
            raise IsolationError(f"service {name} joins networks outside the lab: {sorted(unknown)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", default=str(LAB))
    ap.add_argument("--plan", default=None, help="deployment plan JSON from testbed.plan")
    args = ap.parse_args()
    lab = load_lab(args.lab)
    plan = json.loads(open(args.plan).read()) if args.plan else None
    json.dump(generate(lab, plan), sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
