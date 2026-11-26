"""
Scenario generator: zoned enterprise network whose hosts carry real KEV CVEs.

A scenario is a set of hosts, each one with a role, a zone and a list of
vulnerabilities drawn from data/cve_catalog.json by matching the CPE vendor
and product of the CVE against the software expected for the role. Zones are
connected according to a firewall policy (which zone may open connections to
which zone). Crown-jewel hosts carry the business value the attacker targets.

If the catalog is missing, a synthetic catalog with the same fields is used so
that the pipeline (and the tests) still run offline; results produced that way
are flagged with `scenario.meta["catalog"] == "synthetic"`.
"""

import json
import random
from dataclasses import dataclass, field

from agcm.knowledge.fetch import CVE_CATALOG

ZONES = ["internet", "dmz", "corp", "servers", "data", "mgmt"]

# Allowed connections src_zone -> dst_zone (business flows of a typical enterprise)
DEFAULT_FLOWS = {
    ("internet", "dmz"),
    ("dmz", "servers"),
    ("dmz", "corp"),      # VPN concentrator hands out internal access
    ("corp", "corp"),
    ("corp", "dmz"),
    ("corp", "servers"),
    ("corp", "mgmt"),     # AD authentication, management consoles
    ("servers", "servers"),
    ("servers", "data"),
    ("servers", "mgmt"),
    ("mgmt", "corp"),
    ("mgmt", "servers"),
    ("mgmt", "data"),
    ("mgmt", "dmz"),
}

# role -> (zone, windows_domain_member, crown_jewel_value, CPE match rules)
# A rule is (vendor, product substring); "" matches any product of the vendor.
ROLES = {
    "vpn_gateway": ("dmz", False, 0.0, [("fortinet", ""), ("ivanti", ""), ("citrix", ""), ("paloaltonetworks", ""),
                                        ("sonicwall", ""), ("pulsesecure", ""), ("f5", ""), ("juniper", "")]),
    "web_server": ("dmz", False, 0.0, [("apache", ""), ("atlassian", ""), ("progress", ""), ("zohocorp", ""),
                                       ("jenkins", ""), ("oracle", "weblogic"), ("php", ""), ("drupal", "")]),
    "mail_server": ("dmz", True, 0.0, [("microsoft", "exchange"), ("synacor", "zimbra"), ("roundcube", "")]),
    "workstation": ("corp", True, 0.0, [("microsoft", "windows_10"), ("microsoft", "windows_11"),
                                        ("microsoft", "office"), ("microsoft", "word"), ("microsoft", "excel"),
                                        ("google", "chrome"), ("adobe", "acrobat"), ("adobe", "reader"),
                                        ("mozilla", "firefox"), ("microsoft", "internet_explorer")]),
    "file_server": ("servers", True, 0.3, [("microsoft", "windows_server"), ("qnap", ""), ("netapp", ""),
                                           ("samba", "")]),
    "app_server": ("servers", False, 0.4, [("oracle", ""), ("sap", ""), ("vmware", ""), ("ibm", ""),
                                           ("redhat", ""), ("apache", ""), ("linux", "linux_kernel")]),
    "database": ("data", False, 1.0, [("oracle", "database"), ("microsoft", "sql_server"), ("oracle", "mysql"),
                                      ("linux", "linux_kernel"), ("redhat", "")]),
    "domain_controller": ("mgmt", True, 1.0, [("microsoft", "windows_server")]),
    "hypervisor": ("mgmt", False, 0.8, [("vmware", "esxi"), ("vmware", "vcenter"), ("vmware", "")]),
    # Used only by the validation lab (testbed/): a containerizable management
    # crown jewel with a real KEV CVE (Jenkins). Not listed in SIZES, so it does
    # not change any campaign scenario.
    "management_server": ("mgmt", True, 1.0, [("jenkins", "jenkins")]),
}

# hosts per role for each scenario size
SIZES = {
    "S":  {"vpn_gateway": 1, "web_server": 1, "mail_server": 1, "workstation": 5, "file_server": 1,
           "app_server": 1, "database": 1, "domain_controller": 1, "hypervisor": 0},
    "M":  {"vpn_gateway": 1, "web_server": 3, "mail_server": 1, "workstation": 20, "file_server": 3,
           "app_server": 5, "database": 3, "domain_controller": 2, "hypervisor": 2},
    "L":  {"vpn_gateway": 2, "web_server": 8, "mail_server": 2, "workstation": 70, "file_server": 8,
           "app_server": 20, "database": 8, "domain_controller": 3, "hypervisor": 4},
    "XL": {"vpn_gateway": 3, "web_server": 20, "mail_server": 3, "workstation": 200, "file_server": 20,
           "app_server": 50, "database": 20, "domain_controller": 4, "hypervisor": 10},
}

VULNS_PER_HOST = {"workstation": (1, 3), "default": (1, 2)}


@dataclass
class Vuln:
    cve: str
    AV: str
    AC: str
    PR: str
    UI: str
    S: str
    C: str
    I: str
    A: str
    epss: float
    base_score: float


@dataclass
class Host:
    name: str
    role: str
    zone: str
    domain_member: bool
    value: float
    vulns: list = field(default_factory=list)


@dataclass
class Scenario:
    hosts: list
    flows: set
    meta: dict

    def hosts_in(self, zone):
        return [h for h in self.hosts if h.zone == zone]


def load_catalog():
    if CVE_CATALOG.exists():
        data = json.loads(CVE_CATALOG.read_text())
        return data["cves"], "kev"
    return _synthetic_catalog(), "synthetic"


def _synthetic_catalog(n=600, seed=0):
    rng = random.Random(seed)
    vendors = sorted({v for _, _, _, rules in ROLES.values() for v, _ in rules})
    out = []
    for i in range(n):
        vendor = rng.choice(vendors)
        products = [p for _, _, _, rules in ROLES.values() for v, p in rules if v == vendor and p] or ["generic"]
        out.append({
            "id": f"SYN-{i:04d}", "AV": rng.choice(["NETWORK"] * 3 + ["LOCAL"]),
            "AC": rng.choice(["LOW"] * 4 + ["HIGH"]), "PR": rng.choice(["NONE"] * 3 + ["LOW"]),
            "UI": rng.choice(["NONE"] * 3 + ["REQUIRED"]), "S": rng.choice(["UNCHANGED"] * 4 + ["CHANGED"]),
            "C": "HIGH", "I": rng.choice(["HIGH", "LOW"]), "A": "HIGH",
            "epss": rng.betavariate(0.6, 1.2), "base_score": round(rng.uniform(6.0, 10.0), 1),
            "cpe": [{"part": "a", "vendor": vendor, "product": rng.choice(products)}],
        })
    return out


def _matches(cve, rules):
    for c in cve.get("cpe", []):
        for vendor, prod in rules:
            if c["vendor"] == vendor and prod in c["product"]:
                return True
    return False


def _role_pools(catalog):
    pools = {}
    for role, (_, _, _, rules) in ROLES.items():
        pools[role] = [c for c in catalog if c["AV"] != "PHYSICAL" and _matches(c, rules)]
    return pools


def generate_scenario(size="M", seed=0, catalog=None, flows=None):
    if catalog is None:
        catalog, source = load_catalog()
    else:
        source = "custom"
    rng = random.Random(seed)
    pools = _role_pools(catalog)

    hosts = []
    for role, count in SIZES[size].items():
        zone, domain_member, value, _ = ROLES[role]
        lo, hi = VULNS_PER_HOST.get(role, VULNS_PER_HOST["default"])
        for i in range(count):
            # crown-jewel value jittered so that targets are not interchangeable
            v = round(value * rng.uniform(0.7, 1.0), 3) if value > 0 else 0.0
            host = Host(f"{role}-{i}", role, zone, domain_member, v)
            pool = pools[role]
            k = min(rng.randint(lo, hi), len(pool))
            for c in rng.sample(pool, k):
                host.vulns.append(Vuln(
                    cve=c["id"], AV=c["AV"], AC=c["AC"], PR=c["PR"], UI=c["UI"], S=c["S"],
                    C=c["C"], I=c["I"], A=c["A"],
                    epss=float(c.get("epss") or 0.0), base_score=float(c["base_score"]),
                ))
            hosts.append(host)

    meta = {"size": size, "seed": seed, "catalog": source,
            "n_hosts": len(hosts), "n_vulns": sum(len(h.vulns) for h in hosts)}
    return Scenario(hosts=hosts, flows=set(flows or DEFAULT_FLOWS), meta=meta)
