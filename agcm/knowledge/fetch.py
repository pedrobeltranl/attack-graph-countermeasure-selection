"""
Download and cache the public knowledge used to ground the scenarios.

Sources (all public, no API key needed):
  - NVD CVE API 2.0, filtered with `hasKev`: CVSS v3 vectors, CWE and CPE of
    every CVE in CISA's Known Exploited Vulnerabilities catalog.
  - FIRST EPSS API: exploitation probability and percentile for those CVEs.
  - MITRE D3FEND API: defensive techniques that counter each ATT&CK
    technique used by the attack-graph generator.

Usage:
    python -m agcm.knowledge.fetch            # writes data/cve_catalog.json
                                              # and data/d3fend_mapping.json
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CVE_CATALOG = DATA_DIR / "cve_catalog.json"
D3FEND_MAPPING = DATA_DIR / "d3fend_mapping.json"

NVD_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0?hasKev&resultsPerPage=250&startIndex={start}"
EPSS_URL = "https://api.first.org/data/v1/epss?cve={cves}&limit=200"
D3FEND_URL = "https://d3fend.mitre.org/api/offensive-technique/attack/{tid}.json"

# ATT&CK techniques emitted by agcm.attack_graph
ATTACK_TECHNIQUES = ["T1190", "T1210", "T1203", "T1566", "T1068", "T1003", "T1021", "T1078", "T1133"]


def _get_json(url, retries=4, pause=6.0):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "agcm-research/0.1"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # NVD rate-limits with 403/503
            if attempt == retries - 1:
                raise
            print(f"  retry {attempt + 1} for {url[:80]}... ({exc})")
            time.sleep(pause * (attempt + 1))


def _pick_cvss3(metrics):
    """Primary NVD CVSS v3.x entry, falling back to any v3.x entry."""
    for key in ("cvssMetricV31", "cvssMetricV30"):
        entries = metrics.get(key, [])
        primary = [e for e in entries if e.get("type") == "Primary"]
        if primary or entries:
            return (primary or entries)[0]["cvssData"]
    return None


def _cpes(cve):
    out = []
    for conf in cve.get("configurations", []):
        for node in conf.get("nodes", []):
            for m in node.get("cpeMatch", []):
                if m.get("vulnerable"):
                    parts = m["criteria"].split(":")
                    # cpe:2.3:part:vendor:product:...
                    out.append({"part": parts[2], "vendor": parts[3], "product": parts[4]})
    uniq = {(c["part"], c["vendor"], c["product"]): c for c in out}
    return list(uniq.values())[:10]


def fetch_kev_cves():
    records, start, total = [], 0, None
    while total is None or start < total:
        page = _get_json(NVD_URL.format(start=start))
        total = page["totalResults"]
        for item in page["vulnerabilities"]:
            cve = item["cve"]
            cvss = _pick_cvss3(cve.get("metrics", {}))
            if cvss is None:
                continue
            cwes = sorted({d["value"] for w in cve.get("weaknesses", []) for d in w["description"]})
            records.append({
                "id": cve["id"],
                "published": cve.get("published"),
                "vector": cvss["vectorString"],
                "base_score": cvss["baseScore"],
                "AV": cvss["attackVector"],
                "AC": cvss["attackComplexity"],
                "PR": cvss["privilegesRequired"],
                "UI": cvss["userInteraction"],
                "S": cvss["scope"],
                "C": cvss["confidentialityImpact"],
                "I": cvss["integrityImpact"],
                "A": cvss["availabilityImpact"],
                "cwe": cwes,
                "cpe": _cpes(cve),
                "kev": True,
            })
        start += page["resultsPerPage"]
        print(f"  NVD: {min(start, total)}/{total}")
        time.sleep(6)  # public NVD rate limit: 5 requests / 30 s
    return records


def fetch_epss(cve_ids, chunk=100):
    scores = {}
    for i in range(0, len(cve_ids), chunk):
        batch = cve_ids[i:i + chunk]
        data = _get_json(EPSS_URL.format(cves=",".join(batch)))
        for row in data.get("data", []):
            scores[row["cve"]] = {"epss": float(row["epss"]), "percentile": float(row["percentile"])}
        print(f"  EPSS: {min(i + chunk, len(cve_ids))}/{len(cve_ids)}")
        time.sleep(0.5)
    return scores


def fetch_d3fend(techniques=ATTACK_TECHNIQUES):
    mapping = {}
    for tid in techniques:
        data = _get_json(D3FEND_URL.format(tid=tid))
        defs = {}
        for b in data["off_to_def"]["results"]["bindings"]:
            if "def_tech_id" not in b:
                continue
            did = b["def_tech_id"]["value"]
            defs[did] = {
                "label": b["def_tech_label"]["value"],
                "tactic": b.get("def_tactic_label", {}).get("value"),
                "parent": b.get("def_tech_parent_label", {}).get("value"),
            }
        mapping[tid] = defs
        print(f"  D3FEND: {tid} -> {len(defs)} defensive techniques")
        time.sleep(0.5)
    return mapping


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-cves", action="store_true")
    parser.add_argument("--skip-d3fend", action="store_true")
    args = parser.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not args.skip_cves:
        print("Fetching KEV CVEs from NVD...")
        cves = fetch_kev_cves()
        print("Fetching EPSS scores...")
        epss = fetch_epss([c["id"] for c in cves])
        for c in cves:
            e = epss.get(c["id"], {})
            c["epss"] = e.get("epss")
            c["epss_percentile"] = e.get("percentile")
        meta = {"retrieved": time.strftime("%Y-%m-%d"), "n": len(cves),
                "sources": ["NVD CVE API 2.0 (hasKev)", "FIRST EPSS API"]}
        CVE_CATALOG.write_text(json.dumps({"meta": meta, "cves": cves}, indent=1))
        print(f"Wrote {CVE_CATALOG} ({len(cves)} CVEs)")

    if not args.skip_d3fend:
        print("Fetching ATT&CK -> D3FEND mappings...")
        mapping = fetch_d3fend()
        meta = {"retrieved": time.strftime("%Y-%m-%d"), "source": "MITRE D3FEND API"}
        D3FEND_MAPPING.write_text(json.dumps({"meta": meta, "mapping": mapping}, indent=1))
        print(f"Wrote {D3FEND_MAPPING}")


if __name__ == "__main__":
    main()
