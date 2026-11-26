"""
Operational profiles: budget + prerequisite / exclusion relations among
countermeasures, sampled per run (randomized family) or grounded manually.

Prerequisites and exclusions are expressed over catalog indices. The grounded
profile encodes plausible D3FEND deployment dependencies (e.g. an eviction
control presupposes the matching detection control).
"""

import random
from dataclasses import dataclass, field


@dataclass
class Profile:
    budget_fraction: float
    prerequisites: list = field(default_factory=list)
    exclusions: list = field(default_factory=list)
    name: str = "pi"


def sample_profile(catalog, seed, budget_fraction=0.15, n_pre=3, n_exc=2):
    rng = random.Random(seed)
    n = len(catalog)
    idx = list(range(n))
    pre, exc = [], []
    # prerequisites: a cheaper "Detect/Model" control enables a pricier "Evict/Restore"
    detect = [k for k in idx if catalog[k].tactic in ("Detect", "Model")]
    active = [k for k in idx if catalog[k].tactic in ("Evict", "Restore", "Isolate")]
    for _ in range(min(n_pre, len(detect), len(active))):
        a, b = rng.choice(detect), rng.choice(active)
        if a != b and (a, b) not in pre:
            pre.append((a, b))
    # exclusions: two controls on the same D3FEND id but different tactics conflict
    harden = [k for k in idx if catalog[k].tactic == "Harden"]
    isolate = [k for k in idx if catalog[k].tactic == "Isolate"]
    for _ in range(min(n_exc, len(harden), len(isolate))):
        a, b = rng.choice(harden), rng.choice(isolate)
        if a != b and (a, b) not in exc:
            exc.append((a, b))
    return Profile(budget_fraction, pre, exc, name=f"pi_{seed}")


def grounded_profile(catalog, budget_fraction=0.15):
    """Manually anchored dependencies (ATT&CK/D3FEND sanity-check)."""
    by_tactic = {}
    for k, c in enumerate(catalog):
        by_tactic.setdefault(c.tactic, []).append(k)

    pre = []
    # eviction of credential abuse presupposes credential-abuse detection
    if by_tactic.get("Detect") and by_tactic.get("Evict"):
        pre.append((by_tactic["Detect"][0], by_tactic["Evict"][0]))
    # restore presupposes detection
    if by_tactic.get("Detect") and by_tactic.get("Restore"):
        pre.append((by_tactic["Detect"][0], by_tactic["Restore"][0]))
    exc = []
    return Profile(budget_fraction, pre, exc, name="pi_ground")
