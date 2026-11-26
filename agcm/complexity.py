"""
Parametric "complexity level" for attack-graph countermeasure instances.

Article 1 showed Hybrid AIS-GA overtakes greedy under its *operational*
formulation (deployment dependencies). Here we make complexity a controllable,
compositional quantity and measure where greedy breaks down against the exact
optimum. A complexity level in [0, 1] simultaneously scales several independent
difficulty sources, each of which individually is known to challenge sequential
greedy selection:

  1. surface dispersion   share_frac -> 0 : many substitutable paths, no single
                          AND choke-point (set-cover-like coverage structure);
  2. coverage overlap     each step coverable by several countermeasures with
                          different cost/eff, creating interacting choices;
  3. operational structure prerequisites / exclusions / synergies among controls
                          (the article-1 operational formulation);
  4. budget tightness     tighter budgets force non-greedy trade-offs.

At level 0 the instance is a simple choke-point graph with a loose budget and no
dependencies (greedy near-optimal). At level 1 it is a dispersed, overlapping,
operationally-constrained, tightly-budgeted instance (greedy far from optimal).
"""

import random

from agcm.synthetic_graph import make_graph, make_catalog
from agcm.evaluate import Evaluator
from agcm.solvers.heuristics import Problem


def make_complex_instance(level, seed=0, n_targets=6, paths_per_tgt=8, path_len=3,
                          base_cms_tag=1):
    """Return (graph, catalog, Problem, profile_dict) for a given complexity level."""
    rng = random.Random(seed * 1000 + int(level * 97))
    lv = max(0.0, min(1.0, level))

    # 1. surface dispersion: level 0 -> share 0.75 (choke-points); level 1 -> 0.0
    share = 0.75 * (1.0 - lv)
    g = make_graph(n_targets=n_targets, paths_per_tgt=paths_per_tgt, path_len=path_len,
                   share_frac=share, seed=seed)

    # 2. coverage overlap: more controls per tag as level rises (interacting choices)
    cm_per = 1 + int(round(2 * lv))
    cat = make_catalog(g, cm_per_step=cm_per, seed=seed)
    ev = Evaluator(g, cat)

    # 4. budget tightness: level 0 -> 0.45, level 1 -> 0.15
    budget_frac = 0.45 - 0.30 * lv
    n = len(cat)

    # 3. operational structure: more prerequisites/exclusions as level rises
    n_pre = int(round(3 * lv))
    n_exc = int(round(2 * lv))
    idx = list(range(n))
    pre, exc = [], []
    for _ in range(min(n_pre, n // 2)):
        a, b = rng.sample(idx, 2)
        if (a, b) not in pre:
            pre.append((a, b))
    for _ in range(min(n_exc, n // 2)):
        a, b = rng.sample(idx, 2)
        if (a, b) not in exc and (b, a) not in exc:
            exc.append((a, b))

    p = Problem(ev, budget=ev.budget_from_fraction(budget_frac),
                prerequisites=pre, exclusions=exc, lam_pre=7.0, lam_exc=4.0)
    profile = {"level": lv, "share_frac": share, "cm_per_tag": cm_per,
               "budget_frac": budget_frac, "n_pre": len(pre), "n_exc": len(exc),
               "n_cms": n, "n_steps": len(g.steps)}
    return g, cat, p, profile
