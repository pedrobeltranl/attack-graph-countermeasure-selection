"""
Parametric synthetic attack graphs for probing WHERE population search beats
greedy. Unlike the scenario compiler (which has structural choke-points), this
lets us dial the structure that theory says matters:

  n_targets      number of crown jewels
  paths_per_tgt  independent attack paths to each target (substitutability)
  path_len       steps per path
  share_frac     fraction of steps shared across paths (choke-point-ness: 0 =
                 fully disjoint set-cover-like, 1 = everything funnels together)
  cm_per_step    how many countermeasures can cover each step (coverage overlap)

Low share_frac + many paths_per_tgt + tight budget = set-cover-hard, where the
greedy (1-1/e) bound is loose and population search can pay off. High share_frac
reproduces the choke-point regime where greedy is near-optimal.
"""

import random

from agcm import graph as G
from agcm.countermeasures import Countermeasure
from agcm.evaluate import Evaluator


def make_graph(n_targets=4, paths_per_tgt=6, path_len=3, share_frac=0.1,
               p_range=(0.4, 0.9), seed=0):
    rng = random.Random(seed)
    facts = ["start"]
    steps = []
    targets = {}
    shared_pool = [f"shared_{i}" for i in range(max(1, int(paths_per_tgt * path_len * share_frac)))]
    facts += shared_pool
    # a few shared facts are reachable from start
    for sf in shared_pool:
        steps.append(G.Step(f"s_start_{sf}", ["start"], sf, round(rng.uniform(*p_range), 3),
                            tags=(f"T{rng.randint(1, 8)}",)))

    for t in range(n_targets):
        tgt = f"tgt_{t}"
        facts.append(tgt)
        targets[tgt] = round(rng.uniform(0.6, 1.0), 3)
        for pth in range(paths_per_tgt):
            prev = "start"
            for depth in range(path_len):
                if rng.random() < share_frac and shared_pool:
                    node = rng.choice(shared_pool)
                else:
                    node = f"n_{t}_{pth}_{depth}"
                    if node not in facts:
                        facts.append(node)
                post = tgt if depth == path_len - 1 else node
                steps.append(G.Step(f"s_{t}_{pth}_{depth}", [prev], post,
                                    round(rng.uniform(*p_range), 3),
                                    tags=(f"T{rng.randint(1, 8)}",)))
                prev = node
    facts = list(dict.fromkeys(facts))
    meta = {"source": "synthetic", "n_targets": n_targets, "paths_per_tgt": paths_per_tgt,
            "path_len": path_len, "share_frac": share_frac, "seed": seed}
    return G.Graph(facts, steps, ["start"], targets, meta)


def make_catalog(graph, cm_per_step=1, cost_range=(1.0, 3.0), eff_range=(0.4, 0.85), seed=0):
    """Build a catalog that covers steps by ATT&CK tag, with controllable overlap."""
    rng = random.Random(seed)
    tags = sorted(set(t for s in graph.steps for t in s.tags))
    cms = []
    for i, tag in enumerate(tags):
        for c in range(cm_per_step):
            cms.append(Countermeasure(
                id=f"CM{i}_{c}", label=f"control {tag}.{c}", tactic="Harden",
                cost=round(rng.uniform(*cost_range), 2), eff=round(rng.uniform(*eff_range), 3),
                tags=(tag,)))
    return cms
