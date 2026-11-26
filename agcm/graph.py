"""
Abstract AND/OR probabilistic dependency graph (data structure only).

This module is pure graph theory. A graph has two node kinds:

  - fact nodes (OR semantics): a fact is reachable if ANY incoming step is
    enabled;
  - step nodes (AND semantics): a step is enabled when ALL of its precondition
    facts are reachable, and when enabled it propagates with weight `p`.

`initial` lists the facts true at the root; `targets` maps goal facts to a
non-negative value. Each step carries opaque metadata labels (a tuple of
`tags` plus optional `host`, `zone`, `src_zone`, `ref`) that the countermeasure
layer matches against. The module knows nothing about the meaning of those
labels; it only stores and serializes them.

Loaders: `from_dict`/`to_dict` (JSON), `from_mulval_csv` (MulVAL VERTICES/ARCS),
and `random_layered` for tests.
"""

import csv
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Step:
    name: str
    pre: list            # precondition fact names (AND)
    post: str            # produced fact name
    p: float             # propagation weight in (0, 1]
    tags: tuple = ()     # opaque labels for countermeasure matching
    host: str = None
    zone: str = None
    src_zone: str = None
    ref: str = None      # opaque reference label
    kind: str = "step"


@dataclass
class Graph:
    facts: list
    steps: list
    initial: list
    targets: dict
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.fact_index = {f: i for i, f in enumerate(self.facts)}
        self.validate()

    def validate(self):
        known = set(self.facts)
        if len(known) != len(self.facts):
            raise ValueError("duplicate fact names")
        for s in self.steps:
            bad = [f for f in list(s.pre) + [s.post] if f not in known]
            if bad:
                raise ValueError(f"step {s.name} references unknown facts {bad}")
            if not 0.0 < s.p <= 1.0:
                raise ValueError(f"step {s.name} weight {s.p} not in (0, 1]")
        for f in list(self.initial) + list(self.targets):
            if f not in known:
                raise ValueError(f"unknown initial/target fact {f}")

    def steps_by_post(self):
        out = {}
        for s in self.steps:
            out.setdefault(s.post, []).append(s)
        return out

    def summary(self):
        return {"facts": len(self.facts), "steps": len(self.steps), "targets": len(self.targets),
                "and_steps": sum(len(s.pre) > 1 for s in self.steps),
                "total_value": round(sum(self.targets.values()), 3)}


def to_dict(graph):
    return {"facts": graph.facts, "initial": graph.initial, "targets": graph.targets,
            "meta": graph.meta, "steps": [asdict(s) for s in graph.steps]}


def from_dict(data):
    steps = [Step(**{**s, "tags": tuple(s.get("tags", ()))}) for s in data["steps"]]
    return Graph(data["facts"], steps, data["initial"], data["targets"], data.get("meta", {}))


def save_json(graph, path):
    Path(path).write_text(json.dumps(to_dict(graph), indent=1))


def load_json(path):
    return from_dict(json.loads(Path(path).read_text()))


def from_mulval_csv(directory, targets, default_p=0.8):
    """
    Build a Graph from MulVAL's VERTICES.CSV and ARCS.CSV.

    MulVAL node types: LEAF (primitive fact, true at root), OR (derived fact),
    AND (rule application / step). Arcs point from a node to a node it depends
    on. We map OR/LEAF -> facts, AND -> steps whose `pre` are the facts the AND
    depends on and whose `post` is the fact that depends on the AND.
    `targets` maps MulVAL fact labels to values.
    """
    directory = Path(directory)
    vid_label, vid_type = {}, {}
    with open(directory / "VERTICES.CSV", newline="") as fh:
        for row in csv.reader(fh):
            if len(row) < 3:
                continue
            vid, label, vtype = row[0].strip(), row[1].strip().strip('"'), row[-1].strip().strip('"').upper()
            vid_label[vid] = label
            vid_type[vid] = vtype

    depends_on = {}   # node -> list of nodes it points to (its dependencies)
    with open(directory / "ARCS.CSV", newline="") as fh:
        for row in csv.reader(fh):
            if len(row) < 2:
                continue
            src, dst = row[0].strip(), row[1].strip()
            depends_on.setdefault(src, []).append(dst)

    facts = sorted({vid_label[v] for v, t in vid_type.items() if t in ("OR", "LEAF")})
    initial = sorted({vid_label[v] for v, t in vid_type.items() if t == "LEAF"})
    steps = []
    for v, t in vid_type.items():
        if t != "AND":
            continue
        pre = [vid_label[d] for d in depends_on.get(v, []) if vid_type.get(d) in ("OR", "LEAF")]
        posts = [vid_label[o] for o, deps in depends_on.items() if v in deps and vid_type.get(o) in ("OR", "LEAF")]
        label = vid_label[v]
        for post in posts:
            steps.append(Step(name=f"and{v}->{post}", pre=pre, post=post, p=default_p, ref=label, kind="mulval"))
    tgt = {lbl: val for lbl, val in targets.items() if lbl in set(facts)}
    return Graph(facts, steps, initial, tgt, {"source": "mulval"})


def random_layered(n_layers=4, width=4, seed=0, p_range=(0.3, 0.9), and_prob=0.3):
    """Random layered graph for tests: layer 0 is initial, last layer are targets."""
    rng = random.Random(seed)
    layers = [[f"f{l}_{i}" for i in range(width)] for l in range(n_layers)]
    facts = [f for layer in layers for f in layer]
    steps = []
    for l in range(1, n_layers):
        for post in layers[l]:
            n_in = rng.randint(1, 3)
            for k in range(n_in):
                src_layer = layers[l - 1]
                if rng.random() < and_prob and len(src_layer) >= 2:
                    pre = rng.sample(src_layer, 2)
                else:
                    pre = [rng.choice(src_layer)]
                steps.append(Step(name=f"s{l}_{post}_{k}", pre=pre, post=post,
                                  p=round(rng.uniform(*p_range), 3),
                                  tags=(f"T{rng.randint(1, 5)}",)))
    targets = {f: round(rng.uniform(0.5, 1.0), 3) for f in layers[-1]}
    return Graph(facts, steps, list(layers[0]), targets, {"source": "random", "seed": seed})
