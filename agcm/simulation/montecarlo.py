"""
Independent Monte-Carlo adversary over the AND/OR graph.

This simulator deliberately does NOT reuse Evaluator.risk. It models a
forward-chaining adversary with elements the optimizer ignores, so that
agreement between predicted risk and simulated compromise is a genuine
external check rather than a tautology:

  - stochastic per-step success (Bernoulli with the attenuated weight);
  - per-step detection: a covered step also carries a detection probability
    from its covering Detect/Isolate/Evict controls; on detection the run
    halts (the defender responds), capping the attacker's progress;
  - randomized exploration order and a step budget (the attacker cannot try
    every edge; partial observability);
  - attempt cost: each step consumes effort; the run ends when effort is spent.

Outputs per run: which target facts were compromised and the number of steps
("dwell") to first crown-jewel compromise. Aggregated over many runs it yields
a simulated risk = value-weighted mean compromise rate, comparable to the
predicted Risk(x).
"""

import math
import random
from dataclasses import dataclass

from agcm.countermeasures import coverage_matrix

DETECT_TACTICS = {"Detect": 0.4, "Isolate": 0.3, "Evict": 0.5}


@dataclass
class SimResult:
    compromise_rate: dict      # target fact -> fraction of runs compromised
    sim_risk: float            # value-weighted mean
    mean_dwell: float          # mean steps to first crown-jewel compromise
    detect_rate: float         # fraction of runs that ended in detection


class Simulator:
    def __init__(self, graph, catalog, effort_budget=None, detection=True, seed=0):
        self.graph = graph
        self.catalog = catalog
        self.cover_steps, self.step_cover = coverage_matrix(catalog, graph)
        self.base_p = [s.p for s in graph.steps]
        self.log1m = [math.log(max(1e-9, 1.0 - c.eff)) for c in catalog]
        # per-(countermeasure, covered-step) detection contribution, applied only
        # for SELECTED controls at run time
        self.detect_weight = [(DETECT_TACTICS.get(c.tactic, 0.0) * c.eff if detection else 0.0) for c in catalog]
        self.fidx = graph.fact_index
        self.step_pre = [[self.fidx[f] for f in s.pre] for s in graph.steps]
        self.step_post = [self.fidx[s.post] for s in graph.steps]
        self.initial = [self.fidx[f] for f in graph.initial]
        self.targets = [(self.fidx[f], v) for f, v in graph.targets.items()]
        self.consumers = {}
        for j, pre in enumerate(self.step_pre):
            for f in pre:
                self.consumers.setdefault(f, []).append(j)
        self.effort_budget = effort_budget or max(30, 4 * len(graph.steps) // 3)

    def step_success_p(self, x):
        p = list(self.base_p)
        for k, xk in enumerate(x):
            if xk:
                for j in self.cover_steps[k]:
                    p[j] *= math.exp(self.log1m[k])
        return p

    def step_detect_p(self, x):
        """Detection probability per step from the SELECTED detect-like controls."""
        d = [0.0] * len(self.graph.steps)
        for k, xk in enumerate(x):
            if xk and self.detect_weight[k] > 0:
                w = self.detect_weight[k]
                for j in self.cover_steps[k]:
                    d[j] = 1.0 - (1.0 - d[j]) * (1.0 - w)
        return d

    def _run_once(self, p, dp, rng):
        reached = [False] * len(self.graph.facts)
        for f in self.initial:
            reached[f] = True
        # frontier: steps whose preconditions are all satisfied
        remaining = [len(pre) for pre in self.step_pre]
        frontier = [j for j, r in enumerate(remaining) if r == 0]
        for f in self.initial:
            for j in self.consumers.get(f, ()):
                remaining[j] -= 1
                if remaining[j] == 0:
                    frontier.append(j)
        tried = [False] * len(self.graph.steps)
        effort = 0
        first_cj = None
        detected = False
        while frontier and effort < self.effort_budget:
            rng.shuffle(frontier)
            j = frontier.pop()
            if tried[j]:
                continue
            tried[j] = True
            effort += 1
            # detection check (covered steps may trip a control -> defender responds)
            if dp[j] > 0 and rng.random() < dp[j]:
                detected = True
                break
            if rng.random() >= p[j]:
                continue                       # step failed
            post = self.step_post[j]
            if not reached[post]:
                reached[post] = True
                for jj in self.consumers.get(post, ()):
                    remaining[jj] -= 1
                    if remaining[jj] == 0 and not tried[jj]:
                        frontier.append(jj)
                if first_cj is None and any(post == ft for ft, _ in self.targets):
                    first_cj = effort
        compromised = {ft: reached[ft] for ft, _ in self.targets}
        return compromised, first_cj, detected

    def run(self, x, n_runs=500, seed=0):
        rng = random.Random(seed)
        p = self.step_success_p(x)
        dp = self.step_detect_p(x)
        counts = {ft: 0 for ft, _ in self.targets}
        dwell, n_detect = [], 0
        for _ in range(n_runs):
            comp, first_cj, detected = self._run_once(p, dp, rng)
            for ft, c in comp.items():
                counts[ft] += int(c)
            if first_cj is not None:
                dwell.append(first_cj)
            n_detect += int(detected)
        rate = {self.graph.facts[ft]: counts[ft] / n_runs for ft, _ in self.targets}
        sim_risk = sum(v * counts[ft] / n_runs for ft, v in self.targets)
        return SimResult(
            compromise_rate=rate, sim_risk=sim_risk,
            mean_dwell=(sum(dwell) / len(dwell) if dwell else float("nan")),
            detect_rate=n_detect / n_runs,
        )


class BoundedSimulator(Simulator):
    """Attacker with a small effort budget who favours likely steps.

    Instead of trying every enabled step, each attempt picks a frontier step
    with probability proportional to p_j(x)^beta (a noisy-rational attacker
    with partial knowledge of the defences) until the effort budget is spent.
    Used only to check that conclusions do not hinge on the exhaustive attacker.
    """

    def __init__(self, graph, catalog, effort_budget, beta=3.0, seed=0):
        super().__init__(graph, catalog, effort_budget=effort_budget, detection=False, seed=seed)
        self.beta = beta

    def _run_once(self, p, dp, rng):
        reached = [False] * len(self.graph.facts)
        for f in self.initial:
            reached[f] = True
        remaining = [len(pre) for pre in self.step_pre]
        frontier = {j for j, r in enumerate(remaining) if r == 0}
        for f in self.initial:
            for j in self.consumers.get(f, ()):
                remaining[j] -= 1
                if remaining[j] == 0:
                    frontier.add(j)
        tried, effort = set(), 0
        while frontier and effort < self.effort_budget:
            fl = list(frontier)
            j = rng.choices(fl, weights=[max(p[k], 1e-9) ** self.beta for k in fl])[0]
            frontier.discard(j)
            tried.add(j)
            effort += 1
            if rng.random() >= p[j]:
                continue
            post = self.step_post[j]
            if not reached[post]:
                reached[post] = True
                for jj in self.consumers.get(post, ()):
                    remaining[jj] -= 1
                    if remaining[jj] == 0 and jj not in tried:
                        frontier.add(jj)
        return {ft: reached[ft] for ft, _ in self.targets}, None, False

class CommonRandomSimulator:
    """Exhaustive attacker with common random numbers, for paired comparisons.

    The attacker tries every enabled step once (the effort budget of Simulator
    never binds on the campaign instances), so a run's outcome depends only on
    which steps succeed, not on the order they are tried. Each run draws one
    uniform u[j] per step, and step j succeeds iff u[j] < p_j(x). The draws are
    made once per instance and shared by every portfolio, so two portfolios
    face the same attacker luck and only the defence differs. This removes most
    Monte-Carlo noise from paired differences without changing the marginal
    distribution of any single portfolio.
    """

    def __init__(self, graph, catalog, n_runs=2000, seed=0):
        import numpy as np
        self._np = np
        self.base = Simulator(graph, catalog, detection=False)
        b = self.base
        self.n_runs = n_runs
        u = np.random.default_rng(seed).random((len(graph.steps), n_runs))
        # pad to whole 64-run words with runs where no step succeeds (u = 1);
        # they are dropped from the outcomes, so results match the unpacked draws
        pad = -n_runs % 64
        self.u = np.hstack([u, np.ones((len(graph.steps), pad))]) if pad else u
        self.values = np.array([v for _, v in b.targets])
        self.target_idx = [ft for ft, _ in b.targets]
        self._compile()

    def _compile(self):
        """Padded precondition matrix and steps grouped by the fact they produce."""
        np, b = self._np, self.base
        n_f, n_s = len(b.graph.facts), len(b.graph.steps)
        k = max(1, max(len(pre) for pre in b.step_pre))
        self._pre = np.full((n_s, k), n_f, dtype=np.int64)   # n_f = always-true row
        for j, pre in enumerate(b.step_pre):
            self._pre[j, :len(pre)] = pre
        post = np.array(b.step_post)
        self._by_post = np.argsort(post, kind="stable")
        sp = post[self._by_post]
        self._starts = np.flatnonzero(np.r_[True, sp[1:] != sp[:-1]])
        self._posts = sp[self._starts]

    def outcomes(self, x):
        """Per-run value-weighted compromise (array of length n_runs).

        Fixpoint of AND/OR reachability over the steps that succeed in each run.
        Runs are packed 64 per machine word, so every step and run is updated
        at once with bitwise AND (preconditions) and OR (alternative producers).
        """
        np, b = self._np, self.base
        succ = np.packbits(self.u < np.array(b.step_success_p(x))[:, None],
                           axis=1, bitorder="little").view(np.uint64)
        n_f = len(b.graph.facts)
        reached = np.zeros((n_f + 1, succ.shape[1]), dtype=np.uint64)
        reached[n_f] = ~np.uint64(0)
        reached[b.initial] = ~np.uint64(0)
        while True:
            en = succ & np.bitwise_and.reduce(reached[self._pre], axis=1)
            grown = reached[self._posts] | np.bitwise_or.reduceat(en[self._by_post], self._starts, axis=0)
            if np.array_equal(grown, reached[self._posts]):
                break
            reached[self._posts] = grown
        hit = np.unpackbits(reached[self.target_idx].view(np.uint8), axis=1, bitorder="little")
        return self.values @ hit[:, :self.n_runs]

    def run(self, x):
        return float(self.outcomes(x).mean())


class DetectionCRNSimulator(CommonRandomSimulator):
    """Detection-aware attacker with common random numbers.

    Same attacker as CommonRandomSimulator, but a step covered by a deployed
    Detect/Isolate/Evict control may trip it, and a tripped run stops: the
    defender responds and the attacker makes no further progress.

    Semantics (wave-stopping). Reachability is grown in waves: a wave enables
    every step whose preconditions already hold and applies all of them at once.
    If a run trips detection on any step attempted in a wave, that run keeps
    what the wave produced and is frozen from the next wave on. This is the
    detection-aware analogue of the exhaustive attacker: it is deterministic
    given the draws, so it keeps the common-random-numbers property, and it is
    vectorized exactly like the parent class. It approximates the sequential
    Simulator(detection=True), whose stop point depends on the random order in
    which steps are tried; `validate_detection.py` quantifies the agreement.

    Two independent draw sets are used, both fixed per instance: u[j, n] for
    success (inherited) and d[j, n] for detection, so two portfolios face the
    same attacker luck and the same detector luck.
    """

    def __init__(self, graph, catalog, n_runs=2000, seed=0, detect_seed=None, detect_scale=1.0,
                 detect_attenuates=True):
        super().__init__(graph, catalog, n_runs=n_runs, seed=seed)
        # detect_attenuates=False: Detect-tactic controls only stop the attacker and
        # do not lower step success (robustness check of Section 6.4)
        self.detect_attenuates = detect_attenuates
        self._is_detect = [c.tactic == "Detect" for c in catalog]
        np = self._np
        # a separate stream, so adding detection does not change the success draws
        ds = seed + 7919 if detect_seed is None else detect_seed
        d = np.random.default_rng(ds).random((len(graph.steps), n_runs))
        pad = -n_runs % 64
        # padded runs never detect (d = 1), as they never succeed (u = 1)
        self.d = np.hstack([d, np.ones((len(graph.steps), pad))]) if pad else d
        # Detection weights come from the tactics, as in Simulator(detection=True),
        # scaled by `detect_scale`. The nominal scale (1.0) models a near-perfect
        # detector: a control covering dozens of steps is then tripped almost
        # surely, which makes the selection problem trivial (a single cheap
        # control drives the risk to zero). The scale is swept in the robustness
        # study, where 0 recovers the plain multi-path attacker.
        self.detect_scale = detect_scale
        self.detect_weight = [detect_scale * DETECT_TACTICS.get(c.tactic, 0.0) * c.eff for c in catalog]

    def step_detect_p(self, x):
        """Detection probability per step from the selected detect-like controls."""
        b = self.base
        dp = [0.0] * len(b.graph.steps)
        for k, xk in enumerate(x):
            if xk and self.detect_weight[k] > 0:
                w = self.detect_weight[k]
                for j in b.cover_steps[k]:
                    dp[j] = 1.0 - (1.0 - dp[j]) * (1.0 - w)
        return dp

    def outcomes(self, x):
        """Per-run value-weighted compromise under the detection-aware attacker."""
        np, b = self._np, self.base
        ones = ~np.uint64(0)
        xa = x if self.detect_attenuates else [0 if d else xk for xk, d in zip(x, self._is_detect)]
        succ = np.packbits(self.u < np.array(b.step_success_p(xa))[:, None],
                           axis=1, bitorder="little").view(np.uint64)
        trip = np.packbits(self.d < np.array(self.step_detect_p(x))[:, None],
                           axis=1, bitorder="little").view(np.uint64)
        n_f = len(b.graph.facts)
        reached = np.zeros((n_f + 1, succ.shape[1]), dtype=np.uint64)
        reached[n_f] = ones
        reached[b.initial] = ones
        alive = np.full(succ.shape[1], ones, dtype=np.uint64)   # runs not yet detected
        attempted = np.zeros_like(succ)                          # steps already tried, per run
        while True:
            # steps enabled in this wave, in runs that are still alive
            en = np.bitwise_and.reduce(reached[self._pre], axis=1) & alive[None, :]
            fresh = en & ~attempted                              # attempted for the first time
            if not fresh.any():
                break
            attempted |= fresh
            # the wave's progress counts even in runs that trip detection in it
            grown = reached[self._posts] | np.bitwise_or.reduceat(
                (fresh & succ)[self._by_post], self._starts, axis=0)
            detected_now = np.bitwise_or.reduce(fresh & trip, axis=0)
            alive &= ~detected_now                               # frozen from the next wave on
            if np.array_equal(grown, reached[self._posts]) and not detected_now.any():
                break
            reached[self._posts] = grown
        hit = np.unpackbits(reached[self.target_idx].view(np.uint8), axis=1, bitorder="little")
        return self.values @ hit[:, :self.n_runs]

    def detect_rate(self, x):
        """Fraction of runs in which the attacker is detected (diagnostic)."""
        np, b = self._np, self.base
        succ = np.packbits(self.u < np.array(b.step_success_p(x))[:, None],
                           axis=1, bitorder="little").view(np.uint64)
        trip = np.packbits(self.d < np.array(self.step_detect_p(x))[:, None],
                           axis=1, bitorder="little").view(np.uint64)
        ones = ~np.uint64(0)
        n_f = len(b.graph.facts)
        reached = np.zeros((n_f + 1, succ.shape[1]), dtype=np.uint64)
        reached[n_f] = ones
        reached[b.initial] = ones
        alive = np.full(succ.shape[1], ones, dtype=np.uint64)
        caught = np.zeros(succ.shape[1], dtype=np.uint64)
        attempted = np.zeros_like(succ)
        while True:
            en = np.bitwise_and.reduce(reached[self._pre], axis=1) & alive[None, :]
            fresh = en & ~attempted
            if not fresh.any():
                break
            attempted |= fresh
            grown = reached[self._posts] | np.bitwise_or.reduceat(
                (fresh & succ)[self._by_post], self._starts, axis=0)
            detected_now = np.bitwise_or.reduce(fresh & trip, axis=0)
            caught |= detected_now
            alive &= ~detected_now
            if np.array_equal(grown, reached[self._posts]) and not detected_now.any():
                break
            reached[self._posts] = grown
        bits = np.unpackbits(caught.view(np.uint8), bitorder="little")
        return float(bits[:self.n_runs].mean())
