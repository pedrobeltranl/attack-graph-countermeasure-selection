"""
Bi-level objective: defender picks x, adversary best-responds on the graph.

Given a selection x over the countermeasure catalog, each step weight is
attenuated to p_j(x) = p_j * prod_{k covers j} (1 - eff_k)^{x_k}. The adversary
then maximizes the success probability of reaching each target fact. Because
reachability is an AND/OR graph, the best attainable probability of a single
fact is the max-product over its derivations, computed as a shortest path on
edge lengths w_j = -log p_j(x) in the fact/step hypergraph (AND nodes sum their
preconditions' distances). The defender objective is the value-weighted sum of
target reach probabilities:

    Risk(x) = sum_{t in targets} value(t) * Preach(t ; x)

Lower is better. With no AND nodes this is an ordinary shortest path; with AND
nodes it is the standard AND/OR shortest-derivation recursion, solved by a
Dijkstra-like fixpoint (monotone because attenuation only raises lengths).

This module is the single source of truth for Risk(x); the MILP, the
metaheuristics and the Monte-Carlo simulator are all checked against it.
"""

import heapq
import math

from agcm.countermeasures import coverage_matrix

INF = float("inf")


class Evaluator:
    def __init__(self, graph, catalog):
        self.graph = graph
        self.catalog = catalog
        self.cover_steps, self.step_cover = coverage_matrix(catalog, graph)
        self.cost = [c.cost for c in catalog]
        self.log1m_eff = [math.log(max(1e-9, 1.0 - c.eff)) for c in catalog]
        self.base_len = [-math.log(s.p) for s in graph.steps]
        self.fidx = graph.fact_index
        self.initial = [self.fidx[f] for f in graph.initial]
        self.targets = [(self.fidx[f], v) for f, v in graph.targets.items()]
        # precompute, per fact, the steps that produce it, and each step's
        # preconditions / post as fact indices
        self.step_post = [self.fidx[s.post] for s in graph.steps]
        self.producers = [[] for _ in graph.facts]
        for j in range(len(graph.steps)):
            self.producers[self.step_post[j]].append(j)
        self.step_pre = [[self.fidx[f] for f in s.pre] for s in graph.steps]

    # -- step lengths under selection x -------------------------------------
    def step_lengths(self, x):
        extra = [0.0] * len(self.graph.steps)
        for k, xk in enumerate(x):
            if xk:
                lk = self.log1m_eff[k]
                for j in self.cover_steps[k]:
                    extra[j] += lk          # add -log(1-eff) >= 0  (log is <=0, so -= ... )
        # base_len - sum(log(1-eff)) ; note log1m_eff<=0 so subtract to lengthen
        return [self.base_len[j] - extra[j] for j in range(len(self.graph.steps))]

    # -- AND/OR shortest-derivation distances d(fact) -----------------------
    def fact_distances(self, x):
        L = self.step_lengths(x)
        d = [INF] * len(self.graph.facts)
        for f in self.initial:
            d[f] = 0.0
        # number of unresolved preconditions per step
        remaining = [len(pre) for pre in self.step_pre]
        step_acc = [0.0] * len(self.graph.steps)
        # seed steps that are already fully enabled (no preconditions)
        pq = [(d[f], f) for f in self.initial]
        # steps with zero preconditions fire immediately
        ready = []
        for j, r in enumerate(remaining):
            if r == 0:
                ready.append(j)
        heapq.heapify(pq)
        for j in ready:
            post = self.step_post[j]
            cand = L[j]
            if cand < d[post]:
                d[post] = cand
                heapq.heappush(pq, (cand, post))

        settled = [False] * len(self.graph.facts)
        while pq:
            dist, f = heapq.heappop(pq)
            if settled[f] or dist > d[f]:
                continue
            settled[f] = True
            for j in self._consumers.get(f, ()):  # steps having f as precondition
                step_acc[j] += dist
                remaining[j] -= 1
                if remaining[j] == 0:
                    post = self.step_post[j]
                    cand = step_acc[j] + L[j]
                    if cand < d[post]:
                        d[post] = cand
                        heapq.heappush(pq, (cand, post))
        return d

    @property
    def _consumers(self):
        cons = getattr(self, "_consumers_cache", None)
        if cons is None:
            cons = {}
            for j, pre in enumerate(self.step_pre):
                for f in pre:
                    cons.setdefault(f, []).append(j)
            self._consumers_cache = cons
        return cons

    # -- risk ---------------------------------------------------------------
    def reach_probabilities(self, x):
        d = self.fact_distances(x)
        return {self.graph.facts[f]: (math.exp(-d[f]) if d[f] < INF else 0.0) for f, _ in self.targets}

    def risk(self, x):
        d = self.fact_distances(x)
        total = 0.0
        for f, value in self.targets:
            if d[f] < INF:
                total += value * math.exp(-d[f])
        return total

    def total_cost(self, x):
        return sum(self.cost[k] for k, xk in enumerate(x) if xk)

    def budget_from_fraction(self, frac):
        return frac * sum(self.cost)

    # -- batched risk (same fixpoint, many portfolios at once) ---------------
    def _compile_batch(self):
        import numpy as np
        n_f, n_s = len(self.graph.facts), len(self.graph.steps)
        self._C = np.zeros((len(self.catalog), n_s))
        for k, steps in enumerate(self.cover_steps):
            for j in steps:
                self._C[k, j] = -self.log1m_eff[k]          # >= 0: lengthens the step
        self._C = self._C.astype(np.float32)
        self._L0 = np.array(self.base_len, dtype=np.float32)
        k = max(1, max(len(pre) for pre in self.step_pre))
        self._pre = np.full((n_s, k), n_f, dtype=np.int64)  # n_f = zero-distance padding
        for j, pre in enumerate(self.step_pre):
            self._pre[j, :len(pre)] = pre
        post = np.array(self.step_post)
        self._by_post = np.argsort(post, kind="stable")
        sp = post[self._by_post]
        self._starts = np.flatnonzero(np.r_[True, sp[1:] != sp[:-1]])
        self._posts = sp[self._starts]
        self._tidx = np.array([f for f, _ in self.targets])
        self._tval = np.array([v for _, v in self.targets])

    def risk_batch(self, X):
        """risk(x) for every row of X (portfolios x catalog), vectorized.

        Same AND/OR shortest derivation as fact_distances, computed as a
        Bellman-Ford fixpoint over all steps and portfolios at once: a step's
        length is the sum of its preconditions' distances plus its own, a fact
        takes the minimum over its producers. Lengths are non-negative, so the
        fixpoint is the least one, i.e. the same distances as the Dijkstra form.
        """
        import numpy as np
        if not hasattr(self, "_C"):
            self._compile_batch()
        X = np.asarray(X, dtype=np.float32)
        L = self._L0 + X @ self._C                          # (B, steps), float32
        n_f = len(self.graph.facts)
        D = np.full((X.shape[0], n_f + 1), np.inf, dtype=np.float32)
        D[:, n_f] = 0.0
        D[:, self.initial] = 0.0
        while True:
            sv = D[:, self._pre].sum(axis=2) + L
            best = np.minimum.reduceat(sv[:, self._by_post], self._starts, axis=1)
            new = np.minimum(D[:, self._posts], best)
            if np.array_equal(new, D[:, self._posts]):
                break
            D[:, self._posts] = new
        return np.exp(-D[:, self._tidx].astype(float)) @ self._tval
