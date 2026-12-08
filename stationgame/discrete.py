"""
From allocations to actual stations, and discrete baselines.  Every function returns the indices
(into the candidate list) of the k sites to add.
"""
import itertools

import numpy as np


def worst_of(oracle, idx):
    return oracle.worst(oracle.discrete_w(idx))


def mean_of(oracle, idx):
    return float(oracle.variances(oracle.discrete_w(idx)).mean())


def round_topk(w, k):
    """The k sites with the largest relaxed weight."""
    return np.sort(np.argsort(-w, kind="stable")[:k])


def swap_polish(oracle, idx, objective=worst_of, max_rounds=50):
    """Best-improvement 1-swap local search on the discrete objective, starting from idx."""
    cur = list(idx)
    best = objective(oracle, cur)
    for _ in range(max_rounds):
        move = None
        for a in range(len(cur)):
            for c in range(oracle.n):
                if c in cur:
                    continue
                trial = cur[:a] + [c] + cur[a + 1:]
                val = objective(oracle, trial)
                if val < best - 1e-12:
                    best, move = val, trial
        if move is None:
            break
        cur = move
    return np.sort(cur)


def greedy(oracle, k, objective=worst_of):
    """Add one site at a time, each time the one that most decreases the objective."""
    cur = []
    for _ in range(k):
        vals = [(objective(oracle, cur + [c]), c) for c in range(oracle.n) if c not in cur]
        cur.append(min(vals)[1])
    return np.sort(cur)


def farthest_point(XE, XC, k):
    """Space filling: repeatedly add the candidate farthest (horizontally) from all stations so far."""
    pts = [p for p in XE[:, :2]]
    cur = []
    for _ in range(k):
        d = np.min(np.linalg.norm(XC[:, None, :2] - np.array(pts)[None], axis=2), axis=1)
        d[cur] = -1
        c = int(np.argmax(d))
        cur.append(c)
        pts.append(XC[c, :2])
    return np.sort(cur)


def random_design(n, k, rng):
    return np.sort(rng.choice(n, size=k, replace=False))


def brute_force(oracle, k, objective=worst_of):
    """Exact discrete optimum by enumeration (only for small n choose k)."""
    best = None
    for idx in itertools.combinations(range(oracle.n), k):
        val = objective(oracle, list(idx))
        if best is None or val < best[0]:
            best = (val, np.array(idx))
    return best[1]
