"""The set of placement methods compared in both studies."""
import numpy as np

from . import discrete as DS
from . import solvers as SV

METHODS = {
    "random":      "Random (median of 200 draws)",
    "farthest":    "Space filling (farthest point)",
    "greedy_mean": "Greedy, average variance",
    "greedy_max":  "Greedy, worst-case variance",
    "greedy_swap": "Greedy, worst-case variance + swaps",
    "aopt_round":  "Average-variance design (FW), rounded",
    "game_round":  "Minimax game (EG), rounded",
    "game_swap":   "Minimax game (EG), rounded + swaps",
}


def run_all(oracle, XE, XC, k, seed=0, iters=2000):
    """
    Continuous solutions and the k-site designs of every method.

    Returns dict(designs={method: idx}, game=<extragradient result>, aopt=<frank-wolfe result>,
    lb=certified lower bound on the relaxed game value, which also bounds every k-site design).
    """
    rng = np.random.default_rng(seed)
    game = SV.extragradient(oracle, iters, every=max(iters // 100, 1))
    aopt = SV.frank_wolfe(oracle, iters, mu=None, every=max(iters // 100, 1))
    lb = float(max(game["hist"]["lb"].max(), aopt["hist"]["lb"].max()))
    d = {}
    draws = [DS.random_design(oracle.n, k, rng) for _ in range(200)]
    vals = np.array([DS.worst_of(oracle, i) for i in draws])
    d["random"] = draws[int(np.argsort(vals)[len(vals) // 2])]
    d["farthest"] = DS.farthest_point(XE, XC, k)
    d["greedy_mean"] = DS.greedy(oracle, k, DS.mean_of)
    d["greedy_max"] = DS.greedy(oracle, k, DS.worst_of)
    d["greedy_swap"] = DS.swap_polish(oracle, d["greedy_max"], DS.worst_of)
    d["aopt_round"] = DS.round_topk(aopt["w"], k)
    d["game_round"] = DS.round_topk(game["w"], k)
    d["game_swap"] = DS.swap_polish(oracle, d["game_round"], DS.worst_of)
    return dict(designs=d, game=game, aopt=aopt, lb=lb)


def summarise(oracle, designs):
    """Worst-case and mean posterior standard deviation (deg C) at the targets, per design."""
    out = {}
    for m, idx in designs.items():
        v = oracle.variances(oracle.discrete_w(idx))
        out[m] = dict(worst_sd=float(np.sqrt(v.max())), mean_sd=float(np.sqrt(v).mean()),
                      idx=np.asarray(idx))
    return out
