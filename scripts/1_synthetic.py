"""
Study 1: synthetic mountainous regions where the true GP is known  (-> results/synthetic.pkl).

S1  solver comparison: GDA with four fixed steps, adaptive extragradient, adaptive entropic
    mirror-prox and smoothed Frank-Wolfe, on every region (certified gap vs gradient calls)
S2  k = 5 new stations out of 40 candidates: all placement methods, worst-case and mean
    posterior std at a 20 x 20 grid of targets, compared with the certified lower bound
S3  realised errors: 300 joint draws of the true field per region, worst-target RMSE
S4  wrong length scale: design with ell x 0.5 or x 2, evaluate under the true model
S5  exact check: 15 candidates, k = 3, brute-force optimum of every region
"""
import pickle
import sys
import time

import numpy as np

from stationgame import compare as CM, design as D, discrete as DS, paths, solvers as SV
from stationgame import synthetic as S

N_REGIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
K, ITERS = 5, 2000
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def oracle_for(r, p, k=K):
    return D.VarianceOracle(*D.condition_on_existing(S.MODEL, p, r["XE"], r["XC"], r["XT"]), k=k)


def realised_worst_rmse(r, idx, n_draws, rng):
    """Worst-target RMSE of the GP posterior mean against the true latent field, over joint draws."""
    X = np.r_[r["XE"], r["XC"][idx], r["XT"]]
    sn = S.MODEL.sn(S.P_TRUE)
    nc = len(r["XE"]) + len(idx)
    Kf = S.MODEL.K(X[None], X[None], S.P_TRUE)[0]
    F = (np.linalg.cholesky(Kf + 1e-6 * np.eye(len(X))) @ rng.standard_normal((len(X), n_draws))).T
    Yc = F[:, :nc] + sn * rng.standard_normal((n_draws, nc))
    W = np.linalg.solve(Kf[:nc, :nc] + sn**2 * np.eye(nc), Kf[:nc, nc:])   # posterior-mean weights
    return float(np.sqrt(((F[:, nc:] - Yc @ W) ** 2).mean(0).max()))


R = dict(k=K, iters=ITERS, p_true=S.P_TRUE, regions=[])
for seed in range(N_REGIONS):
    r = S.make_region(seed)
    o = oracle_for(r, S.P_TRUE)
    rec = dict(seed=seed, XE=r["XE"], XC=r["XC"], XT=r["XT"])

    # S1 solvers
    solv = {f"GDA, step {eta:g}": SV.gda(o, eta, ITERS, every=20) for eta in (0.1, 0.3, 1.0, 3.0)}
    solv["Extragradient (adaptive)"] = SV.extragradient(o, ITERS, every=20)
    solv["Mirror-prox (adaptive)"] = SV.mirror_prox(o, ITERS, every=20)
    solv["Frank-Wolfe (smoothed)"] = SV.frank_wolfe(o, ITERS, mu=1e-3, every=20)
    rec["solvers"] = {k_: v["hist"] for k_, v in solv.items()}

    # S2 designs
    res = CM.run_all(o, r["XE"], r["XC"], K, seed=seed, iters=ITERS)
    lb = max(res["lb"], max(h["lb"].max() for h in rec["solvers"].values()))
    rec.update(lb=lb, w_game=res["game"]["w"], q_game=res["game"]["q"], w_aopt=res["aopt"]["w"],
               summary=CM.summarise(o, res["designs"]),
               sd_prior=np.sqrt(o.ktt), sd_maps={m: np.sqrt(o.variances(o.discrete_w(i)))
                                                for m, i in res["designs"].items()})

    # S3 realised errors
    rng = np.random.default_rng(1000 + seed)
    rec["realised"] = {m: realised_worst_rmse(r, i, 300, rng) for m, i in res["designs"].items()}

    # S4 misspecified length scale (designs chosen with the wrong ell, judged with the true one)
    rec["misspec"] = {}
    for f in (0.5, 2.0):
        p = S.P_TRUE.copy()
        p[0] *= f
        ow = oracle_for(r, p)
        g = SV.extragradient(ow, ITERS, every=ITERS)
        d = dict(greedy_mean=DS.greedy(ow, K, DS.mean_of), greedy_max=DS.greedy(ow, K, DS.worst_of),
                 game_swap=DS.swap_polish(ow, DS.round_topk(g["w"], K)))
        rec["misspec"][f] = {m: float(np.sqrt(DS.worst_of(o, i))) for m, i in d.items()}

    # S5 brute force on a smaller candidate set
    rs = S.make_region(seed, n_cand=15)
    os_ = oracle_for(rs, S.P_TRUE, k=3)
    small = CM.run_all(os_, rs["XE"], rs["XC"], 3, seed=seed, iters=ITERS)
    small["designs"]["optimum"] = DS.brute_force(os_, 3)
    rec["small"] = dict(lb=small["lb"], summary=CM.summarise(os_, small["designs"]))

    R["regions"].append(rec)
    s = rec["summary"]
    log(f"region {seed:2d}: worst sd  bound {np.sqrt(lb):.3f}  game+swap {s['game_swap']['worst_sd']:.3f}"
        f"  greedy-max {s['greedy_max']['worst_sd']:.3f}  greedy-mean {s['greedy_mean']['worst_sd']:.3f}"
        f"  random {s['random']['worst_sd']:.3f}")

with open(paths.out("results", "synthetic.pkl"), "wb") as fh:
    pickle.dump(R, fh)
log("saved results/synthetic.pkl")
