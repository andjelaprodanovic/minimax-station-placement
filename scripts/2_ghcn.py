"""
Study 2: hindcast on real stations from GHCN-Monthly v4  (-> results/ghcn.pkl).

Needs the GHCN-M v4 files under data/ghcn/ (or $GHCN_DIR), see the README.

1. Fit shared hyper-parameters of the thesis model (Matern 3/2 + elevation) by pooled marginal
   likelihood on 1991-2005 tasks.
2. Draw regions of 8 existing + 30 candidate + 60 target stations within 400 km.
3. Each method picks k = 5 candidates from coordinates and the GP prior only.
4. Score: RMSE of the monthly temperature at the targets over 2006-2020, predicted from the
   existing + chosen stations.  The headline number is the worst target's RMSE in each region.
"""
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

# gpthesis looks for the data in $GHCN_DIR; default to this repository's data/ghcn
os.environ.setdefault("GHCN_DIR", str(Path(__file__).resolve().parent.parent / "data" / "ghcn"))

from gpthesis import ghcn_tasks as GT
from gpthesis import gp_spatial as GS
from stationgame import compare as CM, design as D, ghcn as G, paths

N_REGIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
K, ITERS = 5, 2000
MODEL = GS.MODELS["M32"]
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def main(cube, inv, p=None):
    if p is None:
        p = G.fit_hyper(cube, inv, MODEL)
    log("hyper-parameters " + ", ".join(f"{n}={v:.3g}" for n, v in zip(MODEL.names, p)))
    regions = G.make_regions(cube, inv, N_REGIONS, seed=0)
    log(f"{len(regions)} regions")
    out = dict(k=K, p=p, names=MODEL.names, regions=[])
    for i, r in enumerate(regions):
        o = D.VarianceOracle(*D.condition_on_existing(MODEL, p, r["XE"], r["XC"], r["XT"]), k=K)
        res = CM.run_all(o, r["XE"], r["XC"], K, seed=i, iters=ITERS)
        summ = CM.summarise(o, res["designs"])
        for m, idx in res["designs"].items():
            rmse, cnt = G.hindcast(cube, r, idx, MODEL, p)
            summ[m].update(rmse=rmse, months=cnt, worst_rmse=float(np.nanmax(rmse)),
                           mean_rmse=float(np.nanmean(rmse)))
        rmse0, _ = G.hindcast(cube, r, np.array([], dtype=int), MODEL, p)
        out["regions"].append(dict(region=r, lb=res["lb"], summary=summ,
                                   lat=float(inv["lat"][r["centre"]]), lon=float(inv["lon"][r["centre"]]),
                                   label=GT.region_label(inv["lat"][r["centre"]], inv["lon"][r["centre"]]),
                                   worst_rmse_none=float(np.nanmax(rmse0))))
        s = summ
        log(f"region {i:2d} ({out['regions'][-1]['label']}): worst-target RMSE  game+swap "
            f"{s['game_swap']['worst_rmse']:.2f}  greedy-max {s['greedy_max']['worst_rmse']:.2f}  "
            f"greedy-mean {s['greedy_mean']['worst_rmse']:.2f}  random {s['random']['worst_rmse']:.2f}")
    return out


if __name__ == "__main__":
    cube, inv, _ = GT.build_cube("qcu")
    out = main(cube, inv)
    with open(paths.out("results", "ghcn.pkl"), "wb") as fh:
        pickle.dump(out, fh)
    log("saved results/ghcn.pkl")
