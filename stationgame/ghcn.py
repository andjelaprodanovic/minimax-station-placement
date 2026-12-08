"""
Hindcast regions from GHCN-Monthly v4.

Idea: pretend that a dense real network is only partly built.  In each region, a few stations
play the existing network E, some play candidate sites C, and all others are targets T whose
temperatures we want to map.  A method chooses k of the candidates using only station
coordinates and the GP prior; it is then judged by how well E + chosen sites actually predict
the measured monthly temperatures at T over 2006-2020, months that were never used for fitting.

The data loading, the covariance model and the hyper-parameter fit come from the thesis package
``gpthesis`` (https://github.com/andjelaprodanovic/gp-temperature-interpolation).
"""
import numpy as np
from scipy.spatial import cKDTree

from gpthesis import ghcn_tasks as GT
from gpthesis import gp_spatial as GS

R_EARTH = GT.R_EARTH
TRAIN_YEARS = range(1991, 2006)
TEST_YEARS = range(2006, 2021)


def unit_vectors(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def local_coords(lat, lon, elev, centre):
    """(east km, north km, elevation km) in the tangent plane at station index ``centre``."""
    u = unit_vectors(lat, lon)
    la0, lo0 = np.radians(lat[centre]), np.radians(lon[centre])
    e_east = np.array([-np.sin(lo0), np.cos(lo0), 0.0])
    e_north = np.array([-np.sin(la0) * np.cos(lo0), -np.sin(la0) * np.sin(lo0), np.cos(la0)])
    return np.c_[R_EARTH * (u @ e_east), R_EARTH * (u @ e_north), elev / 1000.0]


def qualifying(cube, inv, min_frac=0.8):
    """Stations with a valid elevation and data in at least min_frac of the test months."""
    t0, t1 = TEST_YEARS[0] - GT.Y0, TEST_YEARS[-1] - GT.Y0 + 1
    frac = np.isfinite(cube[:, t0:t1]).mean(axis=(1, 2))
    return np.where((frac >= min_frac) & (inv["elev"] < 9000))[0]


def make_regions(cube, inv, n_regions, seed=0, n_exist=8, n_cand=30, n_targ=60,
                 radius=400.0, max_tries=20000):
    """
    Draw regions: a centre station (every occupied 5 x 5 degree cell equally likely), the
    n_exist + n_cand + n_targ qualifying stations nearest to it (all within ``radius`` km),
    and a random assignment of these stations to the roles E, C and T.  Regions whose stations
    overlap an earlier region by more than half are skipped.
    """
    rng = np.random.default_rng(seed)
    ok = qualifying(cube, inv)
    lat, lon = inv["lat"][ok], inv["lon"][ok]
    tree = cKDTree(unit_vectors(lat, lon))
    cell = np.floor((lat + 90) / 5).astype(int) * 72 + np.floor((lon + 180) / 5).astype(int)
    pw = 1.0 / np.bincount(cell)[cell]
    pw /= pw.sum()
    N = n_exist + n_cand + n_targ
    regions, used = [], []
    for _ in range(max_tries):
        if len(regions) == n_regions:
            break
        c = rng.choice(len(ok), p=pw)
        chord, nn = tree.query(unit_vectors(lat[[c]], lon[[c]])[0], k=N)
        if np.isinf(chord).any() or 2 * R_EARTH * np.arcsin(min(chord[-1] / 2, 1.0)) > radius:
            continue
        st = ok[nn]
        if any(len(np.intersect1d(st, u)) > N // 2 for u in used):
            continue
        perm = rng.permutation(N)
        X = local_coords(inv["lat"], inv["lon"], inv["elev"], ok[c])[st]
        roles = dict(E=perm[:n_exist], C=perm[n_exist:n_exist + n_cand], T=perm[n_exist + n_cand:])
        regions.append(dict(centre=int(ok[c]), XE=X[roles["E"]], XC=X[roles["C"]], XT=X[roles["T"]],
                            **{r: st[i] for r, i in roles.items()}))
        used.append(st)
    return regions


def fit_hyper(cube, inv, model, n_tasks=300, seed=0):
    """Shared hyper-parameters by pooled marginal likelihood on 1991-2005 tasks (as in the thesis)."""
    sampler = GT.Sampler(cube, inv, target="temp")
    tasks = sampler.make_tasks(seed, n_tasks, TRAIN_YEARS, n_ctx=10, n_test=20)
    Xc, yc, Xs, ys = GT.split(tasks)
    return GS.fit_shared(model, Xc, yc, Xs, ys, objective="lml", n_starts=4, seed=seed)


def hindcast(cube, region, idx, model, p):
    """
    Monthly mean temperature at the targets, predicted from E + the candidates idx, for every
    month of 2006-2020.  Returns per-target RMSE (deg C) and the number of months used.
    """
    ctx = np.r_[region["E"], region["C"][idx]]
    Xctx = np.r_[region["XE"], region["XC"][idx]]
    T, XT = region["T"], region["XT"]
    sq, cnt = np.zeros(len(T)), np.zeros(len(T))
    for yr in TEST_YEARS:
        for m in range(12):
            yc = cube[ctx, yr - GT.Y0, m].astype(float)
            ys = cube[T, yr - GT.Y0, m].astype(float)
            a, b = np.isfinite(yc), np.isfinite(ys)
            if a.sum() < 3 or not b.any():
                continue
            mean, _, _ = GS.predict_alg21(model, p, Xctx[a], yc[a], XT[b])
            sq[b] += (ys[b] - mean) ** 2
            cnt[b] += 1
    with np.errstate(invalid="ignore"):
        return np.sqrt(sq / cnt), cnt
