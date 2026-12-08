"""
Synthetic regions that look like a mountainous area with a station network biased toward
valleys, on which the true GP is known (so posterior variances are exact and realised errors
can be simulated).
"""
import numpy as np

from gpthesis.gp_spatial import MODELS

HALF = 200.0                       # the region is [-200, 200] x [-200, 200] km

# Matern 3/2 + constant mean + lapse rate (the thesis model "M32"); values of the same order as
# shared fits on monthly mean temperature.  Order: ell, sf, sn, sb, se.
MODEL = MODELS["M32"]
P_TRUE = np.array([250.0, 1.5, 0.4, 20.0, 6.0])


def terrain(rng, n_hills=4):
    """Elevation function (km) made of Gaussian hills on a low plain."""
    c = rng.uniform(-HALF, HALF, size=(n_hills, 2))
    h = rng.uniform(0.8, 2.5, size=n_hills)
    s = rng.uniform(30.0, 80.0, size=n_hills)

    def z(xy):
        d2 = np.sum((xy[:, None, :] - c[None]) ** 2, axis=2)
        return 0.1 + np.sum(h * np.exp(-0.5 * d2 / s**2), axis=1)
    return z


def make_region(seed, n_exist=8, n_cand=40, grid=20, n_clusters=3):
    """
    Existing stations: clustered around a few low-lying 'towns'.  Candidates: uniform over the
    region.  Targets: a grid x grid lattice.  Returns dict of XE, XC, XT ((., 3) arrays).
    """
    rng = np.random.default_rng(seed)
    z = terrain(rng)
    # towns: low points among random draws
    pool = rng.uniform(-HALF, HALF, size=(400, 2))
    towns = pool[np.argsort(z(pool))[:40]]
    towns = towns[rng.choice(len(towns), n_clusters, replace=False)]
    xy = towns[rng.integers(n_clusters, size=n_exist)] + rng.normal(0, 25.0, size=(n_exist, 2))
    XE = np.c_[np.clip(xy, -HALF, HALF), z(np.clip(xy, -HALF, HALF))]
    xc = rng.uniform(-HALF, HALF, size=(n_cand, 2))
    XC = np.c_[xc, z(xc)]
    g = np.linspace(-HALF, HALF, grid)
    gx, gy = np.meshgrid(g, g)
    xt = np.c_[gx.ravel(), gy.ravel()]
    XT = np.c_[xt, z(xt)]
    return dict(XE=XE, XC=XC, XT=XT, z=z, seed=seed)


def sample_fields(model, p, X, n, rng):
    """n joint draws of the noisy observations y = f + eps at the points X (N, 3)."""
    K = model.K(X[None], X[None], p)[0] + model.sn(p) ** 2 * np.eye(len(X))
    L = np.linalg.cholesky(K + 1e-8 * np.eye(len(X)))
    return (L @ rng.standard_normal((len(X), n))).T
