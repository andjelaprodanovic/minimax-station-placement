import numpy as np
import pytest
from scipy.optimize import minimize

from gpthesis import gp_spatial as GS
from stationgame import design as D, discrete as DS, solvers as SV, synthetic as S


@pytest.fixture(scope="module")
def small():
    r = S.make_region(3, n_exist=6, n_cand=12, grid=8)
    o = D.VarianceOracle(*D.condition_on_existing(S.MODEL, S.P_TRUE, r["XE"], r["XC"], r["XT"]), k=3)
    return r, o


def test_projection():
    rng = np.random.default_rng(0)
    for _ in range(50):
        x = rng.normal(size=7) * 3
        p = SV.project_simplex(x)
        assert abs(p.sum() - 1) < 1e-12 and (p >= 0).all()
        # optimality: p minimises ||y - x|| over random feasible y
        for y in rng.dirichlet(np.ones(7), size=20):
            assert np.sum((p - x) ** 2) <= np.sum((y - x) ** 2) + 1e-12


def test_discrete_matches_plain_gp(small):
    """w = 1_A / k must give exactly the GP posterior variance with E + A as context."""
    r, o = small
    idx = [1, 5, 9]
    v = o.variances(o.discrete_w(idx))
    X = np.r_[r["XE"], r["XC"][idx]]
    _, fvar, _ = GS.predict_alg21(S.MODEL, S.P_TRUE, X, np.zeros(len(X)), r["XT"])
    np.testing.assert_allclose(v, fvar, rtol=1e-6, atol=1e-8)


def test_gradient(small):
    _, o = small
    rng = np.random.default_rng(1)
    w, q = rng.dirichlet(np.ones(o.n)), rng.dirichlet(np.ones(o.m))
    _, f, g = o.value_and_grads(w, q)
    h = 1e-6
    fd = np.array([(o.value_and_grads(w + h * e, q)[1] - o.value_and_grads(w - h * e, q)[1]) / (2 * h)
                   for e in np.eye(o.n)])
    np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-8)


def test_convexity(small):
    _, o = small
    rng = np.random.default_rng(2)
    for _ in range(20):
        a, b = rng.dirichlet(np.ones(o.n), size=2)
        lam = rng.uniform()
        assert (o.variances(lam * a + (1 - lam) * b)
                <= lam * o.variances(a) + (1 - lam) * o.variances(b) + 1e-10).all()


def test_solvers_reach_value_and_bounds(small):
    _, o = small
    # reference: epigraph form  min t  s.t.  v(w) <= t, w in simplex  (SLSQP, small problem)
    cons = [{"type": "eq", "fun": lambda z: z[:-1].sum() - 1},
            {"type": "ineq", "fun": lambda z: z[-1] - o.variances(z[:-1])}]
    z0 = np.r_[np.full(o.n, 1 / o.n), o.worst(np.full(o.n, 1 / o.n))]
    ref = minimize(lambda z: z[-1], z0, constraints=cons, bounds=[(0, 1)] * o.n + [(0, None)],
                   method="SLSQP", options=dict(maxiter=500, ftol=1e-12)).fun
    for res in (SV.extragradient(o, 1500), SV.mirror_prox(o, 3000)):
        h = res["hist"]
        assert h["lb"].max() <= ref + 1e-6                 # certified bound is a lower bound
        assert h["worst"][-1] <= ref * (1 + 1e-3)          # and the solver reaches the value
        assert h["gap"][-1] >= -1e-9
    # every discrete design is feasible in the relaxation, so lb also bounds the discrete optimum
    best = DS.brute_force(o, 3)
    assert DS.worst_of(o, best) >= SV.extragradient(o, 1500)["hist"]["lb"].max() - 1e-9
    assert DS.worst_of(o, DS.greedy(o, 3)) >= DS.worst_of(o, best) - 1e-12


def test_ghcn_pipeline_on_mock_data():
    """make_regions + hindcast on a fake GHCN cube drawn from the GP itself."""
    from stationgame import ghcn as G
    from gpthesis import ghcn_tasks as GT
    rng = np.random.default_rng(0)
    n = 160
    inv = dict(lat=46 + rng.uniform(-2, 2, n), lon=8 + rng.uniform(-3, 3, n),
               elev=rng.uniform(200, 2000, n), ids=np.array([f"X{i:010d}" for i in range(n)]))
    X = G.local_coords(inv["lat"], inv["lon"], inv["elev"], 0)
    nyears = GT.Y1 - GT.Y0 + 1
    Y = S.sample_fields(S.MODEL, S.P_TRUE, X, nyears * 12, rng)
    cube = Y.T.reshape(n, nyears, 12).astype(np.float32)
    cube[rng.uniform(size=cube.shape) < 0.05] = np.nan
    regions = G.make_regions(cube, inv, 2, n_exist=5, n_cand=10, n_targ=20, radius=600)
    assert len(regions) >= 1
    r = regions[0]
    np.testing.assert_allclose(r["XE"], G.local_coords(inv["lat"], inv["lon"], inv["elev"],
                                                       r["centre"])[r["E"]])
    rmse, cnt = G.hindcast(cube, r, np.array([0, 1, 2]), S.MODEL, S.P_TRUE)
    assert rmse.shape == (20,) and (cnt > 100).all()
    assert np.nanmax(rmse) < 3.0
