"""
Posterior variance of a GP as a function of a (relaxed) station allocation.

Setting
-------
The latent temperature field f is a GP.  Some stations already exist (set E); we may add stations
at n candidate sites (set C); we care about the map at m target points (set T).

After conditioning on E, the prior over (f_C, f_T) has covariance

    [ Kcc  Kct ]
    [ Ktc  Ktt ]                      (only diag(Ktt) is needed)

Relaxation (approximate design theory).  An allocation w in the simplex
Delta_n = {w >= 0, sum w = 1} spends a budget of k station-equivalents: site i gets k*w_i of
them, i.e. it is observed with noise variance sn^2 / (k w_i).  Picking a set A of k distinct
sites is the special case w = 1_A / k, so every discrete design is feasible in the relaxation.

With S = diag(sqrt(k w)) and M(w) = sn^2 I + S Kcc S (always positive definite, also when some
w_i = 0) the posterior quantities are

    Sigma_CT(w) = Kct - Kcc S M^-1 S Kct
    v_t(w)      = Ktt_tt - [Ktc S M^-1 S Kct]_tt              (posterior variance at target t)

and, since the posterior precision is affine in w,

    d v_t / d w_i = -(k / sn^2) * Sigma_CT(w)[i, t]^2.

Each v_t is convex in w (t' X^-1 t is convex in X > 0 and X is affine in w), so

    min_{w in Delta_n} max_{q in Delta_m}  f(w, q) = sum_t q_t v_t(w)

is a convex-concave game: the planner picks w, the adversary picks a distribution q over the
targets, and its value is the smallest achievable worst-case posterior variance.
"""
import numpy as np


class VarianceOracle:
    """
    Posterior variances v(w) at the targets and their gradients.

    Kcc  : (n, n) prior covariance of the latent field at the candidates (given E)
    Kct  : (n, m) cross-covariance candidates x targets (given E)
    ktt  : (m,)   prior variance at the targets (given E)
    sn2  : noise variance of one station
    k    : budget, number of stations to add
    """

    def __init__(self, Kcc, Kct, ktt, sn2, k):
        self.Kcc = 0.5 * (Kcc + Kcc.T)
        self.Kct, self.ktt = Kct, ktt
        self.sn2, self.k = float(sn2), float(k)
        self.n, self.m = Kct.shape

    def _solve(self, w):
        s = np.sqrt(self.k * np.clip(w, 0.0, None))
        M = self.sn2 * np.eye(self.n) + s[:, None] * self.Kcc * s[None, :]
        L = np.linalg.cholesky(M)
        B = np.linalg.solve(L, s[:, None] * self.Kct)           # L^-1 S Kct     (n, m)
        return s, L, B

    def variances(self, w):
        """v(w), shape (m,)."""
        _, _, B = self._solve(w)
        return np.maximum(self.ktt - np.sum(B * B, axis=0), 0.0)

    def value_and_grads(self, w, q):
        """v(w) (m,), f(w, q) and grad_w f(w, q) (n,).  grad_q f = v."""
        s, L, B = self._solve(w)
        v = np.maximum(self.ktt - np.sum(B * B, axis=0), 0.0)
        C = s[:, None] * np.linalg.solve(L.T, B)                # S M^-1 S Kct (n, m)
        sig = self.Kct - self.Kcc @ C                            # Sigma_CT(w)
        g = -(self.k / self.sn2) * (sig * sig) @ q
        return v, float(q @ v), g

    def discrete_w(self, idx):
        """Allocation of the discrete design that adds stations at the sites idx."""
        w = np.zeros(self.n)
        w[np.asarray(idx, dtype=int)] = 1.0 / self.k
        return w

    def worst(self, w):
        return float(self.variances(w).max())


def condition_on_existing(model, p, XE, XC, XT):
    """
    Prior of the latent field at candidates and targets, conditioned on noisy observations at the
    existing stations XE, for a ``gpthesis.gp_spatial.SpatialModel`` with hyper-parameters p.
    Inputs are (., 3) arrays [east km, north km, elevation km].  Returns Kcc, Kct, ktt, sn^2.
    """
    sn2 = model.sn(p) ** 2

    def K(A, B):
        return model.K(A[None], B[None], p)[0]

    XCT = np.vstack([XC, XT])
    Kj = K(XCT, XCT)
    if len(XE):
        KE = K(XE, XE) + sn2 * np.eye(len(XE))
        L = np.linalg.cholesky(KE)
        V = np.linalg.solve(L, K(XE, XCT))
        Kj = Kj - V.T @ V
    n = len(XC)
    Kj = 0.5 * (Kj + Kj.T)
    return Kj[:n, :n], Kj[:n, n:], np.diag(Kj)[n:].copy(), sn2
