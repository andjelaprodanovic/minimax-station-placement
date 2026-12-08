"""
First-order methods for the station-placement game

    min_{w in Delta_n} max_{q in Delta_m}  f(w, q) = sum_t q_t v_t(w).

The game is convex-concave but not bilinear: v_t is a convex, nonlinear function of w.
Internally the payoff is divided by the largest prior variance, so that values lie in [0, 1] and
the step sizes below are comparable across regions.

Solvers
-------
gda            simultaneous projected gradient descent-ascent, fixed step
extragradient  projected extragradient, with an adaptive (backtracking) step
mirror_prox    entropic mirror-prox = extragradient with multiplicative-weights steps, adaptive step
frank_wolfe    conditional gradient on the planner's problem only (average or smoothed worst case)

Every solver returns the final iterates, their running averages and a history, recorded every
``every`` iterations, of
  worst : max_t v_t(w)       (the planner's objective, in the original units)
  gap   : certified duality gap of (w, q)  (see ``certified_gap``)
  lb    : certified lower bound on the value of the game
  grads : cumulative number of gradient (oracle) evaluations
"""
import numpy as np


def project_simplex(x):
    """Euclidean projection onto {w >= 0, sum w = 1} (sort-based, e.g. Duchi et al. 2008)."""
    u = np.sort(x)[::-1]
    css = np.cumsum(u) - 1.0
    ind = np.arange(1, len(x) + 1)
    rho = np.nonzero(u - css / ind > 0)[0][-1]
    return np.maximum(x - css[rho] / (rho + 1.0), 0.0)


def certified_gap(oracle, w, q):
    """
    Upper bound on  max_t v_t(w) - OPT  computable from (w, q) alone.

    For any q:  OPT >= min_w' f(w', q) >= f(w, q) + min_i g_i - g.w,  g = grad_w f(w, q)
    (convexity of f(., q) and linearity of g.w' on the simplex).  Hence

        lb  = f(w, q) + min_i g_i - g.w      is a lower bound on the game value, and
        gap = max_t v_t(w) - lb  >= max_t v_t(w) - OPT  bounds the sub-optimality of w.
    """
    v, f, g = oracle.value_and_grads(w, q)
    lb = f + g.min() - g @ w
    return float(v.max() - lb), float(lb)


class _Run:
    """Bookkeeping shared by the solvers."""

    def __init__(self, oracle, every):
        self.o, self.every = oracle, every
        self.scale = float(oracle.ktt.max())
        self.hist = {k: [] for k in ("it", "worst", "gap", "lb", "grads")}
        self.grads = 0
        self.w = np.full(oracle.n, 1.0 / oracle.n)
        self.q = np.full(oracle.m, 1.0 / oracle.m)
        self.wa, self.qa = self.w.copy(), self.q.copy()

    def F(self, w, q):
        """Normalised operator: (grad_w f, v) / scale."""
        v, _, g = self.o.value_and_grads(w, q)
        self.grads += 1
        return g / self.scale, v / self.scale

    def record(self, it):
        if it % self.every:
            return
        gap, lb = certified_gap(self.o, self.w, self.q)
        for k, val in (("it", it), ("worst", self.o.worst(self.w)), ("gap", gap), ("lb", lb),
                       ("grads", self.grads)):
            self.hist[k].append(val)

    def average(self, it):
        self.wa += (self.w - self.wa) / (it + 2)
        self.qa += (self.q - self.qa) / (it + 2)

    def result(self, **extra):
        out = dict(w=self.w, q=self.q, w_avg=self.wa, q_avg=self.qa,
                   hist={k: np.array(v) for k, v in self.hist.items()})
        out.update(extra)
        return out


def gda(oracle, eta, iters, every=10):
    """Simultaneous projected gradient descent-ascent with a fixed (normalised) step eta."""
    R = _Run(oracle, every)
    for it in range(iters):
        R.record(it)
        g, v = R.F(R.w, R.q)
        R.w, R.q = project_simplex(R.w - eta * g), project_simplex(R.q + eta * v)
        R.average(it)
    R.record(iters)
    return R.result()


def extragradient(oracle, iters, eta0=1.0, every=10, theta=0.9, grow=1.2):
    """
    Projected extragradient (Korpelevich 1976) with the backtracking rule of Khobotov (1987):
    a step eta is accepted if  eta * ||F(z_half) - F(z)|| <= theta * ||z_half - z||  and halved
    otherwise; after an accepted step the next trial step is eta * grow.
    """
    R = _Run(oracle, every)
    eta = eta0
    for it in range(iters):
        R.record(it)
        g, v = R.F(R.w, R.q)
        while True:
            wh, qh = project_simplex(R.w - eta * g), project_simplex(R.q + eta * v)
            gh, vh = R.F(wh, qh)
            num = np.sqrt(np.sum((gh - g) ** 2) + np.sum((vh - v) ** 2))
            den = np.sqrt(np.sum((wh - R.w) ** 2) + np.sum((qh - R.q) ** 2))
            if eta * num <= theta * den or den < 1e-15:
                break
            eta *= 0.5
        R.w, R.q = project_simplex(R.w - eta * gh), project_simplex(R.q + eta * vh)
        R.average(it)
        eta *= grow
    R.record(iters)
    return R.result()


def _mw(x, step):
    """Multiplicative-weights (entropic mirror) step on the simplex: x_i exp(step_i) / Z."""
    z = np.log(np.maximum(x, 1e-300)) + step
    e = np.exp(z - z.max())
    return e / e.sum()


def mirror_prox(oracle, iters, eta0=1.0, every=10, theta=0.9, grow=1.2, floor=1e-12):
    """
    Mirror-prox (Nemirovski 2004) with the entropy on both simplices.  Adaptive step: accepted if
    eta * ||F(z_half) - F(z)||_inf <= theta * ||z_half - z||_1, the l1 / l_inf form of the
    Lipschitz condition under which the entropic method converges.
    """
    R = _Run(oracle, every)
    eta = eta0
    for it in range(iters):
        R.record(it)
        g, v = R.F(R.w, R.q)
        while True:
            wh, qh = _mw(R.w, -eta * g), _mw(R.q, eta * v)
            gh, vh = R.F(wh, qh)
            num = max(np.abs(gh - g).max(), np.abs(vh - v).max())
            den = np.abs(wh - R.w).sum() + np.abs(qh - R.q).sum()
            if eta * num <= theta * den or den < 1e-15:
                break
            eta *= 0.5
        w, q = _mw(R.w, -eta * gh), _mw(R.q, eta * vh)
        R.w = np.maximum(w, floor) / np.maximum(w, floor).sum()
        R.q = np.maximum(q, floor) / np.maximum(q, floor).sum()
        R.average(it)
        eta *= grow
    R.record(iters)
    return R.result()


def frank_wolfe(oracle, iters, mu=None, every=10):
    """
    Frank-Wolfe (conditional gradient) on the planner's problem alone, step 2 / (it + 2).

    mu=None : average-variance design  min_w mean_t v_t(w)  (A-optimal-type design)
    mu > 0  : smoothed worst case      min_w mu log sum_t exp(v_t(w) / mu),  mu relative to the
              largest prior variance
    The linear minimisation oracle over the simplex is the vertex with the smallest gradient entry.
    The recorded q is the uniform / softmax weighting, so the certified gap is still valid.
    """
    R = _Run(oracle, every)
    for it in range(iters + 1):
        v = oracle.variances(R.w) / R.scale
        if mu is None:
            R.q = np.full(oracle.m, 1.0 / oracle.m)
        else:
            e = np.exp((v - v.max()) / mu)
            R.q = e / e.sum()
        R.record(it)
        if it == iters:
            break
        g, _ = R.F(R.w, R.q)
        s = np.zeros(oracle.n)
        s[np.argmin(g)] = 1.0
        R.w = R.w + 2.0 / (it + 2.0) * (s - R.w)
    return R.result()
