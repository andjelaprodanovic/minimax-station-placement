# Where should the next weather stations go? Station placement as a minimax game

A region already has a few weather stations, and the budget allows **k** more. Which candidate
sites should get them, so that the temperature map of the whole region is as reliable as possible
**everywhere**, and not only on average?

This project follows on from my BSc thesis on Gaussian-process interpolation of station
temperatures ([gp-temperature-interpolation](https://github.com/andjelaprodanovic/gp-temperature-interpolation)).
It reuses the thesis GP model and turns the placement question into a two-player game. A
*planner* spreads the station budget over the candidate sites, and an *adversary* picks where on
the map to look for the largest remaining uncertainty.

![Example region](figures/fig1_example_region.png)

*A synthetic mountainous region. Squares are the existing stations, which sit in the valleys. Orange
dots are the 5 added stations. The average-variance design (left) leaves the north-west mountains
uncertain. The minimax design (right) sends stations there and lowers the worst-case posterior
std from 1.29 °C to 0.89 °C.*

## The method

**Model.** The thesis model: a Matérn 3/2 GP on (east, north) plus a constant-mean term and a linear
elevation (lapse-rate) term, with shared hyper-parameters fitted by pooled marginal likelihood.
After conditioning on the existing stations, the GP gives a prior over the field at the candidate
sites C and the target points T.

**Relaxation.** An allocation `w` in the probability simplex gives site `i` a share `k·w_i` of
the budget, so it is observed with noise variance `σ²/(k·w_i)`. Choosing a set A of k sites is the
special case `w = 1_A / k`. The posterior variance at target `t`,

```
v_t(w) = K_tt − K_tC S (σ² I + S K_CC S)⁻¹ S K_Ct,     S = diag(√(k w)),
```

is **convex** in `w`, because the posterior precision is affine in `w`. Its gradient has a closed form,
`∂v_t/∂w_i = −(k/σ²)·Σ_it(w)²`, which is checked against finite differences in the tests. This
gives a convex-concave game:

```
min_{w ∈ Δ_n}  max_{q ∈ Δ_m}  Σ_t q_t v_t(w)   =   min_w  max_t v_t(w).
```

The payoff is linear in the adversary's `q` but nonlinear in the planner's `w`. It is not a
bilinear matrix game.

**Solvers** ([`stationgame/solvers.py`](stationgame/solvers.py)):
- simultaneous projected gradient descent-ascent (GDA) with a fixed step;
- projected **extragradient** with a backtracking step (Khobotov's rule), so no step size needs tuning;
- entropic **mirror-prox** (extragradient with multiplicative-weights steps), also with an adaptive step;
- **Frank-Wolfe** on a log-sum-exp smoothing of the worst case. The linear minimisation oracle
  over the simplex is a single vertex.

**A certificate instead of a guess.** For any pair `(w, q)`, convexity gives the lower bound
`OPT ≥ f(w,q) + min_i g_i − gᵀw`, with `g = ∇_w f(w,q)`. This yields a *certified* duality gap that
bounds how far `w` is from optimal. Every discrete k-station design is feasible in the relaxation,
so the same number is also a **lower bound for every possible choice of k stations**. Each design
can then be reported as "within x % of the best possible", without enumerating designs.

**From weights to stations.** Keep the k largest weights, then run a 1-swap local search on the
true discrete objective ([`stationgame/discrete.py`](stationgame/discrete.py)).

## Results

Full tables are in [`results/summary.md`](results/summary.md). All numbers are medians over 30 regions.

### Study 1: synthetic regions with a known GP

Each region is 400 × 400 km with Gaussian hills up to 2.5 km. It has 8 existing stations clustered
in low-lying "towns", 40 random candidate sites, a 20 × 20 grid of targets, and k = 5.

![Synthetic results](figures/fig2_methods_synthetic.png)

| Method | worst-case std (°C) | ÷ certified bound | mean std (°C) |
|---|---|---|---|
| Random (median of 200 draws) | 1.71 | 2.12 | 0.74 |
| Space filling (farthest point) | 1.51 | 1.67 | 0.62 |
| Greedy, average variance | 1.08 | 1.31 | **0.56** |
| Greedy, worst-case variance | 1.10 | 1.30 | 0.60 |
| Greedy, worst-case variance + swaps | 0.93 | 1.09 | 0.57 |
| **Minimax game + swaps** | **0.91** | **1.06** | 0.57 |

- The minimax design is within **6 %** of the certified lower bound in the median region. It is
  provably near-optimal without a combinatorial search.
- Raw rounding of the relaxed solution is poor (1.42 × the bound). The swap step matters. With
  swaps added, the greedy worst-case design comes close, and the game's main advantages are a
  slightly better starting point and the certificate.
- On a smaller version (15 candidates, k = 3) with the exact optimum found by brute force, the
  game + swaps design matches it in 93 % of regions. The relaxation bound is on average 12 %
  below the true discrete optimum, which shows how much is lost in the relaxation.
- Realised errors from 300 simulated fields per region agree with the predicted stds (0.92 °C
  realised vs 0.91 °C predicted for the minimax design).
- Designing with a length scale off by a factor of 2 costs the minimax design only about 3 %.

**Solvers.** Extragradient with backtracking reaches a certified gap below 10⁻⁴ of the prior
variance in every region and never needs a step size. GDA's result depends on the step: with
steps 0.1 and 0.3 it is still far from that after 2000 iterations. Smoothed Frank-Wolfe stalls at
the smoothing error.

![Convergence](figures/fig3_convergence.png)

### Study 2: hindcast on real stations (GHCN-Monthly v4)

Real networks can be used to check whether the model's notion of "uncertain" holds up. In each
of 30 regions with dense coverage (400 km radius), 8 real stations act as the existing network,
30 as candidates, and 60 as targets. Each method picks 5 candidates using only coordinates and
the GP prior fitted on 1991–2005. It is then scored on how well existing + chosen stations predict
the **measured** monthly temperatures at the targets over 2006–2020.

![GHCN results](figures/fig4_methods_ghcn.png)

| Method | predicted worst std | worst-target RMSE | mean RMSE |
|---|---|---|---|
| Random | 1.36 | 2.39 | 0.83 |
| Space filling | 1.11 | 2.33 | 0.80 |
| Greedy, average variance | 1.01 | **2.05** | **0.76** |
| Greedy, worst-case variance + swaps | 0.96 | 2.13 | 0.78 |
| Minimax game + swaps | **0.96** | 2.16 | 0.78 |

The finding here is the honest one, and it was not what I expected. All GP-based designs beat
random and space-filling placement on mean RMSE (about 6–9 % lower). The minimax design does
lower the *predicted* worst case, but on real data that **does not carry over to the worst real
station**. The worst-target RMSE (about 2 °C) is roughly twice the predicted std. In 40 % of
regions every method has the same worst station. Errors at that station come from local effects
that a stationary GP cannot see, such as coastlines, inversions, urban heat and station moves, and
not from where the other stations are. A worst-case design is only as good as its model of the
worst case.

That points to the natural next step: a model with station-specific noise or a non-stationary
kernel, or a game in which the adversary also picks among plausible covariance models
(distributionally robust design).

Limitations: 24 of the 30 regions are in North America, where GHCN is densest. Targets are real
stations, so they are themselves clustered. Hyper-parameters are shared across all regions, as in
the thesis.

## Repository layout

```
stationgame/
  design.py      posterior variance of a relaxed allocation, its gradient, conditioning on existing stations
  solvers.py     GDA, adaptive extragradient, adaptive entropic mirror-prox, Frank-Wolfe, certified gap
  discrete.py    rounding, swap local search, greedy / space-filling / random / brute-force designs
  compare.py     the set of methods compared in both studies
  synthetic.py   synthetic mountainous regions with a known GP
  ghcn.py        hindcast regions from GHCN-M v4 (data loading and GP model from gpthesis)
scripts/
  1_synthetic.py study 1                    -> results/synthetic.pkl   (~12 min on a laptop)
  2_ghcn.py      study 2                    -> results/ghcn.pkl        (~1 min after the data are parsed)
  3_figures.py   figures and tables         -> figures/, results/summary.md
tests/           gradient vs finite differences, convexity, discrete design = plain GP posterior,
                 solvers vs SLSQP, lower bound vs brute force, GHCN pipeline on mock data
```

## Running it

```bash
git clone https://github.com/andjelaprodanovic/minimax-station-placement.git
cd minimax-station-placement
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"        # also installs the thesis package gpthesis from GitHub
make test
make synthetic                  # study 1
make data && make ghcn          # study 2: downloads GHCN-M v4 (unadjusted, ~45 MB) into data/ghcn
make figures
```

The results above used GHCN-M v4 release `v4.0.1.20260919`, the same release as the thesis.

## References

- G. M. Korpelevich (1976). The extragradient method for finding saddle points and other problems.
- E. N. Khobotov (1987). Modification of the extra-gradient method for solving variational inequalities.
- A. Nemirovski (2004). Prox-method with rate of convergence O(1/t) for variational inequalities. *SIAM J. Optim.*
- M. Jaggi (2013). Revisiting Frank-Wolfe: projection-free sparse convex optimization. *ICML.*
- A. Krause, A. Singh, C. Guestrin (2008). Near-optimal sensor placements in Gaussian processes. *JMLR.*
- F. Pukelsheim (2006). *Optimal Design of Experiments.* SIAM.
- C. E. Rasmussen, C. K. I. Williams (2006). *Gaussian Processes for Machine Learning.* MIT Press.

## License

MIT, see [LICENSE](LICENSE).
