# Results

## Synthetic study (30 regions, k = 5 of 40 candidates)

Medians over regions; std in deg C.

| Method | worst-case std | / lower bound | realised worst RMSE | mean std | best in region |
|---|---|---|---|---|---|
| Random (median of 200 draws) | 1.712 | 2.123 | 1.706 | 0.737 | 0% |
| Space filling (farthest point) | 1.506 | 1.668 | 1.488 | 0.619 | 0% |
| Greedy, average variance | 1.084 | 1.312 | 1.109 | 0.555 | 0% |
| Average-variance design (FW), rounded | 1.128 | 1.328 | 1.102 | 0.578 | 0% |
| Greedy, worst-case variance | 1.100 | 1.302 | 1.102 | 0.596 | 10% |
| Greedy, worst-case variance + swaps | 0.928 | 1.089 | 0.947 | 0.566 | 77% |
| Minimax game (EG), rounded | 1.285 | 1.423 | 1.234 | 0.613 | 7% |
| Minimax game (EG), rounded + swaps | 0.911 | 1.064 | 0.917 | 0.574 | 90% |

### Against the exact optimum (15 candidates, k = 3, brute force)

| Method | mean excess over optimum | max excess | finds optimum |
|---|---|---|---|
| Random (median of 200 draws) | 86.1% | 355.2% | 0% |
| Space filling (farthest point) | 79.5% | 390.3% | 0% |
| Greedy, average variance | 7.1% | 28.4% | 13% |
| Average-variance design (FW), rounded | 27.4% | 279.4% | 10% |
| Greedy, worst-case variance | 3.8% | 19.0% | 27% |
| Greedy, worst-case variance + swaps | 0.1% | 2.2% | 97% |
| Minimax game (EG), rounded | 41.1% | 635.9% | 10% |
| Minimax game (EG), rounded + swaps | 0.4% | 12.3% | 93% |
| Exact optimum (brute force) | 0.0% | 0.0% | 100% |

Relaxation bound vs exact optimum: the optimum is on average 11.8% (max 55.0%) above the certified lower bound.

### Designed with the wrong length scale (median worst-case std under the true model)

| Method | true ell | ell x 0.5 | ell x 2 |
|---|---|---|---|
| Greedy, average variance | 1.084 | 1.138 | 1.069 |
| Greedy, worst-case variance | 1.100 | 1.082 | 1.123 |
| Minimax game (EG), rounded + swaps | 0.911 | 0.938 | 0.943 |

### Solvers (2000 iterations; gap relative to the largest prior variance, final iterate)

| Solver | median gap | worst gap | regions with gap < 1e-4 |
|---|---|---|---|
| GDA, step 0.1 | 6.8e-04 | 1.0e-03 | 3% |
| GDA, step 0.3 | 2.7e-04 | 3.8e-04 | 7% |
| GDA, step 1 | 5.2e-05 | 1.0e-04 | 97% |
| GDA, step 3 | 2.4e-06 | 8.7e-04 | 97% |
| Extragradient (adaptive) | 7.2e-16 | 3.0e-08 | 100% |
| Mirror-prox (adaptive) | 2.2e-08 | 2.8e-04 | 93% |
| Frank-Wolfe (smoothed) | 1.8e-03 | 3.1e-03 | 3% |

## GHCN hindcast (30 regions, k = 5 of 30 candidates, 2006-2020)

Hyper-parameters: ell = 556, sf = 3.43, sn = 0.866, sb = 17.7, se = 4.96

Regions: 1 Australia/Oceania, 5 Europe, 24 North America.
No new stations: median worst-target RMSE 2.49 °C.

| Method | predicted worst std | worst-target RMSE | 90th pct. RMSE | mean RMSE |
|---|---|---|---|---|
| Random (median of 200 draws) | 1.36 | 2.39 | 1.38 | 0.83 |
| Space filling (farthest point) | 1.11 | 2.33 | 1.25 | 0.80 |
| Greedy, average variance | 1.01 | 2.05 | 1.19 | 0.76 |
| Average-variance design (FW), rounded | 1.03 | 2.09 | 1.24 | 0.75 |
| Greedy, worst-case variance | 0.99 | 2.06 | 1.26 | 0.81 |
| Greedy, worst-case variance + swaps | 0.96 | 2.13 | 1.25 | 0.78 |
| Minimax game (EG), rounded | 0.98 | 2.12 | 1.19 | 0.77 |
| Minimax game (EG), rounded + swaps | 0.96 | 2.16 | 1.25 | 0.78 |

In 40% of regions every method has the same worst target station.

