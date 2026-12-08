"""
Where should the next weather stations go?  Station placement as a convex-concave game on the
posterior variance of a Gaussian process.

Modules
-------
design     posterior variance of a relaxed allocation, its gradient, conditioning on existing stations
solvers    GDA, extragradient, entropic mirror-prox, Frank-Wolfe, certified duality gap
discrete   rounding, swap local search, greedy / space-filling / random / brute-force designs
compare    the methods compared in the experiments
synthetic  synthetic mountainous regions with a known GP
ghcn       hindcast regions built from GHCN-Monthly v4 (uses the thesis package ``gpthesis``)
"""
