"""Figures and tables from results/*.pkl  (-> figures/, results/summary.md)."""
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from stationgame import compare as CM, paths  # noqa: E402

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True, "grid.alpha": 0.25,
    "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.05, "figure.dpi": 150,
})
# categorical slots in fixed order (blue, orange, aqua, yellow, ...); text stays in neutral inks
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2 = "#191919", "#666666"
ORDER = ["random", "farthest", "greedy_mean", "aopt_round", "greedy_max", "greedy_swap", "game_round", "game_swap"]
LINES = []


def save(fig, name):
    fig.savefig(paths.out("figures", name + ".png"))
    plt.close(fig)
    print("saved", name)


def table(rows, header):
    LINES.append("| " + " | ".join(header) + " |")
    LINES.append("|" + "---|" * len(header))
    for r in rows:
        LINES.append("| " + " | ".join(r) + " |")
    LINES.append("")


def method_strip(ax, data, xlabel, ref=None):
    """One row per method: every region as a dot, the median as a bar."""
    for j, m in enumerate(ORDER):
        x = np.asarray(data[m])
        y = j + np.random.default_rng(j).uniform(-0.18, 0.18, len(x))
        ax.scatter(x, y, s=12, color=C[0], alpha=0.45, linewidths=0)
        ax.plot([np.median(x)] * 2, [j - 0.32, j + 0.32], color=INK, lw=2)
    ax.set_yticks(range(len(ORDER)), [CM.METHODS[m] for m in ORDER])
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    if ref is not None:
        ax.axvline(ref, color=INK2, lw=1, ls="--")


# ----------------------------------------------------------------------------- synthetic
S = pickle.load(open(paths.out("results", "synthetic.pkl"), "rb"))
regs = S["regions"]
LINES += ["# Results", "", f"## Synthetic study ({len(regs)} regions, k = {S['k']} of 40 candidates)", ""]

# S2: ratio to the lower bound
ratio = {m: [r["summary"][m]["worst_sd"] / np.sqrt(r["lb"]) for r in regs] for m in ORDER}
fig, ax = plt.subplots(figsize=(6.4, 3.3))
method_strip(ax, ratio, "worst-case posterior std / certified lower bound  (1 = provably optimal)", ref=1.0)
ax.set_title("Worst-case map uncertainty after adding 5 stations, 30 synthetic regions", loc="left")
save(fig, "fig2_methods_synthetic")
rows = []
for m in ORDER:
    ws = [r["summary"][m]["worst_sd"] for r in regs]
    ms = [r["summary"][m]["mean_sd"] for r in regs]
    rr = [r["realised"][m] for r in regs]
    wins = np.mean([r["summary"][m]["worst_sd"] <= min(r["summary"][x]["worst_sd"] for x in ORDER) + 1e-9
                    for r in regs])
    rows.append([CM.METHODS[m], f"{np.median(ws):.3f}", f"{np.median(ratio[m]):.3f}",
                 f"{np.median(rr):.3f}", f"{np.median(ms):.3f}", f"{100 * wins:.0f}%"])
LINES.append("Medians over regions; std in deg C.")
LINES.append("")
table(rows, ["Method", "worst-case std", "/ lower bound", "realised worst RMSE", "mean std", "best in region"])

# S5 exact optimum
sm = [r["small"] for r in regs]
rows = []
for m in ORDER + ["optimum"]:
    gap = [s["summary"][m]["worst_sd"] / s["summary"]["optimum"]["worst_sd"] - 1 for s in sm]
    hit = np.mean([abs(g) < 1e-9 for g in gap])
    rows.append([CM.METHODS.get(m, "Exact optimum (brute force)"), f"{100 * np.mean(gap):.1f}%",
                 f"{100 * np.max(gap):.1f}%", f"{100 * hit:.0f}%"])
bound_gap = [s["summary"]["optimum"]["worst_sd"] / np.sqrt(s["lb"]) - 1 for s in sm]
LINES += ["### Against the exact optimum (15 candidates, k = 3, brute force)", ""]
table(rows, ["Method", "mean excess over optimum", "max excess", "finds optimum"])
LINES += [f"Relaxation bound vs exact optimum: the optimum is on average {100 * np.mean(bound_gap):.1f}% "
          f"(max {100 * np.max(bound_gap):.1f}%) above the certified lower bound.", ""]

# S4 misspecification
LINES += ["### Designed with the wrong length scale (median worst-case std under the true model)", ""]
rows = []
for m in ("greedy_mean", "greedy_max", "game_swap"):
    rows.append([CM.METHODS[m], f"{np.median([r['summary'][m]['worst_sd'] for r in regs]):.3f}"]
                + [f"{np.median([r['misspec'][f][m] for r in regs]):.3f}" for f in (0.5, 2.0)])
table(rows, ["Method", "true ell", "ell x 0.5", "ell x 2"])

# S1 convergence
names = list(regs[0]["solvers"])
grid = np.linspace(0, 4000, 201)
fig, ax = plt.subplots(figsize=(6.4, 3.2))
show = ["Extragradient (adaptive)", "Mirror-prox (adaptive)", "Frank-Wolfe (smoothed)", "GDA, step 1"]
for j, nm in enumerate(show):
    curves = []
    for r in regs:
        h = r["solvers"][nm]
        rel = np.maximum(h["gap"], 1e-16) / r["sd_prior"].max() ** 2
        curves.append(np.interp(grid, h["grads"], np.minimum.accumulate(rel), right=np.nan))
    med = np.nanmedian(np.array(curves), axis=0)
    ax.semilogy(grid, med, color=C[j], lw=2, label=nm)
ax.set_xlabel("gradient evaluations")
ax.set_ylabel("certified duality gap / prior variance\n(best so far, median over regions)")
ax.set_title("Solver comparison on the placement game", loc="left")
ax.legend(frameon=False)
save(fig, "fig3_convergence")
rows = []
for nm in names:
    fin = [r["solvers"][nm]["gap"][-1] / r["sd_prior"].max() ** 2 for r in regs]
    rows.append([nm, f"{np.median(fin):.1e}", f"{np.max(fin):.1e}",
                 f"{100 * np.mean(np.array(fin) < 1e-4):.0f}%"])
LINES += ["### Solvers (2000 iterations; gap relative to the largest prior variance, final iterate)", ""]
table(rows, ["Solver", "median gap", "worst gap", "regions with gap < 1e-4"])

# example map: the region where game+swap improves most on greedy (average variance)
i = int(np.argmax([r["summary"]["greedy_mean"]["worst_sd"] - r["summary"]["game_swap"]["worst_sd"]
                   for r in regs]))
r = regs[i]
g = int(round(np.sqrt(len(r["XT"]))))
xs = r["XT"][:, 0].reshape(g, g)[0]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True, constrained_layout=True)
vmax = max(r["sd_maps"][m].max() for m in ("greedy_mean", "game_swap"))
for ax, m in zip(axes, ("greedy_mean", "game_swap")):
    im = ax.imshow(r["sd_maps"][m].reshape(g, g), origin="lower", cmap="Blues", vmin=0, vmax=vmax,
                   extent=[xs[0], xs[-1], xs[0], xs[-1]])
    ax.contour(xs, xs, r["XT"][:, 2].reshape(g, g), levels=[0.5, 1.0, 1.5, 2.0], colors=INK2,
               linewidths=0.5)
    ax.scatter(*r["XE"][:, :2].T, marker="s", s=22, color=INK, label="existing")
    ax.scatter(*r["XC"][:, :2].T, s=10, facecolors="none", edgecolors=INK2, label="candidate")
    idx = r["summary"][m]["idx"]
    ax.scatter(*r["XC"][idx, :2].T, s=70, color=C[1], edgecolors="white", linewidths=1.5,
               label="added")
    ax.set_title(f"{CM.METHODS[m]}\nworst-case std {r['summary'][m]['worst_sd']:.2f} °C", loc="left")
    ax.set_xlabel("east (km)")
    ax.grid(False)
axes[0].set_ylabel("north (km)")
axes[0].legend(loc="lower left", fontsize=7, framealpha=0.9)
fig.colorbar(im, ax=axes, label="posterior std (°C)", shrink=0.85)
save(fig, "fig1_example_region")

# ----------------------------------------------------------------------------- GHCN (optional)
try:
    Gr = pickle.load(open(paths.out("results", "ghcn.pkl"), "rb"))
except FileNotFoundError:
    Gr = None
    print("results/ghcn.pkl not found, skipping the GHCN figures")
if Gr is not None:
    regs = Gr["regions"]
    LINES += [f"## GHCN hindcast ({len(regs)} regions, k = {Gr['k']} of 30 candidates, 2006-2020)", "",
              "Hyper-parameters: " + ", ".join(f"{n} = {v:.3g}" for n, v in zip(Gr["names"], Gr["p"])), ""]
    for r in regs:
        for m in ORDER:
            r["summary"][m]["p90_rmse"] = float(np.nanpercentile(r["summary"][m]["rmse"], 90))
    rel = {key: {m: [r["summary"][m][key] / r["summary"]["random"][key] for r in regs] for m in ORDER}
           for key in ("worst_rmse", "mean_rmse")}
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.3), sharey=True, constrained_layout=True)
    method_strip(axes[0], rel["worst_rmse"], "worst-target RMSE / random design", ref=1.0)
    method_strip(axes[1], rel["mean_rmse"], "mean target RMSE / random design", ref=1.0)
    axes[1].tick_params(labelleft=False)
    axes[0].set_title("Real stations (GHCN), monthly temperature 2006-2020; lower is better", loc="left")
    save(fig, "fig4_methods_ghcn")
    rows = []
    for m in ORDER:
        med = {key: np.median([r["summary"][m][key] for r in regs])
               for key in ("worst_sd", "worst_rmse", "p90_rmse", "mean_rmse")}
        rows.append([CM.METHODS[m], f"{med['worst_sd']:.2f}", f"{med['worst_rmse']:.2f}",
                     f"{med['p90_rmse']:.2f}", f"{med['mean_rmse']:.2f}"])
    labels, counts = np.unique([r["label"] for r in regs], return_counts=True)
    LINES.append("Regions: " + ", ".join(f"{c} {lab}" for lab, c in zip(labels, counts)) + ".")
    LINES.append(f"No new stations: median worst-target RMSE "
                 f"{np.median([r['worst_rmse_none'] for r in regs]):.2f} °C.")
    LINES.append("")
    table(rows, ["Method", "predicted worst std", "worst-target RMSE", "90th pct. RMSE", "mean RMSE"])
    same = np.mean([len({int(np.nanargmax(r["summary"][m]["rmse"])) for m in ORDER}) == 1 for r in regs])
    LINES += [f"In {100 * same:.0f}% of regions every method has the same worst target station.", ""]

open(paths.out("results", "summary.md"), "w").write("\n".join(LINES) + "\n")
print("saved results/summary.md")
