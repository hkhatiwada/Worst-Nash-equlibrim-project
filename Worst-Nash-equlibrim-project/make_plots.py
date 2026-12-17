# Draws the figures in the report from results/summary_table.csv.
#
#   python make_plots.py
#
# Saves PDF and PNG versions in results/figures/.

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize

RESULTS = "results"
OUT = os.path.join(RESULTS, "figures")
WIDTH = 6.5   # inches, width of the text on a letter page

DISTS = ["uniform", "beta", "exponential", "twovalue", "twovalue_rare"]
CONTINUOUS = ["uniform", "beta", "exponential"]
LABELS = {
    "uniform": "Uniform$[0,1]$",
    "beta": "Beta$(2,2)$",
    "exponential": "Exponential$(1)$",
    "twovalue": "Two-value, $p=0.5$",
    "twovalue_rare": "Two-value, $p=0.1$",
}

# line colors and markers (each line has its own marker so it also works in black and white)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MARKERS = ["o", "s", "^", "D"]
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DARK = "#0b0b0b"
GREY = "#52514e"

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
    "legend.frameon": False,
})


def line(ax, df, x, y, label, i, err=None):
    df = df.sort_values(x)
    ax.errorbar(df[x], df[y], yerr=None if err is None else df[err], label=label,
                color=COLORS[i], marker=MARKERS[i], markersize=3, linewidth=1.3, capsize=2)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(OUT, name + "." + ext), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("saved", name)


def heatmaps(table):
    # mean ratio for every (n, k), one panel per distribution
    ns = list(range(2, 11))
    ks = list(range(2, 11))
    cmap = LinearSegmentedColormap.from_list("blues", BLUES).with_extremes(bad="#eeeeee")
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.6))
    axes = axes.ravel()

    for ax, dist in zip(axes, DISTS):
        grid = np.full((len(ns), len(ks)), np.nan)   # grey = not run (too big)
        for _, r in table[table["dist"] == dist].iterrows():
            grid[ns.index(r["n"]), ks.index(r["k"])] = r["mean_ratio"]
        img = ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, norm=Normalize(0, 1),
                        origin="lower", aspect="auto")
        for i in range(len(ns)):
            for j in range(len(ks)):
                if not np.isnan(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=4.6,
                            color="white" if grid[i, j] > 0.55 else DARK)
        ax.set_xticks(range(len(ks)), [str(k) for k in ks])
        ax.set_yticks(range(len(ns)), [str(n) for n in ns])
        ax.set_title(LABELS[dist])
        ax.set_xlabel("Actions $k$")
        ax.set_ylabel("Players $n$")
        ax.grid(False)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)

    # last slot: color bar and a note
    axes[5].axis("off")
    cbar = fig.colorbar(img, cax=axes[5].inset_axes([0.08, 0.1, 0.07, 0.8]))
    cbar.set_label("Mean ratio $\\overline{r}$")
    axes[5].text(0.42, 0.5, "Grey cells:\ngame too large\n($k^n > 2^{20}$\nprofiles), not run.",
                 fontsize=6.5, transform=axes[5].transAxes, va="center")
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    save(fig, "fig1_ratio_heatmaps")


def players_and_actions(table):
    # top row: mean ratio vs n (one line per k); bottom row: vs k (one line per n)
    table = table.copy()
    table["ci_half"] = table["ci_high"] - table["mean_ratio"]   # error bar = 95% CI
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.9))

    for col, dist in enumerate(CONTINUOUS):
        d = table[table["dist"] == dist]
        top, bottom = axes[0, col], axes[1, col]
        for i, k in enumerate([2, 3, 4]):
            line(top, d[d["k"] == k], "n", "mean_ratio", f"$k={k}$", i, err="ci_half")
        for i, n in enumerate([2, 3, 5, 6]):
            dn = d[d["n"] == n]
            line(bottom, dn, "k", "mean_ratio", f"$n={n}$", i, err="ci_half")
            # circle the lowest point of each line
            low = dn.loc[dn["mean_ratio"].idxmin()]
            bottom.plot(low["k"], low["mean_ratio"], "o", markersize=7, markerfacecolor="none",
                        markeredgecolor=DARK, markeredgewidth=0.9, zorder=5)
        top.set_title(LABELS[dist])
        top.set_xticks(range(2, 11))
        bottom.set_xticks(range(2, 11))
        top.set_xlabel("Players $n$")
        bottom.set_xlabel("Actions $k$")

    axes[0, 0].set_ylabel("Mean ratio $\\overline{r}$")
    axes[1, 0].set_ylabel("Mean ratio $\\overline{r}$")
    axes[0, 2].legend(loc="upper right")
    axes[1, 2].legend(loc="upper right", ncol=2)
    fig.tight_layout(h_pad=1.2, w_pad=0.8)
    save(fig, "fig2_players_actions")


def payoff_levels(table, k=3):
    # average best / NE / worst NE / overall payoff as n grows, with k = 3
    series = [("mean_best", "best profile"), ("mean_ne_payoff", "average NE"),
              ("mean_worst_ne", "worst NE"), ("mean_avg_payoff", "average over all profiles")]
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.9))
    axes = axes.ravel()

    for ax, dist in zip(axes, DISTS):
        d = table[(table["dist"] == dist) & (table["k"] == k)]
        for i, (col, label) in enumerate(series):
            line(ax, d, "n", col, label, i)
        ax.set_xticks(range(2, 11))
        ax.set_title(f"{LABELS[dist]}, $k={k}$")
        ax.set_xlabel("Players $n$")

    axes[0].set_ylabel("Mean payoff")
    axes[3].set_ylabel("Mean payoff")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[5].axis("off")
    axes[5].legend(handles, labels, loc="center", fontsize=7)
    fig.tight_layout(h_pad=1.2, w_pad=0.8)
    save(fig, "fig3_payoff_levels")


if __name__ == "__main__":
    table = pd.read_csv(os.path.join(RESULTS, "summary_table.csv"))
    heatmaps(table)
    players_and_actions(table)
    payoff_levels(table)
