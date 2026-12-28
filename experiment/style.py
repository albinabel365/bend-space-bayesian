"""Shared figure style (cream/navy palette used across the series)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BG, INK, MUTED, GRID = "#FBF7EE", "#1F2A44", "#5B6478", "#E6DECD"
NICE, HOT, COLD, DRY = "#1E8F6E", "#C65D3B", "#2B5C9E", "#A79F8E"
AMBER = "#B7791F"
DIAG = "../diagrams"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 11,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "font.family": "DejaVu Sans", "figure.dpi": 110,
})

UNC = matplotlib.colors.LinearSegmentedColormap.from_list("unc", ["#FBF7EE", "#EBD7B0", "#C98A3A", "#8A3B1E", "#3A1A10"])
PROB = matplotlib.colors.LinearSegmentedColormap.from_list("prob", ["#F1E9DA", "#BFDDD1", NICE, "#0E4D3B"])


def save(fig, name):
    fig.savefig(f"{DIAG}/{name}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def wedge(ax, lim=6, lw=1.6, ls="--", color=INK, label=True):
    """Outline of the 'nice' region with nominal thresholds (35-43 C, >= 4 L/min) on an (h, c) map.
    Axes: x = cold tap c, y = hot tap h."""
    # h = k c lines: T=43 -> h = 28/17 c ; T=35 -> h = 20/25 c ; flow h+c=4
    k_hot, k_cold = 28 / 17, 20 / 25
    c_hot0, c_cold0 = 4 / (1 + k_hot), 4 / (1 + k_cold)
    cmax_hot = lim / k_hot
    pts = [(c_hot0, k_hot * c_hot0), (cmax_hot, lim), (lim, lim), (lim, k_cold * lim), (c_cold0, k_cold * c_cold0)]
    pts = [(min(a, lim), min(b, lim)) for a, b in pts]
    P = np.array(pts + [pts[0]])
    ax.plot(P[:, 0], P[:, 1], ls=ls, color=color, lw=lw, zorder=5)
    if label:
        ax.text(3.95, 4.95, "nice", color=color, fontsize=10, fontweight="bold", rotation=47, ha="center", zorder=6)


def reasons(X, y):
    """Colour per shower: nice / too hot / too cold / too little water (nominal reason)."""
    import bnn_core as B
    T = B.temperature(X[:, 0], X[:, 1])
    col = np.where(y == 1, NICE, np.where(X.sum(1) < 4, DRY, np.where(T > 39, HOT, COLD)))
    return col
