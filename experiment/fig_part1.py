"""Figures for Part 1 (why bend space) and Part 2 (Bayesian network). Axes: x = cold tap, y = hot tap."""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Patch
from matplotlib.lines import Line2D
from style import *
import bnn_core as B

X, y = B.make_showers(600, 11)
P1 = json.load(open("results/part1.json"))
col = reasons(X, y)
LEG = [Line2D([], [], marker="o", ls="", color=c, label=l, ms=7) for c, l in
       [(NICE, "nice"), (HOT, "too hot"), (COLD, "too cold"), (DRY, "too little water")]]


def base(ax, title=None, lim=6.2):
    ax.set_xlim(-0.1, lim); ax.set_ylim(-0.1, lim); ax.set_aspect("equal")
    ax.set_xlabel("cold tap (litres / minute)"); ax.set_ylabel("hot tap (litres / minute)")
    if title: ax.set_title(title, loc="left")


def scatter(ax, s=14, alpha=0.85):
    ax.scatter(X[:, 1], X[:, 0], c=col, s=s, alpha=alpha, lw=0, zorder=3)


# ---- 02 the shower map
fig, ax = plt.subplots(figsize=(6.6, 6.2))
base(ax, "600 showers, one map")
scatter(ax); wedge(ax, label=False)
ax.legend(handles=LEG + [Line2D([], [], color=INK, ls="--", label="the 'nice' wedge (35-43 °C, 4+ L/min)")],
          loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, frameon=False, fontsize=9.5)
save(fig, "02_shower_map.png")

# ---- 03 one straight line
fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), gridspec_kw=dict(width_ratios=[1.15, 1]))
ax = axes[0]; base(ax, "The best single straight line")
scatter(ax, alpha=0.6); wedge(ax, label=False)
w = np.array(P1["line"]["coef"]); b = P1["line"]["b"]       # w . (h, c) + b = 0
cc = np.linspace(0, 6.2, 50); hh = -(b + w[1] * cc) / w[0]
ax.plot(cc, hh, color=INK, lw=2.4); ax.fill_between(cc, hh, 7, color=NICE, alpha=0.07)
ax.text(5.9, 5.75, "line says: nice", ha="right", color=NICE, fontweight="bold")
ax.text(0.2, 0.3, "line says: not nice", color=MUTED, fontweight="bold")
ax = axes[1]
vals = [P1["line"]["all_no_acc"], P1["line"]["acc"]]
bars = ax.barh([1, 0], [v * 100 for v in vals], color=[GRID, HOT], height=0.55)
for yv, v in zip([1, 0], vals):
    ax.text(v * 100 + 1, yv, f"{v*100:.1f}%", va="center", fontweight="bold")
ax.set_yticks([1, 0], ["always say\n'not nice'", "best straight\nline"])
ax.set_xlim(0, 100); ax.set_xlabel("test accuracy (2,000 new showers)")
ax.set_title("A line does worse than giving up", loc="left")
ax.spines["left"].set_visible(False)
save(fig, "03_one_line_fails.png")

# ---- 04 perceptron chasing its tail
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), gridspec_kw=dict(width_ratios=[1.2, 1]))
ax = axes[0]
m = P1["perceptron"]["mistakes"]
ax.plot(range(1, len(m) + 1), m, color=HOT, lw=2, marker="o", ms=4)
ax.axhline(0, color=NICE, lw=1.2, ls=":"); ax.text(40, 4, "zero mistakes (never reached)", ha="right", color=NICE, fontsize=9.5)
ax.set_xlabel("pass through all 600 showers (epoch)"); ax.set_ylabel("mistakes in that pass")
ax.set_ylim(-5, 170); ax.set_title("The perceptron rule never settles", loc="left")
ax = axes[1]; base(ax, "Its line after epochs 10, 20, 30, 40")
scatter(ax, s=8, alpha=0.35); wedge(ax, label=False)
for k, a in zip([9, 19, 29, 39], [0.35, 0.55, 0.75, 1.0]):
    (wv, bv) = P1["perceptron"]["snaps"][k]
    wv = np.array(wv)
    if abs(wv[0]) > 1e-9:
        ax.plot(cc, -(bv + wv[1] * cc) / wv[0], color=INK, alpha=a, lw=1.8)
save(fig, "04_perceptron_circles.png")

# ---- 05 three questions
fig, ax = plt.subplots(figsize=(6.8, 6.4))
base(ax, "Three yes/no questions, three straight lines")
scatter(ax, s=10, alpha=0.45)
qcol = {"too_hot": HOT, "too_cold": COLD, "enough_water": INK}
qlab = {"too_hot": "Q1  too hot?  (above 43 °C)", "too_cold": "Q2  too cold?  (below 35 °C)", "enough_water": "Q3  enough water?  (4 L/min or more)"}
for k, q in P1["questions"].items():
    wv = np.array(q["w"]); bv = q["b"]
    ax.plot(cc, -(bv + wv[1] * cc) / wv[0], color=qcol[k], lw=2.6, label=qlab[k])
ax.legend(loc="upper left", frameon=False, fontsize=9.5)
ax.text(4.75, 5.55, "nice = no, no, yes", color=NICE, fontweight="bold", ha="center",
        bbox=dict(fc=BG, ec=NICE, boxstyle="round,pad=0.3"))
save(fig, "05_three_questions.png")

# ---- 06 the new space: a cube of answers
fig = plt.figure(figsize=(10.5, 5.6))
ax = fig.add_subplot(1, 2, 1, projection="3d")
ax.set_facecolor(BG)
corners = P1["corners"]
for key, v in corners.items():
    z = eval(key)
    if v["n"] == 0:
        ax.scatter(*z, s=40, facecolors="none", edgecolors=GRID); continue
    frac = v["nice"] / v["n"]
    ax.scatter(*z, s=60 + 4 * v["n"], color=NICE if frac > 0.5 else HOT, alpha=0.85, edgecolors=INK)
    ax.text(z[0], z[1], z[2] + 0.13, f"{v['n']}", ha="center", fontsize=9)
for a in [(0, 1), (0, 0), (1, 0), (1, 1)]:
    ax.plot([a[0]] * 2, [a[1]] * 2, [0, 1], color=GRID, lw=0.8)
    ax.plot([a[0]] * 2, [0, 1], [a[1]] * 2, color=GRID, lw=0.8)
    ax.plot([0, 1], [a[0]] * 2, [a[1]] * 2, color=GRID, lw=0.8)
# separating plane: -2 q1 - 2 q2 + q3 - 1 = 0  ->  q3 = 1 + 2 q1 + 2 q2 - small ; draw at q3 = 0.5 + 2q1 + 2q2
g = np.linspace(0, 1, 10); G1, G2 = np.meshgrid(g, g); Z3 = 0.5 + 1.2 * (G1 + G2)
Z3 = np.where(Z3 <= 1.1, Z3, np.nan)
ax.text(0, 0, 0.62, "the nice corner\n(no, no, yes)", color=NICE, fontweight="bold", ha="center", fontsize=9.5)
ax.set_xlabel("Q1 too hot?"); ax.set_ylabel("Q2 too cold?"); ax.set_zlabel("Q3 enough water?")
ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_zticks([0, 1])
ax.view_init(22, -58)
ax.set_title("Each shower becomes a corner of a cube", loc="left")
ax2 = fig.add_subplot(1, 2, 2); ax2.axis("off")
rows = [("Q1", "Q2", "Q3", "showers", "nice")]
for key, v in corners.items():
    z = eval(key)
    if v["n"]:
        rows.append((str(z[0]), str(z[1]), str(z[2]), str(v["n"]), str(v["nice"])))
for i, r in enumerate(rows):
    for j, t in enumerate(r):
        hl = (i > 0 and r[:3] == ("0", "0", "1"))
        ax2.text(0.08 + j * 0.18, 0.88 - i * 0.1, t, fontsize=11, fontweight="bold" if i == 0 or hl else "normal",
                 color=NICE if hl else INK, transform=ax2.transAxes, ha="center")
ax2.text(0.08, 0.12, "Hundreds of different tap settings land on the same corner.\nWho cares exactly how far each tap was open?\nOnly the corner matters. One flat plane now cuts\n'no, no, yes' away from the rest: 99.7% right on clean labels.",
         transform=ax2.transAxes, fontsize=9.5, color=MUTED)
save(fig, "06_new_space_cube.png")

# ---- 07 network diagram
fig, ax = plt.subplots(figsize=(10.5, 4.6)); ax.axis("off"); ax.set_xlim(0, 10.5); ax.set_ylim(0, 4.6)
def node(x, y_, t, c, r=0.42):
    ax.add_patch(Circle((x, y_), r, fc=BG, ec=c, lw=2.4)); ax.text(x, y_, t, ha="center", va="center", fontsize=10, fontweight="bold", color=c)
inp = [(1.2, 3.2, "hot\ntap", HOT), (1.2, 1.4, "cold\ntap", COLD)]
hid = [(4.6, 3.8, "Q1", HOT), (4.6, 2.3, "Q2", COLD), (4.6, 0.8, "Q3", INK)]
for xi, yi, *_ in inp:
    for xh, yh, *_ in hid:
        ax.plot([xi + 0.42, xh - 0.42], [yi, yh], color=GRID, lw=1.6, zorder=0)
for xh, yh, *_ in hid:
    ax.plot([xh + 0.42, 7.8 - 0.5], [yh, 2.3], color=GRID, lw=1.6, zorder=0)
for a in inp: node(*a)
for a in hid: node(*a)
node(7.8, 2.3, "nice?", NICE, r=0.5)
for (xh, yh, t, c), lab in zip(hid, ["too hot?", "too cold?", "enough water?"]):
    ax.text(xh + 0.6, yh + 0.38, lab, fontsize=9.5, color=c)
ax.text(1.2, 4.25, "Input layer\n(the map)", ha="center", fontsize=9.5, color=MUTED)
ax.text(4.6, 4.45, "Hidden layer: the new space", ha="center", fontsize=9.5, color=MUTED)
ax.text(7.8, 3.2, "Output: one\nflat cut", ha="center", fontsize=9.5, color=MUTED)
ax.text(9.0, 1.0, "2 inputs → 3 questions → 1 answer\n= 13 numbers to learn", fontsize=9.5, color=INK, ha="left")
save(fig, "07_network.png")

# ---- 09 Bayesian network DAG with tables
bn = P1["bn"]
fig, ax = plt.subplots(figsize=(11, 6.2)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 6.2)
def box(x, y_, t, c, w=2.4, h=0.8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y_ - h / 2), w, h, boxstyle="round,pad=0.05,rounding_size=0.15", fc=BG, ec=c, lw=2.2))
    ax.text(x, y_, t, ha="center", va="center", fontsize=10.5, fontweight="bold", color=c)
def arrow(a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, mutation_scale=16))
box(2.2, 5.3, "Boiler faulty?", HOT); box(6.2, 5.3, "Flatmate showered first?", COLD, w=3.2)
box(4.2, 3.2, "Hot water ran out?", AMBER, w=2.8); box(4.2, 1.1, "My shower was cold", INK, w=2.8)
arrow((2.5, 4.88), (3.7, 3.62)); arrow((5.9, 4.88), (4.7, 3.62)); arrow((4.2, 2.78), (4.2, 1.52))
tab = [(2.2, 5.95, "P(faulty) = 0.05"), (6.2, 5.95, "P(showered first) = 0.40")]
for x, y_, t in tab: ax.text(x, y_, t, ha="center", fontsize=9.5, color=MUTED)
ax.text(7.6, 3.9, "P(ran out | boiler, flatmate)", fontsize=10, fontweight="bold")
rows = [("faulty", "yes", "0.95"), ("faulty", "no", "0.95"), ("fine", "yes", "0.60"), ("fine", "no", "0.05")]
for i, (bb, ff, pp) in enumerate(rows):
    ax.text(7.7, 3.45 - i * 0.33, f"boiler {bb:<6}  flatmate {ff:<3}  →  {pp}", fontsize=9.5, family="DejaVu Sans Mono")
ax.text(7.6, 1.55, "P(cold | ran out)", fontsize=10, fontweight="bold")
ax.text(7.7, 1.15, "ran out  →  0.90", fontsize=9.5, family="DejaVu Sans Mono")
ax.text(7.7, 0.82, "plenty   →  0.10", fontsize=9.5, family="DejaVu Sans Mono")
ax.text(0.2, 0.25, f"Four yes/no facts have 16 combinations (15 free numbers). The arrows say who depends on whom, so we only need {bn['n_cpt']} numbers.",
        fontsize=9.3, color=MUTED)
save(fig, "09_bayes_net.png")

# ---- 10 explaining away
fig, ax = plt.subplots(figsize=(9.5, 4.6))
labels = ["before anything\n(prior)", "my shower\nwas cold", "cold, and the\nflatmate DID\nshower first", "cold, and the\nflatmate did NOT\nshower first"]
vals = [bn["p_B"], bn["p_B_given_S"], bn["p_B_given_S_F"], bn["p_B_given_S_notF"]]
cols = [GRID, AMBER, COLD, HOT]
ax.bar(range(4), [v * 100 for v in vals], color=cols, width=0.6)
for i, v in enumerate(vals):
    ax.text(i, v * 100 + 0.8, f"{v*100:.1f}%", ha="center", fontweight="bold")
ax.set_xticks(range(4), labels, fontsize=9.5); ax.set_ylabel("chance the boiler is faulty (%)")
ax.set_ylim(0, 30); ax.set_title("Explaining away: one clue changes the meaning of another", loc="left")
save(fig, "10_explaining_away.png")
