"""Figures for Parts 3-4 (Bayesian NN and the experiment). Axes: x = cold tap, y = hot tap."""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle, Patch
from style import *
import bnn_core as B
from run_main import datasets

R = "results"
rng = np.random.default_rng(3)
S1 = json.load(open(f"{R}/summary.json"))
d = datasets(); Xs, y, Xts, yt, X, Xt = d["shower"]
col = reasons(X, y)
HS = np.load(f"{R}/hmc_s1.npy"); TH = HS.reshape(-1, HS.shape[-1])
MAPS = np.load(f"{R}/map_s1.npz")["TH"]; MAP = MAPS[0]
vi = np.load(f"{R}/mfvi_s1.npz"); VI = vi["mu"] + vi["sd"] * rng.normal(size=(2000, len(vi["mu"])))


def grid(lim, n):
    g = np.linspace(0, lim, n)
    C, Hh = np.meshgrid(g, g)                    # x = cold, y = hot
    G = np.stack([Hh.ravel(), C.ravel()], 1)     # model input order (h, c)
    return C, Hh, G


def setax(ax, lim, title=None, labels=True):
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
    if labels:
        ax.set_xlabel("cold tap (L/min)"); ax.set_ylabel("hot tap (L/min)")
    if title: ax.set_title(title, loc="left", fontsize=11.5)


def hole(ax, **kw):
    ax.add_patch(Circle((B.HOLE_C[1], B.HOLE_C[0]), B.HOLE_R, fill=False, ec=INK, lw=1.3, ls=":", **kw))


def creases(ax, th, lim, H=3, color=INK, alpha=1.0, lw=1.4):
    W1, b1, v, b2 = B.unpack(th, H)
    cc = np.linspace(0, lim, 200)
    for k in range(H):
        # neuron k zero line in standardised coords: W[k,0] u_h + W[k,1] u_c + b = 0, u = x/3 - 1
        wh, wc = W1[k] / 3; bb = b1[k] - W1[k].sum()
        if abs(wh) > 1e-9:
            ax.plot(cc, -(bb + wc * cc) / wh, color=color, alpha=alpha, lw=lw)
        else:
            ax.axvline(-bb / wc, color=color, alpha=alpha, lw=lw)


# ---- 08 the learned fold (one ordinary network)
C6, H6, G6 = grid(6.2, 200)
f = B.forward(MAP, B.std(G6), 3)[0].reshape(C6.shape)
fig = plt.figure(figsize=(12, 5.4))
ax = fig.add_subplot(1, 2, 1)
setax(ax, 6.2, "One trained network: three creases and one cut")
ax.contourf(C6, H6, f > 0, levels=[0.5, 1.5], colors=[NICE], alpha=0.13)
ax.contour(C6, H6, f, levels=[0], colors=[NICE], linewidths=2.4)
ax.scatter(X[:, 1], X[:, 0], c=col, s=9, alpha=0.6, lw=0)
creases(ax, MAP, 6.2, color=INK, lw=1.2)
ax.plot([], [], color=INK, lw=1.2, label="creases (where a ReLU neuron switches on)")
ax.plot([], [], color=NICE, lw=2.4, label="the network's 'nice' boundary")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=9.5)
ax3 = fig.add_subplot(1, 2, 2, projection="3d"); ax3.set_facecolor(BG)
A = B.hidden(MAP, Xs, 3)
ax3.scatter(A[:, 0], A[:, 1], A[:, 2], c=col, s=10, alpha=0.8, lw=0)
W1, b1, v, b2 = B.unpack(MAP, 3)
mx = A.max(0) * 1.05 + 1e-3
k = int(np.argmax(np.abs(v)))
o = [i for i in range(3) if i != k]
g1, g2 = np.meshgrid(np.linspace(0, mx[o[0]], 10), np.linspace(0, mx[o[1]], 10))
gk = -(b2 + v[o[0]] * g1 + v[o[1]] * g2) / v[k]
gk = np.where((gk >= 0) & (gk <= mx[k]), gk, np.nan)
P = [None] * 3; P[o[0]], P[o[1]], P[k] = g1, g2, gk
ax3.plot_surface(*P, color=NICE, alpha=0.22, lw=0)
ax3.set_xlabel("neuron 1"); ax3.set_ylabel("neuron 2"); ax3.set_zlabel("neuron 3")
ax3.view_init(24, 35)
ax3.set_title("The same showers in the hidden space", loc="left", fontsize=11.5)
save(fig, "08_learned_fold.png")

# ---- 11 a crowd of folds
fig, axes = plt.subplots(2, 4, figsize=(13.5, 7.2))
C12, H12, G12 = grid(12, 160)
for i, ax in enumerate(axes.ravel()[:7]):
    th = HS[i, -1]
    f = B.forward(th, B.std(G12), 3)[0].reshape(C12.shape)
    ax.contourf(C12, H12, f > 0, levels=[0.5, 1.5], colors=[NICE], alpha=0.35)
    creases(ax, th, 12, lw=1.0, alpha=0.7)
    ax.add_patch(Rectangle((0, 0), 6, 6, fill=False, ec=AMBER, lw=1.6))
    setax(ax, 12, f"sample {i+1}", labels=(i == 4))
ax = axes.ravel()[7]
p = B.summarise(TH, B.std(G12), 3)[0].reshape(C12.shape)
im = ax.imshow(p, origin="lower", extent=[0, 12, 0, 12], cmap=PROB, vmin=0, vmax=1)
ax.add_patch(Rectangle((0, 0), 6, 6, fill=False, ec=AMBER, lw=1.6))
setax(ax, 12, "the crowd's average (2,000)", labels=False)
fig.suptitle("Seven members of the posterior crowd, drawn out to 12 L/min (orange box = where the logbook has data). They draw almost the same wedge;\nthe edges' angles wobble a little, and the wobble grows with distance. The third crease wanders freely: where no data needs it, nothing pins it.",
             fontsize=11, color=MUTED, y=0.995)
save(fig, "12_crowd_of_folds.png")

# ---- 12 what changes: numbers become distributions
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
names = ["hidden weight 1 (hot)", "hidden bias 2", "output weight 3", "output bias"]
idx = [0, 7, 11, 12]
for ax, j, nm in zip(axes, idx, names):
    ch = HS[2, :, j]
    ax.hist(ch, bins=35, color=COLD, alpha=0.75)
    ax.axvline(HS[2, :, j].mean(), color=INK, lw=0.8, ls=":")
    ax.axvline(MAPS[2][j], color=HOT, lw=2)
    ax.set_title(nm, fontsize=10.5); ax.set_yticks([])
axes[0].legend(handles=[Line2D([], [], color=HOT, lw=2, label="where the chain started\n(an ordinary trained net)"),
                        Line2D([], [], color=COLD, lw=6, alpha=0.75, label="the posterior: every value\nthe data still allows")],
               fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(2.3, -0.12), ncol=2)
fig.suptitle("One HMC chain, 250 samples: each weight becomes a spread of values, often with two humps", fontsize=12, x=0.02, y=1.06, ha="left", fontweight="bold")
save(fig, "11_weights_become_spreads.png")

# ---- 13 experiment setup
fig, ax = plt.subplots(figsize=(6.6, 6.4))
setax(ax, 18, "Where the logbook has data, and where it does not")
ax.add_patch(Rectangle((0, 0), 18, 18, color=GRID, alpha=0.35, lw=0))
ax.add_patch(Rectangle((0, 0), 7, 7, color=BG, lw=0))
ax.scatter(X[:, 1], X[:, 0], c=col, s=5, lw=0, alpha=0.8)
hole(ax)
ax.annotate("H: the soaked page (no data)", xy=(B.HOLE_C[1] + 1.1, B.HOLE_C[0]), xytext=(8.5, 4.2), fontsize=9.5,
            arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
ax.text(12, 12, "F: the new power shower\n(taps open 3× wider; no data)", ha="center", fontsize=10, color=INK)
ax.text(0.3, 7.4, "D: the logbook (600 showers, 0-6 L/min)", fontsize=9.5, color=INK)
save(fig, "13_experiment_setup.png")

# ---- 14 uncertainty maps
C18, H18, G18 = grid(18, 181)
models = [("one network (MAP)", MAPS[:1]), ("deep ensemble (10)", MAPS), ("mean-field VI", VI), ("HMC posterior", TH)]
fig, axes = plt.subplots(3, 4, figsize=(15, 11.5))
for j, (nm, T) in enumerate(models):
    p, mi, _ = B.summarise(T, B.std(G18), 3)
    ax = axes[0, j]
    ax.imshow(p.reshape(C18.shape), origin="lower", extent=[0, 18, 0, 18], cmap=PROB, vmin=0, vmax=1)
    ax.add_patch(Rectangle((0, 0), 6, 6, fill=False, ec=AMBER, lw=1.4))
    setax(ax, 18, nm, labels=(j == 0))
    ax = axes[1, j]
    ax.imshow(mi.reshape(C18.shape), origin="lower", extent=[0, 18, 0, 18], cmap=UNC, vmin=0, vmax=0.5)
    ax.add_patch(Rectangle((0, 0), 6, 6, fill=False, ec=INK, lw=1.0))
    setax(ax, 18, None, labels=(j == 0))
    if j == 0:
        ax.text(9, 9, "one network has no crowd,\nso no disagreement:\nMI = 0 everywhere", ha="center", va="center", fontsize=9.5, color=MUTED)
    p6, mi6, _ = B.summarise(T, B.std(G6), 3)
    ax = axes[2, j]
    im = ax.imshow(mi6.reshape(C6.shape), origin="lower", extent=[0, 6.2, 0, 6.2], cmap=UNC, vmin=0, vmax=0.06)
    hole(ax); setax(ax, 6.2, None, labels=(j == 0))
for r, t in enumerate(["chance of 'nice'", "disagreement (MI), 0-18 L/min", "MI, zoom 0-6 (scale ×8)"]):
    axes[r, 0].annotate(t, xy=(-0.42, 0.5), xycoords="axes fraction", rotation=90, va="center", fontsize=11, fontweight="bold")
save(fig, "14_uncertainty_maps.png")

# ---- 15 absolute disagreement per region
s = S1["s1"]
PH0 = json.load(open(f"{R}/posthoc.json"))
meth = [("ensemble\n(all 10)", s["ens"]), ("ensemble, good 6\n(post hoc)", PH0["ens_good"]), ("mean-field VI", s["mfvi"]), ("HMC", s["hmc"])]
fig, ax = plt.subplots(figsize=(10.5, 4.8))
xx = np.arange(4); wbar = 0.26
for k, (key, c_, lab) in enumerate([("mi_D", NICE, "D: the logbook"), ("mi_H", AMBER, "H: the soaked page"), ("mi_F", HOT, "F: the power shower")]):
    vals = [m[key] for _, m in meth]
    ax.bar(xx + (k - 1) * wbar, vals, wbar, color=c_, label=lab)
    for i, v_ in enumerate(vals):
        ax.text(i + (k - 1) * wbar, v_ * 1.12, f"{v_:.3f}", ha="center", fontsize=8.3, rotation=0)
ax.set_xticks(xx, [m for m, _ in meth]); ax.set_ylabel("mean disagreement (MI, nats, log scale)")
ax.set_yscale("log"); ax.set_ylim(1e-4, 1.2); ax.legend(frameon=False, ncol=3, loc="upper left")
ax.set_title("Where each method's crowd disagrees", loc="left")
save(fig, "15_disagreement_by_region.png")

# ---- 16 far-field rays
fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), sharey=True)
centre = np.array([3.0, 3.0])
for ax, (deg, nm) in zip(axes, [(70, "hot-heavy direction"), (49, "along the nice wedge"), (25, "cold-heavy direction")]):
    # direction in (c, h) map angle deg from the cold axis
    dvec = np.array([np.sin(np.radians(deg)), np.cos(np.radians(deg))])   # (h, c)
    t = np.linspace(0, 60, 400)
    Xr = centre + t[:, None] * dvec
    pm = B.sigmoid(B.logits_many(MAPS[:1], B.std(Xr), 3))[0]
    ph, _, vote = B.summarise(TH, B.std(Xr), 3)
    truth = B.true_nice(Xr[:, 0], Xr[:, 1])
    ax.plot(t, np.maximum(pm, 1 - pm), color=INK, lw=2, label="one network: confidence")
    ax.plot(t, np.maximum(ph, 1 - ph), color=HOT, lw=2.4, label="HMC crowd: confidence")
    ax.plot(t, ph, color=NICE, lw=1.4, ls="--", label="HMC: chance of 'nice'")
    ax.plot(t, vote, color=AMBER, lw=1.2, ls=":", label="HMC: share of members voting 'nice'")
    ax.axvspan(0, 3, color=GRID, alpha=0.6)
    ax.set_title(f"{nm}  (truth: {'nice' if truth[-1] else 'not nice'})", loc="left", fontsize=11)
    ax.set_xlabel("distance from the logbook centre (L/min)"); ax.set_ylim(-0.02, 1.02)
axes[0].set_ylabel("probability"); axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
save(fig, "16_far_rays.png")

# ---- 17 same answers, different folds
pz = np.load(f"{R}/pairs_s1.npz")
fig = plt.figure(figsize=(14, 8.4))
for i, c_ in enumerate([0, 3, 6]):
    th = HS[c_, -1]
    A = B.hidden(th, Xs, 3)
    ax3 = fig.add_subplot(2, 3, i + 1, projection="3d"); ax3.set_facecolor(BG)
    ax3.scatter(A[:, 0], A[:, 1], A[:, 2], c=col, s=7, alpha=0.8, lw=0)
    acc = ((B.forward(th, Xs, 3)[0] > 0) == y).mean()
    ax3.set_title(f"member {i+1}: train accuracy {acc*100:.1f}%", fontsize=10.5)
    ax3.set_xticks([]); ax3.set_yticks([]); ax3.set_zticks([]); ax3.view_init(22, 35 + 40 * i)
ax = fig.add_subplot(2, 2, 3)
ax.hist(pz["agr"] * 100, bins=30, color=NICE)
ax.axvline(np.median(pz["agr"]) * 100, color=INK, ls="--"); ax.set_xlabel("pairs of members: % of showers where they agree")
ax.set_title(f"Answers: median agreement {np.median(pz['agr'])*100:.1f}%", loc="left", fontsize=11)
ax = fig.add_subplot(2, 2, 4)
ax.hist(pz["cka"], bins=30, color=COLD)
ax.axvline(np.nanmedian(pz["cka"]), color=INK, ls="--"); ax.set_xlabel("pairs of members: hidden-space similarity (CKA; 1 = same shape)")
ax.set_title(f"Folds: median CKA {np.nanmedian(pz['cka']):.2f}", loc="left", fontsize=11)
save(fig, "17_same_answers_same_folds.png")

# ---- 18 fuzzy creases + soft average
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
ax = axes[0]
for i in rng.choice(len(TH), 150, replace=False):
    creases(ax, TH[i], 12, color=INK, alpha=0.06, lw=0.8)
ax.scatter(X[:, 1], X[:, 0], c=col, s=4, alpha=0.6, lw=0, zorder=3)
ax.add_patch(Rectangle((0, 0), 6, 6, fill=False, ec=AMBER, lw=1.6))
setax(ax, 12, "Creases of 150 members, overlaid")
ax = axes[1]
PH = json.load(open(f"{R}/posthoc.json"))
cc = np.linspace(3.5, 6, 801); Xtr = np.stack([9.5 - cc, cc], 1)
for i in rng.choice(len(TH), 40, replace=False):
    ax.plot(cc, B.sigmoid(B.forward(TH[i], B.std(Xtr), 3)[0]), color=COLD, alpha=0.18, lw=0.9)
ax.plot(cc, B.sigmoid(B.forward(MAP, B.std(Xtr), 3)[0]), color=INK, lw=2.2, label=f"one network (cold-edge 10-90% width {PH['width95']['map'][0][1]:.2f})")
ax.plot(cc, B.summarise(TH, B.std(Xtr), 3)[0], color=HOT, lw=2.6, label=f"crowd average (width {PH['width95']['hmc'][0][1]:.2f})")
ax.plot([], [], color=COLD, alpha=0.5, label="40 individual members")
ax.set_xlabel("walking along 'total flow = 9.5 L/min': cold tap grows →"); ax.set_ylabel("chance of 'nice'")
ax.legend(frameon=False, fontsize=9, loc="lower left"); ax.set_title("Members hug each other; the average is barely softer", loc="left", fontsize=11.5)
save(fig, "18_fuzzy_creases.png")

# ---- 19 the prior
fig, axes = plt.subplots(1, 3, figsize=(14, 4.9))
for ax, nm, sg in zip(axes, ["s05", "s1", "s2"], [0.5, 1, 2]):
    T = np.load(f"{R}/hmc_{nm}.npy").reshape(-1, 13)
    mi = B.summarise(T, B.std(G18), 3)[1]
    ax.imshow(mi.reshape(C18.shape), origin="lower", extent=[0, 18, 0, 18], cmap=UNC, vmin=0, vmax=0.5)
    ax.add_patch(Rectangle((0, 0), 6, 6, fill=False, ec=INK, lw=1.0))
    h = S1[nm]["hmc"]
    setax(ax, 18, f"prior width σ = {sg}", labels=(sg == 0.5))
    ax.text(17.5, 0.6, f"test accuracy {h['test_acc']*100:.1f}%\nfar disagreement {h['mi_F']:.3f}", ha="right", fontsize=9.5,
            bbox=dict(fc=BG, ec=GRID))
save(fig, "20_prior_speaks_off_data.png")

# ---- 20 iris
Xi, yi = d["iris"][0], d["iris"][1]
gi = np.linspace(-8, 8, 161); GI = np.stack(np.meshgrid(gi, gi), -1).reshape(-1, 2)
HI = np.load(f"{R}/hmc_iris.npy").reshape(-1, 13); MI_ = np.load(f"{R}/map_iris.npz")["TH"][:1]
pm = B.sigmoid(B.logits_many(MI_, GI, 3))[0]; ph, mih, _ = B.summarise(HI, GI, 3)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, Z, cm, t, vmax in [(axes[0], np.maximum(pm, 1 - pm), PROB, "one network: confidence", 1),
                            (axes[1], np.maximum(ph, 1 - ph), PROB, "HMC crowd: confidence", 1),
                            (axes[2], mih, UNC, "HMC crowd: disagreement (MI)", 0.5)]:
    im = ax.imshow(Z.reshape(161, 161), origin="lower", extent=[-8, 8, -8, 8], cmap=cm, vmin=0.5 if vmax == 1 else 0, vmax=vmax)
    ax.scatter(Xi[:, 0], Xi[:, 1], c=np.where(yi == 1, HOT, COLD), s=10, edgecolors=BG, lw=0.4)
    ax.set_title(t, loc="left", fontsize=11); ax.set_aspect("equal")
    ax.set_xlabel("petal length (standardised)")
    plt.colorbar(im, ax=ax, fraction=0.045)
axes[0].set_ylabel("petal width (standardised)")
fig.suptitle("Real data: Iris versicolor (blue) vs virginica (orange), 100 flowers", x=0.02, ha="left", fontsize=12, fontweight="bold")
save(fig, "21_iris_real_data.png")

# ---- 19 the torch beam (post hoc)
BM = json.load(open(f"{R}/beam.json"))
fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw=dict(width_ratios=[1, 1.1]))
ax = axes[0]
r = BM["radii"]
for nm, c_, lab in [("map", INK, "one network"), ("hmc", HOT, "HMC crowd")]:
    ax.plot(r, BM[nm]["hot"], color=c_, lw=2.4, marker="o", label=f"{lab}: hot edge")
    ax.plot(r, BM[nm]["cold"], color=c_, lw=1.4, ls="--", marker="s", ms=4, label=f"{lab}: cold edge")
ax.axvspan(0, 6 * np.sqrt(2), color=GRID, alpha=0.5); ax.text(4.3, 9.3, "logbook\nrange", fontsize=9, color=MUTED)
ax.set_xlabel("distance from the taps' zero point (L/min)"); ax.set_ylabel("width of the doubtful band, 0.1 < p < 0.9 (L/min)")
ax.legend(frameon=False, fontsize=9); ax.set_title("A pencil line versus a torch beam", loc="left")
ax = axes[1]
C30, H30, G30 = grid(30, 241)
p = B.summarise(TH, B.std(G30), 3)[0].reshape(C30.shape)
pm = B.sigmoid(B.forward(MAP, B.std(G30), 3)[0]).reshape(C30.shape)
ax.contourf(C30, H30, (p > 0.1) & (p < 0.9), levels=[0.5, 1.5], colors=[HOT], alpha=0.45)
ax.contourf(C30, H30, (pm > 0.1) & (pm < 0.9), levels=[0.5, 1.5], colors=[INK], alpha=0.7)
ax.add_patch(Rectangle((0, 0), 6, 6, fill=False, ec=AMBER, lw=1.6))
setax(ax, 30, "Where each one is unsure (0.1 < p < 0.9), out to 30 L/min")
ax.legend(handles=[Patch(color=INK, alpha=0.7, label="one network"), Patch(color=HOT, alpha=0.45, label="HMC crowd")], frameon=False, loc="lower right")
save(fig, "19_torch_beam.png")
