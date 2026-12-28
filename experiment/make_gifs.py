"""Animated GIFs: (1) the tap map morphing into the cube of answers (three perceptrons);
(2) a trained ReLU network folding the map into its hidden space."""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from style import *
import bnn_core as B

X, y = B.make_showers(600, 11)
col = reasons(X, y)
P1 = json.load(open("results/part1.json"))
ease = lambda t: 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))


def cube_frame(ax):
    for a in [(0, 1), (0, 0), (1, 0), (1, 1)]:
        ax.plot([a[0]] * 2, [a[1]] * 2, [0, 1], color=GRID, lw=0.8)
        ax.plot([a[0]] * 2, [0, 1], [a[1]] * 2, color=GRID, lw=0.8)
        ax.plot([0, 1], [a[0]] * 2, [a[1]] * 2, color=GRID, lw=0.8)


def style3d(ax, lim=(-0.15, 1.15)):
    ax.set_facecolor(BG)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((0.98, 0.97, 0.93, 1.0))
    ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_zlim(*lim)


# ============================================================ GIF 1: map -> cube
keys = ["too_hot", "too_cold", "enough_water"]
W = np.array([P1["questions"][k]["w"] for k in keys]); b = np.array([P1["questions"][k]["b"] for k in keys])
dist = (X @ W.T + b) / np.linalg.norm(W, axis=1)          # signed distance (L/min) to each question's line
flat = np.stack([X[:, 1] / 6, X[:, 0] / 6, np.zeros(len(X))], 1)   # map lying on the floor: x = cold, y = hot

N1, N2, N3, N4, N5 = 18, 50, 45, 30, 20                    # hold, morph, harden, plane+spin, hold
F = N1 + N2 + N3 + N4 + N5
fig = plt.figure(figsize=(8, 6.4), dpi=90)
ax = fig.add_subplot(111, projection="3d")


def soft_answers(tau):
    return 1 / (1 + np.exp(-dist / tau))


def draw1(f):
    ax.cla(); style3d(ax)
    if f < N1:
        stage, P, a_lines, a_cube = "1. The tap map: every shower is a point. Three questions = three straight lines.", flat, 1.0, 0.0
    elif f < N1 + N2:
        t = ease((f - N1) / N2)
        P = (1 - t) * flat + t * soft_answers(1.0)
        stage, a_lines, a_cube = "2. Move each shower to its three answers (too hot? too cold? enough water?)", 1 - t, t
    elif f < N1 + N2 + N3:
        t = ease((f - N1 - N2) / N3)
        P = soft_answers(np.exp((1 - t) * np.log(1.0) + t * np.log(0.02)))
        stage, a_lines, a_cube = "3. Make the answers firm yes/no: hundreds of showers snap onto a few corners", 0, 1
    else:
        P = soft_answers(0.02)
        stage, a_lines, a_cube = "4. In the new space one flat plane cuts off the nice corner (no, no, yes)", 0, 1
    if a_cube > 0:
        cube_frame(ax)
    if a_lines > 0:   # the three question lines on the floor map
        cc = np.linspace(0, 6, 50)
        for k, c_ in zip(range(3), [HOT, COLD, INK]):
            hh = -(b[k] + W[k, 1] * cc) / W[k, 0]
            m = (hh >= 0) & (hh <= 6)
            ax.plot(cc[m] / 6, hh[m] / 6, 0 * cc[m], color=c_, lw=2.4, alpha=a_lines)
    jit = 0.0 if f < N1 + N2 else 0.035 * ease((f - N1 - N2) / N3)
    rng = np.random.default_rng(0)
    J = rng.normal(0, 1, P.shape) * jit                    # tiny jitter so stacked points stay visible
    ax.scatter(P[:, 0] + J[:, 0], P[:, 1] + J[:, 1], P[:, 2] + J[:, 2], c=col, s=9, alpha=0.85, lw=0, depthshade=False)
    if f >= N1 + N2 + N3:
        t = ease((f - N1 - N2 - N3) / (N4 * 0.6))
        tri = [[(0, 0, 0.5), (0.5, 0, 1), (0, 0.5, 1)]]          # plane q3 = 0.5 + q1 + q2, clipped to the cube
        ax.add_collection3d(Poly3DCollection(tri, color=NICE, alpha=0.45 * t, edgecolor=NICE, lw=1.5))
        ax.text(0, 0, 1.22, "nice corner", color=NICE, fontweight="bold", ha="center", alpha=t)
    if f < N1 + N2 * 0.5:
        ax.set_xlabel("cold tap"); ax.set_ylabel("hot tap"); ax.set_zlabel("")
    else:
        ax.set_xlabel("Q1 too hot?"); ax.set_ylabel("Q2 too cold?"); ax.set_zlabel("Q3 enough water?")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_zticks([0, 1])
    elev = 58 - 36 * ease((f - N1) / (N2 + N3)) if f >= N1 else 58
    if f >= N1 + N2 + N3:                      # turn to face the cutting plane
        elev = 22 + 8 * ease((f - N1 - N2 - N3) / N4)
    azim = -60 - (65 * ease((f - N1 - N2 - N3) / N4) if f >= N1 + N2 + N3 else 0)
    ax.view_init(elev, azim)
    fig.suptitle(stage, fontsize=11, color=INK, x=0.03, ha="left", y=0.97)


anim = FuncAnimation(fig, draw1, frames=F)
anim.save(f"{DIAG}/06b_map_to_cube.gif", writer=PillowWriter(fps=12))
plt.close(fig); print("saved 06b_map_to_cube.gif")

# ============================================================ GIF 2: ReLU fold (learned network)
TH = np.load("results/map_s1.npz")["TH"][0]
W1, b1, v, b2 = B.unpack(TH, 3)
U = B.std(X)
Z = U @ W1.T + b1                                           # pre-activation: the map, tilted into 3D
R = np.maximum(Z, 0)
flat2 = np.stack([U[:, 1], U[:, 0], np.zeros(len(U))], 1) * 1.5
lo, hi = np.minimum(Z.min(0), flat2.min(0)), np.maximum(R.max(0), flat2.max(0))
M1, M2, M3, M4 = 15, 40, 55, 35
F2 = M1 + M2 + M3 + M4
fig = plt.figure(figsize=(8, 6.4), dpi=90)
ax = fig.add_subplot(111, projection="3d")


def draw2(f):
    ax.cla(); ax.set_facecolor(BG)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((0.98, 0.97, 0.93, 1.0))
    if f < M1:
        P, stage = flat2, "1. The tap map, lying flat"
    elif f < M1 + M2:
        t = ease((f - M1) / M2); P = (1 - t) * flat2 + t * Z
        stage = "2. Weights and biases tilt and stretch the sheet into 3D (no bending yet)"
    elif f < M1 + M2 + M3:
        t = ease((f - M1 - M2) / M3); P = Z + t * (R - Z)
        stage = "3. ReLU: every negative value is pushed to zero, so the sheet folds along three creases"
    else:
        P, stage = R, "4. The folded sheet: one flat plane now separates the nice showers"
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=col, s=9, alpha=0.85, lw=0, depthshade=False)
    if f >= M1 + M2 + M3:
        t = ease((f - M1 - M2 - M3) / (M4 * 0.5))
        k = int(np.argmax(np.abs(v))); o = [i for i in range(3) if i != k]
        g1, g2 = np.meshgrid(np.linspace(0, R[:, o[0]].max(), 10), np.linspace(0, R[:, o[1]].max(), 10))
        gk = -(b2 + v[o[0]] * g1 + v[o[1]] * g2) / v[k]
        gk = np.where((gk >= 0) & (gk <= R[:, k].max()), gk, np.nan)
        S = [None] * 3; S[o[0]], S[o[1]], S[k] = g1, g2, gk
        ax.plot_surface(*S, color=NICE, alpha=0.25 * t, lw=0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_xlabel("neuron 1"); ax.set_ylabel("neuron 2"); ax.set_zlabel("neuron 3")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.view_init(24, 5 + 30 * ease(f / (M1 + M2 + M3)))
    fig.suptitle(stage, fontsize=11, color=INK, x=0.03, ha="left", y=0.97)


anim = FuncAnimation(fig, draw2, frames=F2)
anim.save(f"{DIAG}/08b_relu_fold.gif", writer=PillowWriter(fps=12))
plt.close(fig); print("saved 08b_relu_fold.gif")
