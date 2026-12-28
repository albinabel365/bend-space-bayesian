"""Scorecard PNG: pre-registered predictions + post-hoc findings."""
import json
import matplotlib.pyplot as plt
from style import *
S = json.load(open("results/summary.json"))["predictions"]
rows = [
 ("P1", "Doubt grows far from home", "far ÷ data disagreement ≥ 3", f"{S['P1']['value']:.1f}×", True),
 ("P2", "Doubt grows in the gap", "gap ÷ data ≥ 2", f"{S['P2']['value']:.1f}×", True),
 ("P3", "Mean-field VI misses the gap", "VI ratio ≤ half of HMC's", f"{S['P3']['value'][0]:.1f}× vs {S['P3']['value'][1]:.1f}×", False),
 ("P4", "One net over-sure far away", "MAP ≥ 0.99 and HMC ≥ 0.05 lower", f"{S['P4']['value'][0]:.3f} / {S['P4']['value'][1]:.3f}", False),
 ("P5", "Same answers, different folds", "agree ≥ 95% and CKA ≤ 0.80", f"{S['P5']['value'][0]*100:.1f}% / {S['P5']['value'][1]:.2f}", False),
 ("P6", "Average of folds is soft", "width ≥ 1.5× (flow-5 line)", "not measurable (peak 0.55)", False),
 ("P7", "Prior speaks only off-data", "acc range < 2 pts and far ×1.5", f"{(max(S['P7']['value'][0])-min(S['P7']['value'][0]))*100:.1f} pts / ×{max(S['P7']['value'][1])/min(S['P7']['value'][1]):.2f}", False),
 ("P8", "An ensemble is a smaller crowd", "ensemble far < HMC far", f"{S['P8']['value'][0]:.3f} vs {S['P8']['value'][1]:.3f}", False),
 ("P9", "Real data (Iris) behaves alike", "ratio ≥ 3 and MAP ≥ 0.99", f"{S['P9']['value'][0]:.1f}× / {S['P9']['value'][1]:.3f}", False),
]
post = [
 "Torch beam: the crowd's doubtful band widens 1.1 → 10.2 L/min from 5 to 60 L/min out; one network's stays ~1.1.",
 "Far limit: one network's confidence climbs 0.976 → 0.998 (20 → 200 L/min); the crowd's stays ~0.925 = its vote share.",
 "Ensemble: its humility came from 4 failed members; the 6 good ones collapse to one function (far MI 0.021 < HMC 0.060).",
 "Weight space wanders (two-humped weights in one chain) while answers agree 98.7%; chains from bad starts all escaped.",
 "Width 16: the crowd doubts 19.7× more far away than at home (3-neuron net: 9.9×).",
]
fig, ax = plt.subplots(figsize=(12.5, 7.6)); ax.axis("off")
ax.text(0, 1.0, "Scorecard: 2 of 9 pre-registered predictions held", fontsize=15, fontweight="bold", transform=ax.transAxes)
hdr = ["", "prediction", "pass if", "result", ""]
xs = [0.0, 0.05, 0.36, 0.64, 0.9]
y0 = 0.93
for x, h in zip(xs, hdr): ax.text(x, y0, h, fontweight="bold", color=MUTED, transform=ax.transAxes)
for i, (k, a, b, c, ok) in enumerate(rows):
    yy = y0 - 0.055 * (i + 1)
    if i % 2 == 0: ax.add_patch(plt.Rectangle((-0.01, yy - 0.017), 1.0, 0.05, color="#F3EEE2", transform=ax.transAxes, zorder=0))
    for x, t in zip(xs, [k, a, b, c]): ax.text(x, yy, t, transform=ax.transAxes, fontsize=10.5)
    ax.text(xs[4], yy, "HELD" if ok else "FAILED", color=NICE if ok else HOT, fontweight="bold", transform=ax.transAxes)
yy = y0 - 0.055 * 10 - 0.03
ax.text(0, yy, "What the failures led to (post hoc, exploratory, not pre-registered)", fontweight="bold", fontsize=12, transform=ax.transAxes)
for j, t in enumerate(post):
    ax.text(0.01, yy - 0.05 * (j + 1), "•  " + t, fontsize=10.3, transform=ax.transAxes)
save(fig, "22_scorecard.png")
