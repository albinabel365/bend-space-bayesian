"""Post-hoc: width of the doubtful band (0.1 < p < 0.9) across each wedge edge, versus distance. -> results/beam.json"""
import json
import numpy as np
import bnn_core as B
from analyze import load, maps
S, TH = load("s1"); THm, _ = maps("s1")
radii = [5, 7, 9, 12, 18, 30, 60]
out = {"radii": radii}
for nm, T in [("map", THm[:1]), ("hmc", TH)]:
    res = {"hot": [], "cold": []}
    for r in radii:
        phi = np.radians(np.linspace(1, 89, 4001))
        X = np.stack([r * np.sin(phi), r * np.cos(phi)], 1)        # (h, c); phi from cold axis
        p = B.summarise(T, B.std(X), 3)[0]
        dphi = phi[1] - phi[0]
        for edge, m in [("hot", phi > np.radians(50)), ("cold", phi < np.radians(45))]:
            res[edge].append(float(r * dphi * np.sum((p > 0.1) & (p < 0.9) & m)))
    out[nm] = res
json.dump(out, open("results/beam.json", "w"), indent=1)
print(json.dumps(out, indent=1))
