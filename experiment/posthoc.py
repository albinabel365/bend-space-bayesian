"""Post-hoc (exploratory, NOT pre-registered) checks to understand the failed predictions -> results/posthoc.json."""
import json
import numpy as np
import bnn_core as B
from analyze import load, maps, region_stats, G6, G18, Dm, Hm, Fm, Xs, y, rng, mfvi_samples

out = {}
S, TH = load("s1"); THm, U = maps("s1")
# (a) transect width at h + c = 9.5 (c from 3.5 to 6), away from the hole
def width95(T):
    c = np.linspace(3.5, 6, 2001); X = np.stack([9.5 - c, c], 1)
    p = B.summarise(T, B.std(X), 3)[0]
    s = np.sqrt(2) * (c[1] - c[0]); ip = int(np.argmax(p)); w = []
    for seg in (p[:ip + 1], p[ip:][::-1]):
        a = np.argmax(seg >= 0.1); b = np.argmax(seg >= 0.9)
        w.append(float((b - a) * s) if seg.max() >= 0.9 and seg.min() <= 0.1 else None)
    return w, float(p.max())
out["width95"] = {"hmc": width95(TH), "map": width95(THm[:1]), "mfvi": width95(mfvi_samples())}
# (b) CKA of hidden spaces on data points vs hole points vs far points
def cka_on(Xq, n=300):
    r = []
    for _ in range(n):
        i, j = rng.choice(len(TH), 2, replace=False)
        r.append(B.linear_cka(B.hidden(TH[i], Xq, 3), B.hidden(TH[j], Xq, 3)))
    return float(np.nanmedian(r))
Fpts = G18[Fm][rng.choice(Fm.sum(), 1500, replace=False)]
Hpts = G6[Hm]
out["cka"] = {"data": cka_on(Xs), "hole": cka_on(B.std(Hpts)), "far": cka_on(B.std(Fpts))}
# also agreement on far points
lab = B.logits_many(TH[rng.choice(len(TH), 300, replace=False)], B.std(Fpts), 3) > 0
ag = [(lab[i] == lab[j]).mean() for i, j in rng.integers(0, 300, (500, 2)) if i != j]
out["agree_far"] = float(np.median(ag))
# (c) ensemble of only the good members
good = THm[U <= U.min() + 3]
out["ens_good"] = dict(n=int(len(good)), **region_stats(good, 3))
out["ens_bad_members_U"] = U[U > U.min() + 3].tolist()
# (d) far-field limit: confidence at 20, 60, 200 L/min along 32 rays in the quadrant
ang = np.linspace(2, 88, 32); res = {}
for dist in [20, 60, 200]:
    Xr = np.array([[3 + dist * np.cos(np.radians(a)), 3 + dist * np.sin(np.radians(a))] for a in ang])  # (h, c)
    pm = B.sigmoid(B.logits_many(THm[:1], B.std(Xr), 3))[0]
    ph, _, vote = B.summarise(TH, B.std(Xr), 3)
    res[dist] = dict(map_conf=float(np.mean(np.maximum(pm, 1 - pm))), hmc_conf=float(np.mean(np.maximum(ph, 1 - ph))),
                     hmc_minus_vote=float(np.max(np.abs(ph - vote))))
out["far_limit"] = res
# (e) did chains started in poor modes escape? mean training loss per chain
out["chain_U_start"] = U[:8].tolist()
out["chain_U_mean"] = [float(np.mean([B.U_and_grad(t, Xs, y, 3, 1.0)[0] for t in S[c]])) for c in range(8)]
# (f) width 16 ratios
s = json.load(open("results/summary.json"))
h16 = s["w16"]["hmc"]; out["w16"] = dict(FD=h16["mi_F"] / h16["mi_D"], HD=h16["mi_H"] / h16["mi_D"], ens_F=s["w16"]["ens"]["mi_F"], hmc_F=h16["mi_F"],
                                        agree=s["w16"]["agree_median"], cka=s["w16"]["cka_median"])
json.dump(out, open("results/posthoc.json", "w"), indent=1)
print(json.dumps(out, indent=1))
