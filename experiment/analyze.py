"""Compute every pre-registered measure from results/ and write results/summary.json."""
import json
import numpy as np
import bnn_core as B
from run_main import datasets, CONFIGS

R = "results"
rng = np.random.default_rng(0)
d = datasets()
Xs, y, Xts, yt, Xraw, Xtraw = d["shower"]


def grids():
    g6 = np.linspace(0, 6, 121)
    G6 = np.stack(np.meshgrid(g6, g6, indexing="xy"), -1).reshape(-1, 2)    # columns: h, c
    g18 = np.linspace(0, 18, 181)
    G18 = np.stack(np.meshgrid(g18, g18, indexing="xy"), -1).reshape(-1, 2)
    dist6 = np.linalg.norm(G6 - B.HOLE_C, axis=1)
    D = dist6 > B.HOLE_R
    Hm = dist6 < 1.0
    F = G18.max(1) > 7
    return G6, G18, D, Hm, F


G6, G18, Dm, Hm, Fm = grids()


def load(name):
    S = np.load(f"{R}/hmc_{name}.npy")
    return S, S.reshape(-1, S.shape[-1])


def maps(name):
    z = np.load(f"{R}/map_{name}.npz")
    return z["TH"], z["U"]


def mfvi_samples(n=2000):
    z = np.load(f"{R}/mfvi_s1.npz")
    return z["mu"] + z["sd"] * rng.normal(size=(n, len(z["mu"])))


def region_stats(TH, H):
    p6, mi6, v6 = B.summarise(TH, B.std(G6), H)
    p18, mi18, v18 = B.summarise(TH, B.std(G18), H)
    conf18 = np.maximum(p18, 1 - p18)
    return dict(mi_D=float(mi6[Dm].mean()), mi_H=float(mi6[Hm].mean()), mi_F=float(mi18[Fm].mean()),
                conf_F=float(conf18[Fm].mean()), conf_D=float(np.maximum(p6, 1 - p6)[Dm].mean()),
                test_acc=float(((B.summarise(TH, Xts, H)[0] > 0.5) == yt).mean()),
                train_acc=float(((B.summarise(TH, Xs, H)[0] > 0.5) == y).mean()))


def transect_width(TH, H, n=2001):
    c = np.linspace(0, 5, n); h = 5 - c
    X = np.stack([h, c], 1)
    p = B.summarise(TH, B.std(X), H)[0]
    s = np.sqrt(2) * (c[1] - c[0])           # distance along transect per step
    i_peak = int(np.argmax(p))
    widths = []
    # hot edge: c increasing from 0 to peak, p rises 0.1 -> 0.9 ; cold edge: falls after peak
    left, right = p[:i_peak + 1], p[i_peak:]
    for seg in (left, right[::-1]):
        a = np.argmax(seg >= 0.1); b = np.argmax(seg >= 0.9)
        widths.append((b - a) * s if seg.max() >= 0.9 else np.nan)
    return float(np.nanmean(widths)), widths, float(p.max())


def pairs_stats(TH, H, npairs=500):
    S = TH.shape[0]
    lab = B.logits_many(TH, Xs, H) > 0
    agr, cka = [], []
    for _ in range(npairs):
        i, j = rng.choice(S, 2, replace=False)
        agr.append((lab[i] == lab[j]).mean())
        cka.append(B.linear_cka(B.hidden(TH[i], Xs, H), B.hidden(TH[j], Xs, H)))
    return np.array(agr), np.array(cka)


def rhat_fs(S, H):
    G = G6[rng.choice(len(G6), 50, replace=False)]
    P = np.stack([B.sigmoid(B.logits_many(S[c], B.std(G), H)) for c in range(S.shape[0])])
    return [float(B.split_rhat(P[:, :, j])) for j in range(P.shape[2])]


def iris_stats():
    Xi, yi = d["iris"][0], d["iris"][1]
    gi = np.linspace(-8, 8, 161)
    G = np.stack(np.meshgrid(gi, gi), -1).reshape(-1, 2)
    dmin = np.min(np.linalg.norm(G[:, None, :] - Xi[None], axis=2), 1)
    Dm_, Fm_ = dmin < 0.5, dmin > 3
    S, TH = load("iris")
    p, mi, _ = B.summarise(TH, G, 3)
    THm, _ = maps("iris")
    pm = B.sigmoid(B.logits_many(THm[:1], G, 3))[0]
    return dict(mi_D=float(mi[Dm_].mean()), mi_F=float(mi[Fm_].mean()),
                ratio=float(mi[Fm_].mean() / mi[Dm_].mean()),
                map_conf_F=float(np.maximum(pm, 1 - pm)[Fm_].mean()),
                hmc_conf_F=float(np.maximum(p, 1 - p)[Fm_].mean()),
                hmc_train_acc=float(((B.summarise(TH, Xi, 3)[0] > 0.5) == yi).mean()),
                rhat_max=max(rhat_fs(S, 3)))


if __name__ == "__main__":
    out = {}
    for name in ["s1", "s05", "s2", "w16"]:
        H = CONFIGS[name][1]
        S, TH = load(name)
        THm, U = maps(name)
        r = dict(hmc=region_stats(TH, H), map=region_stats(THm[:1], H), ens=region_stats(THm, H),
                 rhat=rhat_fs(S, H), map_U=U.tolist())
        r["hmc_width"] = transect_width(TH, H)
        r["map_width"] = transect_width(THm[:1], H)
        agr, cka = pairs_stats(TH, H)
        r["agree_median"] = float(np.median(agr)); r["cka_median"] = float(np.nanmedian(cka))
        np.savez(f"{R}/pairs_{name}.npz", agr=agr, cka=cka)
        if name == "s1":
            r["mfvi"] = region_stats(mfvi_samples(), H)
        out[name] = r
        print(name, "done", flush=True)
    out["iris"] = iris_stats()

    s1 = out["s1"]; h = s1["hmc"]; m = s1["map"]; v = s1["mfvi"]; e = s1["ens"]
    hd_hmc = h["mi_H"] / h["mi_D"]; hd_vi = v["mi_H"] / v["mi_D"]
    accs = [out[k]["hmc"]["test_acc"] for k in ["s05", "s1", "s2"]]
    fmis = [out[k]["hmc"]["mi_F"] for k in ["s05", "s1", "s2"]]
    P = {
        "P1": dict(value=h["mi_F"] / h["mi_D"], passed=h["mi_F"] / h["mi_D"] >= 3),
        "P2": dict(value=hd_hmc, passed=hd_hmc >= 2),
        "P3": dict(value=[hd_vi, hd_hmc], passed=hd_vi <= 0.5 * hd_hmc),
        "P4": dict(value=[m["conf_F"], h["conf_F"]], passed=(m["conf_F"] >= 0.99) and (h["conf_F"] <= m["conf_F"] - 0.05)),
        "P5": dict(value=[s1["agree_median"], s1["cka_median"]], passed=(s1["agree_median"] >= 0.95) and (s1["cka_median"] <= 0.80)),
        "P6": dict(value=[s1["hmc_width"][0], s1["map_width"][0]], passed=s1["hmc_width"][0] >= 1.5 * s1["map_width"][0]),
        "P7": dict(value=[accs, fmis], passed=(max(accs) - min(accs) < 0.02) and (max(fmis) / min(fmis) >= 1.5)),
        "P8": dict(value=[e["mi_F"], h["mi_F"]], passed=e["mi_F"] < h["mi_F"]),
        "P9": dict(value=[out["iris"]["ratio"], out["iris"]["map_conf_F"]], passed=(out["iris"]["ratio"] >= 3) and (out["iris"]["map_conf_F"] >= 0.99)),
    }
    for k in P:
        P[k]["passed"] = bool(P[k]["passed"])
    out["predictions"] = P
    json.dump(out, open(f"{R}/summary.json", "w"), indent=1, default=float)
    for k, v_ in P.items():
        print(k, "PASS" if v_["passed"] else "FAIL", v_["value"])
