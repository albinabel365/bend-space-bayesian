"""Main run (pre-registered in PROTOCOL.md). Saves posterior samples to results/."""
import os, time, json
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
from sklearn.datasets import load_iris
import bnn_core as B

OUT = "results"
os.makedirs(OUT, exist_ok=True)


def datasets():
    X, y = B.make_showers(600, 11); Xt, yt = B.make_showers(2000, 12)
    iris = load_iris(); m = iris.target > 0
    Xi = iris.data[m][:, 2:4]; yi = (iris.target[m] == 2).astype(float)
    mu, sd = Xi.mean(0), Xi.std(0)
    return dict(shower=(B.std(X), y, B.std(Xt), yt, X, Xt),
                iris=((Xi - mu) / sd, yi, None, None, Xi, mu, sd))


# configurations: name -> (dataset, H, sigma)
CONFIGS = {"s1": ("shower", 3, 1.0), "s05": ("shower", 3, 0.5), "s2": ("shower", 3, 2.0),
           "w16": ("shower", 16, 1.0), "iris": ("iris", 3, 1.0)}


def _map(a):
    name, seed = a
    ds, H, sig = CONFIGS[name]; d = datasets()[ds]
    th, U = B.train_map(d[0], d[1], H, sig, seed)
    return name, seed, th, U


def _hmc(a):
    name, th0, seed = a
    ds, H, sig = CONFIGS[name]; d = datasets()[ds]
    t = time.time()
    S, acc, eps = B.hmc_chain(d[0], d[1], H, sig, th0, seed)
    return name, S, acc, eps, time.time() - t


def _vi(a):
    mu0, seed = a
    d = datasets()["shower"]
    mu, sd, loss = B.mfvi(d[0], d[1], 3, 1.0, mu0, seed)
    return mu, sd, loss


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(n, s) for n in CONFIGS for s in range(100, 110)]
    with Pool(11) as p:
        maps = p.map(_map, jobs)
    print(f"MAP fits done {time.time()-t0:.0f}s", flush=True)
    bym = {n: sorted([(U, th) for (m, s, th, U) in maps if m == n], key=lambda r: r[0]) for n in CONFIGS}
    for n in CONFIGS:
        np.savez(f"{OUT}/map_{n}.npz", TH=np.array([th for U, th in bym[n]]), U=np.array([U for U, th in bym[n]]))
        print(n, "MAP losses", np.round([U for U, _ in bym[n]], 1), flush=True)

    hjobs = [(n, bym[n][k][1], 1000 + 10 * i + k) for i, n in enumerate(CONFIGS) for k in range(8)]
    vjobs = [(bym["s1"][k][1], 2000 + k) for k in range(5)]
    with Pool(11) as p:
        vres = p.map_async(_vi, vjobs)
        hres = p.map(_hmc, hjobs)
        vres = vres.get()
    diag = {}
    for n in CONFIGS:
        rs = [r for r in hres if r[0] == n]
        S = np.stack([r[1] for r in rs])          # (C, 250, P)
        np.save(f"{OUT}/hmc_{n}.npy", S)
        diag[n] = dict(acc=[r[2] for r in rs], eps=[r[3] for r in rs], secs=[r[4] for r in rs])
        print(n, "HMC acc", np.round(diag[n]["acc"], 2), "secs", np.round(diag[n]["secs"]), flush=True)
    best = min(vres, key=lambda r: r[2])
    np.savez(f"{OUT}/mfvi_s1.npz", mu=best[0], sd=best[1], losses=np.array([r[2] for r in vres]))
    print("MFVI final -ELBO per restart", np.round([r[2] for r in vres], 1))
    json.dump(diag, open(f"{OUT}/hmc_diag.json", "w"), indent=1)
    print(f"total {time.time()-t0:.0f}s")
