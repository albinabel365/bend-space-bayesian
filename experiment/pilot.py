"""Pilot (data seed 0): mechanics only -- gradient check, MAP train acc, HMC acceptance, R-hat, timing."""
import os, time
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
import bnn_core as B

H, SIG = 3, 1.0
X, y = B.make_showers(600, 0); Xs = B.std(X)
print("positive fraction", y.mean())
rng = np.random.default_rng(0); th = rng.normal(size=B.n_params(H))
U, g = B.U_and_grad(th, Xs, y, H, SIG)
num = np.array([(B.U_and_grad(th + 1e-6 * e, Xs, y, H, SIG)[0] - B.U_and_grad(th - 1e-6 * e, Xs, y, H, SIG)[0]) / 2e-6 for e in np.eye(len(th))])
print("grad check max abs diff", np.abs(num - g).max())
t = time.time(); [B.U_and_grad(th, Xs, y, H, SIG) for _ in range(1000)]; print("us/grad", (time.time() - t) * 1e3)

def fit(s): return B.train_map(Xs, y, H, SIG, s)
def chain(a):
    th0, s = a
    t = time.time(); S, acc, eps = B.hmc_chain(Xs, y, H, SIG, th0, s, warmup=600, keep=1600, thin=16)
    return S, acc, eps, time.time() - t
if __name__ == "__main__":
    t = time.time()
    with Pool(10) as p: maps = p.map(fit, range(10))
    print("map time", time.time() - t)
    for th, U in maps:
        f = B.forward(th, Xs, H)[0]; print(f"U={U:.1f} train acc={((f>0)==y).mean():.3f}")
    order = np.argsort([U for _, U in maps])
    with Pool(8) as p: res = p.map(chain, [(maps[i][0], 500 + k) for k, i in enumerate(order[:8])])
    for S, acc, eps, tt in res: print(f"acc={acc:.2f} eps={eps:.4f} time={tt:.0f}s n={len(S)}")
    G = np.stack(np.meshgrid(np.linspace(0, 6, 7), np.linspace(0, 6, 7)), -1).reshape(-1, 2)
    P = np.array([B.sigmoid(B.logits_many(S, B.std(G), H)) for S, *_ in res])  # (C,S,N)
    rh = [B.split_rhat(P[:, :, j]) for j in range(P.shape[2])]
    print("Rhat median/max", np.median(rh), np.max(rh))
