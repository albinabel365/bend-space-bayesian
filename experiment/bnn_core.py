"""Core of the two-tap shower experiment: data, a tiny ReLU net, MAP, HMC, mean-field VI, metrics.

Plain NumPy with hand-written gradients (the nets have 13 parameters; PyTorch overhead would dominate).
"""
import numpy as np

HOT, COLD = 60.0, 15.0
HOLE_C = np.array([3.8, 3.2])      # (h, c) centre of the soaked-logbook hole
HOLE_R = 1.2


# ----------------------------------------------------------------------------- data
def temperature(h, c):
    return (HOT * h + COLD * c) / np.maximum(h + c, 1e-9)


def true_nice(h, c, lo=35.0, hi=43.0, fmin=4.0):
    T = temperature(h, c)
    return ((T >= lo) & (T <= hi) & (h + c >= fmin)).astype(float)


def make_showers(n, seed, hole=True):
    rng = np.random.default_rng(seed)
    out = []
    while sum(len(o) for o in out) < n:
        X = rng.uniform(0, 6, size=(4 * n, 2))
        if hole:
            X = X[np.linalg.norm(X - HOLE_C, axis=1) > HOLE_R]
        out.append(X)
    X = np.concatenate(out)[:n]
    lo = 35 + rng.normal(0, 1, n)
    hi = 43 + rng.normal(0, 1, n)
    fm = 4 + rng.normal(0, 0.3, n)
    y = true_nice(X[:, 0], X[:, 1], lo, hi, fm)
    return X, y


def std(X):
    return X / 3.0 - 1.0


# ----------------------------------------------------------------------------- network
def n_params(H):
    return 2 * H + H + H + 1


def unpack(th, H, D=2):
    i = 0
    W1 = th[..., i:i + H * D].reshape(th.shape[:-1] + (H, D)); i += H * D
    b1 = th[..., i:i + H]; i += H
    v = th[..., i:i + H]; i += H
    b2 = th[..., i]
    return W1, b1, v, b2


def init_params(H, rng, D=2):
    W1 = rng.normal(0, np.sqrt(2.0 / D), (H, D))
    b1 = np.full(H, 0.1)
    v = rng.normal(0, np.sqrt(1.0 / H), H)
    return np.concatenate([W1.ravel(), b1, v, [0.0]])


def forward(th, X, H):
    W1, b1, v, b2 = unpack(th, H, X.shape[1])
    z = X @ W1.T + b1
    a = np.maximum(z, 0)
    return a @ v + b2, z, a


def softplus(f):
    return np.logaddexp(0, f)


def sigmoid(f):
    return 0.5 * (1 + np.tanh(0.5 * f))


def U_and_grad(th, X, y, H, sigma):
    """Negative log posterior (up to a constant) and its gradient."""
    f, z, a = forward(th, X, H)
    nll = np.sum(softplus(f) - y * f)
    g = sigmoid(f) - y
    W1, b1, v, b2 = unpack(th, H, X.shape[1])
    dv = a.T @ g
    db2 = g.sum()
    dz = (g[:, None] * v[None, :]) * (z > 0)
    dW1 = dz.T @ X
    db1 = dz.sum(0)
    grad = np.concatenate([dW1.ravel(), db1, dv, [db2]])
    U = nll + 0.5 * np.sum(th ** 2) / sigma ** 2
    return U, grad + th / sigma ** 2


# ----------------------------------------------------------------------------- MAP / ensemble
def train_map(X, y, H, sigma, seed, steps=6000, lr=0.01):
    rng = np.random.default_rng(seed)
    th = init_params(H, rng, X.shape[1])
    m = np.zeros_like(th); s = np.zeros_like(th)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        U, g = U_and_grad(th, X, y, H, sigma)
        m = b1 * m + (1 - b1) * g
        s = b2 * s + (1 - b2) * g * g
        th = th - lr * (m / (1 - b1 ** t)) / (np.sqrt(s / (1 - b2 ** t)) + eps)
    U, _ = U_and_grad(th, X, y, H, sigma)
    return th, U


# ----------------------------------------------------------------------------- HMC
def hmc_chain(X, y, H, sigma, th0, seed, warmup=1500, keep=4000, thin=16, Lmin=16, Lmax=48,
              target=0.8):
    rng = np.random.default_rng(seed)
    th = th0.copy()
    P = len(th)
    U, g = U_and_grad(th, X, y, H, sigma)
    minv = np.ones(P)                 # inverse mass (= variance estimate)
    # dual averaging state
    def da_reset(eps0):
        return dict(mu=np.log(10 * eps0), Hbar=0.0, logeps=np.log(eps0), logeps_bar=0.0, t=0)
    eps = 0.01
    da = da_reset(eps)
    win_lo, win_hi = 300, 1200
    win = []
    samples, accs = [], []
    total = warmup + keep
    for it in range(total):
        L = rng.integers(Lmin, Lmax + 1)
        p = rng.normal(size=P) / np.sqrt(minv)
        K0 = 0.5 * np.sum(minv * p * p)
        thn, gn, Un = th.copy(), g.copy(), U
        pn = p - 0.5 * eps * gn
        ok = True
        for l in range(L):
            thn = thn + eps * minv * pn
            Un, gn = U_and_grad(thn, X, y, H, sigma)
            if not np.isfinite(Un):
                ok = False; break
            if l < L - 1:
                pn = pn - eps * gn
        if ok:
            pn = pn - 0.5 * eps * gn
            K1 = 0.5 * np.sum(minv * pn * pn)
            logacc = (U + K0) - (Un + K1)
            acc = float(np.exp(min(0.0, logacc))) if np.isfinite(logacc) else 0.0
        else:
            acc = 0.0
        if rng.uniform() < acc:
            th, U, g = thn, Un, gn
        if it < warmup:
            da["t"] += 1
            t = da["t"]
            da["Hbar"] = (1 - 1 / (t + 10)) * da["Hbar"] + (target - acc) / (t + 10)
            da["logeps"] = da["mu"] - np.sqrt(t) / 0.05 * da["Hbar"]
            w = t ** -0.75
            da["logeps_bar"] = w * da["logeps"] + (1 - w) * da["logeps_bar"]
            eps = np.exp(da["logeps"])
            if win_lo <= it < win_hi:
                win.append(th.copy())
            if it == win_hi - 1:
                minv = np.var(np.array(win), axis=0) + 1e-6
                minv = minv / np.mean(minv) * 1.0
                da = da_reset(eps)
            if it == warmup - 1:
                eps = np.exp(da["logeps_bar"])
        else:
            accs.append(acc)
            if (it - warmup) % thin == thin - 1:
                samples.append(th.copy())
    return np.array(samples), float(np.mean(accs)), float(eps)


# ----------------------------------------------------------------------------- mean-field VI
def mfvi(X, y, H, sigma, mu0, seed, steps=15000, lr=0.01, mc=8, s0=0.05):
    rng = np.random.default_rng(seed)
    P = len(mu0)
    mu = mu0.copy()
    rho = np.full(P, np.log(np.expm1(s0)))
    prm = np.concatenate([mu, rho])
    m = np.zeros_like(prm); s = np.zeros_like(prm)
    b1, b2, e8 = 0.9, 0.999, 1e-8
    hist = []
    for t in range(1, steps + 1):
        mu, rho = prm[:P], prm[P:]
        sd = softplus(rho)
        gmu = np.zeros(P); grho = np.zeros(P); enll = 0.0
        for _ in range(mc):
            e = rng.normal(size=P)
            th = mu + sd * e
            # NLL only (prior handled by closed-form KL)
            f, z, a = forward(th, X, H)
            enll += np.sum(softplus(f) - y * f) / mc
            gfull = U_and_grad(th, X, y, H, 1e12)[1]
            gmu += gfull / mc
            grho += gfull * e * sigmoid(rho) / mc
        kl = np.sum(np.log(sigma / sd) + (sd ** 2 + mu ** 2) / (2 * sigma ** 2) - 0.5)
        gmu += mu / sigma ** 2
        grho += (-1 / sd + sd / sigma ** 2) * sigmoid(rho)
        gr = np.concatenate([gmu, grho])
        m = b1 * m + (1 - b1) * gr
        s = b2 * s + (1 - b2) * gr * gr
        prm = prm - lr * (m / (1 - b1 ** t)) / (np.sqrt(s / (1 - b2 ** t)) + e8)
        if t > steps - 500:
            hist.append(enll + kl)
    return prm[:P], softplus(prm[P:]), float(np.mean(hist))


# ----------------------------------------------------------------------------- predictions & metrics
def logits_many(TH, X, H, chunk=200):
    """TH: (S, P), X: (N, D) -> logits (S, N)."""
    out = np.empty((TH.shape[0], X.shape[0]))
    for i in range(0, TH.shape[0], chunk):
        W1, b1, v, b2 = unpack(TH[i:i + chunk], H, X.shape[1])
        z = np.einsum("nd,shd->snh", X, W1) + b1[:, None, :]
        out[i:i + chunk] = np.einsum("snh,sh->sn", np.maximum(z, 0), v) + b2[:, None]
    return out


def ent(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def summarise(TH, X, H, chunk=100):
    """Return BMA prob, MI, vote fraction for each point in X (streaming over samples)."""
    S = TH.shape[0]
    pbar = np.zeros(X.shape[0]); eh = np.zeros(X.shape[0]); vote = np.zeros(X.shape[0])
    for i in range(0, S, chunk):
        p = sigmoid(logits_many(TH[i:i + chunk], X, H))
        pbar += p.sum(0); eh += ent(p).sum(0); vote += (p > 0.5).sum(0)
    pbar /= S; eh /= S; vote /= S
    return pbar, ent(pbar) - eh, vote


def hidden(th, X, H):
    return forward(th, X, H)[2]


def linear_cka(A, B):
    A = A - A.mean(0); B = B - B.mean(0)
    num = np.linalg.norm(B.T @ A) ** 2
    den = np.linalg.norm(A.T @ A) * np.linalg.norm(B.T @ B)
    return num / den if den > 0 else np.nan


def split_rhat(chains):
    """chains: (C, N) for one scalar -> split R-hat."""
    C, N = chains.shape
    h = N // 2
    sp = np.concatenate([chains[:, :h], chains[:, h:2 * h]], 0)
    m = sp.shape[1]
    W = sp.var(1, ddof=1).mean()
    B = m * sp.mean(1).var(ddof=1)
    var = (m - 1) / m * W + B / m
    return np.sqrt(var / W) if W > 0 else 1.0
