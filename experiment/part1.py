"""Part 1 (why bend) and Part 2 (Bayesian network) numbers -> results/part1.json."""
import json, itertools
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
import bnn_core as B

X, y = B.make_showers(600, 11); Xt, yt = B.make_showers(2000, 12)
out = {"n_train": len(y), "pos_frac": float(y.mean())}

# --- best single line
lr = LogisticRegression(C=1e4, class_weight="balanced", max_iter=5000).fit(X, y)
out["line"] = dict(acc=float(lr.score(Xt, yt)), bal_acc=float(balanced_accuracy_score(yt, lr.predict(Xt))),
                   coef=lr.coef_.ravel().tolist(), b=float(lr.intercept_[0]),
                   all_no_acc=float(1 - yt.mean()))

# --- perceptron learning rule, as in the talk (start at zero, w += err*x, b += err)
def perceptron(X, t, epochs, order_seed=0):
    w = np.zeros(X.shape[1]); b = 0.0; hist = []; snaps = []
    rng = np.random.default_rng(order_seed)
    for ep in range(epochs):
        mistakes = 0
        for i in rng.permutation(len(t)):
            pred = float(X[i] @ w + b >= 0)
            err = t[i] - pred
            if err != 0:
                w = w + err * X[i]; b += err; mistakes += 1
        hist.append(mistakes); snaps.append((w.copy(), b))
    return w, b, hist, snaps

w, b, hist, snaps = perceptron(X, y, 40)
out["perceptron"] = dict(mistakes=hist, snaps=[(s[0].tolist(), s[1]) for s in snaps])

# --- three questions, each its own perceptron trained on its own (noise-free) targets
q_targets = {
    "too_hot": (B.temperature(X[:, 0], X[:, 1]) > 43).astype(float),
    "too_cold": (B.temperature(X[:, 0], X[:, 1]) < 35).astype(float),
    "enough_water": (X.sum(1) >= 4).astype(float),
}
qs = {}
for k, t in q_targets.items():
    wq, bq, hq, _ = perceptron(X, t, 300)
    qs[k] = dict(w=wq.tolist(), b=bq, last_mistakes=hq[-1], epochs_to_zero=int(np.argmax(np.array(hq) == 0)) + 1 if 0 in hq else None)
out["questions"] = qs

def Q(X):
    return np.stack([(X @ np.array(qs[k]["w"]) + qs[k]["b"] >= 0).astype(float) for k in q_targets], 1)

Z = Q(X); Zt = Q(Xt)
clean = B.true_nice(X[:, 0], X[:, 1])
wf, bf, hf, _ = perceptron(Z, clean, 50)
out["final"] = dict(w=wf.tolist(), b=bf, mistakes=hf[:10],
                    test_acc_noisy=float(((Zt @ wf + bf >= 0) == yt).mean()),
                    test_acc_clean=float(((Zt @ wf + bf >= 0) == B.true_nice(Xt[:, 0], Xt[:, 1])).mean()))
corners = {}
for z in itertools.product([0, 1], repeat=3):
    m = (Z == z).all(1)
    corners[str(z)] = dict(n=int(m.sum()), nice=int(y[m].sum()))
out["corners"] = corners

# --- Part 2: the Bayesian network "why was my shower cold?"
pB, pF = 0.05, 0.40                          # boiler fault, flatmate showered first
pW = {(1, 1): 0.95, (1, 0): 0.95, (0, 1): 0.60, (0, 0): 0.05}   # hot water ran out | B,F
pS = {1: 0.90, 0: 0.10}                      # cold shower | W
joint = {}
for b_, f_, w_, s_ in itertools.product([0, 1], repeat=4):
    p = (pB if b_ else 1 - pB) * (pF if f_ else 1 - pF)
    p *= pW[(b_, f_)] if w_ else 1 - pW[(b_, f_)]
    p *= pS[w_] if s_ else 1 - pS[w_]
    joint[(b_, f_, w_, s_)] = p
def P(cond, given=lambda k: True):
    num = sum(p for k, p in joint.items() if cond(k) and given(k)); den = sum(p for k, p in joint.items() if given(k))
    return num / den
out["bn"] = dict(
    p_B=pB, p_B_given_S=P(lambda k: k[0] == 1, lambda k: k[3] == 1),
    p_B_given_S_F=P(lambda k: k[0] == 1, lambda k: k[3] == 1 and k[1] == 1),
    p_B_given_S_notF=P(lambda k: k[0] == 1, lambda k: k[3] == 1 and k[1] == 0),
    p_F_given_S=P(lambda k: k[1] == 1, lambda k: k[3] == 1),
    p_S=P(lambda k: k[3] == 1),
    n_joint_free=15, n_cpt=1 + 1 + 4 + 2)
json.dump(out, open("results/part1.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "perceptron"}, indent=1))
print("perceptron mistakes", hist)
