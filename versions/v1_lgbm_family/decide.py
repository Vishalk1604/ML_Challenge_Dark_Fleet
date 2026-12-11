"""Macro-F1 decision rules: class weights for argmax(P*w)."""
import numpy as np
from sklearn.metrics import f1_score


def macro_f1(y, pred, K):
    return f1_score(y, pred, average='macro', labels=np.arange(K))


def fit_weights(P, y, iters=3, grid=None, init=None):
    K = P.shape[1]
    w = np.ones(K) if init is None else init.copy()
    grid = grid if grid is not None else np.exp(np.linspace(np.log(0.2), np.log(8), 41))
    best = macro_f1(y, (P * w).argmax(1), K)
    for it in range(iters):
        for k in range(K):
            cur = w[k]
            scores = []
            for g in grid:
                w[k] = g
                scores.append(macro_f1(y, (P * w).argmax(1), K))
            j = int(np.argmax(scores))
            if scores[j] > best:
                best = scores[j]; w[k] = grid[j]
            else:
                w[k] = cur
    return w, best


def expected_f1_weights(P, iters=3, grid=None):
    """Optimise weights for expected macro-F1 under the model's own probabilities (no labels)."""
    K = P.shape[1]
    w = np.ones(K)
    grid = grid if grid is not None else np.exp(np.linspace(np.log(0.2), np.log(8), 41))

    def ef1(pred):
        f = []
        for k in range(K):
            m = pred == k
            tp = P[m, k].sum(); fp = m.sum() - tp; fn = P[~m, k].sum()
            f.append(2 * tp / max(2 * tp + fp + fn, 1e-9))
        return np.mean(f)
    best = ef1((P * w).argmax(1))
    for it in range(iters):
        for k in range(K):
            cur = w[k]; scores = []
            for g in grid:
                w[k] = g; scores.append(ef1((P * w).argmax(1)))
            j = int(np.argmax(scores))
            if scores[j] > best:
                best = scores[j]; w[k] = grid[j]
            else:
                w[k] = cur
    return w, best


def em_priors(P, train_prior, iters=100, tol=1e-6):
    """Saerens et al. EM prior adjustment. P: posteriors under train prior."""
    pi = train_prior.copy()
    for _ in range(iters):
        Q = P * (pi / train_prior)
        Q /= Q.sum(1, keepdims=True)
        new = Q.mean(0)
        if np.abs(new - pi).max() < tol:
            pi = new; break
        pi = new
    return pi, Q


def ef1_decide(P, iters=15, seed=0, w=None):
    """Per-ship coordinate ascent on sum_k TP_k/(n_pred_k + n_true_k) using probabilities only."""
    P = np.asarray(P, dtype=float)
    n, k = P.shape
    w = np.ones(n) if w is None else np.asarray(w, dtype=float)
    choice = P.argmax(1)
    den = w @ P + np.bincount(choice, weights=w, minlength=k)
    tp = np.bincount(choice, weights=w * P[np.arange(n), choice], minlength=k)
    rng = np.random.default_rng(seed)
    for _ in range(iters):
        moved = 0
        for i in rng.permutation(n):
            k0 = choice[i]; wi = w[i]; pi = P[i]
            den[k0] -= wi; tp[k0] -= wi * pi[k0]
            gain = (pi - tp / den) / (den + wi)
            k1 = int(gain.argmax())
            if gain[k1] <= gain[k0] + 1e-12:
                k1 = k0
            den[k1] += wi; tp[k1] += wi * pi[k1]
            choice[i] = k1
            moved += int(k1 != k0)
        if not moved:
            break
    return choice


def temp_scale(P, T):
    L = np.log(np.clip(P, 1e-12, 1)) / T
    L -= L.max(1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(1, keepdims=True)


def ef1_value(P, choice):
    """Expected macro-F1 (ratio-of-expectations) of a labelling under probabilities P."""
    n, k = P.shape
    tp = np.bincount(choice, weights=P[np.arange(n), choice], minlength=k)
    den = P.sum(0) + np.bincount(choice, minlength=k)
    return float(np.mean(2 * tp / np.maximum(den, 1e-9)))


def ef1_best(P, seeds=(0, 1, 2, 3, 4), iters=25):
    """Run the coordinate ascent from several random orders and keep the labelling with the highest expected macro-F1."""
    best, best_v = None, -1
    for s in seeds:
        c = ef1_decide(P, iters=iters, seed=s)
        v = ef1_value(P, c)
        if v > best_v:
            best, best_v = c, v
    return best, best_v
