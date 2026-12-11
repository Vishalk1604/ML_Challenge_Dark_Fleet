"""Cross-fitted per-class isotonic calibration of OOF probabilities, then expected-F1 decisions."""
import sys
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold
from decide import macro_f1, ef1_decide, temp_scale
from model import CLASSES
K = len(CLASSES)


def iso_fit(P, y):
    return [IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip').fit(P[:, k], (y == k).astype(float)) for k in range(K)]


def iso_apply(models, P, floor=1e-4):
    Q = np.column_stack([m.predict(P[:, k]) for k, m in enumerate(models)]) + floor
    return Q / Q.sum(1, keepdims=True)


def crossfit_iso(P, y, n=5, seed=7):
    Q = np.zeros_like(P)
    for a, b in StratifiedKFold(n, shuffle=True, random_state=seed).split(P, y):
        Q[b] = iso_apply(iso_fit(P[a], y[a]), P[b])
    return Q


if __name__ == '__main__':
    y = np.load('artifacts/y_train.npy')
    for n in sys.argv[1:]:
        P = np.load(f'artifacts/oof_{n}.npy')
        Q = crossfit_iso(P, y)
        ll = lambda M: -np.log(np.clip(M[np.arange(len(y)), y], 1e-9, 1)).mean()
        print(n, 'raw ll', round(ll(P), 4), 'ef1', round(macro_f1(y, ef1_decide(P), K), 4), '| iso ll', round(ll(Q), 4), 'ef1', round(macro_f1(y, ef1_decide(Q), K), 4), flush=True)
