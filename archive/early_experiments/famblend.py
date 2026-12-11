"""Family posterior (smoothed label mix per signature family) blended with tree probabilities, then expected-F1 decisions."""
import sys; sys.path.insert(0, 'mine')
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from decide import macro_f1, ef1_decide, temp_scale
from model import CLASSES
K = len(CLASSES)
fam_all = pd.read_parquet('artifacts/v0_family.parquet')
X = pd.read_parquet('artifacts/X_train.parquet', columns=['arch'])
ids = X.index
y = np.load('artifacts/y_train.npy')
fam = fam_all.family.reindex(ids).values
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
PROTECT = [('identity_swap', 'dimension_jump'), ('gps_spoofing', 'double_jump'), ('rescue_assist', 'tow')]


def fam_post(fam_fit, y_fit, fam_q, a=0.5):
    t = pd.crosstab(pd.Series(fam_fit, name='f'), pd.Series(y_fit, name='y')).reindex(columns=range(K), fill_value=0).astype(float)
    prior = np.bincount(y_fit, minlength=K) / len(y_fit)
    post = (t + a * prior).div(t.sum(axis=1) + a, axis=0)
    P = post.reindex(pd.Index(fam_q)).to_numpy().copy()
    miss = np.isnan(P[:, 0]); P[miss] = prior
    return P


def oof_fampost(a=0.5):
    P = np.zeros((len(y), K))
    for tr, va in FOLDS:
        P[va] = fam_post(fam[tr], y[tr], fam[va], a)
    return P


def combine(Pf, Pt, w, fam_q, protect=0.15):
    P = (1 - w) * Pf + w * Pt
    if protect is not None:
        for c, g in PROTECT:
            P[fam_q != g, CLASSES.index(c)] *= protect
    return P / P.sum(1, keepdims=True)


if __name__ == '__main__':
    Pf = oof_fampost()
    print('family posterior only: argmax', round(macro_f1(y, Pf.argmax(1), K), 4), 'ef1', round(macro_f1(y, ef1_decide(Pf), K), 4), flush=True)
    v0core = pd.read_parquet('archive/v0_baseline_workspace/runs/04_core.parquet').reindex(ids)[CLASSES].to_numpy()
    for name in sys.argv[1:] + ['v0core']:
        Pt = v0core if name == 'v0core' else np.load(f'artifacts/oof_{name}.npy')
        for w in [0.1, 0.25, 0.4]:
            for pr in [None, 0.15]:
                P = combine(Pf, Pt, w, fam, pr)
                print(name, 'w', w, 'protect', pr, 'ef1', round(macro_f1(y, ef1_decide(P), K), 4), flush=True)
