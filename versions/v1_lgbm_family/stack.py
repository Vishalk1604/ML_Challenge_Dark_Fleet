"""Decision layer (own): family posterior + model probabilities -> calibrated P -> expected-F1 decisions."""
import sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from decide import macro_f1, ef1_decide
from calib import crossfit_iso
from model import CLASSES
K = len(CLASSES)
y = np.load('artifacts/y_train.npy')
ids = pd.read_parquet('artifacts/X_train.parquet', columns=['arch']).index
FAM = pd.read_parquet('artifacts/families_v1.parquet')
fam_tr = FAM[FAM.split == 'train'].fam.reindex(ids).values
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
PROTECT = {'identity_swap': ['f_dims'], 'gps_spoofing': ['f_spoof', 'f_dims'], 'rescue_assist': ['f_tow', 'f_distress']}


def fam_post(f_fit, y_fit, f_q, a=0.5):
    t = pd.crosstab(pd.Series(f_fit, name='f'), pd.Series(y_fit, name='y')).reindex(columns=range(K), fill_value=0).astype(float)
    prior = np.bincount(y_fit, minlength=K) / len(y_fit)
    post = (t + a * prior).div(t.sum(axis=1) + a, axis=0)
    P = post.reindex(pd.Index(f_q)).to_numpy().copy()
    miss = np.isnan(P[:, 0]); P[miss] = prior
    return P


def oof_fampost(a=0.5):
    P = np.zeros((len(y), K))
    for tr, va in FOLDS:
        P[va] = fam_post(fam_tr[tr], y[tr], fam_tr[va], a)
    return P


def protect(P, fam, factor=0.15):
    P = P.copy()
    for c, gs in PROTECT.items():
        P[~np.isin(fam, gs), CLASSES.index(c)] *= factor
    return P / P.sum(1, keepdims=True)


def stack_feats(fam, Ps):
    cats = sorted(set(FAM.fam))
    oh = (np.asarray(fam)[:, None] == np.array(cats)[None]).astype(float)
    return np.hstack([oh] + [np.log(np.clip(P, 1e-4, 1)) for P in Ps])


def stack_oof(Ps, C=0.05):
    Z = stack_feats(fam_tr, Ps)
    out = np.zeros((len(y), K))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=11).split(Z, y):
        m = LogisticRegression(C=C, max_iter=2000).fit(Z[a], y[a])
        out[b] = m.predict_proba(Z[b])
    return out


def score(P):
    return round(macro_f1(y, ef1_decide(P), K), 4)


if __name__ == '__main__':
    names = sys.argv[1:]
    Pf = oof_fampost()
    print('family only', score(Pf), '| protected', score(protect(Pf, fam_tr)), flush=True)
    Ps = [np.load(f'artifacts/oof_{n}.npy') for n in names]
    Pi = [crossfit_iso(P, y) for P in Ps]
    Pm = sum(Pi) / len(Pi)
    for w in [0.15, 0.3, 0.5]:
        print('blend w', w, score((1 - w) * Pf + w * Pm), '| protected', score(protect((1 - w) * Pf + w * Pm, fam_tr)), flush=True)
    for C in [0.02, 0.1, 0.5]:
        S = stack_oof(Ps, C)
        ll = -np.log(np.clip(S[np.arange(len(y)), y], 1e-9, 1)).mean()
        print('stack C', C, 'll', round(ll, 4), score(S), '| protected', score(protect(S, fam_tr)), flush=True)
