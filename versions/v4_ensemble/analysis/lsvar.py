"""Narrower label-shift adjustments: which part of the shift to apply."""
import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from decide import ef1_decide
from calib import crossfit_iso
from stack import oof_fampost, protect, y, fam_tr
from model import CLASSES
import labelshift2
K = len(CLASSES); ci = {c: i for i, c in enumerate(CLASSES)}
Pf = oof_fampost()
iso = {m: crossfit_iso(np.load(f'artifacts/oof_{m}.npy'), y) for m in ['lgb2', 'lgb3', 'et1', 'nn1']}
cand = protect(0.4 * Pf + 0.6 * (iso['lgb2'] + iso['lgb3'] + iso['et1'] + iso['nn1']) / 4, fam_tr)
adj = lambda P, w: (P * w) / (P * w).sum(1, keepdims=True)
full = labelshift2.weights(2000)
def only(classes):
    w = np.ones(K)
    for c in classes: w[ci[c]] = full[ci[c]]
    return w
SIG = ['rescue_assist', 'drifting_breakdown', 'going_dark', 'mpa_fishing', 'unlicensed_fishing', 'catch_transshipment', 'gps_spoofing', 'identity_swap']
V = {'none': np.ones(K), 'full': full, 'rescue only': only(['rescue_assist']), 'rescue+drift': only(['rescue_assist', 'drifting_breakdown']),
     'signature classes': only(SIG), 'up-weights only': np.maximum(full, 1)}
T = {'none': np.ones(K), 'n0=2000': full, 'n0=500': labelshift2.weights(500)}
base = {t: ef1_decide(cand, w=T[t][y]) for t in T}
for v, wv in V.items():
    r = {}
    for t, wt in T.items():
        pred = ef1_decide(adj(cand, wv), w=wt[y])
        r[t] = round(f1_score(y, pred, labels=np.arange(K), average='macro', sample_weight=wt[y], zero_division=0), 4)
        if t == 'n0=2000':
            r['moved'] = int((pred != base[t]).sum())
    print(f'{v:18s}', r, flush=True)
