"""Robustness: adjust with w_a, evaluate assuming the true shift is w_b."""
import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from decide import ef1_decide
from calib import crossfit_iso
from stack import oof_fampost, protect, y, fam_tr
from model import CLASSES
import labelshift2
K = len(CLASSES)
Pf = oof_fampost()
iso = {m: crossfit_iso(np.load(f'artifacts/oof_{m}.npy'), y) for m in ['lgb2', 'lgb3', 'et1', 'nn1']}
cand = protect(0.4 * Pf + 0.6 * (iso['lgb2'] + iso['lgb3'] + iso['et1'] + iso['nn1']) / 4, fam_tr)
adj = lambda P, w: (P * w) / (P * w).sum(1, keepdims=True)
W = {'none': np.ones(K), 'n0=500': labelshift2.weights(500), 'n0=2000': labelshift2.weights(2000), 'n0=8000': labelshift2.weights(8000)}
# id-swap share pinned at the 12x the dimension-change signature implies
w12 = W['n0=2000'].copy(); w12[CLASSES.index('identity_swap')] = 12.0; W['n0=2000,id12'] = w12
rows = {}
per = {}
for a in W:
    r = {}
    for b in W:
        sw = W[b][y]
        pred = ef1_decide(adj(cand, W[a]), w=sw)
        r['truth ' + b] = round(f1_score(y, pred, labels=np.arange(K), average='macro', sample_weight=sw, zero_division=0), 4)
        if b == 'n0=2000':
            per['adjust ' + a] = f1_score(y, pred, labels=np.arange(K), average=None, sample_weight=sw, zero_division=0)
    rows['adjust ' + a] = r
    print('adjust', a, r, flush=True)
print(pd.DataFrame(per, index=CLASSES).round(3).T.to_string())
