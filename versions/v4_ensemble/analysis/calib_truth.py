"""Which shift strength explains the public scores?  Validate each uploaded procedure under several 'true' shifts."""
import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from decide import ef1_decide
from calib import crossfit_iso
from stack import oof_fampost, protect, y, fam_tr
from model import CLASSES
import labelshift2, probe_map
K = len(CLASSES); R = CLASSES.index('rescue_assist')
X = pd.read_parquet('artifacts/X_train.parquet', columns=['vessel_type', 'near_port_km'])
probe = probe_map.physics_labels(pd.Series(fam_tr, index=X.index), X).map({c: i for i, c in enumerate(CLASSES)}).values
Pf = oof_fampost()
iso = {m: crossfit_iso(np.load(f'artifacts/oof_{m}.npy'), y) for m in ['lgb2', 'lgb3', 'et1', 'nn1']}
tab = (iso['lgb2'] + iso['lgb3'] + iso['et1']) / 3
all4 = (tab * 3 + iso['nn1']) / 4
def adj(P, w):
    P = P * w; return P / P.sum(1, keepdims=True)
wr = np.ones(K); wr[R] = labelshift2.weights(2000)[R]
procs = {'tab_v2 (0.4005)': protect(0.5 * Pf + 0.5 * tab, fam_tr),
         'ls_v3 (0.4322)': adj(protect(0.4 * Pf + 0.6 * all4, fam_tr), wr)}
truths = {}
for n0 in [2000, 500]:
    base = labelshift2.weights(n0)
    for r in [None, 6.0, 9.0]:
        w = base.copy()
        if r: w[R] = r
        truths[f'n0={n0} rescue={w[R]:.1f}'] = w
f1 = lambda pred, sw: f1_score(y, pred, labels=np.arange(K), average='macro', sample_weight=sw, zero_division=0)
print('public: probe 0.2962 | ls_v3 - tab_v2 = +0.0317')
for t, w in truths.items():
    sw = w[y]
    v = {p: f1(ef1_decide(P, w=sw), sw) for p, P in procs.items()}
    a, b = list(v.values())
    print(f'{t:26s} probe {f1(probe, sw):.4f} | tab_v2 {a:.4f} | ls_v3 {b:.4f} | diff {b - a:+.4f}', flush=True)
