"""Validation under label shift: weight training ships by w(class); decisions see the shifted population."""
import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from decide import ef1_decide
from calib import crossfit_iso
from stack import oof_fampost, protect, y, fam_tr
from model import CLASSES
import labelshift2, probe_map
K = len(CLASSES)
X = pd.read_parquet('artifacts/X_train.parquet', columns=['vessel_type', 'near_port_km'])
probe = probe_map.physics_labels(pd.Series(fam_tr, index=X.index), X).map({c: i for i, c in enumerate(CLASSES)}).values
Pf = oof_fampost()
iso = {m: crossfit_iso(np.load(f'artifacts/oof_{m}.npy'), y) for m in ['lgb2', 'lgb3', 'et1', 'nn1']}
v1 = protect(0.5 * Pf + 0.5 * iso['lgb2'], fam_tr)
cand = protect(0.4 * Pf + 0.6 * (iso['lgb2'] + iso['lgb3'] + iso['et1'] + iso['nn1']) / 4, fam_tr)
f1 = lambda pred, sw: round(f1_score(y, pred, labels=np.arange(K), average='macro', sample_weight=sw, zero_division=0), 4)
adj = lambda P, w: (P * w) / (P * w).sum(1, keepdims=True)
print('                     probe(public .2962)  v1(public .3961)  v1+adjust  cand  cand+adjust  cand+half-adjust')
for n0 in [None, 500, 2000, 8000]:
    w = np.ones(K) if n0 is None else labelshift2.weights(n0)
    sw = w[y]
    r = [f1(probe, sw), f1(ef1_decide(v1, w=sw), sw), f1(ef1_decide(adj(v1, w), w=sw), sw),
         f1(ef1_decide(cand, w=sw), sw), f1(ef1_decide(adj(cand, w), w=sw), sw), f1(ef1_decide(adj(cand, np.sqrt(w)), w=sw), sw)]
    print(f'{"no shift" if n0 is None else "n0=" + str(n0):10s}', r, flush=True)
