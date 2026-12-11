"""Does the sequence-only network (nn3) help? 5 vs 6 models, w 0.8/0.9, rescue x3.78."""
import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np
from sklearn.metrics import f1_score
from decide import ef1_decide
from calib import crossfit_iso
from stack import oof_fampost, protect, y, fam_tr
from model import CLASSES
import labelshift2
K = len(CLASSES); R = CLASSES.index('rescue_assist')
Pf = oof_fampost()
iso = {m: crossfit_iso(np.load(f'artifacts/oof_{m}.npy'), y) for m in ['lgb2', 'lgb3', 'et1', 'nn1', 'nn2', 'nn3']}
ll = lambda P: -np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1)).mean()
print('nn3 alone log-loss %.4f' % ll(iso['nn3']))
sets = {'5 models': ['lgb2', 'lgb3', 'et1', 'nn1', 'nn2'], '6 models': ['lgb2', 'lgb3', 'et1', 'nn1', 'nn2', 'nn3']}
truths = {'none': np.ones(K), 'shift n0=2000': labelshift2.weights(2000), 'shift n0=500': labelshift2.weights(500)}
wr = np.ones(K); wr[R] = 3.78
for s, ms in sets.items():
    Pm = sum(iso[m] for m in ms) / len(ms)
    print(f'{s} log-loss {ll(Pm):.4f}', flush=True)
    for w in ([0.8, 0.9] if s == '6 models' else [0.8]):
        P = protect((1 - w) * Pf + w * Pm, fam_tr) * wr; P /= P.sum(1, keepdims=True)
        print(f'  w={w}', {t: round(f1_score(y, ef1_decide(P, w=wt[y]), labels=np.arange(K), average='macro', sample_weight=wt[y], zero_division=0), 4) for t, wt in truths.items()}, flush=True)
