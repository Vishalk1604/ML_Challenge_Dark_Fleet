"""Final blend choice: model quality (calibrated log-loss) + decisions under the label-shift validation."""
import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from decide import ef1_decide
from calib import crossfit_iso
from stack import oof_fampost, protect, y, fam_tr
from model import CLASSES
import labelshift2
K = len(CLASSES); R = CLASSES.index('rescue_assist')
names = sys.argv[1:]
Pf = oof_fampost()
iso = {m: crossfit_iso(np.load(f'artifacts/oof_{m}.npy'), y) for m in names}
ll = lambda P: -np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1)).mean()
for m in names:
    print(f'{m:5s} calibrated log-loss {ll(iso[m]):.4f}')
tab = [m for m in names if not m.startswith('nn')]; nns = [m for m in names if m.startswith('nn')]
T_ = sum(iso[m] for m in tab) / len(tab); N_ = sum(iso[m] for m in nns) / len(nns)
sets = {'all equal': sum(iso[m] for m in names) / len(names), 'tab/nn 50:50': 0.5 * T_ + 0.5 * N_}
for s, P in sets.items():
    print(f'{s:13s} log-loss {ll(P):.4f}  (tab {ll(T_):.4f}, nn {ll(N_):.4f})', flush=True)
truths = {'none': np.ones(K), 'shift n0=2000': labelshift2.weights(2000), 'shift n0=500': labelshift2.weights(500)}
for s, Pm in sets.items():
    for w in [0.7, 0.8, 0.9]:
        for r in [3.78, 5.13]:
            wr = np.ones(K); wr[R] = r
            P = protect((1 - w) * Pf + w * Pm, fam_tr) * wr; P /= P.sum(1, keepdims=True)
            res = {t: round(f1_score(y, ef1_decide(P, w=wt[y]), labels=np.arange(K), average='macro', sample_weight=wt[y], zero_division=0), 4) for t, wt in truths.items()}
            print(f'{s:13s} w={w} rescue x{r}', res, flush=True)
