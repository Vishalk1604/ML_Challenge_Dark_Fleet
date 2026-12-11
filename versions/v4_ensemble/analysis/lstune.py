"""Re-tune blend weight and model set under the label-shift validation (rescue-only adjustment)."""
import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from decide import ef1_decide
from calib import crossfit_iso
from stack import oof_fampost, protect, y, fam_tr
from model import CLASSES
import labelshift2
K = len(CLASSES); R = CLASSES.index('rescue_assist')
Pf = oof_fampost()
names = sys.argv[1:] or ['lgb2', 'lgb3', 'et1', 'nn1']
iso = {m: crossfit_iso(np.load(f'artifacts/oof_{m}.npy'), y) for m in names}
full = labelshift2.weights(2000)
wr = np.ones(K); wr[R] = full[R]
T = {'none': np.ones(K), 'shift': full}
def score(Pm, w):
    P = protect((1 - w) * Pf + w * Pm, fam_tr)
    P = P * wr; P /= P.sum(1, keepdims=True)
    return {t: round(f1_score(y, ef1_decide(P, w=wt[y]), labels=np.arange(K), average='macro', sample_weight=wt[y], zero_division=0), 4) for t, wt in T.items()}
tab = [m for m in names if not m.startswith('nn')]; nns = [m for m in names if m.startswith('nn')]
sets = {'tab': sum(iso[m] for m in tab) / len(tab), 'all equal': sum(iso[m] for m in names) / len(names)}
if nns:
    sets['nn only'] = sum(iso[m] for m in nns) / len(nns)
    sets['tab/nn 50:50'] = 0.5 * sets['tab'] + 0.5 * sets['nn only']
for sname, Pm in sets.items():
    for w in [0.4, 0.5, 0.6, 0.7, 0.8]:
        print(f'{sname:13s} w={w}', score(Pm, w), flush=True)
