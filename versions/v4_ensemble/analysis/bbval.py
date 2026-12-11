"""Validation reweighted to the Bay of Bengal family mix (covariate shift at family level)."""
import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from decide import ef1_decide
from calib import crossfit_iso
from stack import oof_fampost, protect, FAM, y, fam_tr
from model import CLASSES
K = len(CLASSES)
cnt_tr = pd.Series(fam_tr).value_counts() / len(fam_tr)
te = FAM[FAM.split == 'test'].fam
cnt_te = te.value_counts() / len(te)
W = pd.Series(fam_tr).map((cnt_te / cnt_tr).fillna(1.0)).values


def evaluate(P):
    plain = f1_score(y, ef1_decide(P), labels=np.arange(K), average='macro', zero_division=0)
    bb = f1_score(y, ef1_decide(P, w=W), labels=np.arange(K), average='macro', sample_weight=W, zero_division=0)
    return round(plain, 4), round(bb, 4)


if __name__ == '__main__':
    Pf = oof_fampost()
    print('family only', evaluate(protect(Pf, fam_tr)), flush=True)
    models = sys.argv[1:]
    Pm = sum(crossfit_iso(np.load(f'artifacts/oof_{m}.npy'), y) for m in models) / len(models)
    for w in [0.3, 0.5, 0.7, 1.0]:
        print(models, 'w', w, '(plain, BB-weighted):', evaluate(protect((1 - w) * Pf + w * Pm, fam_tr)), flush=True)
