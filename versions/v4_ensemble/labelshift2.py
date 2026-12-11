"""Label shift (class priors differ between seas, behaviour given class does not).
Estimate Bay of Bengal class priors from family frequencies (regularised least squares on the
family-given-class matrix), then build a validation that reweights training ships by w(class)."""
import sys
import numpy as np, pandas as pd
from scipy.optimize import nnls
from stack import FAM, y, fam_tr
from model import CLASSES
K = len(CLASSES)
fams = sorted(set(FAM.fam))
fi = {f: i for i, f in enumerate(fams)}
ftr = np.array([fi[f] for f in fam_tr])
C = np.zeros((len(fams), K))
np.add.at(C, (ftr, y), 1)
pi_tr = C.sum(0) / C.sum()
C = C / C.sum(0, keepdims=True)                      # P(family | class), assumed equal in both seas
bb = FAM[FAM.split.isin(['test', 'unlabelled'])].fam
q = bb.map(fi).value_counts().reindex(range(len(fams)), fill_value=0).values / len(bb)


def estimate(n0, N=len(bb)):
    # minimise N * sum_f (C pi - q)^2 / q_f  +  n0 * sum_y (pi_y - pi_tr_y)^2 / pi_tr_y,  pi >= 0, sum pi = 1
    sq = np.sqrt(np.maximum(q, 0.5 / N))
    A = [np.sqrt(N) * C / sq[:, None], np.sqrt(n0) * np.diag(1 / np.sqrt(pi_tr)), 1e4 * np.ones((1, K))]
    b = [np.sqrt(N) * q / sq, np.sqrt(n0) * np.sqrt(pi_tr), [1e4]]
    pi, _ = nnls(np.vstack(A), np.concatenate(b))
    return pi / pi.sum()


def weights(n0=2000):
    return estimate(n0) / pi_tr


if __name__ == '__main__':
    out = {'train_share_%': (100 * pi_tr).round(2)}
    for n0 in [500, 2000, 8000]:
        out[f'w n0={n0}'] = weights(n0).round(2)
    print(pd.DataFrame(out, index=CLASSES).to_string())
    pi = estimate(2000)
    fit = pd.DataFrame({'bb_share_%': 100 * q, 'fit_%': 100 * C @ pi, 'no_shift_%': 100 * C @ pi_tr}, index=fams).round(2)
    print(fit.to_string())
