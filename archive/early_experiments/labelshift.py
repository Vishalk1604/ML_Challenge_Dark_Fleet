"""Family-level EM estimate of Bay of Bengal class priors (label-shift view), own implementation."""
import sys; sys.path.insert(0, 'mine')
import numpy as np, pandas as pd
from stack import FAM, y, fam_tr
from model import CLASSES
K = len(CLASSES)


def bb_prior_ratio(iters=500, smooth=0.5):
    fams = sorted(set(FAM.fam))
    ct = pd.crosstab(pd.Series(fam_tr, name='f'), pd.Series(y, name='y')).reindex(index=fams, columns=range(K), fill_value=0).astype(float) + 0.05
    pi_tr = ct.sum(0) / ct.values.sum()
    p_f_given_c = (ct / ct.sum(0)).values                       # [F, K]
    n_te = FAM[FAM.split.isin(['test', 'unlabelled'])].fam.value_counts().reindex(fams, fill_value=0).values + smooth
    pi = pi_tr.values.copy()
    for _ in range(iters):
        post = p_f_given_c * pi
        post /= post.sum(1, keepdims=True)
        new = (n_te[:, None] * post).sum(0) / n_te.sum()
        if np.abs(new - pi).max() < 1e-10:
            break
        pi = new
    return pd.Series(pi / pi_tr.values, index=CLASSES)


if __name__ == '__main__':
    r = bb_prior_ratio()
    print(r.round(2).sort_values().to_string())
