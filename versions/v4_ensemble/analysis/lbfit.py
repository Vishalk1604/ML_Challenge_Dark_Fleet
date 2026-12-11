"""Fit shift strength to the solution's own public scores (differences vs v2_tabular_ensemble); the v0 baseline is held out as a check."""
import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np, pandas as pd
from lbmodel import P0, PRED, FILES, exp_f1, K, CLASSES
import labelshift2
R = CLASSES.index('rescue_assist')
OWN = ['v1_lgbm_family', 'v1_probe_physics_rules', 'v3_label_shift']
pub = {f: FILES[f] - FILES['v2_tabular_ensemble'] for f in FILES}
L = np.log(labelshift2.weights(500))
def diffs(w):
    P = P0 * w; P /= P.sum(1, keepdims=True)
    base = exp_f1(P, PRED['v2_tabular_ensemble']).mean()
    return {f: exp_f1(P, PRED[f]).mean() - base for f in FILES}
rows = []
for a in [1.0, 1.5, 2.0, 2.5, 3.0]:
    for rb in [1.0, 1.5, 2.0, 3.0]:
        w = np.exp(a * L); w[R] *= rb
        d = diffs(w)
        sse = sum((d[f] - pub[f]) ** 2 for f in OWN if f != 'v1_probe_physics_rules') + ((d['v1_probe_physics_rules'] - pub['v1_probe_physics_rules']) / 3) ** 2
        rows.append(dict(alpha=a, rescue_x=rb, w_rescue=round(w[R], 1), v1=d['v1_lgbm_family'], probe=d['v1_probe_physics_rules'], ls_v3=d['v3_label_shift'], v0_heldout=d['v0_baseline'], err=np.sqrt(sse)))
T = pd.DataFrame(rows).sort_values('err')
print('public:', {k: round(v, 4) for k, v in pub.items()})
print(T.round(4).head(10).to_string(index=False))
