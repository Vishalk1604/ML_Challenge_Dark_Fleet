"""Within-family log-loss of calibrated models vs the family label mix (does any model find within-family signal?)."""
import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np, pandas as pd
from stack import oof_fampost, fam_tr, y
from calib import crossfit_iso
models = sys.argv[1:]
P = {m: crossfit_iso(np.load(f'artifacts/oof_{m}.npy'), y) for m in models}
Pf = oof_fampost()
done = np.ones(len(y), bool)
for m in models:
    done &= np.load(f'artifacts/oof_{m}.npy').sum(1) > 0
ll = lambda Q, idx: -np.log(np.clip(Q[idx, y[idx]], 1e-9, 1)).mean()
rows = []
for f in ['b_trawl', 'b_research', 'b_longline', 'b_anchor', 'b_drift', 'b_drift_f', 'b_transit_cargo', 'b_transit_tanker', 'f_distress', 'f_pair']:
    idx = np.flatnonzero((fam_tr == f) & done)
    r = {'family': f, 'n': len(idx), 'fam_mix': round(ll(Pf, idx), 4)}
    for m in models:
        r[m] = round(ll(P[m], idx), 4)
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))
