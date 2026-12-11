import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np
from bbval import *
from stack import oof_fampost, protect
Pf = oof_fampost()
iso = {m: crossfit_iso(np.load(f'artifacts/oof_{m}.npy'), y) for m in ['lgb2', 'lgb3', 'et1'] + sys.argv[1:]}
tab = (iso['lgb2'] + iso['lgb3'] + iso['et1']) / 3
nns = [iso[m] for m in sys.argv[1:]]
nn = sum(nns) / len(nns)
ll = lambda P: round(-np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1)).mean(), 4)
print('logloss tab', ll(tab), 'nn', ll(nn), 'equal', ll((3 * tab + len(nns) * nn) / (3 + len(nns))), '50/50', ll(0.5 * tab + 0.5 * nn))
for name, Pm in [('tab', tab), ('nn', nn), ('equal', (3 * tab + len(nns) * nn) / (3 + len(nns))), ('50/50', 0.5 * tab + 0.5 * nn)]:
    for w in [0.5, 0.7]:
        print(name, 'w', w, '(plain, BB-weighted):', evaluate(protect((1 - w) * Pf + w * Pm, fam_tr)), flush=True)
