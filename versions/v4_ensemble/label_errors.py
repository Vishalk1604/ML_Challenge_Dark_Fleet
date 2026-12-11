"""Suspected wrong training labels -> runs/label_errors/suspected_label_errors.csv
python versions/v4_ensemble/label_errors.py
"""
import os
import sys
import numpy as np, pandas as pd
from calib import crossfit_iso
from stack import y, ids, fam_tr
from model import CLASSES
C = np.array(CLASSES)
lab = pd.Series(C[y], index=ids)
X = pd.read_parquet('artifacts/X_train.parquet', columns=['partner_id', 'partner_cnt'])
fam = pd.Series(fam_tr, index=ids)
rows = []
# 1. label contradicts a high-purity signature family
PURE = {'f_spoof': 'gps_spoofing', 'f_dims': 'identity_swap', 'f_catch': 'catch_transshipment', 'f_fuel': 'fuel_transfer',
        'f_dark': 'going_dark', 'f_mpa': 'mpa_fishing', 'f_sanction': 'sanctions_tanker'}
for f, c in PURE.items():
    m = (fam == f) & (lab != c)
    for s in ids[m.values]:
        rows.append((s, lab[s], c, f'in signature family {f} ({c})'))
# 2. meeting pair with disagreeing pair-label
PAIR = {'fuel_transfer', 'catch_transshipment', 'rescue_assist', 'identity_swap'}
pid = X.partner_id.reindex(ids)
mutual = pid.notna() & pid.isin(ids) & (pid.map(pid) == pd.Series(ids, index=ids)) & (X.partner_cnt.reindex(ids) >= 3)
for s in ids[mutual.values]:
    a, b = lab[s], lab[pid[s]]
    if a != b and (b in PAIR) and a not in PAIR:
        rows.append((s, a, b, f'mutual meeting partner {pid[s]} labelled {b}'))
# 3. given label very unlikely under the calibrated ensemble
P = sum(crossfit_iso(np.load(f'artifacts/oof_{m}.npy'), y) for m in ['lgb2', 'lgb3', 'et1']) / 3
pg = P[np.arange(len(y)), y]
alt = P.argmax(1)
for i in np.flatnonzero((pg < 0.01) & (P[np.arange(len(y)), alt] > 0.5)):
    rows.append((ids[i], C[y[i]], C[alt[i]], f'model: p(given)={pg[i]:.3f}, p({C[alt[i]]})={P[i, alt[i]]:.2f}'))
# 4. label-file order: train_labels.csv lists both ships of a pair event on consecutive rows; an unpaired
#    pair-class row whose neighbour carries a look-alike label points to a flipped neighbour label
CONF = {'fuel_transfer': {'rendezvous_wait', 'drifting_breakdown', 'at_anchor'}, 'catch_transshipment': {'trawling', 'going_dark'},
        'rescue_assist': {'drifting_breakdown'}, 'identity_swap': {'cargo_transit', 'tanker_transit', 'gps_spoofing'}}
tl = pd.read_csv('data/train_labels.csv'); L, LI = tl.label.values, tl.ship_id.values
order_rows = []
for k in range(len(L)):
    c = L[k]
    if c in CONF and not ((k > 0 and L[k - 1] == c) or (k < len(L) - 1 and L[k + 1] == c)):
        cand = [j for j in (k - 1, k + 1) if 0 <= j < len(L) and L[j] in CONF[c]]
        if len(cand) == 1:
            order_rows.append((LI[cand[0]], L[cand[0]], c, f'label-file neighbour {LI[k]} is an unpaired {c}; pair partners share a label'))
out = pd.DataFrame(rows, columns=['ship_id', 'given_label', 'likely_label', 'reason']).drop_duplicates('ship_id')
out = pd.concat([out, pd.DataFrame(order_rows, columns=out.columns)]).drop_duplicates('ship_id', keep='first')
os.makedirs('runs/label_errors', exist_ok=True)
out.to_csv('runs/label_errors/suspected_label_errors.csv', index=False)
print('flagged', len(out), 'of', len(y), f'({len(out) / len(y):.1%})')
print(out.reason.str.extract(r'^(in signature family \w+|mutual meeting|model|label-file neighbour)')[0].value_counts().to_string())
print(out.groupby(['given_label', 'likely_label']).size().sort_values(ascending=False).head(15).to_string())
