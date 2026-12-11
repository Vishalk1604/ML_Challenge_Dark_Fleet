"""Use train_labels.csv order to recover true pair partners; study how hidden pairs relate in space/time."""
import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np, pandas as pd
from features import hav_km
lab = pd.read_csv('data/train_labels.csv')
L = lab.label.values; ids = lab.ship_id.values
PAIR = ['fuel_transfer', 'catch_transshipment', 'rescue_assist', 'identity_swap']
pairs = []
used = set()
for k in range(len(L) - 1):
    if L[k] == L[k + 1] and L[k] in PAIR and k not in used and k + 1 not in used:
        pairs.append((ids[k], ids[k + 1], L[k])); used |= {k, k + 1}
P = pd.DataFrame(pairs, columns=['a', 'b', 'label'])
# random adjacent control pairs (non-pair classes)
ctrl = [(ids[k], ids[k + 1], 'control') for k in range(0, len(L) - 1, 7) if L[k] not in PAIR and L[k + 1] not in PAIR][:800]
P = pd.concat([P, pd.DataFrame(ctrl, columns=['a', 'b', 'label'])], ignore_index=True)
hp = pd.read_parquet('artifacts/hp_train.parquet')
g = {s: d for s, d in hp.groupby('ship_id')}
rows = []
for a, b, l in P.itertuples(index=False):
    A, B = g.get(a), g.get(b)
    if A is None or B is None:
        continue
    m = A.merge(B, on='h', suffixes=('_a', '_b'))
    t0a, t1a, t0b, t1b = A.h.min(), A.h.max(), B.h.min(), B.h.max()
    ov = max(0, min(t1a, t1b) - max(t0a, t0b)) / 2  # hours
    if len(m):
        d = hav_km(m.lat_a.values, m.lon_a.values, m.lat_b.values, m.lon_b.values)
        rows.append(dict(label=l, overlap_h=ov, common_hh=len(m), dmin=d.min(), dmed=np.median(d), n_lt2=(d < 2).sum(), n_lt5=(d < 5).sum(), n_lt20=(d < 20).sum(), start_diff_h=abs(t0a - t0b) / 2))
    else:
        # no common half-hour: nearest positions over all times
        rows.append(dict(label=l, overlap_h=ov, common_hh=0, dmin=np.nan, dmed=np.nan, n_lt2=0, n_lt5=0, n_lt20=0, start_diff_h=abs(t0a - t0b) / 2))
R = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(R.groupby('label').agg(n=('dmin', 'size'), overlap_h=('overlap_h', 'median'), common_hh=('common_hh', 'median'), no_common=('common_hh', lambda x: (x == 0).mean()),
                             dmin_med=('dmin', 'median'), dmin_q25=('dmin', lambda x: x.quantile(.25)), dmin_q75=('dmin', lambda x: x.quantile(.75)),
                             lt2_any=('n_lt2', lambda x: (x > 0).mean()), lt5_any=('n_lt5', lambda x: (x > 0).mean()), lt20_any=('n_lt20', lambda x: (x > 0).mean()),
                             start_diff=('start_diff_h', 'median')).round(2).to_string())
P.to_csv('artifacts/train_pairs_from_order.csv', index=False)
