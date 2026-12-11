"""Do hidden pair partners (adjacent in train_labels.csv) share owner, port visits, registry changes or licences?"""
import numpy as np, pandas as pd
P = pd.read_csv('artifacts/train_pairs_from_order.csv')
V = pd.read_csv('data/vessels.csv').set_index('ship_id')
PC = pd.read_csv('data/port_calls.csv', parse_dates=['arrival', 'departure'])
RH = pd.read_csv('data/registry_history.csv')
LI = pd.read_csv('data/licences.csv')
print('vessels', V.shape, '| port_calls', PC.shape, PC.ship_id.nunique(), 'ships | registry', RH.shape, '| licences', LI.shape)
pcs = {s: d for s, d in PC.groupby('ship_id')}
rhs = {s: set(zip(d.date, d.field, d.new_value)) for s, d in RH.groupby('ship_id')}
rhd = {s: set(d.date) for s, d in RH.groupby('ship_id')}
lis = {s: set(zip(d.sector_id, d.valid_from)) for s, d in LI.groupby('ship_id')}
def port_meet(a, b, slack_h=0):
    A, B = pcs.get(a), pcs.get(b)
    if A is None or B is None: return np.nan
    m = A.merge(B, on='port_id')
    if not len(m): return 0
    s = pd.Timedelta(hours=slack_h)
    return int(((m.arrival_x <= m.departure_y + s) & (m.arrival_y <= m.departure_x + s)).any())
rows = []
for a, b, l in P.itertuples(index=False):
    if a not in V.index or b not in V.index: continue
    va, vb = V.loc[a], V.loc[b]
    rows.append(dict(label=l, same_owner=va.owner_id == vb.owner_id, same_flag=va.flag == vb.flag,
                     port_overlap=port_meet(a, b), port_48h=port_meet(a, b, 48), both_have_calls=(a in pcs) and (b in pcs),
                     reg_same_date=len(rhd.get(a, set()) & rhd.get(b, set())) > 0, reg_same_change=len(rhs.get(a, set()) & rhs.get(b, set())) > 0,
                     lic_same=len(lis.get(a, set()) & lis.get(b, set())) > 0))
R = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(R.groupby('label').mean(numeric_only=True).round(3).to_string())
print(R.groupby('label').size().to_string())
# file order of vessels.csv: are train pair partners adjacent there?
pos = pd.Series(np.arange(len(V)), index=V.index)
g = (P.a.map(pos) - P.b.map(pos)).abs()
print('data/vessels.csv order: share of label-file pairs adjacent:', P.assign(g=g).groupby('label').g.apply(lambda x: (x == 1).mean()).round(3).to_dict())
