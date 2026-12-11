import pandas as pd, numpy as np, lightgbm as lgb
from sklearn.model_selection import cross_val_predict, StratifiedKFold
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 500)
lab = pd.read_csv('train_labels.csv').set_index('ship_id')
v = pd.read_csv('vessels.csv').set_index('ship_id')
l = pd.read_csv('licences.csv')
f = pd.read_parquet('mine/basic_train.parquet')
d = f.join(lab).join(v)
for gname in ['trawl','longline','purse_seine']:
    d['lic_'+gname] = l[l.gear==gname].groupby('ship_id').size().reindex(d.index).fillna(0)
def pattern(r):
    if r.jumps50 > 0: return 'JUMP'
    if r.p_gt10 > 0.5 and r.sog_std < 1.5: return 'transit'
    if r.nav1 > 0.3 and r.sog_med < 0.5: return 'anchor'
    if r.sog_med < 1.5 and r.p_lt1 > 0.4 and r.nav7 < 0.1 and r.sog_std < 1: return 'drift'
    if 4.2 < r.sog_med < 5.2 and r.sog_std < 0.3: return 'research'
    if 2.5 < r.sog_med < 4.5 and r.nav7 > 0.3: return 'trawl'
    if 7.5 < r.sog_med < 9 and r.sog_std < 1: return 'longline'
    if r.p_lt1 > 0.2 and r.p_7_10 > 0.2: return 'purse'
    return 'other'
d['pat'] = d.apply(pattern, axis=1)
d.to_parquet('mine/train_with_pat.parquet')
feats = [c for c in f.columns] + ['length_m','gross_tonnage','year_built','has_imo','lic_trawl','lic_longline','lic_purse_seine']
for pat in ['research','trawl','longline','anchor','drift','transit','other']:
    sub = d[d.pat==pat]
    vc = sub.label.value_counts(); keep = vc[vc>=40].index
    sub = sub[sub.label.isin(keep)]
    X = sub[feats].copy(); X['vt'] = sub.vessel_type.astype('category'); X['flag'] = sub.flag.astype('category')
    y = sub.label.astype('category').cat.codes
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1, min_child_samples=20)
    pr = cross_val_predict(m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method='predict_proba')
    acc = (pr.argmax(1)==y).mean(); base = vc[keep].max()/vc[keep].sum()
    print(f'=== {pat}: n={len(sub)} classes={list(keep)} acc={acc:.3f} majority={base:.3f}')
    m.fit(X, y); imp = pd.Series(m.booster_.feature_importance('gain'), X.columns).sort_values(ascending=False)
    print((imp/imp.sum()).head(8).round(3).to_dict())
