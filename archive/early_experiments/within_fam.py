"""How much do features beat the family label mix inside each ambiguous family? (CV log-loss gain, top features)"""
import sys; sys.path.insert(0, 'mine')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from model import load_all, CLASSES
allx = load_all()
fam = pd.read_parquet('artifacts/v0_family.parquet').family
tr = allx[allx._split == 'train']
y = pd.Series(np.load('artifacts/y_train.npy'), index=tr.index)
feats = [c for c in allx.columns if not c.startswith('_')]
f = fam.reindex(tr.index)
for g in ['stationary', 'loitering', 'slow_fishing', 'fast_fishing', 'survey_lines', 'cargo_route', 'tanker_route', 'distress', 'other_route']:
    idx = f.index[f == g]
    yy = y.loc[idx]
    keep = yy.value_counts()[lambda s: s >= 30].index
    idx = yy.index[yy.isin(keep)]; yy = yy.loc[idx]
    enc = {c: i for i, c in enumerate(sorted(keep))}; yi = yy.map(enc).values
    Xg = tr.loc[idx, feats]
    oof = np.zeros((len(idx), len(enc)))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(Xg, yi):
        m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.02, num_leaves=7, min_child_samples=60, colsample_bytree=0.5, subsample=0.8, subsample_freq=1, reg_lambda=10, verbose=-1)
        m.fit(Xg.iloc[a], yi[a], eval_set=[(Xg.iloc[b], yi[b])], callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[b] = m.predict_proba(Xg.iloc[b])
    prior = np.bincount(yi, minlength=len(enc)) / len(yi)
    ll_m = -np.log(np.clip(oof[np.arange(len(yi)), yi], 1e-9, 1)).mean()
    ll_p = -np.log(prior[yi]).mean()
    m.fit(Xg, yi)
    imp = pd.Series(m.booster_.feature_importance('gain'), feats).sort_values(ascending=False)
    print(f'{g:14s} n={len(idx):5d} classes={dict(yy.value_counts())}\n   ll prior {ll_p:.4f} model {ll_m:.4f} gain {ll_p-ll_m:.4f}  top: {list(imp.index[:8])}', flush=True)
