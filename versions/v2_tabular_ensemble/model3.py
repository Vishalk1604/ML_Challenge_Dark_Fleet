"""Diverse tabular models: (a) LightGBM + own family categorical, (b) ExtraTrees on quantile-normalised features.
python versions/v2_tabular_ensemble/model3.py lgb3|et1
"""
import sys
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import ExtraTreesClassifier
from model2 import load2
from model import CLASSES
K = len(CLASSES)
kind = sys.argv[1]
y = np.load('artifacts/y_train.npy')
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
if kind == 'lgb3':
    allx = load2()
    fam = pd.read_parquet('artifacts/families_v1.parquet').fam   # lgb3 uses the v1 family rules as its feature
    allx['fam'] = fam.reindex(allx.index).astype('category')
    feats = [c for c in allx.columns if not c.startswith('_')]
    tr, te = allx[allx._split == 'train'], allx[allx._split == 'test']
    params = dict(n_estimators=3000, learning_rate=0.03, num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.5, reg_lambda=5.0, cat_smooth=20, verbose=-1)
    oof = np.zeros((len(tr), K)); its = []
    for k, (a, b) in enumerate(FOLDS):
        m = lgb.LGBMClassifier(**params, random_state=k)
        m.fit(tr[feats].iloc[a], y[a], eval_set=[(tr[feats].iloc[b], y[b])], callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[b] = m.predict_proba(tr[feats].iloc[b]); its.append(m.best_iteration_)
    pte = np.zeros((len(te), K))
    for sd in range(3):
        m = lgb.LGBMClassifier(**{**params, 'n_estimators': int(np.mean(its) * 1.1)}, random_state=100 + sd).fit(tr[feats], y)
        pte += m.predict_proba(te[feats]) / 3
else:
    S = {s: pd.read_parquet(f'artifacts/S_{s}.parquet') for s in ['train', 'test']}
    Z = {s: np.hstack([np.load(f'artifacts/seq/{s}_static.npy'), S[s].fillna(-1).clip(-50, 50).values]) for s in ['train', 'test']}
    oof = np.zeros((len(y), K))
    for k, (a, b) in enumerate(FOLDS):
        m = ExtraTreesClassifier(n_estimators=500, max_features=0.3, min_samples_leaf=15, n_jobs=-1, random_state=k).fit(Z['train'][a], y[a])
        oof[b] = m.predict_proba(Z['train'][b])
    m = ExtraTreesClassifier(n_estimators=800, max_features=0.3, min_samples_leaf=15, n_jobs=-1, random_state=9).fit(Z['train'], y)
    pte = m.predict_proba(Z['test'])
ll = -np.log(np.clip(oof[np.arange(len(y)), y], 1e-9, 1)).mean()
print(kind, 'oof logloss', round(ll, 4), flush=True)
np.save(f'artifacts/oof_{kind}.npy', oof); np.save(f'artifacts/ptest_{kind}.npy', pte)
