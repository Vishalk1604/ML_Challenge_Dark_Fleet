"""LightGBM v2: X features + own signature features (S), early stopping per fold, refit for test.
python versions/v2_tabular_ensemble/model2.py tag [leaves] [min_child] [lambda]
"""
import sys
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from model import load_all, CLASSES
K = len(CLASSES)


def load2():
    allx = load_all()
    S = pd.concat([pd.read_parquet(f'artifacts/S_{s}.parquet') for s in ['train', 'unlabelled', 'test']])
    return allx.join(S)


if __name__ == '__main__':
    tag = sys.argv[1]
    leaves = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    mcs = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    lam = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0
    allx = load2()
    feats = [c for c in allx.columns if not c.startswith('_')]
    tr = allx[allx._split == 'train']; te = allx[allx._split == 'test']; un = allx[allx._split == 'unlabelled']
    y = np.load('artifacts/y_train.npy')
    params = dict(n_estimators=3000, learning_rate=0.03, num_leaves=leaves, min_child_samples=mcs, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.5, reg_lambda=lam, verbose=-1)
    oof = np.zeros((len(tr), K)); its = []
    for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(tr, y)):
        m = lgb.LGBMClassifier(**params, random_state=k)
        m.fit(tr[feats].iloc[a], y[a], eval_set=[(tr[feats].iloc[b], y[b])], callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[b] = m.predict_proba(tr[feats].iloc[b]); its.append(m.best_iteration_)
    ll = -np.log(np.clip(oof[np.arange(len(y)), y], 1e-9, 1)).mean()
    print(tag, 'iters', its, 'oof logloss', round(ll, 4), flush=True)
    np.save(f'artifacts/oof_{tag}.npy', oof)
    n_it = int(np.mean(its) * 1.1)
    pte = np.zeros((len(te), K)); pun = np.zeros((len(un), K))
    for sd in range(3):
        m = lgb.LGBMClassifier(**{**params, 'n_estimators': n_it}, random_state=100 + sd)
        m.fit(tr[feats], y)
        pte += m.predict_proba(te[feats]) / 3; pun += m.predict_proba(un[feats]) / 3
    np.save(f'artifacts/ptest_{tag}.npy', pte); np.save(f'artifacts/punl_{tag}.npy', pun)
    pd.Series(te.index).to_csv('artifacts/test_ids.csv', index=False)
    imp = pd.Series(m.booster_.feature_importance('gain'), feats).sort_values(ascending=False)
    imp.to_csv(f'artifacts/imp_{tag}.csv')
    print(imp.head(25).round(0).to_string(), flush=True)
