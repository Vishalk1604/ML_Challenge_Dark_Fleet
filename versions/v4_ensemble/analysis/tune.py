import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np, pandas as pd, lightgbm as lgb, time
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss
from model import load_all, CLASSES
from decide import ef1_decide, macro_f1, temp_scale

allx = load_all()
feats = [c for c in allx.columns if not c.startswith('_')]
lab = pd.read_csv('data/train_labels.csv').set_index('ship_id').label
tr = allx[allx._split == 'train']
y = lab.reindex(tr.index).map({c: i for i, c in enumerate(CLASSES)}).values
K = len(CLASSES)
configs = {
    'a_l15_m100': dict(num_leaves=15, min_child_samples=100, learning_rate=0.03, colsample_bytree=0.5, subsample=0.8, subsample_freq=1, reg_lambda=5),
    'b_l7_m200': dict(num_leaves=7, min_child_samples=200, learning_rate=0.03, colsample_bytree=0.5, subsample=0.8, subsample_freq=1, reg_lambda=10),
    'c_l31_m60': dict(num_leaves=31, min_child_samples=60, learning_rate=0.02, colsample_bytree=0.4, subsample=0.7, subsample_freq=1, reg_lambda=10, min_split_gain=0.0),
}
which = sys.argv[1:] or list(configs)
for name in which:
    prm = configs[name]
    t = time.time()
    oof = np.zeros((len(tr), K)); its = []
    for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(tr, y)):
        m = lgb.LGBMClassifier(n_estimators=3000, verbose=-1, random_state=k, **prm)
        m.fit(tr[feats].iloc[a], y[a], eval_set=[(tr[feats].iloc[b], y[b])], callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[b] = m.predict_proba(tr[feats].iloc[b]); its.append(m.best_iteration_)
    ll = log_loss(y, oof)
    f_arg = macro_f1(y, oof.argmax(1), K)
    f_ef1 = macro_f1(y, ef1_decide(oof), K)
    print(f'{name}: iters {its} logloss {ll:.4f} argmax {f_arg:.4f} ef1 {f_ef1:.4f}  ({time.time()-t:.0f}s)', flush=True)
    np.save(f'artifacts/oof_{name}.npy', oof)
