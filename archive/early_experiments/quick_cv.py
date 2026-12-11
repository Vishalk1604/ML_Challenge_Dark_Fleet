import pandas as pd, numpy as np, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report
lab = pd.read_csv('train_labels.csv').set_index('ship_id').label
b = pd.read_parquet('mine/basic_train.parquet'); f2 = pd.read_parquet('mine/feats2_train.parquet'); sd = pd.read_parquet('mine/side_train.parquet'); nn = pd.read_parquet('mine/nn_train.parquet')
X = b.join(f2).join(sd.drop(columns=['t0','t1','owner_id'])).join(nn.drop(columns=['partner']))
for c in ['dest','vessel_type','flag','fw']: X[c] = X[c].astype('category')
y = lab.reindex(X.index)
classes = sorted(y.unique()); yi = y.map({c:i for i,c in enumerate(classes)}).values
oof = np.zeros((len(X), len(classes)))
for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(X, yi):
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1)
    m.fit(X.iloc[tr], yi[tr]); oof[va] = m.predict_proba(X.iloc[va])
pred = oof.argmax(1)
print('macro F1 argmax', round(f1_score(yi, pred, average='macro'), 4))
print(classification_report(yi, pred, target_names=classes, digits=3))
np.save('mine/oof_quick.npy', oof)
