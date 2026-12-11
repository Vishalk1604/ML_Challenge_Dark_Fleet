"""Score the physics-rules probe on training labels, plain and Bay-of-Bengal-weighted, per class."""
import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from bbval import W, y, fam_tr, K
from model import CLASSES
import probe_map
X = pd.read_parquet('artifacts/X_train.parquet', columns=['vessel_type', 'near_port_km'])
lab = probe_map.physics_labels(pd.Series(fam_tr, index=X.index), X)
pred = lab.map({c: i for i, c in enumerate(CLASSES)}).values
f_plain = f1_score(y, pred, labels=np.arange(K), average=None, zero_division=0)
f_bb = f1_score(y, pred, labels=np.arange(K), average=None, sample_weight=W, zero_division=0)
print('physics probe on train: plain %.4f | BB-weighted %.4f   (public was 0.2962)' % (f_plain.mean(), f_bb.mean()))
print(pd.DataFrame({'plain': f_plain, 'bbw': f_bb}, index=CLASSES).round(3).T.to_string())
