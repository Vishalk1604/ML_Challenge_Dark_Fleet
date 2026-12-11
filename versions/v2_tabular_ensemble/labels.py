"""Training labels as integer class ids, in the row order of artifacts/X_train.parquet.
python versions/v2_tabular_ensemble/labels.py -> artifacts/y_train.npy
"""
import sys
import numpy as np, pandas as pd
from model import CLASSES
X = pd.read_parquet('artifacts/X_train.parquet', columns=['arch'])
y = pd.read_csv('data/train_labels.csv').set_index('ship_id').label.reindex(X.index).map({c: i for i, c in enumerate(CLASSES)})
assert y.notna().all()
np.save('artifacts/y_train.npy', y.values.astype(np.int64))
print('saved', len(y), 'labels')
