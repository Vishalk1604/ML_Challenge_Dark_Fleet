import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support
from decide import macro_f1, ef1_decide, temp_scale
from model import CLASSES
K = len(CLASSES)
lab = pd.read_csv('data/train_labels.csv')
X = pd.read_parquet('artifacts/X_train.parquet', columns=['arch'])
y = lab.set_index('ship_id').label.reindex(X.index).map({c:i for i,c in enumerate(CLASSES)}).values
rows = {}
for n in sys.argv[1:]:
    P = np.load(f'artifacts/oof_{n}.npy')
    ll = -np.log(np.clip(P[np.arange(len(y)),y],1e-9,1)).mean()
    out=[n, round(ll,4), round(macro_f1(y,P.argmax(1),K),4)]
    for T in [1.0,1.3]:
        d = ef1_decide(temp_scale(P,T)); out.append((T, round(macro_f1(y, d, K),4)))
    rows[n] = precision_recall_fscore_support(y, d, labels=np.arange(K), zero_division=0)[2]
    print(out, flush=True)
print(pd.DataFrame(rows, index=CLASSES).round(3).to_string())
