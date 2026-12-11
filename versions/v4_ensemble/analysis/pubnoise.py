"""Public-vs-private noise of the score difference between two submissions, simulating labels from test probabilities."""
import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np, pandas as pd
from model import CLASSES
K = len(CLASSES); ci = {c: i for i, c in enumerate(CLASSES)}
x_ids = pd.read_parquet('artifacts/X_test.parquet', columns=['arch']).index.values.astype(str)
def load(f): return pd.read_csv(f'runs/{f}/submission.csv').set_index('id').label.reindex(x_ids).map(ci).values
def mf1(t, p):
    cm = np.bincount(t * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm); d = cm.sum(0) + cm.sum(1)
    return np.mean(np.where(d > 0, 2 * tp / np.maximum(d, 1), 0))
a_name, b_name, truth = sys.argv[1], sys.argv[2], sys.argv[3]
A, B = load(a_name), load(b_name)
P = np.load(f'runs/{truth}/test_probabilities.npy')
cum = P.cumsum(1)
rng = np.random.default_rng(0)
pub, prv = [], []
for s in range(400):
    t = (rng.random((len(P), 1)) < cum).argmax(1)
    m = rng.random(len(P)) < 0.3
    pub.append(mf1(t[m], B[m]) - mf1(t[m], A[m])); prv.append(mf1(t[~m], B[~m]) - mf1(t[~m], A[~m]))
pub, prv = np.array(pub), np.array(prv)
print(f'{b_name} - {a_name}: changed {int((A != B).sum())} ships | truth=P of {truth}')
print(f'  public diff mean {pub.mean():+.4f} sd {pub.std():.4f} | private diff mean {prv.mean():+.4f} sd {prv.std():.4f} | corr {np.corrcoef(pub, prv)[0, 1]:.2f}')
