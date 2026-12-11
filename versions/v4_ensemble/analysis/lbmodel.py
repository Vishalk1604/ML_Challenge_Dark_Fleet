"""Leaderboard model: expected public macro-F1 of each uploaded file if true test labels follow P_true(y|ship) ∝ w(y) * P(y|ship)."""
import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np, pandas as pd
from model import CLASSES
import labelshift2
K = len(CLASSES); ci = {c: i for i, c in enumerate(CLASSES)}
x_ids = pd.read_parquet('artifacts/X_test.parquet', columns=['arch']).index.values.astype(str)
FILES = {'v1_lgbm_family': 0.3961, 'v1_probe_physics_rules': 0.2962, 'v2_tabular_ensemble': 0.4005, 'v0_baseline': 0.4166, 'v3_label_shift': 0.4322}
def load(f):
    path = f'runs/{f}/submission.csv'
    return pd.read_csv(path).set_index('id').label.reindex(x_ids).map(ci).values
PRED = {f: load(f) for f in FILES}
P0 = np.load('archive/unsubmitted_runs/Ptest_sub_own_nn_v2.npy')        # calibrated test probabilities, no shift adjustment
def exp_f1(P, pred):
    onehot = np.eye(K)[pred]
    tp = (P * onehot).sum(0); npred = onehot.sum(0); act = P.sum(0)
    return 2 * tp / np.maximum(npred + act, 1e-9)
def table(w, name):
    P = P0 * w; P /= P.sum(1, keepdims=True)
    r = {f: exp_f1(P, p).mean() for f, p in PRED.items()}
    return pd.Series(r, name=name)
if __name__ == '__main__':
    rows = [pd.Series(FILES, name='PUBLIC')]
    rows.append(table(np.ones(K), 'no shift'))
    for n0 in [2000, 500]:
        rows.append(table(labelshift2.weights(n0), f'shift n0={n0}'))
    D = pd.DataFrame(rows)
    print(D.round(4).to_string())
    print('\ndifferences vs sub_own_tab_v2:')
    print(D.sub(D['sub_own_tab_v2'], axis=0).round(4).to_string())
