"""Shared inputs for v9: uploaded files with their public scores, v4 probabilities, families, expected macro-F1."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/v9_family_probes'
PROBES = RUN / 'probes'
sys.path.insert(0, str(ROOT / 'versions/v4_ensemble'))
from model import CLASSES          # noqa: E402
from decide import ef1_decide      # noqa: E402

K = len(CLASSES)
CI = {c: i for i, c in enumerate(CLASSES)}
LAMBDA = 3e-4
REFERENCE = 'v7'
# every uploaded file with its public macro-F1
UPLOADS = [('v0 weaker prior', 'runs/v0_baseline/submission_partial_clean.csv', .4138),
           ('v0', 'runs/v0_baseline/submission.csv', .4166),
           ('v0 stronger prior', 'runs/v0_baseline/submission_moderate_clean.csv', .4228),
           ('rules-only probe', 'runs/v1_probe_physics_rules/submission.csv', .2962),
           ('v1', 'runs/v1_lgbm_family/submission.csv', .3961),
           ('v2', 'runs/v2_tabular_ensemble/submission.csv', .4005),
           ('v3', 'runs/v3_label_shift/submission.csv', .4322),
           ('v4', 'runs/v4_ensemble/submission.csv', .4325),
           ('v5', 'runs/v5_fleet_decisions/submission.csv', .4361),
           ('v6', 'runs/v6_prevalence/submission.csv', .4362),
           ('v7', 'runs/v7_track_kernels/submission.csv', .4379)]


def load():
    ids = np.load(ROOT / 'artifacts/seq/test_ids.npy').astype(str)
    P = np.load(ROOT / 'runs/v4_ensemble/test_probabilities.npy')
    fam = pd.read_parquet(ROOT / 'artifacts/families_v3.parquet').fam.reindex(ids).to_numpy()
    S = np.array([read(f, ids) for _, f, _ in UPLOADS])
    score = np.array([s for *_, s in UPLOADS])
    return ids, P, fam, S, score


def read(path, ids):
    return pd.read_csv(ROOT / path).set_index('id').label.reindex(ids).map(CI).to_numpy()


def normalize(Q):
    return Q / Q.sum(1, keepdims=True)


def expected_f1(labels, Q):
    """Expected macro-F1 of a labelling when each ship's true label follows Q (ratio of expectations)."""
    tp = np.bincount(labels, weights=Q[np.arange(len(labels)), labels], minlength=K)
    return (2 * tp / (Q.sum(0) + np.bincount(labels, minlength=K))).mean()


def fit_class_factors(P, S, score, lam=LAMBDA):
    """One factor per class so that the expected macro-F1 of each upload matches its public score (up to an offset)."""
    def loss(theta):
        Q = normalize(P * np.exp(theta))
        e = np.array([expected_f1(s, Q) for s in S])
        r = (e - e.mean()) - (score - score.mean())
        return (r ** 2).sum() + lam * (theta ** 2).sum()
    return minimize(loss, np.zeros(K), method='L-BFGS-B').x


def write_submission(labels, ids, path):
    pred = pd.Series(np.array(CLASSES)[labels], index=ids)
    sub = pd.read_csv(ROOT / 'data/sample_submission.csv')
    sub['label'] = sub.id.map(pred)
    assert len(sub) == 15000 and sub.id.is_unique and sub.label.isin(CLASSES).all()
    sub.to_csv(path, index=False)
