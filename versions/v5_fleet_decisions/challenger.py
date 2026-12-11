"""Inputs shared by the v5 scripts. Intermediate files go to artifacts/v5/, results to runs/v5_fleet_decisions/."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.isotonic import IsotonicRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# v0 baseline features and model outputs: the original ones if present, else the ones rebuilt by versions/v0_baseline
ORIGINAL = ROOT / "archive" / "v0_baseline_workspace"
ARCHIVE = ORIGINAL if (ORIGINAL / "cache/data.parquet").exists() else ROOT / "versions" / "v0_baseline"
ART = ROOT / "artifacts"
RESULT = ART / "v5"
OUT = ROOT / "runs" / "v5_fleet_decisions"
RESULT.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
sys.dont_write_bytecode = True
sys.path.append(str(ROOT / "versions" / "v4_ensemble"))   # class list and expected-F1 decisions
from model import CLASSES
from decide import ef1_decide

K = len(CLASSES)
MODELS = ["lgb2", "lgb3", "et1", "nn1", "nn2"]
CI = {c: k for k, c in enumerate(CLASSES)}
SCENARIOS = ["source", "prior", "mixed", "family"]


def normalize(p):
    return p / p.sum(axis=1, keepdims=True)


def fit_prior(fit_fam, y, bay_fam, n0=2000):
    families = np.unique(np.r_[fit_fam, bay_fam])
    counts = pd.crosstab(fit_fam, y).reindex(index=families, columns=range(K), fill_value=0).to_numpy()
    pi = counts.sum(0) / len(y)
    cond = counts / counts.sum(0)
    n = len(bay_fam)
    q = pd.Series(bay_fam).value_counts(normalize=True).reindex(families, fill_value=0).to_numpy()
    sd = np.sqrt(np.maximum(q, .5 / n))
    a = np.vstack([np.sqrt(n) * cond / sd[:, None], np.sqrt(n0) * np.diag(1 / np.sqrt(pi)), 1e4 * np.ones((1, K))])
    b = np.r_[np.sqrt(n) * q / sd, np.sqrt(n0 * pi), 1e4]
    target = nnls(a, b)[0]
    return target / target.sum() / pi


def family_post(fit_family, y, query_family):
    table = pd.crosstab(fit_family, y).reindex(columns=range(K), fill_value=0)
    prior = np.bincount(y, minlength=K) / len(y)
    result = ((table + .5 * prior).div(table.sum(1) + .5, axis=0)).reindex(query_family).to_numpy(copy=True)
    result[np.isnan(result[:, 0])] = prior
    return result


def adjusted_v4(raw, family, ratio):
    p = raw.copy()
    guards = {"identity_swap": ["f_dims"], "gps_spoofing": ["f_spoof", "f_dims"], "rescue_assist": ["f_tow", "f_distress"]}
    for name, allowed in guards.items():
        p[~np.isin(family, allowed), CI[name]] *= .15
    p[:, CI["rescue_assist"]] *= ratio[CI["rescue_assist"]]
    return normalize(p)


def data():
    families = pd.read_parquet(ART / "families_v3.parquet")
    x = pd.concat([pd.read_parquet(ART / f"X_{s}.parquet").join(pd.read_parquet(ART / f"S_{s}.parquet"))
                   for s in ("train", "test", "unlabelled")])
    x = x.join(families)
    other = pd.read_parquet(ARCHIVE / "cache/data.parquet").reindex(x.index)
    assert other.split.equals(x.split) or (other.split == x.split).all()
    for name in ["09_context", "16_permits"]:
        other = other.join(pd.read_parquet(ARCHIVE / f"cache/{name}.parquet"), rsuffix="_extra")
    features = x.join(other.add_prefix("old_"))
    assert len(features) == 65000 and features.index.is_unique
    return features


def groups(x, mode):
    # A known mutual encounter receives the same block for both partners.
    if mode == "time":
        key = x.old_bloc
    else:
        key = x.old_lat0.copy()
        mask = x.old_meet_paired.eq(1) & x.old_meet_partner.isin(x.index)
        key.loc[mask] = (key.loc[mask] + x.old_meet_partner[mask].map(key)) / 2
    return pd.qcut(key, 5, labels=False).to_numpy()


def calibrate(fit_y, fit_p, query):
    out = np.empty_like(query, dtype=float)
    for k in range(K):
        iso = IsotonicRegression(out_of_bounds="clip").fit(fit_p[:, k], (fit_y == k).astype(float))
        out[:, k] = iso.predict(query[:, k]) + 1e-4
    return normalize(out)


def baseline(x, y, folds, test=False):
    tr = x[x.split == "train"]
    te = x[x.split == "test"]
    bay_fam = x.loc[x.split != "train", "fam"].to_numpy()
    fam = tr.fam.to_numpy()
    f = te.fam.to_numpy() if test else fam
    oof = [np.load(ART / f"oof_{m}.npy") for m in MODELS]
    target = [np.load(ART / f"ptest_{m}.npy") for m in MODELS] if test else oof
    raw = np.zeros((len(f), K))
    shifted = raw.copy()
    weights = pd.DataFrame(1., index=np.arange(len(f)), columns=SCENARIOS + ["decision"])
    splits = [(np.arange(len(y)), np.arange(len(te)))] if test else [(np.flatnonzero(folds != i), np.flatnonzero(folds == i)) for i in range(5)]
    for fit, val in splits:
        r = fit_prior(fam[fit], y[fit], bay_fam)
        raw[val] = .2 * family_post(fam[fit], y[fit], f[val]) + .8 * sum(
            calibrate(y[fit], p[fit], q[val]) for p, q in zip(oof, target)) / len(oof)
        shifted[val] = adjusted_v4(raw[val], f[val], r)
        if test:
            continue
        source_share = pd.Series(fam[fit]).value_counts(normalize=True)
        target_share = pd.Series(bay_fam).value_counts(normalize=True)
        wr = pd.Series(f[val]).map(target_share/source_share).fillna(1).to_numpy()
        weights.loc[val,"family"] = wr
        weights.loc[val,"prior"] = r[y[val]]
        # Family-only decision weights avoid using held-out class labels to allocate ships.
        weights.loc[val,"decision"] = wr
        weights.loc[val,"mixed"] = .5 * (wr + r[y[val]])
    return raw, shifted, weights


def labels_for(x):
    ids = x.index[x.split == "train"]
    assert np.array_equal(ids, np.load(ART / "seq/train_ids.npy"))
    encoded = pd.read_csv(ROOT / "data/train_labels.csv").set_index("ship_id").label.loc[ids].map(CI).to_numpy()
    assert np.array_equal(encoded, np.load(ART / "y_train.npy"))
    return encoded


def decide(p, weights=None):
    return ef1_decide(p, w=weights)


def save(name, ids, choice):
    ref = pd.read_csv(ROOT / "data/sample_submission.csv")
    pred = pd.Series(np.array(CLASSES)[choice], index=ids)
    assert list(ref) == ["id", "label"] and ref.id.is_unique and pred.index.is_unique
    assert len(ref) == len(pred) == 15000 and set(pred.index) == set(ref.id)
    ref["label"] = ref.id.map(pred)
    assert ref.label.isin(CLASSES).all()
    ref.to_csv(RESULT / (name + ".csv"), index=False)
    return ref
