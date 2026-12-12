"""Stage-2 Semi-Supervised Bay of Bengal Adaptation using fold-pure pseudo-labeling over 25k unlabelled BB tracks."""

from __future__ import annotations

import time
from typing import Dict, Tuple

import catboost as cb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss

import common
from models_v8 import BAY_SHIFT_RAW_DROP

STAGE2_DIR = common.ART_V8 / "stage2"


def estimate_mlls_priors(p_source_on_target: np.ndarray, pi_source: np.ndarray, max_iter: int = 80) -> np.ndarray:
    """
    Saerens-Latinne-Decaestecker EM (Maximum Likelihood Label Shift) estimator
    estimating target class priors `pi_target` on unlabelled Bay predictions without labels.
    """
    p = np.clip(p_source_on_target.astype(np.float64), 1e-6, 1.0)
    pi_s = np.clip(pi_source.astype(np.float64), 1e-5, 1.0)
    pi_s /= pi_s.sum()
    pi_t = pi_s.copy()
    for _ in range(max_iter):
        ratio = pi_t / pi_s
        unnorm = p * ratio[None, :]
        q = unnorm / np.maximum(unnorm.sum(axis=1, keepdims=True), 1e-12)
        pi_new = q.mean(axis=0)
        if np.max(np.abs(pi_new - pi_t)) < 1e-6:
            pi_t = pi_new
            break
        pi_t = pi_new
    return np.clip(pi_t, 1e-4, 1.0)


def apply_prior_shift(p: np.ndarray, pi_s: np.ndarray, pi_t: np.ndarray) -> np.ndarray:
    ratio = np.clip(pi_t / np.maximum(pi_s, 1e-5), 0.55, 2.4)
    out = np.clip(p, 1e-6, 1.0) * ratio[None, :]
    out /= np.maximum(out.sum(axis=1, keepdims=True), 1e-12)
    return out


def run_bay_adaptation(mode: str, force: bool = False) -> Dict[str, np.ndarray]:
    """
    Strictly fold-pure semi-supervised self-training across Bay of Bengal unlabelled tracks:
    Inside each CV fold `f`, a diverse teacher (CatBoost + XGBoost trained ONLY on `folds != f`)
    predicts `unlabelled` BB tracks, applies MLLS shift alignment, selects high-confidence
    pseudo-labels (including rare signature events), and trains Bay-adapted student models on
    (AS train fold `!= f`, weight=1.0) + (BB unlabelled confident subset, weight=0.35).
    """
    assert mode in ("time", "latitude")
    t_start = time.time()
    common.ensure_dirs()
    STAGE2_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = STAGE2_DIR / f"{mode}_bay_adapt.npz"
    if cache_path.exists() and not force:
        z = np.load(cache_path)
        return {k: z[k] for k in z.files}

    x_meta, y = common.load_data()
    df = pd.read_parquet(common.ART_V8 / "features_v8.parquet").reindex(x_meta.index)
    tr_mask = (x_meta["split"] == "train").to_numpy()
    unl_mask = (x_meta["split"] == "unlabelled").to_numpy()
    te_mask = (x_meta["split"] == "test").to_numpy()

    folds, _ = common.pair_clean_folds(x_meta[tr_mask], mode)
    feat_bay = [c for c in df.columns if c not in BAY_SHIFT_RAW_DROP]

    X_tr = df.loc[tr_mask, feat_bay].to_numpy(np.float32)
    X_un = df.loc[unl_mask, feat_bay].to_numpy(np.float32)
    X_te = df.loc[te_mask, feat_bay].to_numpy(np.float32)

    rare_cls = {
        common.CI["rescue_assist"],
        common.CI["identity_swap"],
        common.CI["gps_spoofing"],
        common.CI["mpa_fishing"],
        common.CI["unlicensed_fishing"],
        common.CI["fuel_transfer"],
        common.CI["catch_transshipment"],
        common.CI["going_dark"],
        common.CI["sanctions_tanker"],
    }

    oof_cb = np.zeros((len(y), common.K), dtype=np.float32)
    oof_xgb = np.zeros((len(y), common.K), dtype=np.float32)
    pte_cb = np.zeros((len(X_te), common.K), dtype=np.float32)
    pte_xgb = np.zeros((len(X_te), common.K), dtype=np.float32)
    punl_cb = np.zeros((len(X_un), common.K), dtype=np.float32)
    punl_xgb = np.zeros((len(X_un), common.K), dtype=np.float32)

    for f in range(5):
        va = folds == f
        tr = ~va
        pi_s = np.bincount(y[tr], minlength=common.K).astype(np.float64)
        pi_s /= pi_s.sum()

        # 1. Pure fold-internal teacher (never sees `va`!)
        rng_f = np.random.default_rng(500 + f)
        perm_tr = rng_f.permutation(tr.sum())
        n_sub = int(0.85 * len(perm_tr))
        tr_idx = np.flatnonzero(tr)
        in_tr, in_es = tr_idx[perm_tr[:n_sub]], tr_idx[perm_tr[n_sub:]]

        t_cb = cb.CatBoostClassifier(
            iterations=1100,
            depth=6,
            learning_rate=0.06,
            l2_leaf_reg=15.0,
            loss_function="MultiClass",
            task_type="GPU",
            random_seed=200 + f,
            early_stopping_rounds=50,
            verbose=False,
        )
        t_cb.fit(X_tr[in_tr], y[in_tr], eval_set=(X_tr[in_es], y[in_es]))

        t_xgb = xgb.XGBClassifier(
            n_estimators=1100,
            max_depth=5,
            min_child_weight=30,
            learning_rate=0.05,
            colsample_bytree=0.36,
            subsample=0.80,
            reg_alpha=2.0,
            reg_lambda=15.0,
            tree_method="hist",
            device="cuda",
            eval_metric="mlogloss",
            early_stopping_rounds=50,
            random_state=200 + f,
        )
        t_xgb.fit(X_tr[in_tr], y[in_tr], eval_set=[(X_tr[in_es], y[in_es])], verbose=False)

        p_u1 = np.clip(t_cb.predict_proba(X_un), 1e-6, 1.0)
        p_u2 = np.clip(t_xgb.predict_proba(X_un), 1e-6, 1.0)
        p_u_ens = np.sqrt(p_u1 * p_u2)
        p_u_ens /= p_u_ens.sum(axis=1, keepdims=True)

        # Estimate Bay priors via MLLS & align pseudo-posterior
        pi_bb = estimate_mlls_priors(p_u_ens, pi_s)
        q_u = apply_prior_shift(p_u_ens, pi_s, pi_bb)
        y_pseudo = q_u.argmax(axis=1)
        p_max = q_u.max(axis=1)
        agree = p_u1.argmax(axis=1) == p_u2.argmax(axis=1)
        is_rare = np.isin(y_pseudo, list(rare_cls))

        sel = agree & (
            ((~is_rare) & (p_max >= 0.72))
            | (is_rare & (p_max >= 0.56))
        )
        w_ps = np.where(is_rare, 0.45, 0.30) * p_max

        X_comb = np.vstack([X_tr[tr], X_un[sel]])
        y_comb = np.concatenate([y[tr], y_pseudo[sel]])
        w_comb = np.concatenate([np.ones(tr.sum(), dtype=np.float32), w_ps[sel].astype(np.float32)])

        # Train Bay-adapted student CatBoost + XGBoost stopping on pure `va`
        s_cb = cb.CatBoostClassifier(
            iterations=2000,
            depth=6,
            learning_rate=0.05,
            l2_leaf_reg=15.0,
            loss_function="MultiClass",
            task_type="GPU",
            random_seed=300 + f,
            early_stopping_rounds=70,
            verbose=False,
        )
        s_cb.fit(X_comb, y_comb, sample_weight=w_comb, eval_set=(X_tr[va], y[va]))
        oof_cb[va] = s_cb.predict_proba(X_tr[va])
        punl_cb += s_cb.predict_proba(X_un) / 5.0
        pte_cb += s_cb.predict_proba(X_te) / 5.0

        s_xgb = xgb.XGBClassifier(
            n_estimators=2000,
            max_depth=5,
            min_child_weight=35,
            learning_rate=0.04,
            colsample_bytree=0.35,
            subsample=0.80,
            reg_alpha=2.0,
            reg_lambda=15.0,
            tree_method="hist",
            device="cuda",
            eval_metric="mlogloss",
            early_stopping_rounds=70,
            random_state=300 + f,
        )
        s_xgb.fit(X_comb, y_comb, sample_weight=w_comb, eval_set=[(X_tr[va], y[va])], verbose=False)
        oof_xgb[va] = s_xgb.predict_proba(X_tr[va])
        punl_xgb += s_xgb.predict_proba(X_un) / 5.0
        pte_xgb += s_xgb.predict_proba(X_te) / 5.0

        print(f"  [{mode} fold {f}] pseudo selected: {int(sel.sum())}/{len(X_un)} (rare={int((sel & is_rare).sum())})", flush=True)

    ll_cb = log_loss(y, np.clip(oof_cb, 1e-6, 1.0 - 1e-6))
    ll_xgb = log_loss(y, np.clip(oof_xgb, 1e-6, 1.0 - 1e-6))
    print(f"[{mode}] bay_adapt_cb : logloss={ll_cb:.5f} f1={common.macro_f1(y, oof_cb.argmax(1)):.5f}", flush=True)
    print(f"[{mode}] bay_adapt_xgb: logloss={ll_xgb:.5f} f1={common.macro_f1(y, oof_xgb.argmax(1)):.5f} ({time.time() - t_start:.1f}s)", flush=True)

    out = {
        "oof_cb": oof_cb,
        "punl_cb": punl_cb,
        "ptest_cb": pte_cb,
        "oof_xgb": oof_xgb,
        "punl_xgb": punl_xgb,
        "ptest_xgb": pte_xgb,
    }
    np.savez_compressed(cache_path, **out)
    return out


if __name__ == "__main__":
    for m in ("time", "latitude"):
        run_bay_adaptation(m, force=False)
