"""Stage-1 diverse noise-aware ensemble (LightGBM, GPU CatBoost, GPU XGBoost, ExtraTrees, Residual MLP) on pair-clean CV."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

import common

STAGE1_DIR = common.ART_V8 / "stage1"

# Features with severe cross-sea baseline shifts whose Bay-normalized (_rg_sea/_rg_arch)
# replacements should be preferred in Bay-Safe feature sets.
BAY_SHIFT_RAW_DROP = {
    "old_avg_effort",
    "old_gap_m",
    "old_gap_s",
    "old_gap_h",
    "old_gap90",
    "old_gap98",
    "old_second_gap",
    "old_short_gap",
    "old_jump_t",
    "old_jumpvec_t",
    "old_jumpvec_second",
    "old_jumpvec_third",
    "old_zone_km_m",
    "msgs_per_h",
    "dt_q90",
    "dt_max",
    "gaps_1h",
    "gap_time_frac",
    "nn_med",
    "nn_q10",
    "cnt10_mean",
    "cnt10_max",
    "sog_std_rel",
    "enc10_lt2_pts",
    "enc10_lt5_pts",
    "enc10_lt10_pts",
    "enc10_n_partners_lt2",
    "enc10_n_partners_lt5",
    "enc10_n_partners_lt10",
    "enc10_max_dur_h",
    "enc10_best_pt_degree_2hop",
    "v6r_longest_peer_tail",
    "v6r_relative_peer_tail",
    "v6r_longest_support",
    "v6r_relative_support",
    "v6r_longest_peer_z",
    "v6r_relative_peer_z",
    "v8_seq_nn_km_mean",
    "v8_seq_nn_km_vol",
    "v6d_reference_span_0",
    "v6d_reference_span_3",
}


def build_feature_views(cols: List[str]) -> Tuple[List[str], List[str], List[str]]:
    """Return FEAT_ALL, FEAT_BAY_SAFE, and FEAT_COMPACT column lists."""
    feat_all = [c for c in cols if c != "old_avg_effort"]
    feat_bay = [c for c in feat_all if c not in BAY_SHIFT_RAW_DROP]

    compact_prefixes = (
        "v8_",
        "enc10_",
        "jump_handoff",
        "dm_",
        "v6r_",
        "v6d_",
        "v6p_",
        "v5g_",
        "doc7_",
    )
    core_v4 = {
        "n",
        "hours",
        "dup_frac",
        "nav0",
        "nav1",
        "nav2",
        "nav5",
        "nav7",
        "nav8",
        "nav15",
        "nav_changes",
        "nav2_any",
        "dcog_med",
        "dcog_q90",
        "hd_cog_med",
        "hd_na",
        "rot_med",
        "rot_na",
        "net_km",
        "path_km",
        "straight",
        "net_kn",
        "rgyr_km",
        "jumps30",
        "jumps60",
        "jump_km_max",
        "T",
        "T_far",
        "T_far_frac",
        "rssi_res_absmax",
        "rssi_res_big",
        "recv_ll_mean",
        "recv_ll_min_win",
        "near_n",
        "S_near_frac",
        "shore0_frac",
        "shore_min",
        "shore_med",
        "depth_min",
        "depth_med",
        "dims_changes",
        "draught_changes",
        "draught_rng",
        "aislen",
        "clsB",
        "msg3",
        "msg18",
        "night_frac",
        "wind_med",
        "wave_med",
        "cur_med",
        "cog_cur_med",
        "mpa_frac",
        "mpa_n",
        "mpa_fish_n",
        "mpa_dmin",
        "in_sector_frac",
        "n_sectors",
        "lic_n",
        "lic_trawl",
        "lic_longline",
        "lic_purse_seine",
        "licv_sec_lic",
        "licv_date_ok",
        "licv_all_ok",
        "fishing_pings",
        "lic_valid_now",
        "lic_days_to_expiry",
        "near_commercial_km",
        "near_fishing_km",
        "near_offshore_anchorage_km",
        "near_port_km",
        "dest_is_R",
        "dest_km_end",
        "dest_km_start",
        "dest_closing_rel",
        "pc_n",
        "pc_commercial",
        "pc_fishing",
        "pc_offshore_anchorage",
        "pc_last_days",
        "rh_flag_n",
        "rh_last_days",
        "rh_to_foc",
        "vessel_type",
        "length_m",
        "gt",
        "year_built",
        "has_imo",
        "flag_foc",
        "len_mismatch",
        "owner_fleet",
        "partner_cnt",
        "partner_dmean",
        "partner_sog",
        "partner_own_sog",
        "partner_span",
        "n_partners2",
        "partner_frac",
        "pt_sog_q50",
        "pt_sog_std",
        "pt_nav7",
        "pt_nav1",
        "pt_nav2",
        "pt_length_m",
        "pt_draught_changes",
        "pt_T",
        "pt_vtype",
        "swap_score",
        "swap_min_d",
        "arch",
        "fam",
        "sog_q10",
        "sog_q25",
        "sog_q50",
        "sog_q75",
        "sog_q90",
        "sog_mean",
        "sog_std",
        "sog_cv",
        "dsog_med",
        "state_changes_per_h",
        "p_fishspeed",
        "lic_any",
        "lic_gear_match",
        "lic_gear_match_valid",
        "gear_mismatch",
        "no_licence",
        "old_coverage",
        "old_matched",
        "old_unused",
        "old_share_covered",
    }
    feat_compact = [
        c
        for c in feat_bay
        if c in core_v4 or c.startswith(compact_prefixes) or c.endswith("_rg_arch") or c.endswith("_rg_sea")
    ]
    return feat_all, feat_bay, feat_compact


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


class _FastNumpyResMLP:
    """Fast vectorized mini-batch Residual MLP (AdamW + Cosine LR + Label Smoothing)."""

    def __init__(self, in_dim: int, hidden: int = 320, k: int = 18, seed: int = 8) -> None:
        rng = np.random.default_rng(seed)
        self.k = k
        self.p: Dict[str, np.ndarray] = {
            "W1": (rng.standard_normal((in_dim, hidden)) * np.sqrt(2.0 / in_dim)).astype(np.float32),
            "b1": np.zeros(hidden, dtype=np.float32),
            "g1": np.ones(hidden, dtype=np.float32),
            "Wr": (rng.standard_normal((hidden, hidden)) * np.sqrt(1.0 / hidden)).astype(np.float32),
            "br": np.zeros(hidden, dtype=np.float32),
            "gr": np.ones(hidden, dtype=np.float32),
            "W2": (rng.standard_normal((hidden, hidden // 2)) * np.sqrt(2.0 / hidden)).astype(np.float32),
            "b2": np.zeros(hidden // 2, dtype=np.float32),
            "g2": np.ones(hidden // 2, dtype=np.float32),
            "Wo": (rng.standard_normal((hidden // 2, k)) * np.sqrt(1.0 / (hidden // 2))).astype(np.float32),
            "bo": np.zeros(k, dtype=np.float32),
        }

    @staticmethod
    def _gelu(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        s = 1.0 / (1.0 + np.exp(-np.clip(1.702 * x, -20.0, 20.0)))
        out = x * s
        grad = s * (1.0 + 1.702 * x * (1.0 - s))
        return out, grad

    @staticmethod
    def _norm_fwd(x: np.ndarray, gamma: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu = x.mean(axis=1, keepdims=True)
        xc = x - mu
        inv = 1.0 / np.sqrt((xc * xc).mean(axis=1, keepdims=True) + 1e-5)
        xh = xc * inv
        return xh * gamma, xh, inv

    @staticmethod
    def _norm_bwd(dout: np.ndarray, xh: np.ndarray, inv: np.ndarray, gamma: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dgamma = (dout * xh).sum(axis=0)
        dxh = dout * gamma
        dx = (dxh - dxh.mean(axis=1, keepdims=True) - xh * (dxh * xh).mean(axis=1, keepdims=True)) * inv
        return dx, dgamma

    def _forward(self, X: np.ndarray, train: bool = False, drop: float = 0.25, rng: np.random.Generator | None = None):
        p = self.p
        z1 = X @ p["W1"] + p["b1"]
        n1, xh1, inv1 = self._norm_fwd(z1, p["g1"])
        a1, ga1 = self._gelu(n1)
        if train and rng is not None and drop > 0:
            m1 = (rng.random(a1.shape) >= drop).astype(np.float32) / (1.0 - drop)
            h1 = a1 * m1
        else:
            m1 = None
            h1 = a1

        zr = h1 @ p["Wr"] + p["br"]
        nr, xhr, invr = self._norm_fwd(zr, p["gr"])
        ar, gar = self._gelu(nr)
        if train and rng is not None and drop > 0:
            mr = (rng.random(ar.shape) >= drop).astype(np.float32) / (1.0 - drop)
            hr = h1 + ar * mr
        else:
            mr = None
            hr = h1 + ar

        z2 = hr @ p["W2"] + p["b2"]
        n2, xh2, inv2 = self._norm_fwd(z2, p["g2"])
        a2, ga2 = self._gelu(n2)
        logits = a2 @ p["Wo"] + p["bo"]
        cache = (X, z1, xh1, inv1, ga1, m1, h1, xhr, invr, gar, mr, hr, xh2, inv2, ga2, a2)
        return logits, cache

    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        epochs: int = 24,
        bs: int = 256,
        lr: float = 1.6e-3,
        wd: float = 3e-4,
        smooth: float = 0.05,
        seed: int = 8,
    ) -> None:
        rng = np.random.default_rng(seed)
        n = len(X_tr)
        Y_oh = np.full((n, self.k), smooth / (self.k - 1), dtype=np.float32)
        Y_oh[np.arange(n), y_tr] = 1.0 - smooth

        m_opt = {k: np.zeros_like(v) for k, v in self.p.items()}
        v_opt = {k: np.zeros_like(v) for k, v in self.p.items()}
        step = 0
        best_loss = 999.0
        best_p = {k: v.copy() for k, v in self.p.items()}
        total_steps = max(1, epochs * ((n + bs - 1) // bs))

        for _ep in range(epochs):
            perm = rng.permutation(n)
            for s0 in range(0, n, bs):
                idx = perm[s0 : s0 + bs]
                xb = X_tr[idx]
                yb = Y_oh[idx]
                b_len = len(xb)

                logits, cache = self._forward(xb, train=True, drop=0.30, rng=rng)
                probs = _softmax(logits)
                dlog = (probs - yb) / b_len

                (X_in, z1, xh1, inv1, ga1, m1, h1, xhr, invr, gar, mr, hr, xh2, inv2, ga2, a2) = cache
                grads: Dict[str, np.ndarray] = {}
                grads["Wo"] = a2.T @ dlog
                grads["bo"] = dlog.sum(axis=0)
                da2 = dlog @ self.p["Wo"].T
                dn2 = da2 * ga2
                dz2, grads["g2"] = self._norm_bwd(dn2, xh2, inv2, self.p["g2"])
                grads["W2"] = hr.T @ dz2
                grads["b2"] = dz2.sum(axis=0)

                dhr = dz2 @ self.p["W2"].T
                dar = dhr * mr if mr is not None else dhr
                dnr = dar * gar
                dzr, grads["gr"] = self._norm_bwd(dnr, xhr, invr, self.p["gr"])
                grads["Wr"] = h1.T @ dzr
                grads["br"] = dzr.sum(axis=0)

                dh1 = dhr + (dzr @ self.p["Wr"].T)
                da1 = dh1 * m1 if m1 is not None else dh1
                dn1 = da1 * ga1
                dz1, grads["g1"] = self._norm_bwd(dn1, xh1, inv1, self.p["g1"])
                grads["W1"] = X_in.T @ dz1
                grads["b1"] = dz1.sum(axis=0)

                step += 1
                lr_t = lr * 0.5 * (1.0 + np.cos(np.pi * step / total_steps))
                b1, b2 = 0.9, 0.999
                bc1 = 1.0 - b1 ** step
                bc2 = 1.0 - b2 ** step
                for name, w in self.p.items():
                    g = np.clip(grads[name], -5.0, 5.0)
                    if w.ndim == 2:
                        g = g + wd * w
                    m_opt[name] = b1 * m_opt[name] + (1.0 - b1) * g
                    v_opt[name] = b2 * v_opt[name] + (1.0 - b2) * (g * g)
                    w -= lr_t * (m_opt[name] / bc1) / (np.sqrt(v_opt[name] / bc2) + 1e-8)

            p_va = self.predict_proba(X_va)
            ll = log_loss(y_va, np.clip(p_va, 1e-6, 1.0 - 1e-6), labels=list(range(self.k)))
            if ll < best_loss:
                best_loss = ll
                best_p = {k: v.copy() for k, v in self.p.items()}

        self.p = best_p

    def predict_proba(self, X: np.ndarray, bs: int = 2048) -> np.ndarray:
        out = np.empty((len(X), self.k), dtype=np.float32)
        for s0 in range(0, len(X), bs):
            s1 = min(len(X), s0 + bs)
            logits, _ = self._forward(X[s0:s1], train=False)
            out[s0:s1] = _softmax(logits)
        return out


def _fit_fold_internal_noise_weights(X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 8) -> np.ndarray:
    """Identify high-confidence noisy training rows strictly within the training fold via GPU XGB."""
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof = np.zeros((len(y_tr), common.K), dtype=np.float32)
    for ti, vi in skf.split(X_tr, y_tr):
        m = xgb.XGBClassifier(
            n_estimators=120,
            max_depth=4,
            min_child_weight=30,
            learning_rate=0.08,
            colsample_bytree=0.35,
            subsample=0.80,
            reg_lambda=10.0,
            tree_method="hist",
            device="cuda",
            random_state=seed,
        )
        m.fit(X_tr[ti], y_tr[ti], verbose=False)
        oof[vi] = m.predict_proba(X_tr[vi])
    p_y = oof[np.arange(len(y_tr)), y_tr]
    p_max = oof.max(axis=1)
    suspect = (p_y < 0.015) & (p_max > 0.60)
    return np.where(suspect, 0.15, 1.0).astype(np.float32)


def _save_stage1(mode: str, name: str, oof: np.ndarray, punl: np.ndarray, ptest: np.ndarray) -> None:
    STAGE1_DIR.mkdir(parents=True, exist_ok=True)
    path = STAGE1_DIR / f"{mode}_{name}.npz"
    np.savez_compressed(path, oof=oof.astype(np.float32), punl=punl.astype(np.float32), ptest=ptest.astype(np.float32))


def run_stage1(mode: str, force: bool = False) -> Dict[str, Dict[str, np.ndarray]]:
    assert mode in ("time", "latitude")
    t_start = time.time()
    common.ensure_dirs()
    STAGE1_DIR.mkdir(parents=True, exist_ok=True)

    x_meta, y = common.load_data()
    df = pd.read_parquet(common.ART_V8 / "features_v8.parquet").reindex(x_meta.index)

    tr_mask = (x_meta["split"] == "train").to_numpy()
    unl_mask = (x_meta["split"] == "unlabelled").to_numpy()
    te_mask = (x_meta["split"] == "test").to_numpy()

    folds, _ = common.pair_clean_folds(x_meta[tr_mask], mode)
    feat_all, feat_bay, feat_compact = build_feature_views(list(df.columns))

    X_all_tr = df.loc[tr_mask, feat_all].to_numpy(np.float32)
    X_all_unl = df.loc[unl_mask, feat_all].to_numpy(np.float32)
    X_all_te = df.loc[te_mask, feat_all].to_numpy(np.float32)

    X_bay_tr = df.loc[tr_mask, feat_bay].to_numpy(np.float32)
    X_bay_unl = df.loc[unl_mask, feat_bay].to_numpy(np.float32)
    X_bay_te = df.loc[te_mask, feat_bay].to_numpy(np.float32)

    X_cmp_tr = df.loc[tr_mask, feat_compact].to_numpy(np.float32)
    X_cmp_unl = df.loc[unl_mask, feat_compact].to_numpy(np.float32)
    X_cmp_te = df.loc[te_mask, feat_compact].to_numpy(np.float32)

    specs = [
        ("cb_bay", "cb", X_bay_tr, X_bay_unl, X_bay_te, False),
        ("cb_cmp", "cb", X_cmp_tr, X_cmp_unl, X_cmp_te, False),
        ("xgb_bay", "xgb", X_bay_tr, X_bay_unl, X_bay_te, False),
        ("xgb_clean", "xgb", X_cmp_tr, X_cmp_unl, X_cmp_te, True),
        ("lgb_cmp", "lgb", X_cmp_tr, X_cmp_unl, X_cmp_te, False),
        ("lgb_bay", "lgb", X_bay_tr, X_bay_unl, X_bay_te, False),
        ("et_v8", "et", X_cmp_tr, X_cmp_unl, X_cmp_te, False),
        ("mlp_v8", "mlp", X_cmp_tr, X_cmp_unl, X_cmp_te, False),
    ]

    results: Dict[str, Dict[str, np.ndarray]] = {}
    for name, kind, Xtr, Xun, Xte, use_clean in specs:
        cache_file = STAGE1_DIR / f"{mode}_{name}.npz"
        if cache_file.exists() and not force:
            z = np.load(cache_file)
            results[name] = {"oof": z["oof"], "punl": z["punl"], "ptest": z["ptest"]}
            ll = log_loss(y, np.clip(z["oof"], 1e-6, 1.0 - 1e-6))
            mf1 = common.macro_f1(y, z["oof"].argmax(axis=1))
            print(f"[{mode}][cached] {name:10s}: logloss={ll:.5f} argmax_f1={mf1:.5f}", flush=True)
            continue

        t0 = time.time()
        oof = np.zeros((len(y), common.K), dtype=np.float32)
        punl = np.zeros((len(Xun), common.K), dtype=np.float32)
        ptest = np.zeros((len(Xte), common.K), dtype=np.float32)

        for f in range(5):
            va = folds == f
            tr = ~va
            sw = _fit_fold_internal_noise_weights(Xtr[tr], y[tr], seed=100 + f) if use_clean else None

            if kind == "lgb":
                m = lgb.LGBMClassifier(
                    n_estimators=1800,
                    num_leaves=20,
                    min_child_samples=100,
                    learning_rate=0.05,
                    colsample_bytree=0.35,
                    subsample=0.80,
                    subsample_freq=1,
                    reg_alpha=2.0,
                    reg_lambda=15.0,
                    min_split_gain=0.1,
                    max_bin=127,
                    n_jobs=-1,
                    random_state=42 + f,
                    verbose=-1,
                )
                m.fit(
                    Xtr[tr],
                    y[tr],
                    sample_weight=sw,
                    eval_set=[(Xtr[va], y[va])],
                    callbacks=[lgb.early_stopping(60, verbose=False)],
                )
                oof[va] = m.predict_proba(Xtr[va])
                punl += m.predict_proba(Xun) / 5.0
                ptest += m.predict_proba(Xte) / 5.0

            elif kind == "cb":
                m = cb.CatBoostClassifier(
                    iterations=2000,
                    depth=6,
                    learning_rate=0.05,
                    l2_leaf_reg=15.0,
                    loss_function="MultiClass",
                    task_type="GPU",
                    random_seed=42 + f,
                    early_stopping_rounds=70,
                    verbose=False,
                )
                m.fit(Xtr[tr], y[tr], eval_set=(Xtr[va], y[va]))
                oof[va] = m.predict_proba(Xtr[va])
                punl += m.predict_proba(Xun) / 5.0
                ptest += m.predict_proba(Xte) / 5.0

            elif kind == "xgb":
                m = xgb.XGBClassifier(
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
                    random_state=42 + f,
                )
                m.fit(Xtr[tr], y[tr], sample_weight=sw, eval_set=[(Xtr[va], y[va])], verbose=False)
                oof[va] = m.predict_proba(Xtr[va])
                punl += m.predict_proba(Xun) / 5.0
                ptest += m.predict_proba(Xte) / 5.0

            elif kind == "et":
                med = np.nanmedian(Xtr[tr], axis=0)
                med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)

                def imp_mat(M: np.ndarray) -> np.ndarray:
                    out = M.copy()
                    nan_r, nan_c = np.where(~np.isfinite(out))
                    if len(nan_r) > 0:
                        out[nan_r, nan_c] = med[nan_c]
                    return out

                m = ExtraTreesClassifier(
                    n_estimators=240,
                    max_depth=18,
                    min_samples_leaf=10,
                    max_features=0.18,
                    n_jobs=-1,
                    random_state=42 + f,
                )
                m.fit(imp_mat(Xtr[tr]), y[tr])
                oof[va] = m.predict_proba(imp_mat(Xtr[va]))
                punl += m.predict_proba(imp_mat(Xun)) / 5.0
                ptest += m.predict_proba(imp_mat(Xte)) / 5.0

            elif kind == "mlp":
                tr_raw = Xtr[tr]
                nan_mask_cols = np.isnan(tr_raw).mean(axis=0) > 0.01
                med = np.nanmedian(tr_raw, axis=0)
                med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)

                def prep_mlp(M: np.ndarray) -> np.ndarray:
                    nan_ind = np.isnan(M[:, nan_mask_cols]).astype(np.float32)
                    clean = M.copy()
                    r_idx, c_idx = np.where(~np.isfinite(clean))
                    if len(r_idx) > 0:
                        clean[r_idx, c_idx] = med[c_idx]
                    clean = np.sign(clean) * np.log1p(np.abs(clean))
                    return np.hstack([clean, nan_ind])

                M_tr = prep_mlp(tr_raw)
                mu = M_tr.mean(axis=0)
                sd = np.maximum(M_tr.std(axis=0), 1e-4)
                M_tr = np.clip((M_tr - mu) / sd, -6.0, 6.0).astype(np.float32)
                M_va = np.clip((prep_mlp(Xtr[va]) - mu) / sd, -6.0, 6.0).astype(np.float32)
                M_un = np.clip((prep_mlp(Xun) - mu) / sd, -6.0, 6.0).astype(np.float32)
                M_te = np.clip((prep_mlp(Xte) - mu) / sd, -6.0, 6.0).astype(np.float32)

                mlp = _FastNumpyResMLP(in_dim=M_tr.shape[1], hidden=256, k=common.K, seed=42 + f)
                mlp.fit(M_tr, y[tr], M_va, y[va], epochs=16, bs=256, lr=1.8e-3, wd=3e-4, smooth=0.05, seed=42 + f)
                oof[va] = mlp.predict_proba(M_va)
                punl += mlp.predict_proba(M_un) / 5.0
                ptest += mlp.predict_proba(M_te) / 5.0

        _save_stage1(mode, name, oof, punl, ptest)
        results[name] = {"oof": oof, "punl": punl, "ptest": ptest}
        ll = log_loss(y, np.clip(oof, 1e-6, 1.0 - 1e-6))
        mf1 = common.macro_f1(y, oof.argmax(axis=1))
        print(f"[{mode}] {name:10s}: logloss={ll:.5f} argmax_f1={mf1:.5f} ({time.time() - t0:.1f}s)", flush=True)

    # Report unweighted log-odds ensemble of Stage-1 models
    if len(results) >= 2:
        log_ens = sum(np.log(np.clip(v["oof"], 1e-6, 1.0)) for v in results.values()) / len(results)
        p_ens = _softmax(log_ens)
        ll_ens = log_loss(y, np.clip(p_ens, 1e-6, 1.0 - 1e-6))
        mf1_ens = common.macro_f1(y, p_ens.argmax(axis=1))
        print(f"[{mode}] STAGE1_MEAN_LOGODDS ({len(results)} models): logloss={ll_ens:.5f} argmax_f1={mf1_ens:.5f}", flush=True)

    print(f"[{mode}] Stage-1 complete in {time.time() - t_start:.1f}s", flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["time", "latitude"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for m in args.modes:
        run_stage1(m, force=args.force)
