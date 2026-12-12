"""Cross-fitted V8 domain specialists + hierarchical family Empirical Bayes + regularized track-kernel expert."""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import catboost as cb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

import common

SPEC_DIR = common.ART_V8 / "specialists"


def _impute_and_scale(X_tr: np.ndarray, X_list: List[np.ndarray]) -> Tuple[np.ndarray, List[np.ndarray]]:
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)

    def _fill(M: np.ndarray) -> np.ndarray:
        out = M.copy()
        ri, ci = np.where(~np.isfinite(out))
        if len(ri) > 0:
            out[ri, ci] = med[ci]
        return out

    F_tr = _fill(X_tr)
    mu = F_tr.mean(axis=0)
    sd = np.maximum(F_tr.std(axis=0), 1e-4)
    F_tr_s = np.clip((F_tr - mu) / sd, -6.0, 6.0)
    scaled_others = [np.clip((_fill(M) - mu) / sd, -6.0, 6.0) for M in X_list]
    return F_tr_s, scaled_others


def build_hierarchical_family_prior(mode: str, alpha_sig: float = 6.0, alpha_beh: float = 18.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly fold-internal smoothed Empirical-Bayes family distribution Pf."""
    x_meta, y = common.load_data()
    tr_mask = (x_meta["split"] == "train").to_numpy()
    unl_mask = (x_meta["split"] == "unlabelled").to_numpy()
    te_mask = (x_meta["split"] == "test").to_numpy()

    folds, _ = common.pair_clean_folds(x_meta[tr_mask], mode)
    fam_all = x_meta["fam"].astype(str).to_numpy()
    fam_tr = fam_all[tr_mask]
    fam_unl = fam_all[unl_mask]
    fam_te = fam_all[te_mask]

    pf_oof = np.zeros((len(y), common.K), dtype=np.float32)
    for f in range(5):
        va = folds == f
        tr = ~va
        glob = np.bincount(y[tr], minlength=common.K).astype(np.float64) + 1.0
        glob /= glob.sum()

        fam_counts: Dict[str, np.ndarray] = {}
        for fam_val in np.unique(fam_tr[tr]):
            m = tr & (fam_tr == fam_val)
            c = np.bincount(y[m], minlength=common.K).astype(np.float64)
            alp = alpha_sig if fam_val.startswith("f_") else alpha_beh
            p_f = (c + alp * glob) / (c.sum() + alp)
            fam_counts[fam_val] = p_f

        for i in np.flatnonzero(va):
            pf_oof[i] = fam_counts.get(fam_tr[i], glob)

    # Full train prior for BB
    glob_full = np.bincount(y, minlength=common.K).astype(np.float64) + 1.0
    glob_full /= glob_full.sum()
    fam_full: Dict[str, np.ndarray] = {}
    for fam_val in np.unique(fam_tr):
        m = fam_tr == fam_val
        c = np.bincount(y[m], minlength=common.K).astype(np.float64)
        alp = alpha_sig if fam_val.startswith("f_") else alpha_beh
        fam_full[fam_val] = (c + alp * glob_full) / (c.sum() + alp)

    pf_unl = np.array([fam_full.get(fv, glob_full) for fv in fam_unl], dtype=np.float32)
    pf_te = np.array([fam_full.get(fv, glob_full) for fv in fam_te], dtype=np.float32)
    return pf_oof, pf_unl, pf_te


def _fit_subset_specialist(
    name: str,
    df: pd.DataFrame,
    x_meta: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    feat_cols: List[str],
    cand_mask_all: np.ndarray,
    target_classes: List[int],
    mode: str,
) -> Dict[str, np.ndarray]:
    """
    Train a specialist (CatBoost depth=4 min_leaf=4 + ExtraTrees min_leaf=3 + L2 Logistic)
    restricted to candidates matching `cand_mask_all`.
    Returns `(N, len(target_classes) + 1)` probability matrix where columns 0..m-1 are
    the target classes and col m is 'other', initialized to NaN outside `cand_mask_all`.
    """
    tr_mask = (x_meta["split"] == "train").to_numpy()
    unl_mask = (x_meta["split"] == "unlabelled").to_numpy()
    te_mask = (x_meta["split"] == "test").to_numpy()

    X_tr_raw = df.loc[tr_mask, feat_cols].to_numpy(np.float32)
    X_un_raw = df.loc[unl_mask, feat_cols].to_numpy(np.float32)
    X_te_raw = df.loc[te_mask, feat_cols].to_numpy(np.float32)

    m_tr = cand_mask_all[tr_mask]
    m_un = cand_mask_all[unl_mask]
    m_te = cand_mask_all[te_mask]

    n_out = len(target_classes) + 1
    cls_to_local = {c: idx for idx, c in enumerate(target_classes)}
    y_loc = np.array([cls_to_local.get(int(yi), len(target_classes)) for yi in y], dtype=np.int32)

    oof = np.full((len(y), n_out), np.nan, dtype=np.float32)
    punl = np.full((unl_mask.sum(), n_out), np.nan, dtype=np.float32)
    ptest = np.full((te_mask.sum(), n_out), np.nan, dtype=np.float32)

    if m_tr.sum() < 20:
        return {"oof": oof, "punl": punl, "ptest": ptest}

    punl_acc = np.zeros((m_un.sum(), n_out), dtype=np.float64)
    ptest_acc = np.zeros((m_te.sum(), n_out), dtype=np.float64)

    for f in range(5):
        va = (folds == f) & m_tr
        tr = (folds != f) & m_tr
        if va.sum() == 0 or tr.sum() < 15:
            continue

        present_cls = np.unique(y_loc[tr])
        if len(present_cls) < 2:
            continue
        # Build shallow CatBoost + ET + Logistic
        X_tr_f, (X_va_f, X_un_f, X_te_f) = _impute_and_scale(
            X_tr_raw[tr],
            [X_tr_raw[va], X_un_raw[m_un], X_te_raw[m_te]],
        )

        # Logistic Regression
        lr = LogisticRegression(C=0.25, max_iter=1000)
        lr.fit(X_tr_f, y_loc[tr])
        p_va_lr = np.zeros((va.sum(), n_out), dtype=np.float64)
        p_un_lr = np.zeros((m_un.sum(), n_out), dtype=np.float64)
        p_te_lr = np.zeros((m_te.sum(), n_out), dtype=np.float64)
        p_va_lr[:, lr.classes_] = lr.predict_proba(X_va_f)
        if len(X_un_f) > 0:
            p_un_lr[:, lr.classes_] = lr.predict_proba(X_un_f)
        if len(X_te_f) > 0:
            p_te_lr[:, lr.classes_] = lr.predict_proba(X_te_f)

        # ExtraTrees with small leaves
        et = ExtraTreesClassifier(n_estimators=260, min_samples_leaf=3, max_features=0.45, n_jobs=-1, random_state=42 + f)
        et.fit(X_tr_f, y_loc[tr])
        p_va_et = np.zeros((va.sum(), n_out), dtype=np.float64)
        p_un_et = np.zeros((m_un.sum(), n_out), dtype=np.float64)
        p_te_et = np.zeros((m_te.sum(), n_out), dtype=np.float64)
        p_va_et[:, et.classes_] = et.predict_proba(X_va_f)
        if len(X_un_f) > 0:
            p_un_et[:, et.classes_] = et.predict_proba(X_un_f)
        if len(X_te_f) > 0:
            p_te_et[:, et.classes_] = et.predict_proba(X_te_f)

        # CatBoost (GPU for large subsets, CPU with small leaf cap for small subsets)
        loss_fn = "Logloss" if len(present_cls) == 2 else "MultiClass"
        use_gpu = (m_tr.sum() > 3000) and (len(present_cls) > 2)
        cb_kwargs = dict(
            iterations=650,
            depth=4,
            learning_rate=0.04,
            l2_leaf_reg=6.0,
            loss_function=loss_fn,
            random_seed=42 + f,
            early_stopping_rounds=50,
            verbose=False,
        )
        if use_gpu:
            cb_kwargs["task_type"] = "GPU"
        else:
            cb_kwargs["min_data_in_leaf"] = 4
        cb_m = cb.CatBoostClassifier(**cb_kwargs)
        # Re-index classes safely 0..L-1 if gaps exist
        remap = {c: idx for idx, c in enumerate(present_cls)}
        y_cb_tr = np.array([remap[int(c)] for c in y_loc[tr]])
        # Evaluate only on classes seen in tr for early stopping stability
        in_tr_mask = np.isin(y_loc[va], present_cls)
        if in_tr_mask.sum() >= 5:
            y_cb_va = np.array([remap[int(c)] for c in y_loc[va][in_tr_mask]])
            cb_m.fit(X_tr_raw[tr], y_cb_tr, eval_set=(X_tr_raw[va][in_tr_mask], y_cb_va))
        else:
            cb_m.fit(X_tr_raw[tr], y_cb_tr)

        def _expand_cb(M: np.ndarray) -> np.ndarray:
            if len(M) == 0:
                return np.zeros((0, n_out), dtype=np.float64)
            out = np.zeros((len(M), n_out), dtype=np.float64)
            pr = cb_m.predict_proba(M)
            for idx, orig_c in enumerate(present_cls):
                out[:, orig_c] = pr[:, idx]
            return out

        p_va_cb = _expand_cb(X_tr_raw[va])
        p_un_cb = _expand_cb(X_un_raw[m_un])
        p_te_cb = _expand_cb(X_te_raw[m_te])

        # Blend geometric/linear cleanly
        p_va = 0.45 * p_va_cb + 0.30 * p_va_et + 0.25 * p_va_lr
        oof[va] = np.clip(p_va, 1e-5, 1.0 - 1e-5)
        oof[va] /= oof[va].sum(axis=1, keepdims=True)

        if len(X_un_f) > 0:
            p_un = 0.45 * p_un_cb + 0.30 * p_un_et + 0.25 * p_un_lr
            punl_acc += p_un / 5.0
        if len(X_te_f) > 0:
            p_te = 0.45 * p_te_cb + 0.30 * p_te_et + 0.25 * p_te_lr
            ptest_acc += p_te / 5.0

    if m_un.any():
        punl_acc = np.clip(punl_acc, 1e-5, 1.0)
        punl_acc /= punl_acc.sum(axis=1, keepdims=True)
        punl[m_un] = punl_acc.astype(np.float32)
    if m_te.any():
        ptest_acc = np.clip(ptest_acc, 1e-5, 1.0)
        ptest_acc /= ptest_acc.sum(axis=1, keepdims=True)
        ptest[m_te] = ptest_acc.astype(np.float32)

    # Log AUCs on positive candidate classes
    aucs = []
    for loc_idx, orig_c in enumerate(target_classes):
        yt = (y[m_tr] == orig_c).astype(int)
        if yt.sum() >= 5 and yt.sum() < len(yt):
            a = roc_auc_score(yt, oof[m_tr, loc_idx])
            aucs.append(f"{common.CLASSES[orig_c]}={a:.4f}")
    print(f"[{mode}] spec_{name:16s}: n_tr={m_tr.sum():5d} n_te={m_te.sum():5d} | " + ", ".join(aucs), flush=True)
    return {"oof": oof, "punl": punl, "ptest": ptest}


def run_kernel_specialist(mode: str) -> Dict[str, np.ndarray]:
    """Regularized PCA(96) + L2 LogisticRegression over V7 multiscale track kernels inside pair-clean CV."""
    x_meta, y = common.load_data()
    tr_mask = (x_meta["split"] == "train").to_numpy()
    folds, _ = common.pair_clean_folds(x_meta[tr_mask], mode)

    k_tr = pd.read_parquet(common.ART / "v7" / "kernel_train.parquet").reindex(x_meta.index[tr_mask]).to_numpy(np.float32)
    k_te = pd.read_parquet(common.ART / "v7" / "kernel_test.parquet").reindex(x_meta.index[x_meta["split"] == "test"]).to_numpy(np.float32)

    # Replace inf/nan safely
    k_tr = np.where(np.isfinite(k_tr), k_tr, 0.0)
    k_te = np.where(np.isfinite(k_te), k_te, 0.0)

    oof = np.zeros((len(y), common.K), dtype=np.float32)
    ptest = np.zeros((len(k_te), common.K), dtype=np.float32)

    for f in range(5):
        va = folds == f
        tr = ~va
        sc = StandardScaler()
        Z_tr = np.clip(sc.fit_transform(k_tr[tr]), -6.0, 6.0)
        Z_va = np.clip(sc.transform(k_tr[va]), -6.0, 6.0)
        Z_te = np.clip(sc.transform(k_te), -6.0, 6.0)

        pca = PCA(n_components=96, random_state=42 + f)
        P_tr = pca.fit_transform(Z_tr)
        P_va = pca.transform(Z_va)
        P_te = pca.transform(Z_te)

        lr = LogisticRegression(C=0.08, max_iter=600)
        lr.fit(P_tr, y[tr])
        oof[va] = lr.predict_proba(P_va)
        ptest += lr.predict_proba(P_te) / 5.0

    ll = log_loss(y, np.clip(oof, 1e-6, 1.0 - 1e-6))
    print(f"[{mode}] spec_kernel_pca96 : logloss={ll:.5f} argmax_f1={common.macro_f1(y, oof.argmax(1)):.5f}", flush=True)
    return {"oof": oof, "ptest": ptest}


def run_specialists(mode: str) -> None:
    t0 = time.time()
    common.ensure_dirs()
    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    x_meta, y = common.load_data()
    df = pd.read_parquet(common.ART_V8 / "features_v8.parquet").reindex(x_meta.index)
    tr_mask = (x_meta["split"] == "train").to_numpy()
    folds, _ = common.pair_clean_folds(x_meta[tr_mask], mode)
    all_cols = list(df.columns)

    def pick(prefixes: Tuple[str, ...], explicit: List[str]) -> List[str]:
        out = [c for c in explicit if c in all_cols]
        for c in all_cols:
            if c.startswith(prefixes) and c not in out:
                out.append(c)
        return out

    # 0. Hierarchical family Empirical-Bayes prior
    pf_oof, pf_unl, pf_te = build_hierarchical_family_prior(mode)
    np.savez_compressed(SPEC_DIR / f"{mode}_pf.npz", oof=pf_oof, punl=pf_unl, ptest=pf_te)

    # 1. Distress & Rescue specialist (tug + distress + non-tug rescuer candidates)
    cand_rescue = (
        x_meta["fam"].isin(["f_distress", "f_tow"]).to_numpy()
        | (df["nav2_any"].fillna(0).to_numpy() > 0)
        | (df["pt_nav2"].fillna(0).to_numpy() > 0)
        | (df["enc10_rescuer_score"].fillna(0).to_numpy() > 0)
        | (df["enc10_towed_score"].fillna(0).to_numpy() > 0)
    )
    feats_rescue = pick(
        ("dm_", "v8_flow_", "v8_sog_", "v8_nav2_", "v8_dr_", "enc10_"),
        [
            "vessel_type", "arch", "fam", "nav2_any", "nav2", "nav1", "nav0", "pt_nav2", "pt_vtype",
            "partner_cnt", "partner_sog", "partner_own_sog", "partner_dmean", "sog_q50", "sog_cv",
            "sog_q50_rg_arch", "sog_cv_rg_arch", "T", "T_rg_sea", "rssi_T_med", "rssi_T_med_rg_arch",
            "near_port_km", "near_port_km_rg_sea", "v8_pc_before", "v8_pc_after", "v8_seq_nav2_mean",
            "v8_seq_nav2_halfdiff", "v8_seq_sog_halfdiff", "wind_med_rg_sea", "wave_med_rg_sea",
        ],
    )
    res_rescue = _fit_subset_specialist(
        "rescue_distress", df, x_meta, y, folds, feats_rescue, cand_rescue,
        [common.CI["rescue_assist"], common.CI["drifting_breakdown"], common.CI["at_anchor"], common.CI["rendezvous_wait"]],
        mode,
    )
    np.savez_compressed(SPEC_DIR / f"{mode}_rescue_distress.npz", **res_rescue)

    # 2. Permit & Unlicensed Fishing specialist
    cand_perm = (x_meta["vessel_type"] == "fishing").to_numpy() | x_meta["fam"].isin(["f_nolic", "f_gear", "f_mpa"]).to_numpy()
    feats_perm = pick(
        ("v6p_", "v6d_", "doc7_", "v8_vis_", "v8_mpa_", "v8_seq_sec_lic", "v8_seq_lic_ok"),
        [
            "arch", "fam", "lic_n", "lic_n_region", "lic_trawl", "lic_longline", "lic_purse_seine",
            "licv_sec_lic", "licv_date_ok", "licv_all_ok", "fishing_pings", "lic_valid_now", "lic_valid_now_region",
            "lic_days_to_expiry", "lic_days_since_start", "lic_any", "lic_gear_match", "lic_gear_match_reg",
            "lic_gear_match_valid", "lic_valid_reg", "gear_mismatch", "no_licence",
            "old_coverage", "old_matched", "old_unused", "old_covered_pings", "old_share_covered",
            "v8_log_L", "v8_log_gt", "v8_gt_per_L3", "v8_draught_over_L", "v8_pc_before", "v8_pc_after",
            "mpa_frac", "v8_gap_crosses_mpa_cnt", "v8_turn_rev", "v8_cog_entropy",
        ],
    )
    res_perm = _fit_subset_specialist(
        "permits_fishing", df, x_meta, y, folds, feats_perm, cand_perm,
        [common.CI["unlicensed_fishing"], common.CI["mpa_fishing"], common.CI["trawling"], common.CI["longlining"], common.CI["purse_seining"]],
        mode,
    )
    np.savez_compressed(SPEC_DIR / f"{mode}_permits_fishing.npz", **res_perm)

    # 3. Identity Swap specialist (all anomalous dims/draught/jumps/handoffs)
    cand_swap = (
        x_meta["fam"].eq("f_dims").to_numpy()
        | (df["dims_changes"].fillna(0).to_numpy() > 0)
        | (df["draught_changes"].fillna(0).to_numpy() > 0)
        | (df["jumps30"].fillna(0).to_numpy() > 0)
        | (df["jump_handoff_score"].fillna(0).to_numpy() > 0.25)
        | (df["swap_score"].fillna(999).to_numpy() < 150)
        | (df["len_mismatch"].fillna(0).to_numpy() > 0)
    )
    feats_swap = pick(
        ("jump_handoff_", "v8_dr_", "v8_impl_", "v8_seq_dr_rel", "v8_seq_rssi_res"),
        [
            "vessel_type", "arch", "fam", "dims_changes", "dim_bow_nuniq", "dim_stern_nuniq",
            "draught_nuniq", "draught_changes", "draught_rng", "v8_draught_rel_rng", "v8_draught_over_L",
            "len_mismatch", "jumps30", "jumps60", "jump_km_max", "swap_score", "swap_min_d",
            "rh_flag_n", "v8_rh_flag_cnt", "flag_foc", "has_imo", "enc10_dmin", "enc10_dmin_rg_sea",
            "enc10_new_partner_not_in_v4", "v8_frozen_cog", "v8_zero_move", "v8_axis_jump",
            "v6r_longest_rssi_jump", "v6r_longest_receiver_switch",
        ],
    )
    res_swap = _fit_subset_specialist(
        "identity_swap", df, x_meta, y, folds, feats_swap, cand_swap,
        [common.CI["identity_swap"], common.CI["gps_spoofing"], common.CI["catch_transshipment"], common.CI["fuel_transfer"]],
        mode,
    )
    np.savez_compressed(SPEC_DIR / f"{mode}_identity_swap.npz", **res_swap)

    # 4. Pairs & Encounter Transfer specialist (10-min interpolated encounters + pair families)
    cand_pair = (
        x_meta["fam"].isin(["f_pair", "f_fuel", "f_catch"]).to_numpy()
        | (df["partner_cnt"].fillna(0).to_numpy() > 0)
        | (df["enc10_n_partners_lt5"].fillna(0).to_numpy() > 0)
    )
    feats_pair = pick(
        ("enc10_", "v8_sog_", "v8_seq_sog_", "v8_impl_", "v8_dr_"),
        [
            "vessel_type", "arch", "fam", "partner_cnt", "partner_dmean", "partner_sog", "partner_own_sog",
            "partner_span", "n_partners2", "partner_frac", "pt_sog_q50", "pt_sog_std", "pt_nav7",
            "pt_nav1", "pt_nav2", "pt_length_m", "pt_draught_changes", "pt_T", "pt_vtype",
            "sog_std", "sog_std_rg_arch", "sog_cv", "sog_cv_rg_arch", "dsog_med", "draught_changes",
            "v8_draught_rel_rng", "dest_closing_rel", "near_offshore_anchorage_km", "v8_speed_regimes_cnt",
            "old_ds8_s", "old_partner_draught_r", "old_partner_sog_m",
        ],
    )
    res_pair = _fit_subset_specialist(
        "encounters_pair", df, x_meta, y, folds, feats_pair, cand_pair,
        [common.CI["catch_transshipment"], common.CI["fuel_transfer"], common.CI["rendezvous_wait"]],
        mode,
    )
    np.savez_compressed(SPEC_DIR / f"{mode}_encounters_pair.npz", **res_pair)

    # 5. Kernel PCA specialist
    res_kern = run_kernel_specialist(mode)
    np.savez_compressed(SPEC_DIR / f"{mode}_kernel.npz", **res_kern)
    print(f"[{mode}] All specialists finished in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    for m in ("time", "latitude"):
        run_specialists(m)
