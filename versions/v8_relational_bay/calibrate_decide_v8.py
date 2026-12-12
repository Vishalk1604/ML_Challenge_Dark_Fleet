"""Stage-3 Meta-Ensemble Calibration, Rank Specialists, Family Empirical-Bayes, Bay-Invariant Distress, and Expected Macro-F1 Decisions."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import log_loss

import common

V4_DIR = common.ROOT / "versions" / "v4_ensemble"
if str(V4_DIR) not in sys.path:
    sys.path.insert(0, str(V4_DIR))
import decide as v4_decide  # noqa: E402


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return np.clip(e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12), 1e-7, 1.0)


def _log(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p.astype(np.float64), 1e-6, 1.0))


def load_all_components(
    mode: str, include_hybrid_nn: bool = False
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], Dict[str, Dict[str, np.ndarray]], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load Stage-1 models, Stage-2 Bay-Adapted models, Kernel PCA, Specialists, and Pf."""
    models: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    s1_names = ["cb_bay", "cb_cmp", "xgb_bay", "xgb_clean", "lgb_cmp", "lgb_bay", "et_v8", "mlp_v8"]
    for name in s1_names:
        p = common.ART_V8 / "stage1" / f"{mode}_{name}.npz"
        if p.exists():
            z = np.load(p)
            models[name] = (z["oof"], z["punl"], z["ptest"])

    s2_path = common.ART_V8 / "stage2" / f"{mode}_bay_adapt.npz"
    if s2_path.exists():
        z2 = np.load(s2_path)
        models["bay_cb"] = (z2["oof_cb"], z2["punl_cb"], z2["ptest_cb"])
        models["bay_xgb"] = (z2["oof_xgb"], z2["punl_xgb"], z2["ptest_xgb"])

    k_path = common.ART_V8 / "specialists" / f"{mode}_kernel.npz"
    if k_path.exists():
        zk = np.load(k_path)
        punl_k = np.full((25000, common.K), 1.0 / common.K, dtype=np.float32)
        models["spec_kernel"] = (zk["oof"], punl_k, zk["ptest"])

    if include_hybrid_nn:
        for nn_name in ("nn1", "nn2"):
            oof_nn = np.load(common.ART / f"oof_{nn_name}.npy")
            punl_nn = np.load(common.ART / f"punl_{nn_name}.npy")
            ptest_nn = np.load(common.ART / f"ptest_{nn_name}.npy")
            models[f"seq_{nn_name}"] = (oof_nn, punl_nn, ptest_nn)

    pf_z = np.load(common.ART_V8 / "specialists" / f"{mode}_pf.npz")
    pf = (pf_z["oof"], pf_z["punl"], pf_z["ptest"])

    specs: Dict[str, Dict[str, np.ndarray]] = {}
    for sp_name in ("permits_fishing", "identity_swap", "encounters_pair"):
        sp_p = common.ART_V8 / "specialists" / f"{mode}_{sp_name}.npz"
        if sp_p.exists():
            zs = np.load(sp_p)
            specs[sp_name] = {"oof": zs["oof"], "punl": zs["punl"], "ptest": zs["ptest"]}

    return models, specs, pf


def fit_convex_logodds_stack(
    model_dict: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    y: np.ndarray,
    folds: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit non-negative log-odds ensemble weights + temperature strictly inside each fold (analytical gradient)."""
    names = sorted(model_dict.keys())
    m_cnt = len(names)
    logs_oof = np.stack([_log(model_dict[k][0]) for k in names], axis=0)
    logs_unl = np.stack([_log(model_dict[k][1]) for k in names], axis=0)
    logs_te = np.stack([_log(model_dict[k][2]) for k in names], axis=0)

    n_tr = len(y)
    oof_stack = np.zeros((n_tr, common.K), dtype=np.float64)
    unl_stack = np.zeros((logs_unl.shape[1], common.K), dtype=np.float64)
    te_stack = np.zeros((logs_te.shape[1], common.K), dtype=np.float64)
    w_hist = np.zeros((5, m_cnt), dtype=np.float64)

    for f in range(5):
        va = folds == f
        tr = ~va
        L_tr = logs_oof[:, tr, :]
        y_sub = y[tr]
        idx_r = np.arange(len(y_sub))

        def obj_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            raw_w = params[:m_cnt]
            temp = np.exp(params[m_cnt])
            e_w = np.exp(raw_w - raw_w.max())
            w = e_w / e_w.sum()
            B = np.tensordot(w, L_tr, axes=(0, 0)) / temp
            B -= B.max(axis=1, keepdims=True)
            eb = np.exp(B)
            P = eb / eb.sum(axis=1, keepdims=True)
            nll = -np.log(np.clip(P[idx_r, y_sub], 1e-12, 1.0)).mean() + 1e-4 * np.sum(raw_w ** 2)
            dB = P
            dB[idx_r, y_sub] -= 1.0
            dB /= len(y_sub)
            dw = np.einsum("nk,mnk->m", dB, L_tr) / temp
            drw = w * (dw - np.sum(w * dw)) + 2e-4 * raw_w
            dt_log = -np.sum(dB * B)
            return float(nll), np.append(drw, dt_log)

        init = np.zeros(m_cnt + 1, dtype=np.float64)
        res = minimize(obj_grad, init, jac=True, method="L-BFGS-B", bounds=[(-4.0, 4.0)] * m_cnt + [(-0.7, 0.7)])
        raw_w = res.x[:m_cnt]
        temp = float(np.exp(res.x[m_cnt]))
        e_w = np.exp(raw_w - raw_w.max())
        w = e_w / e_w.sum()
        w_hist[f] = w

        oof_stack[va] = _softmax(np.tensordot(w, logs_oof[:, va, :], axes=(0, 0)) / temp)
        unl_stack += _softmax(np.tensordot(w, logs_unl, axes=(0, 0)) / temp) / 5.0
        te_stack += _softmax(np.tensordot(w, logs_te, axes=(0, 0)) / temp) / 5.0

    print("  Stack weights avg:", {n: round(float(w_hist[:, i].mean()), 3) for i, n in enumerate(names)}, flush=True)
    return oof_stack, unl_stack, te_stack, w_hist.mean(axis=0)


def integrate_specialists_and_family_prior(
    p_oof: np.ndarray,
    p_unl: np.ndarray,
    p_te: np.ndarray,
    specs: Dict[str, Dict[str, np.ndarray]],
    pf: Tuple[np.ndarray, np.ndarray, np.ndarray],
    x_meta: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Combine stacked probabilities with:
      (a) rank-preserving small-leaf specialist relative likelihoods within candidate class subsets,
      (b) cross-fitted group Empirical-Bayes family prior shrinkage Pf.
    """
    spec_targets = {
        "permits_fishing": [common.CI["unlicensed_fishing"], common.CI["mpa_fishing"], common.CI["trawling"], common.CI["longlining"], common.CI["purse_seining"]],
        "identity_swap": [common.CI["identity_swap"], common.CI["gps_spoofing"], common.CI["catch_transshipment"], common.CI["fuel_transfer"]],
        "encounters_pair": [common.CI["catch_transshipment"], common.CI["fuel_transfer"], common.CI["rendezvous_wait"]],
    }

    def apply_spec_rank_only(p_base: np.ndarray, sp_probs: np.ndarray, cls_list: List[int], lam: float) -> np.ndarray:
        valid = np.isfinite(sp_probs[:, 0])
        if not valid.any() or lam <= 1e-5:
            return p_base
        out = p_base.copy()
        sub = out[valid][:, cls_list]
        mass_base = np.clip(sub.sum(axis=1, keepdims=True), 1e-6, 1.0)
        rel_base = sub / mass_base
        sp_sub = np.clip(sp_probs[valid][:, :-1], 1e-6, 1.0)
        rel_sp = sp_sub / np.clip(sp_sub.sum(axis=1, keepdims=True), 1e-6, 1.0)
        log_rel = (1.0 - lam) * np.log(np.clip(rel_base, 1e-6, 1.0)) + lam * np.log(np.clip(rel_sp, 1e-6, 1.0))
        rel_mix = np.exp(log_rel - log_rel.max(axis=1, keepdims=True))
        rel_mix /= rel_mix.sum(axis=1, keepdims=True)
        for j, c in enumerate(cls_list):
            out[valid, c] = rel_mix[:, j] * mass_base[:, 0]
        return out

    cur_oof, cur_unl, cur_te = p_oof.copy(), p_unl.copy(), p_te.copy()

    for sp_name, cls_list in spec_targets.items():
        if sp_name not in specs:
            continue
        sp = specs[sp_name]
        next_oof = cur_oof.copy()
        lams = []
        for f in range(5):
            va = folds == f
            tr = ~va
            valid_tr = tr & np.isfinite(sp["oof"][:, 0])
            best_lam, best_ll = 0.0, 999.0
            for lam in (0.0, 0.08, 0.16, 0.24, 0.32):
                cand = apply_spec_rank_only(cur_oof[valid_tr], sp["oof"][valid_tr], cls_list, lam)
                ll = log_loss(y[valid_tr], np.clip(cand, 1e-6, 1.0), labels=list(range(common.K)))
                if ll < best_ll:
                    best_ll = ll
                    best_lam = lam
            lams.append(best_lam)
            next_oof[va] = apply_spec_rank_only(cur_oof[va], sp["oof"][va], cls_list, best_lam)
        lam_mean = float(np.mean(lams))
        cur_oof = next_oof
        cur_unl = apply_spec_rank_only(cur_unl, sp["punl"], cls_list, lam_mean)
        cur_te = apply_spec_rank_only(cur_te, sp["ptest"], cls_list, lam_mean)
        print(f"  Specialist {sp_name:16s} rank-lambda={lam_mean:.3f}", flush=True)

    tr_mask = (x_meta["split"] == "train").to_numpy()
    unl_mask = (x_meta["split"] == "unlabelled").to_numpy()
    te_mask = (x_meta["split"] == "test").to_numpy()

    fam_tr = x_meta.loc[tr_mask, "fam"].astype(str).to_numpy()
    fam_unl = x_meta.loc[unl_mask, "fam"].astype(str).to_numpy()
    fam_te = x_meta.loc[te_mask, "fam"].astype(str).to_numpy()
    vc = pd.Series(fam_tr).value_counts().to_dict()

    def fam_group(fm: str) -> str:
        if fm.startswith("f_"):
            cnt = vc.get(fm, 0)
            if cnt < 60:
                return "f_tiny"
            if cnt < 180:
                return "f_med"
            return "f_large"
        if fm in ("b_trawl", "b_drift", "b_drift_f", "b_longline", "b_research", "b_other"):
            return "b_stationary"
        return "b_dynamic"

    grp_tr = np.array([fam_group(fm) for fm in fam_tr])
    grp_unl = np.array([fam_group(fm) for fm in fam_unl])
    grp_te = np.array([fam_group(fm) for fm in fam_te])

    log_pf_tr, log_pf_unl, log_pf_te = _log(pf[0]), _log(pf[1]), _log(pf[2])
    log_c_tr, log_c_unl, log_c_te = _log(cur_oof), _log(cur_unl), _log(cur_te)

    fin_oof = np.zeros_like(cur_oof)
    fin_unl_log = log_c_unl.copy()
    fin_te_log = log_c_te.copy()

    beta_acc: Dict[str, List[float]] = {g: [] for g in np.unique(grp_tr)}
    for f in range(5):
        va = folds == f
        tr = ~va
        for g_name in np.unique(grp_tr):
            m_tr = tr & (grp_tr == g_name)
            m_va = va & (grp_tr == g_name)
            best_b, best_ll = 0.0, 999.0
            for b in (0.0, 0.08, 0.16, 0.25, 0.38, 0.55):
                p_try = _softmax((1.0 - b) * log_c_tr[m_tr] + b * log_pf_tr[m_tr])
                ll = -np.log(np.clip(p_try[np.arange(m_tr.sum()), y[m_tr]], 1e-6, 1.0)).mean()
                if ll < best_ll:
                    best_ll = ll
                    best_b = b
            beta_acc[g_name].append(best_b)
            if m_va.any():
                fin_oof[m_va] = _softmax((1.0 - best_b) * log_c_tr[m_va] + best_b * log_pf_tr[m_va])

    beta_mean = {g: float(np.mean(v)) for g, v in beta_acc.items()}
    print("  Family shrinkage betas:", {k: round(v, 3) for k, v in beta_mean.items()}, flush=True)
    for g_name, b_m in beta_mean.items():
        mu = grp_unl == g_name
        mt = grp_te == g_name
        if mu.any():
            fin_unl_log[mu] = (1.0 - b_m) * log_c_unl[mu] + b_m * log_pf_unl[mu]
        if mt.any():
            fin_te_log[mt] = (1.0 - b_m) * log_c_te[mt] + b_m * log_pf_te[mt]

    return fin_oof, _softmax(fin_unl_log), _softmax(fin_te_log)


def compute_bay_invariant_distress_scores(
    df: pd.DataFrame, x_meta: pd.DataFrame, folds: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly out-of-fold standardized 6-axis Bay-invariant kinematic composite inside f_distress:
    higher turning wobble (dcog_med_rg_arch, cog_entropy_rg_arch), lower DR ratio, lower min
    sustained speed, lower finish speed, and more port visit days distinguish rescue towing from drifting.
    """
    axes = [
        ("dcog_med_rg_arch", +1.0),
        ("v8_dr_sog_ratio_med_rg_arch", -1.0),
        ("v8_sog_min_roll5_rg_arch", -1.0),
        ("dm_finish_speed_rg_arch", -0.8),
        ("old_visit_days_mean", +0.6),
        ("v8_cog_entropy_rg_arch", +0.6),
    ]
    cols = [c for c, _ in axes]
    sgn = np.array([w for _, w in axes], dtype=np.float64)

    tr_mask = (x_meta["split"] == "train").to_numpy()
    te_mask = (x_meta["split"] == "test").to_numpy()
    fd_tr = x_meta.loc[tr_mask, "fam"].eq("f_distress").to_numpy()
    fd_te = x_meta.loc[te_mask, "fam"].eq("f_distress").to_numpy()

    X_fd_tr = df.loc[tr_mask, cols].iloc[fd_tr].to_numpy(np.float64)
    X_fd_te = df.loc[te_mask, cols].iloc[fd_te].to_numpy(np.float64)
    f_fd = folds[fd_tr]

    oof_sc = np.zeros(fd_tr.sum(), dtype=np.float64)
    te_sc = np.zeros(fd_te.sum(), dtype=np.float64)
    for f in range(5):
        va = f_fd == f
        tr = ~va
        med = np.nanmedian(X_fd_tr[tr], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xt = np.where(np.isfinite(X_fd_tr[tr]), X_fd_tr[tr], med)
        Xv = np.where(np.isfinite(X_fd_tr[va]), X_fd_tr[va], med)
        Xte = np.where(np.isfinite(X_fd_te), X_fd_te, med)
        mu = Xt.mean(axis=0)
        sd = np.maximum(Xt.std(axis=0), 1e-4)
        oof_sc[va] = ((Xv - mu) / sd) @ sgn
        te_sc += (((Xte - mu) / sd) @ sgn) / 5.0

    return oof_sc, te_sc, fd_tr


def run_calibration_and_decisions(mode: str, include_hybrid_nn: bool = False) -> Dict[str, object]:
    t0 = time.time()
    x_meta, y = common.load_data()
    tr_mask = (x_meta["split"] == "train").to_numpy()
    te_mask = (x_meta["split"] == "test").to_numpy()
    folds, comp = common.pair_clean_folds(x_meta[tr_mask], mode)
    b = common.load_baselines(mode)

    tag = "hybrid" if include_hybrid_nn else "pure"
    print(f"\n=== [{mode}] Calibrate & Decide ({tag}) ===", flush=True)
    models, specs, pf = load_all_components(mode, include_hybrid_nn=include_hybrid_nn)
    p_s_oof, p_s_unl, p_s_te, _ = fit_convex_logodds_stack(models, y, folds)
    ll_stack = log_loss(y, np.clip(p_s_oof, 1e-6, 1.0 - 1e-6))
    print(f"  Stack OOF logloss={ll_stack:.5f} (vs v4={log_loss(y, np.clip(b['v4_prob'], 1e-6, 1.0)):.5f})", flush=True)

    p_c_oof, p_c_unl, p_c_te = integrate_specialists_and_family_prior(
        p_s_oof, p_s_unl, p_s_te, specs, pf, x_meta, y, folds
    )
    ll_cal = log_loss(y, np.clip(p_c_oof, 1e-6, 1.0 - 1e-6))
    print(f"  Post-Specialist+Pf OOF logloss={ll_cal:.5f}", flush=True)

    df = pd.read_parquet(common.ART_V8 / "features_v8.parquet").reindex(x_meta.index)
    oof_fd_sc, te_fd_sc, fd_tr = compute_bay_invariant_distress_scores(df, x_meta, folds)
    fd_idx = np.flatnonzero(fd_tr)
    f_fd = folds[fd_tr]

    m_tow_tr = x_meta.loc[tr_mask, "fam"].eq("f_tow").to_numpy()
    m_tow_te = x_meta.loc[te_mask, "fam"].eq("f_tow").to_numpy()
    fd_te = x_meta.loc[te_mask, "fam"].eq("f_distress").to_numpy()

    def nontug_mask(sub_df: pd.DataFrame) -> np.ndarray:
        return (
            (sub_df["pt_nav2"].fillna(0).to_numpy() > 0)
            & (sub_df["nav2_any"].fillna(0).to_numpy() == 0)
            & (sub_df["enc10_rescuer_score"].fillna(0).to_numpy() >= 3.0)
            & (sub_df["sog_q50"].fillna(0).to_numpy() > 2.0)
            & (sub_df["enc10_best_pt_sog"].fillna(0).to_numpy() > 2.0)
        )

    m_nontug_tr = nontug_mask(df.loc[tr_mask])
    m_nontug_te = nontug_mask(df.loc[te_mask])

    def _guard_fuel_spillover(P: np.ndarray, is_b_fam: np.ndarray) -> np.ndarray:
        """Prevent rare fuel_transfer low-probability spillover inside stationary/drift b_* families."""
        out = P.copy()
        fc = common.CI["fuel_transfer"]
        low = is_b_fam & (out[:, fc] < 0.25)
        if low.any():
            out[low, fc] *= 0.25
            out[low] /= np.maximum(out[low].sum(axis=1, keepdims=True), 1e-12)
        return out

    is_b_tr = ~x_meta.loc[tr_mask, "fam"].astype(str).str.startswith("f_").to_numpy()
    is_b_te = ~x_meta.loc[te_mask, "fam"].astype(str).str.startswith("f_").to_numpy()

    # Global Expected Macro-F1 decisions on spillover-guarded calibrated probabilities
    pr_base_oof = v4_decide.ef1_decide(_guard_fuel_spillover(p_c_oof, is_b_tr))
    pr_base_te = v4_decide.ef1_decide(_guard_fuel_spillover(p_c_te, is_b_te))

    # Strictly out-of-fold select optimal rescue fraction inside f_distress balancing
    # source + Bay prior + mixed + family inside training folds!
    tp = pd.read_csv(common.ART / "v5" / "target_priors.csv").set_index("label").loc[common.CLASSES, "target_source_ratio"].to_numpy()
    pred_oof = pr_base_oof.copy()
    pred_oof[m_tow_tr] = common.CI["rescue_assist"]
    pred_oof[m_nontug_tr] = common.CI["rescue_assist"]

    frac_hist = []
    for f in range(5):
        va_l = f_fd == f
        tr_l = ~va_l
        tr_rows = folds != f
        # Objective on tr ONLY: balanced 0.25*src + 0.40*pri + 0.25*mix + 0.10*fam proxy using tp
        best_sc, best_frac = -1.0, 0.48
        w_src = np.ones(tr_rows.sum())
        w_pri = tp[y[tr_rows]]
        w_mix = 0.5 * w_src + 0.5 * w_pri
        for frac in (0.40, 0.44, 0.48, 0.52, 0.56):
            pr_try = pr_base_oof[tr_rows].copy()
            pr_try_full = pr_base_oof.copy()
            pr_try_full[m_tow_tr] = common.CI["rescue_assist"]
            pr_try_full[m_nontug_tr] = common.CI["rescue_assist"]
            thr_f = np.quantile(oof_fd_sc[tr_l], 1.0 - frac)
            pr_try_full[fd_idx[tr_l][oof_fd_sc[tr_l] >= thr_f]] = common.CI["rescue_assist"]
            pt = pr_try_full[tr_rows]
            sc_b = (
                0.30 * common.macro_f1(y[tr_rows], pt, w_src)
                + 0.45 * common.macro_f1(y[tr_rows], pt, w_pri)
                + 0.25 * common.macro_f1(y[tr_rows], pt, w_mix)
            )
            if sc_b > best_sc:
                best_sc = sc_b
                best_frac = frac
        frac_hist.append(best_frac)
        thr_va = np.quantile(oof_fd_sc[tr_l], 1.0 - best_frac)
        pred_oof[fd_idx[va_l][oof_fd_sc[va_l] >= thr_va]] = common.CI["rescue_assist"]

    frac_fin = float(np.mean(frac_hist))
    print(f"  OOF f_distress frac={frac_fin:.3f} (f_tow={int(m_tow_tr.sum())}, nontug_tr={int(m_nontug_tr.sum())}, nontug_te={int(m_nontug_te.sum())})", flush=True)

    # Apply learned AS quantile threshold onto BB f_distress (recall V8 features are _rg_arch aligned!)
    thr_bb = np.quantile(oof_fd_sc, 1.0 - frac_fin)
    pred_test = pr_base_te.copy()
    pred_test[m_tow_te] = common.CI["rescue_assist"]
    pred_test[m_nontug_te] = common.CI["rescue_assist"]
    pred_test[np.flatnonzero(fd_te)[te_fd_sc >= thr_bb]] = common.CI["rescue_assist"]

    df_vs_v5 = common.compare_policy(y, b["v5_pred"], pred_oof, b["weights"], comp, mode, "v5", f"v8_{tag}", x=x_meta, n_boot=2000)
    df_vs_v6 = common.compare_policy(y, b["v6_pred"], pred_oof, b["weights"], comp, mode, "v6", f"v8_{tag}", x=x_meta, n_boot=2000)
    print("\n  === V8 vs V5 ===", flush=True)
    print(df_vs_v5[["policy", "scenario", "base_f1", "new_f1", "delta", "ci_low", "ci_high", "changed"]].to_string(index=False), flush=True)
    print("  === V8 vs V6 ===", flush=True)
    print(df_vs_v6[["policy", "scenario", "base_f1", "new_f1", "delta", "ci_low", "ci_high", "changed"]].to_string(index=False), flush=True)

    out_npz = common.ART_V8 / f"{mode}_{tag}_final.npz"
    np.savez_compressed(
        out_npz,
        p_cal_oof=p_c_oof.astype(np.float32),
        p_cal_unl=p_c_unl.astype(np.float32),
        p_cal_test=p_c_te.astype(np.float32),
        pred_oof=pred_oof.astype(np.int32),
        pred_test=pred_test.astype(np.int32),
        pred_base_oof=pr_base_oof.astype(np.int32),
        pred_base_test=pr_base_te.astype(np.int32),
        fd_frac=frac_fin,
    )
    return {
        "mode": mode,
        "tag": tag,
        "p_cal_oof": p_c_oof,
        "p_cal_unl": p_c_unl,
        "p_cal_test": p_c_te,
        "pred_oof": pred_oof,
        "pred_test": pred_test,
        "df_vs_v5": df_vs_v5,
        "df_vs_v6": df_vs_v6,
        "elapsed": time.time() - t0,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["time", "latitude"])
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--both", action="store_true")
    args = ap.parse_args()
    for m in args.modes:
        if args.both:
            run_calibration_and_decisions(m, include_hybrid_nn=False)
            run_calibration_and_decisions(m, include_hybrid_nn=True)
        else:
            run_calibration_and_decisions(m, include_hybrid_nn=args.hybrid)
