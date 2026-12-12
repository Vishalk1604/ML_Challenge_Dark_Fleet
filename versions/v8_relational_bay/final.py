"""Final V8 joint inference, full CV validation summary, and deterministic submission verifier."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

import calibrate_decide_v8
import common

V4_DIR = common.ROOT / "versions" / "v4_ensemble"
if str(V4_DIR) not in sys.path:
    sys.path.insert(0, str(V4_DIR))
import decide as v4_decide  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _guard_fuel_spillover(P: np.ndarray, is_b_fam: np.ndarray) -> np.ndarray:
    out = P.copy()
    fc = common.CI["fuel_transfer"]
    low = is_b_fam & (out[:, fc] < 0.25)
    if low.any():
        out[low, fc] *= 0.25
        out[low] /= np.maximum(out[low].sum(axis=1, keepdims=True), 1e-12)
    return out


def build_joint_test_predictions(
    x_meta: pd.DataFrame,
    df: pd.DataFrame,
    tag: str = "hybrid",
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Combine time-trained and latitude-trained BB calibrated posteriors into unified test predictions."""
    tr_mask = (x_meta["split"] == "train").to_numpy()
    te_mask = (x_meta["split"] == "test").to_numpy()
    te_ids = x_meta.index[te_mask].to_numpy()
    sub_ss = pd.read_csv(common.DATA / "sample_submission.csv")

    z_t = np.load(common.ART_V8 / f"time_{tag}_final.npz")
    z_l = np.load(common.ART_V8 / f"latitude_{tag}_final.npz")

    # Geometric mean of 5-fold time & 5-fold latitude calibrated Bay posteriors
    log_te = 0.5 * calibrate_decide_v8._log(z_t["p_cal_test"]) + 0.5 * calibrate_decide_v8._log(z_l["p_cal_test"])
    p_te_joint = calibrate_decide_v8._softmax(log_te)
    is_b_te = ~x_meta.loc[te_mask, "fam"].astype(str).str.startswith("f_").to_numpy()
    pred_te = v4_decide.ef1_decide(_guard_fuel_spillover(p_te_joint, is_b_te))

    # Rescue domain rules: f_tow + crisp non-tug rescuer + joint Bay-invariant f_distress threshold
    folds_t, _ = common.pair_clean_folds(x_meta[tr_mask], "time")
    folds_l, _ = common.pair_clean_folds(x_meta[tr_mask], "latitude")
    oof_fd_t, te_fd_t, _ = calibrate_decide_v8.compute_bay_invariant_distress_scores(df, x_meta, folds_t)
    oof_fd_l, te_fd_l, _ = calibrate_decide_v8.compute_bay_invariant_distress_scores(df, x_meta, folds_l)
    oof_fd_joint = 0.5 * oof_fd_t + 0.5 * oof_fd_l
    te_fd_joint = 0.5 * te_fd_t + 0.5 * te_fd_l

    frac_joint = 0.5 * (float(z_t["fd_frac"]) + float(z_l["fd_frac"]))
    thr_joint = float(np.quantile(oof_fd_joint, 1.0 - frac_joint))

    m_tow_te = x_meta.loc[te_mask, "fam"].eq("f_tow").to_numpy()
    fd_te = x_meta.loc[te_mask, "fam"].eq("f_distress").to_numpy()
    sub_df_te = df.loc[te_mask]
    m_nontug_te = (
        (sub_df_te["pt_nav2"].fillna(0).to_numpy() > 0)
        & (sub_df_te["nav2_any"].fillna(0).to_numpy() == 0)
        & (sub_df_te["enc10_rescuer_score"].fillna(0).to_numpy() >= 3.0)
        & (sub_df_te["sog_q50"].fillna(0).to_numpy() > 2.0)
        & (sub_df_te["enc10_best_pt_sog"].fillna(0).to_numpy() > 2.0)
    )

    pred_te[m_tow_te] = common.CI["rescue_assist"]
    pred_te[m_nontug_te] = common.CI["rescue_assist"]
    pred_te[np.flatnonzero(fd_te)[te_fd_joint >= thr_joint]] = common.CI["rescue_assist"]

    # Align strictly to sample_submission.csv ship_id order!
    aligned = pd.Series(pred_te, index=te_ids).reindex(sub_ss["id"]).to_numpy(dtype=np.int32)
    time_aligned = pd.Series(z_t["pred_test"], index=te_ids).reindex(sub_ss["id"]).to_numpy(dtype=np.int32)
    lat_aligned = pd.Series(z_l["pred_test"], index=te_ids).reindex(sub_ss["id"]).to_numpy(dtype=np.int32)

    stats = {
        "tag": tag,
        "time_lat_prob_corr": float(np.corrcoef(z_t["p_cal_test"].ravel(), z_l["p_cal_test"].ravel())[0, 1]),
        "time_lat_label_agreement": float((time_aligned == lat_aligned).mean()),
        "fd_frac_joint": frac_joint,
        "fd_thr_joint": thr_joint,
        "n_tow_te": int(m_tow_te.sum()),
        "n_nontug_te": int(m_nontug_te.sum()),
        "n_fd_te": int(fd_te.sum()),
        "n_fd_resc_te": int((te_fd_joint >= thr_joint).sum()),
    }
    return aligned, stats


def main() -> None:
    t0 = time.time()
    common.ensure_dirs()
    x_meta, y = common.load_data()
    tr_mask = (x_meta["split"] == "train").to_numpy()
    df = pd.read_parquet(common.ART_V8 / "features_v8.parquet").reindex(x_meta.index)
    sub_ss = pd.read_csv(common.DATA / "sample_submission.csv")

    val_tables = []
    class_rows = []
    for mode in ("time", "latitude"):
        _, comp = common.pair_clean_folds(x_meta[tr_mask], mode)
        b = common.load_baselines(mode)
        wgt = b["weights"]
        for tag in ("pure", "hybrid"):
            z = np.load(common.ART_V8 / f"{mode}_{tag}_final.npz")
            poof = z["pred_oof"]
            df_v5 = common.compare_policy(y, b["v5_pred"], poof, wgt, comp, mode, "v5", f"v8_{tag}", x=x_meta, n_boot=2000)
            df_v6 = common.compare_policy(y, b["v6_pred"], poof, wgt, comp, mode, "v6", f"v8_{tag}", x=x_meta, n_boot=2000)
            val_tables.extend([df_v5, df_v6])

            sc5 = common.scores_matrix(y, b["v5_pred"], wgt)
            sc6 = common.scores_matrix(y, b["v6_pred"], wgt)
            sc8 = common.scores_matrix(y, poof, wgt)
            for s_idx, scen in enumerate(common.SCENARIOS):
                for c_idx, cname in enumerate(common.CLASSES):
                    class_rows.append(
                        {
                            "split": mode,
                            "policy": f"v8_{tag}",
                            "scenario": scen,
                            "class": cname,
                            "v5": float(sc5[s_idx, c_idx]),
                            "v6": float(sc6[s_idx, c_idx]),
                            "v8": float(sc8[s_idx, c_idx]),
                            "delta_v6": float(sc8[s_idx, c_idx] - sc6[s_idx, c_idx]),
                        }
                    )

    val_df = pd.concat(val_tables, ignore_index=True)
    val_path = common.RUNS_V8 / "validation.csv"
    val_df.to_csv(val_path, index=False)

    cls_df = pd.DataFrame(class_rows)
    cls_df.to_csv(common.RUNS_V8 / "validation_by_class.csv", index=False)

    # Generate primary (hybrid) and pure submissions aligned strictly to sample_submission.csv
    pred_hybrid, stats_h = build_joint_test_predictions(x_meta, df, tag="hybrid")
    pred_pure, stats_p = build_joint_test_predictions(x_meta, df, tag="pure")

    sub_hybrid = pd.DataFrame({"id": sub_ss["id"], "label": [common.CLASSES[c] for c in pred_hybrid]})
    sub_pure = pd.DataFrame({"id": sub_ss["id"], "label": [common.CLASSES[c] for c in pred_pure]})

    sub_path = common.RUNS_V8 / "submission.csv"
    sub_pure_path = common.RUNS_V8 / "submission_pure.csv"
    sub_hybrid.to_csv(sub_path, index=False)
    sub_pure.to_csv(sub_pure_path, index=False)

    # Strict format verification checks
    assert len(sub_hybrid) == 15000
    assert list(sub_hybrid.columns) == ["id", "label"]
    assert np.array_equal(sub_hybrid["id"].to_numpy(), sub_ss["id"].to_numpy())
    assert sub_hybrid["label"].isna().sum() == 0
    assert set(sub_hybrid["label"]).issubset(set(common.CLASSES))

    b_ref = common.load_baselines("time")
    v5t = b_ref["v5_test"]
    v6t = b_ref["v6_test"]
    chg_rows = []
    for i in range(len(sub_hybrid)):
        if pred_hybrid[i] != v6t[i]:
            chg_rows.append(
                {
                    "id": str(sub_ss["id"].iloc[i]),
                    "v5": common.CLASSES[v5t[i]],
                    "v6": common.CLASSES[v6t[i]],
                    "v8": common.CLASSES[pred_hybrid[i]],
                }
            )
    pd.DataFrame(chg_rows).to_csv(common.RUNS_V8 / "changes_from_v6.csv", index=False)

    verif = {
        "version": "v8_relational_bay",
        "submission": str(sub_path.relative_to(common.ROOT)),
        "rows": int(len(sub_hybrid)),
        "exact_id_match_sample_submission": True,
        "valid_classes_only": True,
        "nan_count": 0,
        "sha256_submission": _sha256(sub_path),
        "sha256_submission_pure": _sha256(sub_pure_path),
        "changed_vs_v5": int((pred_hybrid != v5t).sum()),
        "changed_vs_v6": int((pred_hybrid != v6t).sum()),
        "joint_stats_hybrid": stats_h,
        "joint_stats_pure": stats_p,
        "class_distribution_v8": sub_hybrid["label"].value_counts().to_dict(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with (common.RUNS_V8 / "verification.json").open("w") as f:
        json.dump(verif, f, indent=2)

    print(json.dumps(verif, indent=2), flush=True)


if __name__ == "__main__":
    main()
