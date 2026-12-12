"""Shared constants, leak-free pair-grouped CV splits, baselines, and evaluators for V8."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ART = ROOT / "artifacts"
ART_V8 = ART / "v8"
RUNS_V8 = ROOT / "runs" / "v8_relational_bay"

V5_DIR = ROOT / "versions" / "v5_fleet_decisions"
V6_DIR = ROOT / "versions" / "v6_prevalence"
for p in (str(V5_DIR), str(V6_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import challenger  # noqa: E402
import fleet  # noqa: E402
import validate as v6_validate  # noqa: E402

CLASSES = list(challenger.CLASSES)
K = len(CLASSES)
CI = dict(challenger.CI)
SCENARIOS = ["source", "prior", "mixed", "family"]


def ensure_dirs() -> None:
    ART_V8.mkdir(parents=True, exist_ok=True)
    RUNS_V8.mkdir(parents=True, exist_ok=True)


def load_data() -> Tuple[pd.DataFrame, np.ndarray]:
    """Load the unified 65k feature table and aligned 25k integer train labels."""
    x = challenger.data()
    y = challenger.labels_for(x)
    return x, y


def load_baselines(mode: str) -> Dict[str, np.ndarray]:
    """Load V4 probabilities, V5/V6 predictions, V5 folds, and scenario weights."""
    base, v5_pred = fleet.base(mode)
    q = v6_validate.input_frame("train")
    swaps = pd.read_parquet(ART / "v6" / f"{mode}_swap_nested.parquet")["version"].to_numpy()
    res = v6_validate.physical_changes(q, v5_pred, swaps)
    v6_pred = res[0] if isinstance(res, tuple) else res

    sample_sub = pd.read_csv(DATA / "sample_submission.csv")
    v5_sub = pd.read_csv(ROOT / "runs" / "v5_fleet_decisions" / "submission.csv")
    v6_sub = pd.read_csv(ROOT / "runs" / "v6_prevalence" / "submission.csv")
    assert np.array_equal(v5_sub["id"].to_numpy(), sample_sub["id"].to_numpy())
    assert np.array_equal(v6_sub["id"].to_numpy(), sample_sub["id"].to_numpy())

    return {
        "fold_v5": base["fold"].astype(np.int32),
        "v4_prob": base["v4"].astype(np.float64),
        "v5_pred": v5_pred.astype(np.int32),
        "v6_swaps": swaps.astype(np.int32),
        "v6_pred": v6_pred.astype(np.int32),
        "weights": base["weights"].astype(np.float64),
        "v5_test": np.array([CI[c] for c in v5_sub["label"]], dtype=np.int32),
        "v6_test": np.array([CI[c] for c in v6_sub["label"]], dtype=np.int32),
    }


def pair_clean_folds(x_train: pd.DataFrame, mode: str, n_folds: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build 5-fold time or latitude CV splits over the 25,000 train rows such that
    mutual encounter partners, swap partners, AND consecutive train_labels order pairs
    ALWAYS reside in the exact same fold (zero pair leakage).
    """
    assert mode in ("time", "latitude")
    n = len(x_train)
    ids = x_train.index.to_numpy()
    id_to_pos = {vid: i for i, vid in enumerate(ids)}

    parent = np.arange(n, dtype=np.int32)

    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def union(u: int, v: int) -> None:
        ru, rv = find(u), find(v)
        if ru != rv:
            if ru < rv:
                parent[rv] = ru
            else:
                parent[ru] = rv

    # Merge encounter & swap partners inside train
    for col in ("partner_id", "swap_partner"):
        if col in x_train.columns:
            vals = x_train[col].to_numpy()
            for i, p_id in enumerate(vals):
                if isinstance(p_id, str) and p_id in id_to_pos:
                    union(i, id_to_pos[p_id])

    # Merge same owner clusters? No — vessels of the same owner occur across time/space in reality,
    # whereas consecutive train_labels order pairs are true hidden encounter partners.
    pairs_path = ART / "train_pairs_from_order.csv"
    if pairs_path.exists():
        tp = pd.read_csv(pairs_path)
        for a, b in zip(tp["a"], tp["b"]):
            ia = id_to_pos.get(a)
            ib = id_to_pos.get(b)
            if ia is not None and ib is not None:
                union(ia, ib)

    comp = np.array([find(i) for i in range(n)], dtype=np.int32)
    _, comp_idx = np.unique(comp, return_inverse=True)

    key_col = "t0" if mode == "time" else "lat_med"
    key_vals = x_train[key_col].to_numpy(dtype=np.float64)
    n_comp = comp_idx.max() + 1
    comp_sum = np.bincount(comp_idx, weights=key_vals, minlength=n_comp)
    comp_cnt = np.bincount(comp_idx, minlength=n_comp)
    comp_mean = comp_sum / np.maximum(comp_cnt, 1)

    order = np.argsort(comp_mean, kind="mergesort")
    folds_comp = np.empty(n_comp, dtype=np.int32)

    # Greedy balanced contiguous split matching challenger.groups quantiles while keeping components intact
    target_per_fold = n / n_folds
    cum = 0
    f = 0
    for c_id in order:
        if f < n_folds - 1 and abs(cum + comp_cnt[c_id] - (f + 1) * target_per_fold) > abs(cum - (f + 1) * target_per_fold) and cum > f * target_per_fold:
            f += 1
        folds_comp[c_id] = f
        cum += comp_cnt[c_id]

    folds = folds_comp[comp_idx]
    return folds, comp_idx


def scores_matrix(y: np.ndarray, pred: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute (4, K) per-scenario per-class F1 scores matching v5/v6 fleet.scores."""
    return fleet.scores(y.astype(np.int32), pred.astype(np.int32), weights.astype(np.float64))


def macro_f1(y: np.ndarray, pred: np.ndarray, w: np.ndarray | None = None) -> float:
    if w is None:
        w = np.ones(len(y), dtype=np.float64)
    f1s = np.empty(K, dtype=np.float64)
    for c in range(K):
        yt = y == c
        yp = pred == c
        tp = w[yt & yp].sum()
        denom = w[yt].sum() + w[yp].sum()
        f1s[c] = (2.0 * tp / denom) if denom > 0.0 else 0.0
    return float(f1s.mean())


def paired_interval(
    y: np.ndarray,
    base_pred: np.ndarray,
    new_pred: np.ndarray,
    weights: np.ndarray,
    block: np.ndarray,
    n_boot: int = 2000,
    seed: int = 8,
) -> np.ndarray:
    """Fast exact block-bootstrap 95% paired CI of (new - base) macro-F1 per scenario."""
    _, b_idx = np.unique(block, return_inverse=True)
    n_blocks = int(b_idx.max()) + 1
    w4 = weights[:, :4].astype(np.float64)

    # Pre-aggregate per-block sufficient statistics: (n_blocks, 4, K)
    # Using numba-free fast vectorized matrix ops: shape (4, K, n_blocks)
    def agg_stats(pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        tp = np.zeros((n_blocks, 4, K), dtype=np.float64)
        yt = np.zeros((n_blocks, 4, K), dtype=np.float64)
        yp = np.zeros((n_blocks, 4, K), dtype=np.float64)
        hit = y == pred
        for c in range(K):
            mc_t = y == c
            mc_p = pred == c
            mc_h = mc_t & hit
            if mc_t.any():
                np.add.at(yt[:, :, c], b_idx[mc_t], w4[mc_t])
            if mc_p.any():
                np.add.at(yp[:, :, c], b_idx[mc_p], w4[mc_p])
            if mc_h.any():
                np.add.at(tp[:, :, c], b_idx[mc_h], w4[mc_h])
        return tp, yt, yp

    tp_b, yt_b, yp_b = agg_stats(base_pred)
    tp_n, yt_n, yp_n = agg_stats(new_pred)
    den_b = yt_b + yp_b
    den_n = yt_n + yp_n

    rng = np.random.default_rng(seed)
    deltas = np.empty((n_boot, 4), dtype=np.float64)
    # Chunk bootstrap matrix multiplies for speed and low memory
    chunk = 200
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        counts = rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=m).astype(np.float64)
        # (m, n_blocks) @ (n_blocks, 4*K) -> (m, 4, K)
        tb = (counts @ tp_b.reshape(n_blocks, -1)).reshape(m, 4, K)
        db = (counts @ den_b.reshape(n_blocks, -1)).reshape(m, 4, K)
        tn = (counts @ tp_n.reshape(n_blocks, -1)).reshape(m, 4, K)
        dn = (counts @ den_n.reshape(n_blocks, -1)).reshape(m, 4, K)
        fb = np.where(db > 0.0, 2.0 * tb / np.maximum(db, 1e-12), 0.0).mean(axis=2)
        fn = np.where(dn > 0.0, 2.0 * tn / np.maximum(dn, 1e-12), 0.0).mean(axis=2)
        deltas[start : start + m] = fn - fb

    return np.column_stack([np.quantile(deltas, 0.025, axis=0), np.quantile(deltas, 0.975, axis=0)])


def bay_speed_band_weights(x: pd.DataFrame, weights: np.ndarray) -> np.ndarray:
    """
    Construct Bay-matched weights by reweighting AS train rows within each vessel archetype
    to match the Bay (test + unlabelled) sog_q50 decile distribution, scaled onto `weights[:, :4]`.
    """
    tr_mask = (x["split"] == "train").to_numpy()
    bay_mask = ~tr_mask
    tr_arch = x.loc[tr_mask, "arch"].astype(str).to_numpy()
    bay_arch = x.loc[bay_mask, "arch"].astype(str).to_numpy()
    tr_sog = x.loc[tr_mask, "sog_q50"].to_numpy(dtype=np.float64)
    bay_sog = x.loc[bay_mask, "sog_q50"].to_numpy(dtype=np.float64)

    factor = np.ones(tr_mask.sum(), dtype=np.float64)
    for arch in np.unique(tr_arch):
        m_tr = tr_arch == arch
        m_bay = bay_arch == arch
        if m_bay.sum() < 20 or m_tr.sum() < 20:
            continue
        edges = np.quantile(np.concatenate([tr_sog[m_tr], bay_sog[m_bay]]), np.linspace(0, 1, 9))
        edges[0] -= 1e-6
        edges[-1] += 1e-6
        b_tr = np.clip(np.searchsorted(edges[1:-1], tr_sog[m_tr], side="right"), 0, 7)
        b_bay = np.clip(np.searchsorted(edges[1:-1], bay_sog[m_bay], side="right"), 0, 7)
        p_tr = (np.bincount(b_tr, minlength=8) + 1.0) / (m_tr.sum() + 8.0)
        p_bay = (np.bincount(b_bay, minlength=8) + 1.0) / (m_bay.sum() + 8.0)
        ratio = np.clip(p_bay / p_tr, 0.25, 4.0)
        factor[m_tr] = ratio[b_tr]
    factor /= factor.mean()
    return weights[:, :4] * factor[:, None]


def compare_policy(
    y: np.ndarray,
    base_pred: np.ndarray,
    new_pred: np.ndarray,
    weights: np.ndarray,
    block: np.ndarray,
    mode: str,
    base_name: str,
    new_name: str,
    x: pd.DataFrame | None = None,
    n_boot: int = 1000,
) -> pd.DataFrame:
    sc_base = scores_matrix(y, base_pred, weights).mean(axis=1)
    sc_new = scores_matrix(y, new_pred, weights).mean(axis=1)
    ci = paired_interval(y, base_pred, new_pred, weights, block, n_boot=n_boot, seed=8)
    changed = int((base_pred != new_pred).sum())
    rows = []
    for i, scen in enumerate(SCENARIOS):
        rows.append(
            {
                "split": mode,
                "base": base_name,
                "policy": new_name,
                "scenario": scen,
                "base_f1": sc_base[i],
                "new_f1": sc_new[i],
                "delta": sc_new[i] - sc_base[i],
                "ci_low": ci[i, 0],
                "ci_high": ci[i, 1],
                "changed": changed,
            }
        )
    if x is not None:
        w_bay = bay_speed_band_weights(x, weights)
        sc_b_bay = scores_matrix(y, base_pred, w_bay).mean(axis=1)
        sc_n_bay = scores_matrix(y, new_pred, w_bay).mean(axis=1)
        for i, scen in enumerate(SCENARIOS):
            rows.append(
                {
                    "split": mode,
                    "base": base_name,
                    "policy": f"{new_name}_bay_speed_band",
                    "scenario": scen,
                    "base_f1": sc_b_bay[i],
                    "new_f1": sc_n_bay[i],
                    "delta": sc_n_bay[i] - sc_b_bay[i],
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "changed": changed,
                }
            )
    return pd.DataFrame(rows)
