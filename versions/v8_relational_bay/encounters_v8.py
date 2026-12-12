"""Vectorized 10-minute interpolated multi-radius encounter and jump-swap graph builder for V8."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import common

SLOT_SEC = 600  # 10-minute interpolation grid
MAX_INTERP_GAP_SEC = 14400  # 4 hours max linear interpolation across missing pings
LAT_BIN_DEG = 0.15  # ~16.7 km cell width (> 10 km search radius)
LON_BIN_DEG = 0.15


def _haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp * 0.5) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl * 0.5) ** 2
    return 2.0 * r * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def _interpolate_to_10min(pings: pd.DataFrame, ship_to_idx: Dict[str, int]) -> Dict[str, np.ndarray]:
    """
    Linearly interpolate each ship's track onto exact 600-second slots within observed
    segments (gap <= 4 hours). Runs fully vectorized in NumPy.
    """
    df = pings[["ship_id", "ts", "lat", "lon", "sog", "cog", "nav_status"]].copy()
    df["sidx"] = df["ship_id"].map(ship_to_idx).astype(np.int32)
    df = df.dropna(subset=["sidx"]).sort_values(["sidx", "ts"], kind="mergesort")

    sidx = df["sidx"].to_numpy(dtype=np.int32)
    ts = df["ts"].to_numpy(dtype=np.int64)
    lat = df["lat"].to_numpy(dtype=np.float64)
    lon = df["lon"].to_numpy(dtype=np.float64)
    sog = df["sog"].fillna(0.0).to_numpy(dtype=np.float64)
    cog_rad = np.radians(df["cog"].fillna(0.0).to_numpy(dtype=np.float64))
    nav2 = (df["nav_status"].fillna(-1).to_numpy(dtype=np.int32) == 2).astype(np.float64)

    # First slot sample (for ship start/end edges) + interior 600s slots per valid segment
    same = sidx[1:] == sidx[:-1]
    dt = ts[1:] - ts[:-1]
    valid = same & (dt > 0) & (dt <= MAX_INTERP_GAP_SEC)

    t0_seg = ts[:-1][valid]
    t1_seg = ts[1:][valid]
    first_slot = ((t0_seg + SLOT_SEC - 1) // SLOT_SEC) * SLOT_SEC
    last_slot = (t1_seg // SLOT_SEC) * SLOT_SEC
    n_ticks = np.maximum(0, (last_slot - first_slot) // SLOT_SEC + 1).astype(np.int32)

    valid_idx = np.flatnonzero(valid)
    nz = n_ticks > 0
    seg_idx = valid_idx[nz]
    counts = n_ticks[nz]
    first_nz = first_slot[nz]

    rep_seg = np.repeat(seg_idx, counts)
    # Local offset 0..count-1 inside each repeated segment
    cum = np.cumsum(counts)
    starts = cum - counts
    tick_offset = np.arange(rep_seg.size, dtype=np.int64) - np.repeat(starts, counts)
    grid_ts = np.repeat(first_nz, counts) + tick_offset * SLOT_SEC

    ts_a = ts[rep_seg]
    ts_b = ts[rep_seg + 1]
    alpha = (grid_ts - ts_a) / np.maximum(1.0, (ts_b - ts_a).astype(np.float64))

    g_sidx = sidx[rep_seg]
    g_slot = (grid_ts // SLOT_SEC).astype(np.int32)
    g_lat = lat[rep_seg] + alpha * (lat[rep_seg + 1] - lat[rep_seg])
    g_lon = lon[rep_seg] + alpha * (lon[rep_seg + 1] - lon[rep_seg])
    g_sog = sog[rep_seg] + alpha * (sog[rep_seg + 1] - sog[rep_seg])
    cs_a, sn_a = np.cos(cog_rad[rep_seg]), np.sin(cog_rad[rep_seg])
    cs_b, sn_b = np.cos(cog_rad[rep_seg + 1]), np.sin(cog_rad[rep_seg + 1])
    g_cos = cs_a + alpha * (cs_b - cs_a)
    g_sin = sn_a + alpha * (sn_b - sn_a)
    norm_c = np.hypot(g_cos, g_sin)
    g_cos = np.where(norm_c > 1e-6, g_cos / np.maximum(norm_c, 1e-6), 1.0)
    g_sin = np.where(norm_c > 1e-6, g_sin / np.maximum(norm_c, 1e-6), 0.0)
    g_nav2 = np.maximum(nav2[rep_seg], nav2[rep_seg + 1]).astype(np.int8)

    # Deduplicate exact boundary points (where tick hits an internal endpoint twice)
    # Also include rounded t0/t1 track endpoints so ultra-short (<10 min) tracks are never dropped.
    ship_first = np.flatnonzero(np.concatenate([[True], sidx[1:] != sidx[:-1]]))
    ship_last = np.flatnonzero(np.concatenate([sidx[1:] != sidx[:-1], [True]]))
    ep = np.unique(np.concatenate([ship_first, ship_last]))
    ep_slot = ((ts[ep] + SLOT_SEC // 2) // SLOT_SEC).astype(np.int32)

    all_sidx = np.concatenate([g_sidx, sidx[ep]])
    all_slot = np.concatenate([g_slot, ep_slot])
    all_lat = np.concatenate([g_lat, lat[ep]])
    all_lon = np.concatenate([g_lon, lon[ep]])
    all_sog = np.concatenate([g_sog, sog[ep]])
    all_cos = np.concatenate([g_cos, np.cos(cog_rad[ep])])
    all_sin = np.concatenate([g_sin, np.sin(cog_rad[ep])])
    all_nav2 = np.concatenate([g_nav2, nav2[ep].astype(np.int8)])

    order = np.lexsort((all_slot, all_sidx))
    all_sidx = all_sidx[order]
    all_slot = all_slot[order]
    keep = np.ones(len(all_sidx), dtype=bool)
    keep[1:] = (all_sidx[1:] != all_sidx[:-1]) | (all_slot[1:] != all_slot[:-1])

    return {
        "sidx": all_sidx[keep],
        "slot": all_slot[keep],
        "lat": all_lat[order][keep].astype(np.float32),
        "lon": all_lon[order][keep].astype(np.float32),
        "sog": all_sog[order][keep].astype(np.float32),
        "cos": all_cos[order][keep].astype(np.float32),
        "sin": all_sin[order][keep].astype(np.float32),
        "nav2": all_nav2[order][keep],
    }


def _find_encounters_region(
    grid: Dict[str, np.ndarray],
    n_ships: int,
    ship_meta: pd.DataFrame,
    v4_has_partner: np.ndarray,
    radius_km: float = 10.0,
) -> pd.DataFrame:
    """
    Spatial-temporal grid join across all 9 spatial offsets inside each 10-minute slot.
    Returns aggregated per-ship encounter graph features aligned to ship index [0..n_ships-1].
    """
    sidx = grid["sidx"]
    slot = grid["slot"]
    lat = grid["lat"]
    lon = grid["lon"]
    sog = grid["sog"]
    cs = grid["cos"]
    sn = grid["sin"]
    nav2 = grid["nav2"]

    lat_b = np.floor(lat / LAT_BIN_DEG).astype(np.int64) + 1000
    lon_b = np.floor(lon / LON_BIN_DEG).astype(np.int64) + 1000
    slot_i = slot.astype(np.int64) - int(slot.min()) + 1

    # Pack spatial-temporal cell key uniquely
    def pack(s: np.ndarray, la: np.ndarray, lo: np.ndarray) -> np.ndarray:
        return (s << 26) | (la << 13) | lo

    keys = pack(slot_i, lat_b, lon_b)
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    uniq_k, start_k, cnt_k = np.unique(keys_s, return_index=True, return_counts=True)

    # Collect contact chunks (u, v, d_km, slot, ...) across all 9 grid neighbor shifts
    u_list: List[np.ndarray] = []
    v_list: List[np.ndarray] = []
    d_list: List[np.ndarray] = []
    sl_list: List[np.ndarray] = []
    su_list: List[np.ndarray] = []
    sv_list: List[np.ndarray] = []
    ca_list: List[np.ndarray] = []
    n2u_list: List[np.ndarray] = []
    n2v_list: List[np.ndarray] = []

    def process_pairs(ia: np.ndarray, ib: np.ndarray, enforce_lt: bool) -> None:
        if len(ia) == 0:
            return
        if enforce_lt:
            m = sidx[ia] < sidx[ib]
        else:
            m = sidx[ia] != sidx[ib]
        ia, ib = ia[m], ib[m]
        if len(ia) == 0:
            return
        # Fast bounding-box prefilter (~0.1 deg ~= 11 km)
        bb = (np.abs(lat[ia] - lat[ib]) <= 0.11) & (np.abs(lon[ia] - lon[ib]) <= 0.12)
        ia, ib = ia[bb], ib[bb]
        if len(ia) == 0:
            return
        d = _haversine_km(lat[ia], lon[ia], lat[ib], lon[ib])
        hit = d <= radius_km
        if not hit.any():
            return
        ia, ib, d = ia[hit], ib[hit], d[hit]
        su, sv = sidx[ia], sidx[ib]
        sog_u, sog_v = sog[ia], sog[ib]
        n2u, n2v = nav2[ia], nav2[ib]
        calign = cs[ia] * cs[ib] + sn[ia] * sn[ib]
        if not enforce_lt:
            # Canonicalize u < v
            swap = su > sv
            u = np.where(swap, sv, su)
            v = np.where(swap, su, sv)
            su_fin = np.where(swap, sog_v, sog_u)
            sv_fin = np.where(swap, sog_u, sog_v)
            n2u_fin = np.where(swap, n2v, n2u)
            n2v_fin = np.where(swap, n2u, n2v)
        else:
            u, v, su_fin, sv_fin, n2u_fin, n2v_fin = su, sv, sog_u, sog_v, n2u, n2v
        u_list.append(u)
        v_list.append(v)
        d_list.append(d.astype(np.float32))
        sl_list.append(slot[ia])
        su_list.append(su_fin.astype(np.float32))
        sv_list.append(sv_fin.astype(np.float32))
        ca_list.append(calign.astype(np.float32))
        n2u_list.append(n2u_fin)
        n2v_list.append(n2v_fin)

    # 1. Same-cell pairs (split by small bucket sizes k=2..max for pure vectorization)
    multi = cnt_k > 1
    for msize in np.unique(cnt_k[multi]):
        sel = np.flatnonzero(cnt_k == msize)
        base_idx = start_k[sel]
        # Build all (i < j) pairs in O(msize^2)
        ii_idx = []
        jj_idx = []
        for a in range(msize):
            for b in range(a + 1, msize):
                ii_idx.append(order[base_idx + a])
                jj_idx.append(order[base_idx + b])
        if ii_idx:
            process_pairs(np.concatenate(ii_idx), np.concatenate(jj_idx), enforce_lt=True)

    # 2. Half-neighborhood shifts (4 positive half-offsets cover all adjacent bins without duplicates)
    shifts = [(0, 1), (1, -1), (1, 0), (1, 1)]
    for dlat_b, dlon_b in shifts:
        nbr_keys = pack(slot_i, lat_b + dlat_b, lon_b + dlon_b)
        pos = np.searchsorted(uniq_k, nbr_keys)
        valid = pos < len(uniq_k)
        pos_v = pos[valid]
        hit = uniq_k[pos_v] == nbr_keys[valid]
        src_pt = np.flatnonzero(valid)[hit]
        dst_bucket = pos_v[hit]
        dst_cnt = cnt_k[dst_bucket]
        dst_start = start_k[dst_bucket]
        ia = np.repeat(src_pt, dst_cnt)
        # Compute per-target point index vectorized
        cum = np.cumsum(dst_cnt)
        starts = cum - dst_cnt
        off = np.arange(len(ia), dtype=np.int64) - np.repeat(starts, dst_cnt)
        ib = order[np.repeat(dst_start, dst_cnt) + off]
        process_pairs(ia, ib, enforce_lt=False)

    # Empty init fallback
    out_cols = [
        "enc10_dmin",
        "enc10_lt05_pts",
        "enc10_lt1_pts",
        "enc10_lt2_pts",
        "enc10_lt5_pts",
        "enc10_lt10_pts",
        "enc10_n_partners_lt2",
        "enc10_n_partners_lt5",
        "enc10_n_partners_lt10",
        "enc10_moving_lt2",
        "enc10_slow_lt2",
        "enc10_aligned_lt2",
        "enc10_max_dur_h",
        "enc10_rescuer_score",
        "enc10_towed_score",
        "enc10_pt_nav2_moving_cnt",
        "enc10_is_nontug_rescuer",
        "enc10_reefer_fish_score",
        "enc10_bunker_transfer_score",
        "enc10_tanker_sts_score",
        "enc10_best_pt_dmin",
        "enc10_best_pt_sog_diff",
        "enc10_best_pt_cos_align",
        "enc10_best_pt_sog",
        "enc10_best_pt_sog_std",
        "enc10_best_pt_nav2",
        "enc10_best_pt_draught_chg",
        "enc10_best_pt_T",
        "enc10_best_pt_len",
        "enc10_best_pt_foc",
        "enc10_best_pt_same_owner",
        "enc10_best_pt_degree_2hop",
        "enc10_new_partner_not_in_v4",
    ]
    res = pd.DataFrame(0.0, index=ship_meta.index, columns=out_cols, dtype=np.float32)
    res["enc10_dmin"] = 999.0
    res["enc10_best_pt_dmin"] = 999.0
    res["enc10_best_pt_sog_diff"] = 99.0

    if not u_list:
        return res

    u_all = np.concatenate(u_list)
    v_all = np.concatenate(v_list)
    d_all = np.concatenate(d_list)
    sl_all = np.concatenate(sl_list)
    su_all = np.concatenate(su_list)
    sv_all = np.concatenate(sv_list)
    ca_all = np.concatenate(ca_list)
    n2u_all = np.concatenate(n2u_list)
    n2v_all = np.concatenate(n2v_list)

    # Duplicate into directed edges (self = src, partner = dst) for symmetric per-ship aggregation
    src = np.concatenate([u_all, v_all])
    dst = np.concatenate([v_all, u_all])
    d_dir = np.concatenate([d_all, d_all])
    sl_dir = np.concatenate([sl_all, sl_all])
    s_self = np.concatenate([su_all, sv_all])
    s_pt = np.concatenate([sv_all, su_all])
    n2_self = np.concatenate([n2u_all, n2v_all])
    n2_pt = np.concatenate([n2v_all, n2u_all])
    ca_dir = np.concatenate([ca_all, ca_all])

    # Pair-level aggregation via DataFrame (fast groupby on contact table)
    vtypes = ship_meta["vessel_type"].astype(str).to_numpy()
    owners = ship_meta["owner_id"].astype(str).to_numpy()
    sog_std_arr = ship_meta["sog_std"].fillna(0).to_numpy(dtype=np.float32)
    sog_q50_arr = ship_meta["sog_q50"].fillna(0).to_numpy(dtype=np.float32)
    nav2_any_arr = ship_meta["nav2_any"].fillna(0).to_numpy(dtype=np.float32)
    dr_chg_arr = ship_meta["draught_changes"].fillna(0).to_numpy(dtype=np.float32)
    t_arr = ship_meta["T"].fillna(0).to_numpy(dtype=np.float32)
    len_arr = ship_meta["length_m"].fillna(0).to_numpy(dtype=np.float32)
    foc_arr = ship_meta["flag_foc"].fillna(0).to_numpy(dtype=np.float32)

    edges = pd.DataFrame(
        {
            "src": src,
            "dst": dst,
            "d": d_dir,
            "lt05": (d_dir < 0.5).astype(np.float32),
            "lt1": (d_dir < 1.0).astype(np.float32),
            "lt2": (d_dir < 2.0).astype(np.float32),
            "lt5": (d_dir < 5.0).astype(np.float32),
            "lt10": np.ones(len(d_dir), dtype=np.float32),
            "mov2": ((d_dir < 2.0) & (s_self > 1.5) & (s_pt > 1.5)).astype(np.float32),
            "slow2": ((d_dir < 2.0) & (s_self < 2.0) & (s_pt < 2.0)).astype(np.float32),
            "alg2": ((d_dir < 2.0) & (ca_dir > 0.7)).astype(np.float32),
            "sdiff": np.abs(s_self - s_pt),
            "ca": ca_dir,
            "resc": ((d_dir < 2.5) & (s_self > 1.8) & (s_pt > 1.8) & (n2_pt > 0) & (n2_self == 0)).astype(np.float32),
            "towd": ((d_dir < 2.5) & (s_self > 1.8) & (s_pt > 1.8) & (n2_self > 0)).astype(np.float32),
            "sl": sl_dir,
        }
    )

    pair_agg = edges.groupby(["src", "dst"], sort=False).agg(
        dmin=("d", "min"),
        lt05=("lt05", "sum"),
        lt1=("lt1", "sum"),
        lt2=("lt2", "sum"),
        lt5=("lt5", "sum"),
        lt10=("lt10", "sum"),
        mov2=("mov2", "sum"),
        slow2=("slow2", "sum"),
        alg2=("alg2", "sum"),
        sdiff=("sdiff", "mean"),
        ca=("ca", "mean"),
        resc=("resc", "sum"),
        towd=("towd", "sum"),
        sl_min=("sl", "min"),
        sl_max=("sl", "max"),
    ).reset_index()

    pair_agg["dur_h"] = np.maximum(1.0 / 6.0, (pair_agg["sl_max"] - pair_agg["sl_min"]) / 6.0)
    pair_src = pair_agg["src"].to_numpy(dtype=np.int32)
    pair_dst = pair_agg["dst"].to_numpy(dtype=np.int32)

    vt_s = vtypes[pair_src]
    vt_d = vtypes[pair_dst]
    pair_agg["is_rf_pair"] = (((vt_s == "fishing") & (vt_d == "reefer")) | ((vt_s == "reefer") & (vt_d == "fishing"))).astype(np.float32) * np.maximum(pair_agg["lt2"], 0.25 * pair_agg["lt5"])
    pair_agg["is_bk_pair"] = (((vt_s == "bunker") & (vt_d != "bunker")) | ((vt_s != "bunker") & (vt_d == "bunker"))).astype(np.float32) * np.maximum(pair_agg["lt2"], 0.25 * pair_agg["lt5"])
    pair_agg["is_tk_pair"] = ((vt_s == "tanker") & (vt_d == "tanker")).astype(np.float32) * np.maximum(pair_agg["lt2"], 0.25 * pair_agg["lt5"])

    # Compute 2-hop node degrees (<5 km and <10 km partner counts)
    deg_lt5 = pair_agg[pair_agg["lt5"] > 0].groupby("src").size().reindex(range(n_ships), fill_value=0).to_numpy(dtype=np.float32)
    deg_lt10 = pair_agg.groupby("src").size().reindex(range(n_ships), fill_value=0).to_numpy(dtype=np.float32)

    ship_sums = pair_agg.groupby("src").agg(
        dmin=("dmin", "min"),
        lt05=("lt05", "sum"),
        lt1=("lt1", "sum"),
        lt2=("lt2", "sum"),
        lt5=("lt5", "sum"),
        lt10=("lt10", "sum"),
        mov2=("mov2", "sum"),
        slow2=("slow2", "sum"),
        alg2=("alg2", "sum"),
        dur_h=("dur_h", "max"),
        resc=("resc", "sum"),
        towd=("towd", "sum"),
        rf=("is_rf_pair", "sum"),
        bk=("is_bk_pair", "sum"),
        tk=("is_tk_pair", "sum"),
    )

    best_idx = pair_agg.sort_values(["src", "dmin", "lt2"], ascending=[True, True, False]).drop_duplicates("src").set_index("src")

    idx_s = ship_sums.index.to_numpy(dtype=np.int32)
    res_arr = res.to_numpy()
    col_pos = {c: k for k, c in enumerate(res.columns)}

    res_arr[idx_s, col_pos["enc10_dmin"]] = ship_sums["dmin"].to_numpy()
    res_arr[idx_s, col_pos["enc10_lt05_pts"]] = ship_sums["lt05"].to_numpy()
    res_arr[idx_s, col_pos["enc10_lt1_pts"]] = ship_sums["lt1"].to_numpy()
    res_arr[idx_s, col_pos["enc10_lt2_pts"]] = ship_sums["lt2"].to_numpy()
    res_arr[idx_s, col_pos["enc10_lt5_pts"]] = ship_sums["lt5"].to_numpy()
    res_arr[idx_s, col_pos["enc10_lt10_pts"]] = ship_sums["lt10"].to_numpy()

    cnt_lt2 = pair_agg[pair_agg["lt2"] > 0].groupby("src").size().reindex(range(n_ships), fill_value=0).to_numpy(dtype=np.float32)
    res_arr[:, col_pos["enc10_n_partners_lt2"]] = cnt_lt2
    res_arr[:, col_pos["enc10_n_partners_lt5"]] = deg_lt5
    res_arr[:, col_pos["enc10_n_partners_lt10"]] = deg_lt10

    res_arr[idx_s, col_pos["enc10_moving_lt2"]] = ship_sums["mov2"].to_numpy()
    res_arr[idx_s, col_pos["enc10_slow_lt2"]] = ship_sums["slow2"].to_numpy()
    res_arr[idx_s, col_pos["enc10_aligned_lt2"]] = ship_sums["alg2"].to_numpy()
    res_arr[idx_s, col_pos["enc10_max_dur_h"]] = ship_sums["dur_h"].to_numpy()
    res_arr[idx_s, col_pos["enc10_rescuer_score"]] = ship_sums["resc"].to_numpy()
    res_arr[idx_s, col_pos["enc10_towed_score"]] = ship_sums["towd"].to_numpy()
    res_arr[idx_s, col_pos["enc10_reefer_fish_score"]] = ship_sums["rf"].to_numpy()
    res_arr[idx_s, col_pos["enc10_bunker_transfer_score"]] = ship_sums["bk"].to_numpy()
    res_arr[idx_s, col_pos["enc10_tanker_sts_score"]] = ship_sums["tk"].to_numpy()

    b_src = best_idx.index.to_numpy(dtype=np.int32)
    b_dst = best_idx["dst"].to_numpy(dtype=np.int32)
    res_arr[b_src, col_pos["enc10_best_pt_dmin"]] = best_idx["dmin"].to_numpy()
    res_arr[b_src, col_pos["enc10_best_pt_sog_diff"]] = best_idx["sdiff"].to_numpy()
    res_arr[b_src, col_pos["enc10_best_pt_cos_align"]] = best_idx["ca"].to_numpy()
    res_arr[b_src, col_pos["enc10_best_pt_sog"]] = sog_q50_arr[b_dst]
    res_arr[b_src, col_pos["enc10_best_pt_sog_std"]] = sog_std_arr[b_dst]
    res_arr[b_src, col_pos["enc10_best_pt_nav2"]] = nav2_any_arr[b_dst]
    res_arr[b_src, col_pos["enc10_best_pt_draught_chg"]] = dr_chg_arr[b_dst]
    res_arr[b_src, col_pos["enc10_best_pt_T"]] = t_arr[b_dst]
    res_arr[b_src, col_pos["enc10_best_pt_len"]] = len_arr[b_dst]
    res_arr[b_src, col_pos["enc10_best_pt_foc"]] = foc_arr[b_dst]
    res_arr[b_src, col_pos["enc10_best_pt_same_owner"]] = (owners[b_src] == owners[b_dst]).astype(np.float32)
    res_arr[b_src, col_pos["enc10_best_pt_degree_2hop"]] = deg_lt5[b_dst]

    # Moving-nav2 partner encounters & non-tug rescuer detection
    pt_n2_mov = pair_agg[(pair_agg["resc"] > 0)].groupby("src").size().reindex(range(n_ships), fill_value=0).to_numpy(dtype=np.float32)
    res_arr[:, col_pos["enc10_pt_nav2_moving_cnt"]] = pt_n2_mov
    res_arr[:, col_pos["enc10_is_nontug_rescuer"]] = (
        (vtypes != "tug")
        & (nav2_any_arr == 0)
        & ((res_arr[:, col_pos["enc10_rescuer_score"]] > 0) | ((deg_lt5 >= 1) & (res_arr[:, col_pos["enc10_best_pt_nav2"]] > 0)))
    ).astype(np.float32)
    res_arr[:, col_pos["enc10_new_partner_not_in_v4"]] = (
        (res_arr[:, col_pos["enc10_n_partners_lt5"]] > 0) & (~v4_has_partner)
    ).astype(np.float32)

    return pd.DataFrame(res_arr, index=ship_meta.index, columns=out_cols)


def _compute_jump_handoff_scores(x: pd.DataFrame) -> pd.DataFrame:
    """
    Search across ships inside each sea (AS vs BB=unlabelled+test) for endpoint/jump
    complementary handoffs (identity swaps with/without dims_changes).
    """
    cols = ["jump_handoff_best_km", "jump_handoff_best_hours", "jump_handoff_same_vtype", "jump_handoff_score"]
    out = pd.DataFrame(index=x.index, columns=cols, dtype=np.float32)
    out["jump_handoff_best_km"] = 999.0
    out["jump_handoff_best_hours"] = 999.0
    out["jump_handoff_same_vtype"] = 0.0
    out["jump_handoff_score"] = 0.0

    # Candidate anomalies: dims_changes > 0 OR draught_changes > 0 OR jumps30 > 0 OR firmware_nuniq > 1
    meta = x[["split", "t0", "t1", "old_lat0", "old_lon0", "lat_med", "lon_med", "vessel_type", "dims_changes", "draught_changes", "jumps30", "firmware_nuniq"]].copy()
    is_as = (meta["split"] == "train").to_numpy()
    for mask in (is_as, ~is_as):
        sub = meta[mask]
        idx = sub.index
        t0 = sub["t0"].to_numpy(dtype=np.float64)
        t1 = sub["t1"].to_numpy(dtype=np.float64)
        lat = sub["lat_med"].to_numpy(dtype=np.float64)
        lon = sub["lon_med"].to_numpy(dtype=np.float64)
        vt = sub["vessel_type"].astype(str).to_numpy()
        anom = (
            (sub["dims_changes"].fillna(0).to_numpy() > 0)
            | (sub["draught_changes"].fillna(0).to_numpy() > 0)
            | (sub["jumps30"].fillna(0).to_numpy() > 0)
            | (sub["firmware_nuniq"].fillna(1).to_numpy() > 1)
        )
        cand_pos = np.flatnonzero(anom)
        best_km = np.full(len(sub), 999.0, dtype=np.float32)
        best_h = np.full(len(sub), 999.0, dtype=np.float32)
        best_vt = np.zeros(len(sub), dtype=np.float32)
        best_sc = np.zeros(len(sub), dtype=np.float32)

        # Compare each anomalous ship against tracks starting/ending near its midpoint or vice versa (vectorized per candidate)
        for i in cand_pos:
            # Temporal proximity between endpoint transitions or midpoint overlap
            dt_end_start = np.abs(t0 - t1[i]) / 3600.0
            dt_start_end = np.abs(t1 - t0[i]) / 3600.0
            dt_mid = np.minimum(dt_end_start, dt_start_end)
            overlap = (np.minimum(t1, t1[i]) - np.maximum(t0, t0[i])) / 3600.0
            # Complementary partner either hands off cleanly (|dt_mid| < 4h) OR overlaps while jumping
            close_t = (dt_mid < 6.0) | (overlap > 2.0)
            close_t[i] = False
            # Fast box filter (< 1.5 deg)
            close_geo = close_t & (np.abs(lat - lat[i]) < 1.5) & (np.abs(lon - lon[i]) < 1.5)
            js = np.flatnonzero(close_geo)
            if len(js) == 0:
                continue
            dkm = _haversine_km(np.full(len(js), lat[i]), np.full(len(js), lon[i]), lat[js], lon[js])
            dh = np.where(anom[js], 0.5 * dt_mid[js], dt_mid[js] + 2.0)
            same_vt = (vt[js] == vt[i]).astype(np.float64)
            # Handoff score higher when close in space, tight handoff in time, same vessel type, and partner also anomalous
            score = np.exp(-dkm / 20.0) * np.exp(-np.minimum(dh, 48.0) / 8.0) * (1.0 + 0.5 * same_vt + 1.0 * anom[js])
            k_best = int(np.argmax(score))
            best_km[i] = float(dkm[k_best])
            best_h[i] = float(dt_mid[js[k_best]])
            best_vt[i] = float(same_vt[k_best])
            best_sc[i] = float(score[k_best])

        out.loc[idx, "jump_handoff_best_km"] = best_km
        out.loc[idx, "jump_handoff_best_hours"] = best_h
        out.loc[idx, "jump_handoff_same_vtype"] = best_vt
        out.loc[idx, "jump_handoff_score"] = best_sc
    return out


def build_encounters(save: bool = True) -> pd.DataFrame:
    t_start = time.time()
    common.ensure_dirs()
    x, _ = common.load_data()
    v4_has_pt = (x["partner_cnt"].fillna(0) > 0).to_numpy()

    parts = []
    # 1. Arabian Sea (train)
    print("[encounters_v8] Building AS 10-min encounter graph...", flush=True)
    p_train = pd.read_parquet(
        common.DATA / "train_pings.parquet",
        columns=["ship_id", "ts", "lat", "lon", "sog", "cog", "nav_status"],
    )
    meta_as = x[x["split"] == "train"]
    idx_as = {vid: i for i, vid in enumerate(meta_as.index)}
    g_as = _interpolate_to_10min(p_train, idx_as)
    parts.append(_find_encounters_region(g_as, len(meta_as), meta_as, v4_has_pt[x["split"] == "train"]))
    print(f"[encounters_v8] AS done in {time.time() - t_start:.1f}s", flush=True)

    # 2. Bay of Bengal (test + unlabelled combined!)
    print("[encounters_v8] Building BB (unlabelled + test) 10-min encounter graph...", flush=True)
    p_test = pd.read_parquet(
        common.DATA / "test_pings.parquet",
        columns=["ship_id", "ts", "lat", "lon", "sog", "cog", "nav_status"],
    )
    p_unl = pd.read_parquet(
        common.DATA / "unlabelled_pings.parquet",
        columns=["ship_id", "ts", "lat", "lon", "sog", "cog", "nav_status"],
    )
    p_bay = pd.concat([p_unl, p_test], ignore_index=True)
    meta_bay = x[x["split"] != "train"]
    idx_bay = {vid: i for i, vid in enumerate(meta_bay.index)}
    g_bay = _interpolate_to_10min(p_bay, idx_bay)
    parts.append(_find_encounters_region(g_bay, len(meta_bay), meta_bay, v4_has_pt[x["split"] != "train"]))
    print(f"[encounters_v8] BB done at {time.time() - t_start:.1f}s", flush=True)

    enc_df = pd.concat(parts, axis=0).reindex(x.index)
    handoff_df = _compute_jump_handoff_scores(x)
    full_df = pd.concat([enc_df, handoff_df], axis=1)

    if save:
        out_path = common.ART_V8 / "encounters_v8.parquet"
        full_df.to_parquet(out_path)
        print(f"Saved {out_path} shape={full_df.shape} in {time.time() - t_start:.1f}s")
    return full_df


if __name__ == "__main__":
    build_encounters(save=True)
