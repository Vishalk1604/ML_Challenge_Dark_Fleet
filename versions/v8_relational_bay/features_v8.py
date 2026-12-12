"""V8 multi-modal feature builder: ping physics, MPA geometry, licence checks, seq stats, and Bay-invariant rank-Gaussianization."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from shapely.geometry import LineString, Point, Polygon
from shapely.prepared import prep

import common


def _haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp * 0.5) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl * 0.5) ** 2
    return 2.0 * r * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def _load_mpa_polygons() -> Dict[str, List[Tuple[str, Polygon, object, Tuple[float, float, float, float]]]]:
    pz = pd.read_csv(common.DATA / "protected_zones.csv").sort_values(["region", "zone_id", "vertex"])
    polys: Dict[str, List[Tuple[str, Polygon, object, Tuple[float, float, float, float]]]] = {"AS": [], "BB": []}
    for (reg, zid), grp in pz.groupby(["region", "zone_id"]):
        coords = list(zip(grp["lon"].to_numpy(float), grp["lat"].to_numpy(float)))
        poly = Polygon(coords)
        polys[str(reg)].append((str(zid), poly, prep(poly), poly.bounds))
    return polys


def _extract_ping_physics_and_mpa(
    pings_path: Path,
    ship_ids: np.ndarray,
    region: str,
    polys: List[Tuple[str, Polygon, object, Tuple[float, float, float, float]]],
    sectors_reg: pd.DataFrame,
    lic_map: Dict[str, List[Tuple[str, str, int, int]]],
    vessel_gear_map: Dict[str, str],
) -> pd.DataFrame:
    """Compute vectorized per-ship ping physics, 3-segment dynamics, MPA geometry, and visited sector checks."""
    cols_to_read = [
        "ship_id",
        "ts",
        "lat",
        "lon",
        "sog",
        "cog",
        "heading",
        "rot",
        "nav_status",
        "receiver",
        "rssi",
        "current_speed",
        "current_dir",
        "dist_shore_km",
        "is_night",
    ]
    p = pd.read_parquet(pings_path, columns=cols_to_read)
    sid_to_idx = {vid: i for i, vid in enumerate(ship_ids)}
    p["sidx"] = p["ship_id"].map(sid_to_idx).astype(np.int32)
    p = p.dropna(subset=["sidx"]).sort_values(["sidx", "ts"], kind="mergesort").reset_index(drop=True)

    n_ships = len(ship_ids)
    sidx = p["sidx"].to_numpy(np.int32)
    ts = p["ts"].to_numpy(np.int64)
    lat = p["lat"].to_numpy(np.float64)
    lon = p["lon"].to_numpy(np.float64)
    sog = p["sog"].fillna(0.0).to_numpy(np.float64)
    cog = p["cog"].fillna(0.0).to_numpy(np.float64)
    head = p["heading"].to_numpy(np.float64)
    nav = p["nav_status"].fillna(-1).to_numpy(np.int32)
    is_t = (p["receiver"].astype(str).to_numpy() == "T").astype(np.float64)
    rssi = p["rssi"].fillna(-110.0).to_numpy(np.float64)
    cspd = p["current_speed"].fillna(0.0).to_numpy(np.float64)
    cdir = p["current_dir"].fillna(0.0).to_numpy(np.float64)
    shore = p["dist_shore_km"].fillna(100.0).to_numpy(np.float64)
    night = p["is_night"].fillna(0).to_numpy(np.float64)

    # Track time normalization per ship
    first_mask = np.concatenate([[True], sidx[1:] != sidx[:-1]])
    last_mask = np.concatenate([sidx[1:] != sidx[:-1], [True]])
    starts = np.flatnonzero(first_mask)
    ends = np.flatnonzero(last_mask) + 1
    ship_of_run = sidx[starts]
    t0_per_ship = np.zeros(n_ships, dtype=np.int64)
    t1_per_ship = np.ones(n_ships, dtype=np.int64)
    t0_per_ship[ship_of_run] = ts[starts]
    t1_per_ship[ship_of_run] = ts[ends - 1]
    t0_ping = t0_per_ship[sidx]
    t1_ping = t1_per_ship[sidx]
    u_frac = (ts - t0_ping) / np.maximum(1.0, (t1_ping - t0_ping).astype(np.float64))

    # 1. Vector flow residual & heading-cog crabbing
    rad = np.pi / 180.0
    vx = sog * np.sin(cog * rad)
    vy = sog * np.cos(cog * rad)
    cx = cspd * np.sin(cdir * rad)
    cy = cspd * np.cos(cdir * rad)
    flow_res = np.hypot(vx - cx, vy - cy)
    flow_align = (vx * cx + vy * cy) / (np.maximum(sog, 0.05) * np.maximum(cspd, 0.15))
    flow_diff_pct = np.abs(sog - cspd) / np.maximum(cspd, 0.2)

    hd_ok = ~np.isnan(head)
    hd_diff_rad = np.where(hd_ok, (head - cog) * rad, 0.0)
    hd_cos = np.where(hd_ok, np.cos(hd_diff_rad), np.nan)
    hd_sin_abs = np.where(hd_ok, np.abs(np.sin(hd_diff_rad)), np.nan)

    # 2. Step-wise DR kinematics & turning structure
    same = np.concatenate([[False], sidx[1:] == sidx[:-1]])
    dt = np.zeros(len(p), dtype=np.float64)
    dt[1:] = np.where(same[1:], ts[1:] - ts[:-1], np.nan)
    valid_step = (dt > 0.0) & (dt <= 7200.0)

    dlat = np.zeros(len(p), dtype=np.float64)
    dlon = np.zeros(len(p), dtype=np.float64)
    dlat[1:] = np.where(same[1:], lat[1:] - lat[:-1], 0.0)
    dlon[1:] = np.where(same[1:], lon[1:] - lon[:-1], 0.0)

    step_km = np.zeros(len(p), dtype=np.float64)
    step_km[1:] = np.where(same[1:], _haversine_km(lat[:-1], lon[:-1], lat[1:], lon[1:]), 0.0)
    step_kn = np.where(valid_step, (step_km / 1.852) / np.maximum(dt / 3600.0, 1e-4), np.nan)
    sog_mid_step = np.empty(len(p), dtype=np.float64)
    sog_mid_step[0] = np.nan
    sog_mid_step[1:] = 0.5 * (sog[:-1] + sog[1:])
    vx_mid = np.empty(len(p), dtype=np.float64)
    vy_mid = np.empty(len(p), dtype=np.float64)
    vx_mid[0] = np.nan
    vy_mid[0] = np.nan
    vx_mid[1:] = 0.5 * (vx[:-1] + vx[1:])
    vy_mid[1:] = 0.5 * (vy[:-1] + vy[1:])

    cos_lat = np.cos(lat * rad)
    step_vx = np.where(valid_step, (dlon * 111.32 * cos_lat / 1.852) / np.maximum(dt / 3600.0, 1e-4), np.nan)
    step_vy = np.where(valid_step, (dlat * 111.0 / 1.852) / np.maximum(dt / 3600.0, 1e-4), np.nan)
    dr_vec_res = np.hypot(step_vx - vx_mid, step_vy - vy_mid)
    dr_sog_ratio = np.where(valid_step, step_kn / np.maximum(sog_mid_step, 0.3), np.nan)

    dsog_abs = np.empty(len(p), dtype=np.float64)
    dsog_abs[0] = np.nan
    dsog_abs[1:] = np.where(same[1:], np.abs(sog[1:] - sog[:-1]), np.nan)
    impl_accel = np.where(valid_step, dsog_abs / np.maximum(dt / 60.0, 0.5), np.nan)

    dcog_signed = np.zeros(len(p), dtype=np.float64)
    dcog_signed[1:] = np.where(same[1:], (cog[1:] - cog[:-1] + 180.0) % 360.0 - 180.0, 0.0)
    dcog_abs = np.where(same, np.abs(dcog_signed), np.nan)

    # Turning autocorrelation (sign of dcog_t * sign of dcog_t-1 when both moving > 0.8 kn)
    same2 = np.concatenate([[False], same[1:] & same[:-1]])
    turn_prod = np.where(
        same2 & (sog > 0.8) & (np.abs(dcog_signed) > 3.0),
        np.sign(dcog_signed) * np.sign(np.concatenate([[0.0], dcog_signed[:-1]])),
        np.nan,
    )

    zero_move = same & (np.abs(dlat) < 1e-6) & (np.abs(dlon) < 1e-6)
    frozen_cog = same & (dcog_abs < 0.05) & (sog > 1.0)
    axis_jump = same & (step_km > 3.0) & ((np.abs(dlat) < 1e-3) | (np.abs(dlon) < 1e-3))
    rect_turn = same & (np.abs(dcog_abs - 90.0) < 3.0)
    lat_round2 = (np.abs(lat * 100.0 - np.round(lat * 100.0)) < 1e-5).astype(np.float64)
    lon_round2 = (np.abs(lon * 100.0 - np.round(lon * 100.0)) < 1e-5).astype(np.float64)

    # Speed regime crossings (across 2.0 kn and 6.0 kn)
    reg_code = np.where(sog < 2.0, 0, np.where(sog < 6.0, 1, 2))
    reg_chg = np.concatenate([[False], same[1:] & (reg_code[1:] != reg_code[:-1])]).astype(np.float64)

    # Rolling 5-ping speed windows (min & max sustained speed per track)
    s_ser = pd.Series(sog)
    r5_min = s_ser.rolling(5, min_periods=3).mean().to_numpy()
    # Mask roll boundaries across ships
    bad5 = np.zeros(len(p), dtype=bool)
    for k in range(1, 5):
        m = np.zeros(len(p), dtype=bool)
        m[k:] = sidx[k:] != sidx[:-k]
        bad5 |= m
    r5_valid = np.where(~bad5, r5_min, np.nan)

    # 3. Within-sea RSSI baseline model residual
    recv_bins = np.clip((shore / 20.0).astype(np.int32), 0, 15)
    key_rb = is_t.astype(np.int32) * 20 + recv_bins
    exp_rssi = np.zeros(40, dtype=np.float64)
    cnt_rb = np.bincount(key_rb, minlength=40)
    sum_rb = np.bincount(key_rb, weights=rssi, minlength=40)
    exp_rssi[:] = np.where(cnt_rb > 0, sum_rb / np.maximum(cnt_rb, 1), -100.0)
    rssi_sea_res = rssi - exp_rssi[key_rb]
    recv_switch = np.concatenate([[False], same[1:] & (is_t[1:] != is_t[:-1])]).astype(np.float64)
    s_close_shore = ((shore < 40.0) & (is_t == 0)).astype(np.float64)

    # 4. Exact MPA polygon distances and dark-gap polygon intersections
    mpa_in = np.zeros(len(p), dtype=bool)
    min_poly_dkm = np.full(len(p), 999.0, dtype=np.float64)
    for zid, poly, ppoly, (minx, miny, maxx, maxy) in polys:
        # Bbox test for containment (deg -> exact Shapely)
        in_bb = (lon >= minx) & (lon <= maxx) & (lat >= miny) & (lat <= maxy)
        cand_in = np.flatnonzero(in_bb)
        if len(cand_in) > 0:
            hits = np.array([ppoly.contains(Point(lon[j], lat[j])) for j in cand_in], dtype=bool)
            mpa_in[cand_in[hits]] = True
        # Fast approximate distance to polygon exterior (~deg*111) refined with Shapely inside < 0.8 deg bbox
        near_bb = (lon >= minx - 0.8) & (lon <= maxx + 0.8) & (lat >= miny - 0.8) & (lat <= maxy + 0.8)
        cand_d = np.flatnonzero(near_bb)
        if len(cand_d) > 0:
            # Approximate deg-to-km using midpoint cos(lat)
            c_lat = np.cos(0.5 * (miny + maxy) * rad)
            ext = poly.exterior
            dists = np.array(
                [ext.distance(Point(lon[j], lat[j])) * 111.1 * (0.5 + 0.5 * c_lat) for j in cand_d],
                dtype=np.float64,
            )
            min_poly_dkm[cand_d] = np.minimum(min_poly_dkm[cand_d], dists)
    signed_mpa_km = np.where(mpa_in, -min_poly_dkm, min_poly_dkm)
    mpa_entry = np.concatenate([[False], same[1:] & (mpa_in[1:] != mpa_in[:-1])]).astype(np.float64)
    ping_dt_h = np.where(same & (dt > 0) & (dt <= 7200), dt / 3600.0, 0.0)
    mpa_hours_p = np.where(mpa_in, ping_dt_h, 0.0)

    # Gap crosses MPA (>1 hour gaps)
    long_gap = same & (dt > 3600.0)
    gap_idx = np.flatnonzero(long_gap)
    gap_cross_mpa_ship = np.zeros(n_ships, dtype=np.float32)
    gap_near_mpa_ship = np.full(n_ships, 999.0, dtype=np.float32)
    if len(gap_idx) > 0:
        glon_a, glat_a = lon[gap_idx - 1], lat[gap_idx - 1]
        glon_b, glat_b = lon[gap_idx], lat[gap_idx]
        g_cross = np.zeros(len(gap_idx), dtype=bool)
        g_dmin = np.full(len(gap_idx), 999.0, dtype=np.float64)
        mid_lon = 0.5 * (glon_a + glon_b)
        mid_lat = 0.5 * (glat_a + glat_b)
        for zid, poly, ppoly, (minx, miny, maxx, maxy) in polys:
            bb_g = (
                (np.maximum(glon_a, glon_b) >= minx - 0.5)
                & (np.minimum(glon_a, glon_b) <= maxx + 0.5)
                & (np.maximum(glat_a, glat_b) >= miny - 0.5)
                & (np.minimum(glat_a, glat_b) <= maxy + 0.5)
            )
            for gi in np.flatnonzero(bb_g):
                line = LineString([(glon_a[gi], glat_a[gi]), (glon_b[gi], glat_b[gi])])
                if ppoly.intersects(line):
                    g_cross[gi] = True
                g_dmin[gi] = min(g_dmin[gi], poly.distance(Point(mid_lon[gi], mid_lat[gi])) * 111.1)
        g_ships = sidx[gap_idx]
        np.add.at(gap_cross_mpa_ship, g_ships, g_cross.astype(np.float32))
        for gi, gs in enumerate(g_ships):
            if g_dmin[gi] < gap_near_mpa_ship[gs]:
                gap_near_mpa_ship[gs] = g_dmin[gi]

    # 5. Visited sector vs licence coherence (fishing pings 1.0..6.5 kn)
    sec_df = sectors_reg.sort_values("sector_id")
    s_lat0 = sec_df["lat_min"].to_numpy(float)
    s_lat1 = sec_df["lat_max"].to_numpy(float)
    s_lon0 = sec_df["lon_min"].to_numpy(float)
    s_lon1 = sec_df["lon_max"].to_numpy(float)
    s_ids = sec_df["sector_id"].to_numpy(str)

    # Broadcast grid lookup per ping: ~56 sectors (tiny!)
    fish_cand = (sog >= 1.0) & (sog <= 6.5)
    fc_idx = np.flatnonzero(fish_cand)
    vis_sec_ok = np.zeros(n_ships, dtype=np.float32)
    vis_gear_ok = np.zeros(n_ships, dtype=np.float32)
    vis_n_tot = np.zeros(n_ships, dtype=np.float32)
    vis_n_uniq_secs = np.zeros(n_ships, dtype=np.float32)

    if len(fc_idx) > 0:
        fc_lat = lat[fc_idx][:, None]
        fc_lon = lon[fc_idx][:, None]
        in_sec = (fc_lat >= s_lat0[None, :]) & (fc_lat < s_lat1[None, :]) & (fc_lon >= s_lon0[None, :]) & (fc_lon < s_lon1[None, :])
        has_any = in_sec.any(axis=1)
        sec_pos = np.where(has_any, np.argmax(in_sec, axis=1), -1)

        fc_sidx = sidx[fc_idx]
        np.add.at(vis_n_tot, fc_sidx[has_any], 1.0)
        # Iterate unique ships that have licences for speed (fast)
        fc_df = pd.DataFrame({"sidx": fc_sidx[has_any], "sec": s_ids[sec_pos[has_any]]})
        uniq_secs_per_ship = fc_df.groupby("sidx")["sec"].nunique()
        vis_n_uniq_secs[uniq_secs_per_ship.index.to_numpy(np.int32)] = uniq_secs_per_ship.to_numpy(np.float32)
        ship_sec_counts = fc_df.groupby(["sidx", "sec"]).size()
        for (si, sec_id), cnt in ship_sec_counts.items():
            sid_str = ship_ids[si]
            lics = lic_map.get(sid_str)
            if not lics:
                continue
            gear_want = vessel_gear_map.get(sid_str, "")
            sec_match = any(l_sec == sec_id for l_sec, _, _, _ in lics)
            gear_match = any((l_sec == sec_id) and (l_gear == gear_want or gear_want == "") for l_sec, l_gear, _, _ in lics)
            if sec_match:
                vis_sec_ok[si] += float(cnt)
            if gear_match:
                vis_gear_ok[si] += float(cnt)

    # 6. Build aggregate table cleanly via Pandas/NumPy
    slow_m = sog < 2.5
    early_m = u_frac < 0.333
    mid_m = (u_frac >= 0.333) & (u_frac < 0.667)
    late_m = u_frac >= 0.667
    last20_m = u_frac >= 0.80
    n2_m = nav == 2

    df_p = pd.DataFrame(
        {
            "sidx": sidx,
            "sog": sog,
            "flow_res": flow_res,
            "flow_diff_pct": flow_diff_pct,
            "flow_res_slow": np.where(slow_m, flow_res, np.nan),
            "flow_align_slow": np.where(slow_m, flow_align, np.nan),
            "hd_cos": hd_cos,
            "hd_sin_abs": hd_sin_abs,
            "dr_vec_res": dr_vec_res,
            "dr_sog_ratio": dr_sog_ratio,
            "impl_accel": impl_accel,
            "zero_move": zero_move.astype(np.float64),
            "zero_move_sog1": (zero_move & (sog > 1.0)).astype(np.float64),
            "frozen_cog": frozen_cog.astype(np.float64),
            "axis_jump": axis_jump.astype(np.float64),
            "rect_turn": rect_turn.astype(np.float64),
            "lat_round2": lat_round2,
            "lon_round2": lon_round2,
            "reg_chg": reg_chg,
            "r5_valid": r5_valid,
            "turn_rev": np.where(same, (dcog_abs > 120.0).astype(np.float64), np.nan),
            "sharp_turn": np.where(same, (dcog_abs > 45.0).astype(np.float64), np.nan),
            "turn_ac1": turn_prod,
            "sog_early": np.where(early_m, sog, np.nan),
            "sog_mid": np.where(mid_m, sog, np.nan),
            "sog_late": np.where(late_m, sog, np.nan),
            "sog_last20": np.where(last20_m, sog, np.nan),
            "flow_early": np.where(early_m, flow_res, np.nan),
            "flow_late": np.where(late_m, flow_res, np.nan),
            "nav2_early": np.where(early_m, (nav == 2).astype(np.float64), np.nan),
            "nav2_mid": np.where(mid_m, (nav == 2).astype(np.float64), np.nan),
            "nav2_late": np.where(late_m, (nav == 2).astype(np.float64), np.nan),
            "nav2_dur_h": np.where(n2_m, ping_dt_h, 0.0),
            "sog_nav2": np.where(n2_m, sog, np.nan),
            "flow_nav2": np.where(n2_m, flow_res, np.nan),
            "rssi_res": rssi_sea_res,
            "rssi_res_abs": np.abs(rssi_sea_res),
            "recv_switch": recv_switch,
            "s_close_shore": s_close_shore,
            "signed_mpa": signed_mpa_km,
            "mpa_entry": mpa_entry,
            "mpa_hours": mpa_hours_p,
            "sog_in_mpa": np.where(mpa_in, sog, np.nan),
            "sog_out_mpa": np.where(~mpa_in, sog, np.nan),
            "mpa_night": np.where(mpa_in, night, np.nan),
            "mpa_T": np.where(mpa_in, is_t, np.nan),
        }
    )

    g = df_p.groupby("sidx", sort=True)
    mean_df = g.mean()

    res = pd.DataFrame(index=ship_ids)
    res["v8_flow_res_mean"] = mean_df["flow_res"].reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_flow_res_q25"] = g["flow_res"].quantile(0.25).reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_flow_res_q50"] = g["flow_res"].quantile(0.50).reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_flow_res_q90"] = g["flow_res"].quantile(0.90).reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_flow_diff_pct"] = mean_df["flow_diff_pct"].reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_flow_res_slow"] = mean_df["flow_res_slow"].reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_flow_align_slow"] = mean_df["flow_align_slow"].reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_hd_cos"] = mean_df["hd_cos"].reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_hd_sin_abs"] = mean_df["hd_sin_abs"].reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_dr_vec_res_med"] = g["dr_vec_res"].median().reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_dr_vec_res_q90"] = g["dr_vec_res"].quantile(0.90).reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_dr_vec_res_max"] = g["dr_vec_res"].max().reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_dr_sog_ratio_med"] = g["dr_sog_ratio"].median().reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_dr_sog_ratio_iqr"] = (
        g["dr_sog_ratio"].quantile(0.75) - g["dr_sog_ratio"].quantile(0.25)
    ).reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_impl_accel_q95"] = g["impl_accel"].quantile(0.95).reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_impl_accel_max"] = g["impl_accel"].max().reindex(range(n_ships)).to_numpy(np.float32)

    for c in [
        "zero_move",
        "zero_move_sog1",
        "frozen_cog",
        "axis_jump",
        "rect_turn",
        "lat_round2",
        "lon_round2",
        "turn_rev",
        "sharp_turn",
        "turn_ac1",
        "sog_early",
        "sog_mid",
        "sog_late",
        "sog_last20",
        "flow_early",
        "flow_late",
        "nav2_early",
        "nav2_mid",
        "nav2_late",
        "sog_nav2",
        "flow_nav2",
        "rssi_res_abs",
        "recv_switch",
        "s_close_shore",
        "sog_in_mpa",
        "sog_out_mpa",
        "mpa_night",
        "mpa_T",
    ]:
        res[f"v8_{c}"] = mean_df[c].reindex(range(n_ships)).to_numpy(np.float32)

    res["v8_sog_early_std"] = g["sog_early"].std().reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_sog_late_std"] = g["sog_late"].std().reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_sog_late_minus_early"] = res["v8_sog_late"] - res["v8_sog_early"]
    res["v8_sog_mid_minus_early"] = res["v8_sog_mid"] - res["v8_sog_early"]
    res["v8_sog_min_roll5"] = g["r5_valid"].min().reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_sog_max_roll5"] = g["r5_valid"].max().reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_speed_regimes_cnt"] = g["reg_chg"].sum().reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_nav2_dur_h"] = g["nav2_dur_h"].sum().reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_rssi_res_std"] = g["rssi_res"].std().reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_rssi_res_max"] = g["rssi_res_abs"].max().reindex(range(n_ships)).to_numpy(np.float32)

    res["v8_mpa_min_dist_km"] = g["signed_mpa"].min().reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_mpa_med_dist_km"] = g["signed_mpa"].median().reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_mpa_p10_dist_km"] = g["signed_mpa"].quantile(0.10).reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_mpa_entries"] = g["mpa_entry"].sum().reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_mpa_hours"] = g["mpa_hours"].sum().reindex(range(n_ships)).to_numpy(np.float32)
    res["v8_sog_mpa_diff"] = res["v8_sog_in_mpa"] - res["v8_sog_out_mpa"]
    res["v8_gap_crosses_mpa_cnt"] = gap_cross_mpa_ship
    res["v8_gap_near_mpa_km"] = gap_near_mpa_ship

    res["v8_vis_fish_pings"] = vis_n_tot
    res["v8_vis_n_secs"] = vis_n_uniq_secs
    res["v8_vis_sec_ok_frac"] = np.where(vis_n_tot > 0, vis_sec_ok / np.maximum(vis_n_tot, 1.0), 1.0).astype(np.float32)
    res["v8_vis_gear_ok_frac"] = np.where(vis_n_tot > 0, vis_gear_ok / np.maximum(vis_n_tot, 1.0), 1.0).astype(np.float32)

    # COG 12-bin normalized Shannon entropy per ship
    cog_bin = np.clip((cog // 30.0).astype(np.int32), 0, 11)
    cmat = np.zeros((n_ships, 12), dtype=np.float64)
    np.add.at(cmat, (sidx, cog_bin), 1.0)
    csum = np.maximum(cmat.sum(axis=1, keepdims=True), 1.0)
    cp = cmat / csum
    ent = -np.sum(np.where(cp > 0, cp * np.log(np.maximum(cp, 1e-12)), 0.0), axis=1) / np.log(12.0)
    res["v8_cog_entropy"] = ent.astype(np.float32)

    return res


def _extract_static_and_doc_features(x: pd.DataFrame) -> pd.DataFrame:
    """Vessel proportions, owner aggregation across AS+BB, port/registry coherence."""
    vessels = pd.read_csv(common.DATA / "vessels.csv").set_index("ship_id").reindex(x.index)
    rh = pd.read_csv(common.DATA / "registry_history.csv")
    ports = pd.read_csv(common.DATA / "ports.csv").set_index("port_id")
    pc = pd.read_csv(common.DATA / "port_calls.csv")

    out = pd.DataFrame(index=x.index)
    L = np.maximum(vessels["length_m"].fillna(20.0).to_numpy(float), 5.0)
    gt = np.maximum(vessels["gross_tonnage"].fillna(50.0).to_numpy(float), 1.0)
    dr = x["draught_first"].fillna(0.0).to_numpy(float)

    out["v8_log_L"] = np.log1p(L).astype(np.float32)
    out["v8_log_gt"] = np.log1p(gt).astype(np.float32)
    out["v8_gt_per_L3"] = (gt / (L ** 3) * 1000.0).astype(np.float32)
    out["v8_draught_over_L"] = (dr / L).astype(np.float32)
    out["v8_draught_rel_rng"] = (x["draught_rng"].fillna(0.0).to_numpy(float) / np.maximum(dr, 0.5)).astype(np.float32)
    out["v8_vessel_age"] = (2026.0 - vessels["year_built"].fillna(2015).to_numpy(float)).astype(np.float32)

    # Global owner statistics across full 65k fleet
    own = vessels[["owner_id", "vessel_type", "has_imo"]].copy()
    own["foc"] = x["flag_foc"].fillna(0).to_numpy(float)
    own_agg = own.groupby("owner_id").agg(
        own_cnt=("has_imo", "size"),
        own_imo=("has_imo", "mean"),
        own_foc=("foc", "mean"),
    )
    own_merged = own.join(own_agg, on="owner_id")
    out["v8_owner_total_cnt"] = own_merged["own_cnt"].fillna(1).to_numpy(np.float32)
    out["v8_owner_imo_frac"] = own_merged["own_imo"].fillna(0.5).to_numpy(np.float32)
    out["v8_owner_foc_frac"] = own_merged["own_foc"].fillna(0).to_numpy(np.float32)

    # Registry history counts by field
    rh_flag = rh[rh["field"] == "flag"].groupby("ship_id").size().reindex(x.index, fill_value=0)
    rh_own = rh[rh["field"] == "owner_id"].groupby("ship_id").size().reindex(x.index, fill_value=0)
    rh_name = rh[rh["field"] == "ship_name"].groupby("ship_id").size().reindex(x.index, fill_value=0) if "ship_name" in rh["field"].unique() else pd.Series(0, index=x.index)
    out["v8_rh_flag_cnt"] = rh_flag.to_numpy(np.float32)
    out["v8_rh_own_cnt"] = rh_own.to_numpy(np.float32)
    out["v8_rh_other_cnt"] = rh_name.to_numpy(np.float32)

    # Port-call timings vs AIS track [t0, t1]
    pc = pc.copy()
    pc["arr_ts"] = pd.to_datetime(pc["arrival"]).astype("int64") // 10**9
    pc["dep_ts"] = pd.to_datetime(pc["departure"]).astype("int64") // 10**9
    pc["kind"] = pc["port_id"].map(ports["kind"])
    t0_s = x["t0"].reindex(pc["ship_id"]).to_numpy(float)
    t1_s = x["t1"].reindex(pc["ship_id"]).to_numpy(float)
    pc["before"] = (pc["dep_ts"].to_numpy(float) <= t0_s).astype(np.float32)
    pc["after"] = (pc["arr_ts"].to_numpy(float) >= t1_s).astype(np.float32)
    pc["overlap"] = ((pc["arr_ts"].to_numpy(float) <= t1_s) & (pc["dep_ts"].to_numpy(float) >= t0_s)).astype(np.float32)
    pc_agg = pc.groupby("ship_id")[["before", "after", "overlap"]].sum().reindex(x.index, fill_value=0.0)
    out["v8_pc_before"] = pc_agg["before"].to_numpy(np.float32)
    out["v8_pc_after"] = pc_agg["after"].to_numpy(np.float32)
    out["v8_pc_overlap"] = pc_agg["overlap"].to_numpy(np.float32)

    return out


def _extract_seq_features(x: pd.DataFrame) -> pd.DataFrame:
    """Extract compact dynamic sequence statistics from pre-built (N, 320, 41) track tensors."""
    seq_dir = common.ROOT / "full_rebuild" / "artifacts" / "seq"
    ch = list(np.load(seq_dir / "channels.npy", allow_pickle=True))
    pick_names = [
        "sog",
        "rot",
        "nav2",
        "T",
        "rssi_res",
        "dr_rel",
        "mpa_in",
        "mpa_d",
        "sec_lic",
        "lic_ok",
        "nn_km",
        "cnt2",
        "nn_sog",
    ]
    pick_idx = [ch.index(c) for c in pick_names]

    rows = []
    idx_names = []
    for sp in ("train", "unlabelled", "test"):
        ids = np.load(seq_dir / f"{sp}_ids.npy", allow_pickle=True)
        arr = np.load(seq_dir / f"{sp}_x.npy", mmap_mode="r")
        lens = np.load(seq_dir / f"{sp}_len.npy")
        n = len(ids)
        feats = np.zeros((n, len(pick_idx) * 4), dtype=np.float32)
        chunk = 2500
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            sub = np.asarray(arr[s0:s1, :, pick_idx], dtype=np.float32)  # (b, 320, C)
            ln = np.clip(lens[s0:s1], 1, 320)
            t_grid = np.arange(320)[None, :]
            mask = t_grid < ln[:, None]
            half = ln // 2
            m1 = t_grid < half[:, None]
            m2 = mask & (~m1)

            m_f = mask[:, :, None].astype(np.float32)
            cnt = np.maximum(m_f.sum(axis=1), 1.0)
            mean_v = (sub * m_f).sum(axis=1) / cnt
            # Std inside valid steps
            var_v = (((sub - mean_v[:, None, :]) ** 2) * m_f).sum(axis=1) / cnt
            std_v = np.sqrt(np.maximum(var_v, 0.0))
            # Half2 - Half1 difference
            c1 = np.maximum(m1[:, :, None].sum(axis=1), 1.0)
            c2 = np.maximum(m2[:, :, None].sum(axis=1), 1.0)
            mu1 = (sub * m1[:, :, None]).sum(axis=1) / c1
            mu2 = (sub * m2[:, :, None]).sum(axis=1) / c2
            delta_h = np.where((ln[:, None] >= 4), mu2 - mu1, 0.0)
            # Temporal step volatility
            m_step = mask[:, 1:, None] & mask[:, :-1, None]
            c_step = np.maximum(m_step.sum(axis=1), 1.0)
            vol = (np.abs(sub[:, 1:, :] - sub[:, :-1, :]) * m_step).sum(axis=1) / c_step

            feats[s0:s1] = np.hstack([mean_v, std_v, delta_h, vol])
        idx_names.extend(ids.tolist())
        rows.append(feats)

    col_names = []
    for stat in ("mean", "std", "halfdiff", "vol"):
        for name in pick_names:
            col_names.append(f"v8_seq_{name}_{stat}")
    df = pd.DataFrame(np.vstack(rows), index=idx_names, columns=col_names)
    return df.reindex(x.index)


def _add_sea_invariant_ranks(df: pd.DataFrame, x_meta: pd.DataFrame) -> pd.DataFrame:
    """
    Create tie-safe, sea-invariant rank-Gaussian (`norm.ppf`) transforms within `sea` (`AS` vs `BB`)
    AND within `(sea, arch)` across ALL 9 true `arch` values (`transit`, `trawl`, `research`,
    `longline`, `drift`, `anchor`, `drift_f`, `other`, `purse`).
    Mode/zero-inflated sentinel values (>=4% ties) map identically to 0.0 in both seas so
    zero/default sentinels cannot leak sea identity; continuous non-mode values map smoothly
    by within-group quantile. Strictly unsupervised (zero labels touched).
    """
    is_as = (x_meta["split"] == "train").to_numpy()
    arch_arr = x_meta["arch"].astype(str).to_numpy()
    arch_values = sorted(np.unique(arch_arr).tolist())

    shift_candidates = [
        "n",
        "hours",
        "msgs_per_h",
        "dup_frac",
        "dcog_med",
        "dcog_q90",
        "rot_med",
        "net_km",
        "path_km",
        "straight",
        "net_kn",
        "rgyr_km",
        "T",
        "rssi_S_med",
        "rssi_T_med",
        "shore_med",
        "depth_med",
        "dt_med",
        "dt_q90",
        "gaps_1h",
        "gap_time_frac",
        "old_short_gap",
        "old_gap_m",
        "old_gap_s",
        "old_gap90",
        "old_gap98",
        "old_second_gap",
        "old_jumpvec_second",
        "old_jumpvec_third",
        "old_zone_km_m",
        "wind_med",
        "wave_med",
        "cur_med",
        "nn_med",
        "nn_q10",
        "cnt10_mean",
        "cnt10_max",
        "sog_q25",
        "sog_q50",
        "sog_q75",
        "sog_q90",
        "sog_mean",
        "sog_std",
        "sog_cv",
        "sog_std_rel",
        "dsog_med",
        "state_changes_per_h",
        "p_fishspeed",
        "near_commercial_km",
        "near_fishing_km",
        "near_port_km",
        "v8_flow_res_mean",
        "v8_flow_res_q50",
        "v8_flow_res_slow",
        "v8_flow_diff_pct",
        "v8_dr_vec_res_med",
        "v8_dr_sog_ratio_med",
        "v8_impl_accel_max",
        "v8_turn_rev",
        "v8_sharp_turn",
        "v8_sog_early",
        "v8_sog_mid",
        "v8_sog_late",
        "v8_sog_min_roll5",
        "v8_mpa_min_dist_km",
        "v8_mpa_med_dist_km",
        "v8_mpa_hours",
        "v8_cog_entropy",
        "v8_seq_nn_km_mean",
        "v8_seq_nn_km_vol",
        "enc10_dmin",
        "enc10_lt2_pts",
        "enc10_lt5_pts",
        "enc10_lt10_pts",
        "enc10_n_partners_lt2",
        "enc10_n_partners_lt5",
        "enc10_n_partners_lt10",
        "enc10_max_dur_h",
        "enc10_best_pt_sog",
        "enc10_best_pt_sog_std",
        "enc10_best_pt_len",
        "enc10_best_pt_degree_2hop",
        "dm_finish_speed",
        "dm_middle_speed",
        "dm_distress_speed",
        "dm_finish_variability",
        "dm_finish_flow_residual",
        "v6r_longest_peer_z",
        "v6r_relative_peer_z",
        "v6r_longest_peer_tail",
        "v6r_relative_peer_tail",
        "v6r_longest_support",
        "v6r_relative_support",
        "v6r_longest_nm_error",
        "v6r_longest_turn",
        "v5g_gap_window_nm",
        "v5g_gap_window_kn",
        "v6d_reference_span_0",
        "v6d_reference_span_3",
        "v8_flow_res_early",
        "v8_flow_res_late",
        "v8_rssi_res_std",
    ]
    cols = [c for c in shift_candidates if c in df.columns]
    sea_cols: Dict[str, np.ndarray] = {}

    def _avg_ranks(v: np.ndarray) -> np.ndarray:
        n_v = len(v)
        order = np.argsort(v, kind="mergesort")
        sv = v[order]
        ranks = np.empty(n_v, dtype=np.float64)
        i = 0
        while i < n_v:
            j = i + 1
            while j < n_v and sv[j] == sv[i]:
                j += 1
            ranks[order[i:j]] = 0.5 * (i + j - 1) + 0.5
            i = j
        return ranks

    def rank_gauss_tie_safe(vals: np.ndarray, mask: np.ndarray) -> np.ndarray:
        sub = vals[mask]
        valid = np.isfinite(sub)
        out = np.full(mask.sum(), np.nan, dtype=np.float32)
        if valid.sum() < 15:
            return out
        v = sub[valid]
        # Detect dominant tie sentinel (>= 4% exact duplicates) so constant sentinels map identically to 0.0 across AS & BB
        u_vals, u_cnt = np.unique(v, return_counts=True)
        top_k = int(np.argmax(u_cnt))
        if u_cnt[top_k] / len(v) >= 0.04:
            mode_val = u_vals[top_k]
            z = np.zeros(len(v), dtype=np.float64)
            above = v > mode_val
            below = v < mode_val
            if above.sum() >= 5:
                r_hi = _avg_ranks(v[above])
                pct_hi = np.clip(0.55 + 0.449 * (r_hi / above.sum()), 0.55, 0.999)
                z[above] = norm.ppf(pct_hi)
            elif above.any():
                z[above] = 0.5
            if below.sum() >= 5:
                r_lo = _avg_ranks(v[below])
                pct_lo = np.clip(0.001 + 0.449 * ((r_lo - 1.0) / max(below.sum() - 1.0, 1.0)), 0.001, 0.45)
                z[below] = norm.ppf(pct_lo)
            elif below.any():
                z[below] = -0.5
            out[valid] = z.astype(np.float32)
        else:
            ranks = _avg_ranks(v)
            pct = np.clip(ranks / len(v), 1e-4, 1.0 - 1e-4)
            out[valid] = norm.ppf(pct).astype(np.float32)
        return out

    for c in cols:
        vals = df[c].to_numpy(dtype=np.float64)
        rg_sea = np.full(len(df), np.nan, dtype=np.float32)
        rg_arch = np.full(len(df), np.nan, dtype=np.float32)
        for m_sea in (is_as, ~is_as):
            rg_sea[m_sea] = rank_gauss_tie_safe(vals, m_sea)
            for ar in arch_values:
                m_sa = m_sea & (arch_arr == ar)
                if m_sa.sum() >= 15:
                    rg_arch[m_sa] = rank_gauss_tie_safe(vals, m_sa)
        sea_cols[f"{c}_rg_sea"] = rg_sea
        sea_cols[f"{c}_rg_arch"] = rg_arch

    return pd.DataFrame(sea_cols, index=df.index)


def build_features(save: bool = True, refresh_pings: bool = False) -> pd.DataFrame:
    t0 = time.time()
    common.ensure_dirs()
    x, _ = common.load_data()

    print("[features_v8] Loading encounters & existing artifacts...", flush=True)
    enc = pd.read_parquet(common.ART_V8 / "encounters_v8.parquet").reindex(x.index)
    gap5 = pd.read_parquet(common.ART / "v5" / "gap_evidence.parquet").reindex(x.index).add_prefix("v5g_")
    rec6 = pd.read_parquet(common.ART / "v6" / "reception.parquet").reindex(x.index).add_prefix("v6r_")
    doc6 = pd.read_parquet(common.ART / "v6" / "document_evidence.parquet").reindex(x.index).add_prefix("v6d_")
    perm6 = pd.read_parquet(common.ART / "v6" / "permit_likelihood.parquet").reindex(x.index).add_prefix("v6p_")
    dm6 = pd.read_parquet(common.ART / "v6" / "distress_motion.parquet").reindex(x.index).add_prefix("dm_")
    doc7 = pd.concat(
        [
            pd.read_parquet(common.ART / "v7" / "documents_train.parquet"),
            pd.read_parquet(common.ART / "v7" / "documents_unlabelled.parquet"),
            pd.read_parquet(common.ART / "v7" / "documents_test.parquet"),
        ]
    ).reindex(x.index).add_prefix("doc7_")

    ping_cache = common.ART_V8 / "raw_ping_feats_v8.parquet"
    if ping_cache.exists() and not refresh_pings:
        print("[features_v8] Loading cached raw ping physics & MPA features...", flush=True)
        ping_df = pd.read_parquet(ping_cache).reindex(x.index)
    else:
        print("[features_v8] Extracting raw ping physics, MPA polygons, & sector licences...", flush=True)
        polys = _load_mpa_polygons()
        sectors = pd.read_csv(common.DATA / "sectors.csv")
        lics = pd.read_csv(common.DATA / "licences.csv")

        lic_map: Dict[str, List[Tuple[str, str, int, int]]] = {}
        for row in lics.itertuples(index=False):
            lic_map.setdefault(str(row.ship_id), []).append((str(row.sector_id), str(row.gear), 0, 0))

        vessel_gear_map: Dict[str, str] = {}
        for sid, a in zip(x.index, x["arch"].astype(str)):
            if "trawl" in a:
                vessel_gear_map[sid] = "trawl"
            elif "longline" in a:
                vessel_gear_map[sid] = "longline"
            elif "purse" in a:
                vessel_gear_map[sid] = "purse_seine"

        ping_parts = []
        for sp, reg in (("train", "AS"), ("unlabelled", "BB"), ("test", "BB")):
            sids = x.index[x["split"] == sp].to_numpy(str)
            sec_reg = sectors[sectors["region"] == reg]
            ping_parts.append(
                _extract_ping_physics_and_mpa(
                    common.DATA / f"{sp}_pings.parquet",
                    sids,
                    reg,
                    polys[reg],
                    sec_reg,
                    lic_map,
                    vessel_gear_map,
                )
            )
        ping_df = pd.concat(ping_parts, axis=0).reindex(x.index)
        ping_df.to_parquet(ping_cache)

    print("[features_v8] Extracting static proportions & compact sequence features...", flush=True)
    stat_df = _extract_static_and_doc_features(x)
    seq_df = _extract_seq_features(x)

    # Drop timestamp, geographic coordinate, constant-in-AS, and identifier leak columns
    drop_leak = {
        "split",
        "partner_id",
        "swap_partner",
        "pt_is_test",
        "t0",
        "t1",
        "lat_med",
        "lon_med",
        "old_start",
        "old_lat0",
        "old_lon0",
        "old_bloc",
        "old_split",
        "speed_fac",
        "owner_id",
        "flag",
    }
    x_clean = x.drop(columns=[c for c in drop_leak if c in x.columns]).copy()
    for c in x_clean.select_dtypes(include=["object", "category", "string"]).columns:
        x_clean[c] = x_clean[c].astype("category").cat.codes.astype(np.int32)

    combined = pd.concat([x_clean, enc, gap5, rec6, doc6, perm6, dm6, doc7, ping_df, stat_df, seq_df], axis=1)
    combined = combined.loc[:, ~combined.columns.duplicated()].copy()

    print("[features_v8] Adding tie-safe sea-invariant rank-Gaussian features...", flush=True)
    rg_df = _add_sea_invariant_ranks(combined, x)
    full_df = pd.concat([combined, rg_df], axis=1)

    # Drop any columns constant inside AS train (guaranteed non-informative or pure split leak)
    as_mask = (x["split"] == "train").to_numpy()
    drop_const = [c for c in full_df.columns if float(np.nanstd(full_df.loc[as_mask, c].to_numpy(float))) < 1e-7]
    if drop_const:
        print(f"[features_v8] Dropping {len(drop_const)} constant-in-AS columns: {drop_const[:10]}", flush=True)
        full_df = full_df.drop(columns=drop_const)

    for c in full_df.columns:
        if pd.api.types.is_bool_dtype(full_df[c]):
            full_df[c] = full_df[c].astype(np.float32)
        elif full_df[c].dtype == np.float64 or pd.api.types.is_integer_dtype(full_df[c]):
            full_df[c] = full_df[c].astype(np.float32)

    if save:
        out_path = common.ART_V8 / "features_v8.parquet"
        full_df.to_parquet(out_path)
        print(f"[features_v8] Saved {out_path} shape={full_df.shape} in {time.time() - t0:.1f}s", flush=True)
    return full_df


if __name__ == "__main__":
    build_features(save=True, refresh_pings=True)
