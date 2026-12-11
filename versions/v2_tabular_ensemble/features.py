"""Full per-ship feature extraction for Dark Fleet round 2.
Run: python versions/v2_tabular_ensemble/features.py   (writes artifacts/F_{train,unlabelled,test}.parquet)
"""
import pandas as pd, numpy as np, sys, os
from matplotlib.path import Path
from scipy.spatial import cKDTree

D = 'data'
OUT = 'artifacts'
R_EARTH = 6371.0


def hav_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def to_sec(x):
    return pd.to_datetime(x).astype('datetime64[s]').astype('int64')


def circ_diff(a, b):
    return (a - b + 180) % 360 - 180


def load(split):
    p = pd.read_parquet(f'{D}/{split}_pings.parquet')
    n0 = p.groupby('ship_id').size().rename('n_raw')
    p = p.drop_duplicates(['ship_id', 'ts']).sort_values(['ship_id', 'ts']).reset_index(drop=True)
    return p, n0


def per_ping(p):
    sid = p.ship_id.values
    same = np.r_[False, sid[1:] == sid[:-1]]
    p['same'] = same
    dt = np.r_[np.nan, np.diff(p.ts.values)].astype(float)
    dt[~same] = np.nan
    p['dt'] = dt
    dkm = hav_km(np.r_[np.nan, p.lat.values[:-1]], np.r_[np.nan, p.lon.values[:-1]], p.lat.values, p.lon.values)
    dkm[~same] = np.nan
    p['dkm'] = dkm
    p['impl_kn'] = (dkm / 1.852) / (dt / 3600)
    lat = np.radians(p.lat.values); lon = np.radians(p.lon.values)
    plat = np.r_[np.nan, lat[:-1]]; plon = np.r_[np.nan, lon[:-1]]
    y = np.sin(lon - plon) * np.cos(lat)
    x = np.cos(plat) * np.sin(lat) - np.sin(plat) * np.cos(lat) * np.cos(lon - plon)
    brg = (np.degrees(np.arctan2(y, x)) + 360) % 360
    brg[~same] = np.nan
    p['brg'] = brg
    dcog = np.r_[np.nan, np.abs(circ_diff(p.cog.values[1:], p.cog.values[:-1]))]
    dcog[~same] = np.nan
    p['dcog'] = dcog
    hd = p.heading.values.astype(float); hd[hd == 511] = np.nan
    p['hd_cog'] = np.abs(circ_diff(hd, p.cog.values))
    rot = p.rot.values.astype(float); rot[rot == -128] = np.nan
    p['rot_abs'] = np.abs(rot)
    p['T'] = (p.receiver == 'T').astype(np.int8)
    p['dsog'] = np.r_[np.nan, np.abs(np.diff(p.sog.values))]
    p.loc[~same, 'dsog'] = np.nan
    return p


def mpa_flags(p, region):
    z = pd.read_csv(f'{D}/protected_zones.csv')
    z = z[z.region == region]
    pts = np.c_[p.lon.values, p.lat.values]
    inside = np.zeros(len(p), dtype=bool)
    dmin = np.full(len(p), np.inf)
    for zid, g in z.groupby('zone_id'):
        g = g.sort_values('vertex')
        path = Path(np.c_[g.lon.values, g.lat.values])
        # quick bbox prefilter
        bb = (p.lon.values > g.lon.min() - 1) & (p.lon.values < g.lon.max() + 1) & (p.lat.values > g.lat.min() - 1) & (p.lat.values < g.lat.max() + 1)
        idx = np.flatnonzero(bb)
        if len(idx):
            inside[idx] |= path.contains_points(pts[idx])
        # distance to zone centroid minus approx radius
        clat, clon = g.lat.mean(), g.lon.mean()
        rad = hav_km(clat, clon, g.lat.values, g.lon.values).mean()
        dmin = np.minimum(dmin, hav_km(p.lat.values, p.lon.values, clat, clon) - rad)
    return inside, dmin


def sector_of(p, region):
    s = pd.read_csv(f'{D}/sectors.csv')
    s = s[s.region == region]
    lat0, lon0 = s.lat_min.min(), s.lon_min.min()
    # 2x2 degree grid
    i = np.floor((p.lat.values - lat0) / 2).astype(int)
    j = np.floor((p.lon.values - lon0) / 2).astype(int)
    ok = (p.lat.values >= s.lat_min.min()) & (p.lat.values < s.lat_max.max()) & (p.lon.values >= s.lon_min.min()) & (p.lon.values < s.lon_max.max())
    sec = np.where(ok, np.char.add(np.char.add(f'{region}', i.astype(str)), np.char.add('-', j.astype(str))), '')
    # verify against table ids
    valid = set(s.sector_id)
    sec = np.array([x if x in valid else '' for x in sec])
    return sec


def licence_feats(p, sec, gear_guess):
    lic = pd.read_csv(f'{D}/licences.csv')
    lic['vf'] = to_sec(lic.valid_from)
    lic['vt'] = to_sec(lic.valid_to) + 86400
    lic = lic[lic.ship_id.isin(set(p.ship_id.unique()))]
    # merge pings with licences on ship and sector
    q = pd.DataFrame({'ship_id': p.ship_id.values, 'ts': p.ts.values, 'sector_id': sec, 'row': np.arange(len(p))})
    m = q.merge(lic, on=['ship_id', 'sector_id'], how='left')
    m['date_ok'] = (m.ts >= m.vf) & (m.ts <= m.vt)
    m['gear_ok'] = m.gear.values == gear_guess.reindex(m.ship_id).values
    m['all_ok'] = m.date_ok & m.gear_ok
    m['sec_lic'] = m.gear.notna()
    agg = m[['row', 'sec_lic', 'date_ok', 'all_ok', 'gear_ok']].groupby('row').max()
    agg = agg.reindex(np.arange(len(p))).fillna(False)
    return agg


def pairs_feats(hp_all, ids):
    """hp_all: half-hour positions for all ships in the domain pool."""
    hp = hp_all.sort_values('h').reset_index(drop=True)
    lat = np.radians(hp.lat.values); lon = np.radians(hp.lon.values)
    xyz = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)] * R_EARTH
    hv = hp.h.values
    starts = np.r_[0, np.flatnonzero(np.diff(hv)) + 1, len(hv)]
    d1 = np.full(len(hp), np.inf); j1 = np.full(len(hp), -1)
    cnt2 = np.zeros(len(hp)); cnt10 = np.zeros(len(hp))
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a < 2:
            continue
        t = cKDTree(xyz[a:b])
        dd, ii = t.query(xyz[a:b], k=2)
        d1[a:b] = dd[:, 1]; j1[a:b] = ii[:, 1] + a
        c2 = t.query_ball_point(xyz[a:b], r=2.0, return_length=True) - 1
        c10 = t.query_ball_point(xyz[a:b], r=10.0, return_length=True) - 1
        cnt2[a:b] = c2; cnt10[a:b] = c10
    hp['nn_km'] = d1
    hp['nn_ship'] = np.where(j1 >= 0, hp.ship_id.values[np.clip(j1, 0, None)], '')
    hp['nn_sog'] = np.where(j1 >= 0, hp.sog.values[np.clip(j1, 0, None)], np.nan)
    hp['cnt2'] = cnt2; hp['cnt10'] = cnt10
    hp = hp[hp.ship_id.isin(ids)]
    g = hp.groupby('ship_id')
    f = pd.DataFrame({
        'nn_min': g.nn_km.min(), 'nn_med': g.nn_km.median(), 'nn_q10': g.nn_km.quantile(.1),
        'nn_lt05_n': (hp.nn_km < 0.5).groupby(hp.ship_id).sum(), 'nn_lt1_n': (hp.nn_km < 1).groupby(hp.ship_id).sum(),
        'nn_lt2_n': (hp.nn_km < 2).groupby(hp.ship_id).sum(), 'nn_lt5_n': (hp.nn_km < 5).groupby(hp.ship_id).sum(),
        'cnt2_mean': g.cnt2.mean(), 'cnt10_mean': g.cnt10.mean(), 'cnt10_max': g.cnt10.max(),
        'n_halfhours': g.size(),
    })
    close = hp[hp.nn_km < 2]
    if len(close):
        top = close.groupby(['ship_id', 'nn_ship']).agg(cnt=('h', 'size'), dmean=('nn_km', 'mean'), psog=('nn_sog', 'mean'), osog=('sog', 'mean'), hfirst=('h', 'min'), hlast=('h', 'max')).reset_index()
        top = top.sort_values('cnt', ascending=False).drop_duplicates('ship_id').set_index('ship_id')
        f['partner'] = top.nn_ship.reindex(f.index)
        f['partner_cnt'] = top.cnt.reindex(f.index).fillna(0)
        f['partner_dmean'] = top.dmean.reindex(f.index)
        f['partner_sog'] = top.psog.reindex(f.index)
        f['partner_own_sog'] = top.osog.reindex(f.index)
        f['partner_span'] = (top.hlast - top.hfirst + 1).reindex(f.index)
        n_partners = close.groupby('ship_id').nn_ship.nunique()
        f['n_partners2'] = n_partners.reindex(f.index).fillna(0)
    else:
        for c in ['partner', 'partner_cnt', 'partner_dmean', 'partner_sog', 'partner_own_sog', 'partner_span', 'n_partners2']:
            f[c] = np.nan
    f['partner_frac'] = f.partner_cnt / f.n_halfhours
    return f


def jump_partner_feats(p, pool_jumps):
    """identity swap: ship has a big jump at t; another ship has a jump at ~t whose post-position is near this ship's pre-position."""
    return None


def build(split, pool_splits):
    print('==', split, flush=True)
    region = 'AS' if split == 'train' else 'BB'
    p, n_raw = load(split)
    p = per_ping(p)
    v = pd.read_csv(f'{D}/vessels.csv').set_index('ship_id')
    ports = pd.read_csv(f'{D}/ports.csv')
    g = p.groupby('ship_id', sort=True)
    F = pd.DataFrame(index=g.size().index)
    F['n'] = g.size(); F['n_raw'] = n_raw.reindex(F.index); F['dup_frac'] = 1 - F.n / F.n_raw
    F['hours'] = (g.ts.max() - g.ts.min()) / 3600
    F['msgs_per_h'] = F.n / F.hours.clip(lower=0.5)
    s = p.sog
    for q in [5, 10, 25, 50, 75, 90, 95]:
        F[f'sog_q{q}'] = g.sog.quantile(q / 100)
    F['sog_mean'] = g.sog.mean(); F['sog_std'] = g.sog.std(); F['sog_max'] = g.sog.max()
    F['sog_cv'] = F.sog_std / F.sog_mean.clip(lower=0.05)
    F['dsog_med'] = g.dsog.median(); F['dsog_q90'] = g.dsog.quantile(.9)
    bins = [(0, 0.3), (0.3, 1.5), (1.5, 2.2), (2.2, 5.5), (5.5, 7.5), (7.5, 9.0), (9.0, 20)]
    for lo, hi in bins:
        F[f'p_sog_{lo}_{hi}'] = ((s >= lo) & (s < hi)).groupby(p.ship_id).mean()
    # stop-go transitions
    mv = (s > 5).astype(int); st = (s < 1).astype(int)
    state = np.where(mv == 1, 2, np.where(st == 1, 0, 1))
    chg = np.r_[False, state[1:] != state[:-1]] & p.same.values
    F['state_changes_per_h'] = pd.Series(chg, index=p.index).groupby(p.ship_id).sum() / F.hours.clip(lower=0.5)
    for k in [0, 1, 2, 5, 7, 8, 15]:
        F[f'nav{k}'] = (p.nav_status == k).groupby(p.ship_id).mean()
    navchg = np.r_[False, p.nav_status.values[1:] != p.nav_status.values[:-1]] & p.same.values
    F['nav_changes'] = pd.Series(navchg, index=p.index).groupby(p.ship_id).sum()
    # nav2 episodes
    F['nav2_any'] = (p.nav_status == 2).groupby(p.ship_id).sum()
    # geometry
    F['dcog_med'] = g.dcog.median(); F['dcog_q90'] = g.dcog.quantile(.9); F['dcog_mean'] = g.dcog.mean()
    F['hd_cog_med'] = g.hd_cog.median(); F['hd_na'] = (p.heading == 511).groupby(p.ship_id).mean()
    F['rot_med'] = g.rot_abs.median(); F['rot_na'] = (p.rot == -128).groupby(p.ship_id).mean()
    F['brg_cog_med'] = pd.Series(np.abs(circ_diff(p.brg.values, p.cog.values)), index=p.index).groupby(p.ship_id).median()
    fl = g.agg(lat0=('lat', 'first'), lon0=('lon', 'first'), lat1=('lat', 'last'), lon1=('lon', 'last'))
    F['net_km'] = hav_km(fl.lat0.values, fl.lon0.values, fl.lat1.values, fl.lon1.values)
    F['path_km'] = g.dkm.sum()
    F['straight'] = F.net_km / F.path_km.clip(lower=1e-3)
    F['net_kn'] = F.net_km / 1.852 / F.hours.clip(lower=0.5)
    latc = g.lat.transform('mean'); lonc = g.lon.transform('mean')
    dy = (p.lat - latc) * 111.0; dx = (p.lon - lonc) * 111.0 * np.cos(np.radians(latc))
    F['rgyr_km'] = np.sqrt((dx ** 2 + dy ** 2).groupby(p.ship_id).mean())
    F['lat_rng'] = g.lat.max() - g.lat.min(); F['lon_rng'] = g.lon.max() - g.lon.min()
    # implied speed consistency
    ok = p.same & (p.dt > 120)
    ratio = (p.impl_kn / p.sog.clip(lower=0.5)).where(ok & (p.sog > 2))
    F['impl_ratio_med'] = ratio.groupby(p.ship_id).median()
    F['impl_ratio_iqr'] = ratio.groupby(p.ship_id).quantile(.75) - ratio.groupby(p.ship_id).quantile(.25)
    F['impl_max'] = p.impl_kn.where(ok).groupby(p.ship_id).max()
    F['jumps30'] = ((p.impl_kn > 30) & ok).groupby(p.ship_id).sum()
    F['jumps60'] = ((p.impl_kn > 60) & ok).groupby(p.ship_id).sum()
    F['jump_km_max'] = p.dkm.where(p.impl_kn > 30).groupby(p.ship_id).max()
    F['dkm_max'] = g.dkm.max()
    # receiver consistency (spoofing)
    T = p['T'].values.astype(bool)
    dsh = p.dist_shore_km.values
    res = p.rssi.values - (-60.0 - 0.35 * dsh)
    p['rssi_res'] = np.where(T, res, np.nan)
    F['T'] = g['T'].mean()
    F['T_far'] = pd.Series(T & (dsh > 75), index=p.index).groupby(p.ship_id).sum()
    F['T_far_frac'] = F.T_far / F.n
    F['rssi_res_absmax'] = p.rssi_res.abs().groupby(p.ship_id).max()
    F['rssi_res_big'] = (p.rssi_res.abs() > 12).groupby(p.ship_id).sum()
    pT = np.where(dsh < 60, 0.8, np.where(dsh < 75, 0.4, 0.002))
    ll = np.where(T, np.log(pT), np.log(1 - pT))
    F['recv_ll_mean'] = pd.Series(ll, index=p.index).groupby(p.ship_id).mean()
    F['recv_ll_min_win'] = pd.Series(ll, index=p.index).groupby(p.ship_id).apply(lambda s: s.rolling(10, min_periods=3).mean().min())
    near = dsh < 50
    F['near_n'] = pd.Series(near, index=p.index).groupby(p.ship_id).sum()
    F['S_near_frac'] = pd.Series(near & ~T, index=p.index).groupby(p.ship_id).sum() / F.near_n.clip(lower=1)
    F['rssi_S_med'] = p.rssi.where(~T).groupby(p.ship_id).median()
    F['rssi_S_std'] = p.rssi.where(~T).groupby(p.ship_id).std()
    F['rssi_T_med'] = p.rssi.where(T).groupby(p.ship_id).median()
    # land / position plausibility
    F['shore0_frac'] = (p.dist_shore_km <= 0.01).groupby(p.ship_id).mean()
    F['shore_min'] = g.dist_shore_km.min(); F['shore_med'] = g.dist_shore_km.median(); F['shore_max'] = g.dist_shore_km.max()
    F['depth_min'] = g.depth_m.min(); F['depth_med'] = g.depth_m.median()
    # gaps (going dark)
    dt = p.dt
    F['dt_med'] = dt.groupby(p.ship_id).median(); F['dt_q90'] = dt.groupby(p.ship_id).quantile(.9); F['dt_max'] = dt.groupby(p.ship_id).max()
    for hh in [1, 2, 4, 8]:
        F[f'gaps_{hh}h'] = (dt > hh * 3600).groupby(p.ship_id).sum()
    F['gap_time_frac'] = dt.where(dt > 3600).groupby(p.ship_id).sum() / (F.hours * 3600).clip(lower=1)
    F['dt_max_rel'] = F.dt_max / F.dt_med.clip(lower=60)
    # displacement across largest gap & conditions at gap
    gi = dt.groupby(p.ship_id).idxmax().dropna().astype(int)
    gp = p.loc[gi]
    F['gap_dkm'] = pd.Series(gp.dkm.values, index=gp.ship_id.values).reindex(F.index)
    F['gap_impl_kn'] = pd.Series(gp.impl_kn.values, index=gp.ship_id.values).reindex(F.index)
    F['gap_shore_after'] = pd.Series(gp.dist_shore_km.values, index=gp.ship_id.values).reindex(F.index)
    prev = p.loc[gi - 1]
    F['gap_shore_before'] = pd.Series(prev.dist_shore_km.values, index=gp.ship_id.values).reindex(F.index)
    F['gap_sog_before'] = pd.Series(prev.sog.values, index=gp.ship_id.values).reindex(F.index)
    F['gap_sog_after'] = pd.Series(gp.sog.values, index=gp.ship_id.values).reindex(F.index)
    F['gap_nav7_before'] = pd.Series((prev.nav_status == 7).values.astype(int), index=gp.ship_id.values).reindex(F.index)
    F['gap_T_before'] = pd.Series(prev['T'].values, index=gp.ship_id.values).reindex(F.index)
    F['gap_pos_frac'] = pd.Series((gp.ts.values - p.groupby('ship_id').ts.min().reindex(gp.ship_id).values), index=gp.ship_id.values).reindex(F.index) / (F.hours * 3600).clip(lower=1)
    # static data changes (identity swap)
    for c in ['dim_bow', 'dim_stern', 'draught', 'firmware', 'ais_class', 'destination', 'msg_type']:
        F[f'{c}_nuniq'] = g[c].nunique()
    chg_dims = (np.r_[False, (p.dim_bow.values[1:] != p.dim_bow.values[:-1]) | (p.dim_stern.values[1:] != p.dim_stern.values[:-1])] & p.same.values)
    F['dims_changes'] = pd.Series(chg_dims, index=p.index).groupby(p.ship_id).sum()
    chg_dr = np.r_[False, p.draught.values[1:] != p.draught.values[:-1]] & p.same.values
    F['draught_changes'] = pd.Series(chg_dr, index=p.index).groupby(p.ship_id).sum()
    F['draught_rng'] = g.draught.max() - g.draught.min()
    F['draught_first'] = g.draught.first(); F['draught_last'] = g.draught.last()
    F['draught_delta'] = F.draught_last - F.draught_first
    F['aislen'] = g.dim_bow.median() + g.dim_stern.median()
    F['clsB'] = (p.ais_class == 'B').groupby(p.ship_id).mean()
    F['msg3'] = (p.msg_type == 3).groupby(p.ship_id).mean()
    F['msg18'] = (p.msg_type == 18).groupby(p.ship_id).mean()
    F['fw'] = g.firmware.agg(lambda x: x.mode().iloc[0])
    F['night_frac'] = g.is_night.mean()
    # weather (domain dependent; kept few)
    F['wind_med'] = g.wind_speed.median(); F['wave_med'] = g.wave_height.median(); F['cur_med'] = g.current_speed.median()
    # drift vs current
    cd = pd.Series(np.abs(circ_diff(p.cog.values, p.current_dir.values)), index=p.index)
    F['cog_cur_med'] = cd.where(p.sog < 2).groupby(p.ship_id).median()
    # MPA
    inside, dmpa = mpa_flags(p, region)
    p['mpa'] = inside
    F['mpa_frac'] = p.mpa.groupby(p.ship_id).mean()
    F['mpa_n'] = p.mpa.groupby(p.ship_id).sum()
    F['mpa_fish_n'] = (p.mpa & ((p.nav_status == 7) | (p.sog.between(1.5, 6)))).groupby(p.ship_id).sum()
    F['mpa_dmin'] = pd.Series(dmpa, index=p.index).groupby(p.ship_id).min()
    # sectors & licences
    sec = sector_of(p, region)
    p['sector'] = sec
    F['in_sector_frac'] = (p.sector != '').groupby(p.ship_id).mean()
    F['n_sectors'] = p.sector.where(p.sector != '').groupby(p.ship_id).nunique()
    lic = pd.read_csv(f'{D}/licences.csv')
    lic_r = lic[lic.sector_id.str[:2] == region]
    F['lic_n'] = lic.groupby('ship_id').size().reindex(F.index).fillna(0)
    F['lic_n_region'] = lic_r.groupby('ship_id').size().reindex(F.index).fillna(0)
    F['lic_n_other_region'] = F.lic_n - F.lic_n_region
    for gr in ['trawl', 'longline', 'purse_seine']:
        F[f'lic_{gr}'] = lic[lic.gear == gr].groupby('ship_id').size().reindex(F.index).fillna(0)
    gear_mode = lic.groupby('ship_id').gear.agg(lambda x: x.mode().iloc[0])
    agg = licence_feats(p, sec, gear_mode)
    fishing_ping = ((p.nav_status == 7) | p.sog.between(1.5, 9.5)) & (p.sector != '')
    fp = fishing_ping.values
    for c in ['sec_lic', 'date_ok', 'all_ok']:
        p[f'l_{c}'] = agg[c].values.astype(bool)
        F[f'licv_{c}'] = (p[f'l_{c}'] & fp).groupby(p.ship_id).sum() / pd.Series(fp, index=p.index).groupby(p.ship_id).sum().clip(lower=1)
    F['fishing_pings'] = pd.Series(fp, index=p.index).groupby(p.ship_id).sum()
    t0 = g.ts.min()
    lic['vf'] = to_sec(lic.valid_from)
    lic['vt'] = to_sec(lic.valid_to)
    lic['t0'] = t0.reindex(lic.ship_id).values
    lic_now = lic[(lic.vf <= lic.t0) & (lic.vt >= lic.t0)]
    F['lic_valid_now'] = lic_now.groupby('ship_id').size().reindex(F.index).fillna(0)
    F['lic_valid_now_region'] = lic_now[lic_now.sector_id.str[:2] == region].groupby('ship_id').size().reindex(F.index).fillna(0)
    F['lic_days_to_expiry'] = ((lic.vt - lic.t0) / 86400).groupby(lic.ship_id).max().reindex(F.index)
    F['lic_days_since_start'] = ((lic.t0 - lic.vf) / 86400).groupby(lic.ship_id).min().reindex(F.index)
    # ports
    pr = ports[ports.region == region]
    latm = g.lat.median().values; lonm = g.lon.median().values
    Dp = np.stack([hav_km(latm, lonm, r.lat, r.lon) for r in pr.itertuples()], 1)
    for k in ['commercial', 'fishing', 'offshore_anchorage']:
        F[f'near_{k}_km'] = Dp[:, (pr.kind == k).values].min(1)
    F['near_port_km'] = Dp.min(1)
    lat_end = g.lat.last().values; lon_end = g.lon.last().values
    dest = g.destination.agg(lambda x: x.mode().iloc[0])
    pidx = ports.set_index('port_id')
    F['dest_is_R'] = dest.str.startswith('R').astype(int)
    F['dest_km_end'] = hav_km(lat_end, lon_end, pidx.lat.reindex(dest).values, pidx.lon.reindex(dest).values)
    F['dest_km_start'] = hav_km(g.lat.first().values, g.lon.first().values, pidx.lat.reindex(dest).values, pidx.lon.reindex(dest).values)
    F['dest_closing_kn'] = (F.dest_km_start - F.dest_km_end) / 1.852 / F.hours.clip(lower=0.5)
    F['dest_closing_rel'] = (F.dest_km_start - F.dest_km_end) / F.path_km.clip(lower=1)
    # port calls
    pc = pd.read_csv(f'{D}/port_calls.csv')
    pc['arr'] = to_sec(pc.arrival); pc['dep'] = to_sec(pc.departure)
    pc['kind'] = pidx.kind.reindex(pc.port_id).values
    pc = pc[pc.ship_id.isin(F.index)]
    pc['days_before'] = (t0.reindex(pc.ship_id).values - pc.dep) / 86400
    F['pc_n'] = pc.groupby('ship_id').size().reindex(F.index).fillna(0)
    for k in ['commercial', 'fishing', 'offshore_anchorage']:
        F[f'pc_{k}'] = pc[pc.kind == k].groupby('ship_id').size().reindex(F.index).fillna(0)
    F['pc_last_days'] = pc.groupby('ship_id').days_before.min().reindex(F.index)
    F['pc_dur_h'] = ((pc.dep - pc.arr) / 3600).groupby(pc.ship_id).mean().reindex(F.index)
    # registry history
    rh = pd.read_csv(f'{D}/registry_history.csv'); rh['t'] = to_sec(rh.date)
    rh = rh[rh.ship_id.isin(F.index)]
    rh['days_before'] = (t0.reindex(rh.ship_id).values - rh.t) / 86400
    F['rh_flag_n'] = rh[rh.field == 'flag'].groupby('ship_id').size().reindex(F.index).fillna(0)
    F['rh_name_n'] = rh[rh.field == 'name'].groupby('ship_id').size().reindex(F.index).fillna(0)
    F['rh_last_days'] = rh.groupby('ship_id').days_before.min().reindex(F.index)
    F['rh_n_365'] = rh[rh.days_before < 365].groupby('ship_id').size().reindex(F.index).fillna(0)
    foc = {'PA', 'LR', 'MH', 'KM', 'TG', 'CM', 'GA'}
    rhf = rh[rh.field == 'flag']
    F['rh_to_foc'] = rhf[rhf.new_value.isin(foc)].groupby('ship_id').size().reindex(F.index).fillna(0)
    F['rh_same_flag'] = rhf[rhf.old_value == rhf.new_value].groupby('ship_id').size().reindex(F.index).fillna(0)
    # vessel registry
    vv = v.reindex(F.index)
    F['vessel_type'] = vv.vessel_type; F['flag'] = vv.flag
    F['length_m'] = vv.length_m; F['gt'] = vv.gross_tonnage; F['year_built'] = vv.year_built; F['has_imo'] = vv.has_imo
    F['flag_foc'] = vv.flag.isin(foc).astype(int)
    F['len_mismatch'] = (F.aislen - F.length_m).abs()
    own = v.groupby('owner_id').size(); F['owner_fleet'] = own.reindex(vv.owner_id).values
    F['owner_id'] = vv.owner_id
    F['t0'] = t0; F['t1'] = g.ts.max()
    F['lat_med'] = g.lat.median(); F['lon_med'] = g.lon.median()
    # half-hour track for pairs (save)
    p['h'] = (p.ts // 1800).astype(np.int64)
    hp = p.groupby(['ship_id', 'h']).agg(lat=('lat', 'mean'), lon=('lon', 'mean'), sog=('sog', 'mean')).reset_index()
    hp.to_parquet(f'{OUT}/hp_{split}.parquet')
    # jump events for identity swap
    jp = p[(p.impl_kn > 30) & p.same & (p.dt > 60)][['ship_id', 'ts', 'lat', 'lon']].copy()
    prevp = p.loc[jp.index - 1]
    jp['lat_prev'] = prevp.lat.values; jp['lon_prev'] = prevp.lon.values; jp['ts_prev'] = prevp.ts.values
    jp.to_parquet(f'{OUT}/jumps_{split}.parquet')
    F.to_parquet(f'{OUT}/F0_{split}.parquet')
    return F


def add_pairs():
    pools = {'train': ['train'], 'unlabelled': ['unlabelled', 'test'], 'test': ['unlabelled', 'test']}
    hps = {s: pd.read_parquet(f'{OUT}/hp_{s}.parquet') for s in ['train', 'unlabelled', 'test']}
    v = pd.read_csv(f'{D}/vessels.csv').set_index('ship_id')
    for s in ['train', 'unlabelled', 'test']:
        F = pd.read_parquet(f'{OUT}/F0_{s}.parquet')
        pool = pd.concat([hps[x] for x in pools[s]])
        pf = pairs_feats(pool, set(F.index))
        # partner attributes
        allF = pd.concat([pd.read_parquet(f'{OUT}/F0_{x}.parquet') for x in pools[s]])
        allF = allF[~allF.index.duplicated()]
        part = pf.partner
        for c in ['sog_q50', 'sog_std', 'nav7', 'nav1', 'nav2', 'length_m', 'draught_changes', 'T']:
            pf[f'pt_{c}'] = allF[c].reindex(part).values
        pf['pt_vtype'] = v.vessel_type.reindex(part).values
        pf['pt_is_test'] = part.isin(pd.read_parquet(f'{OUT}/F0_test.parquet').index).astype(int) if s != 'train' else 0
        F = F.join(pf.drop(columns=['partner']))
        F['partner_id'] = part
        # identity swap: complementary jumps
        J = pd.concat([pd.read_parquet(f'{OUT}/jumps_{x}.parquet') for x in pools[s]])
        J = J.reset_index(drop=True)
        mine_ = J[J.ship_id.isin(set(F.index))]
        best = {}
        if len(J):
            tt = J.ts.values
            for r in mine_.itertuples():
                cand = J[(np.abs(tt - r.ts) < 4 * 3600) & (J.ship_id.values != r.ship_id)]
                if len(cand) == 0:
                    continue
                # other ship jumped from near my new position to near my old position
                d1 = hav_km(r.lat, r.lon, cand.lat_prev.values, cand.lon_prev.values)
                d2 = hav_km(r.lat_prev, r.lon_prev, cand.lat.values, cand.lon.values)
                sc = np.minimum(d1, 9999) + np.minimum(d2, 9999)
                k = sc.argmin()
                if r.ship_id not in best or sc[k] < best[r.ship_id][0]:
                    best[r.ship_id] = (sc[k], d1[k], d2[k], cand.ship_id.values[k])
        sw = pd.DataFrame.from_dict(best, orient='index', columns=['swap_score', 'swap_d1', 'swap_d2', 'swap_partner'])
        F['swap_score'] = sw.swap_score.reindex(F.index)
        F['swap_min_d'] = np.minimum(sw.swap_d1, sw.swap_d2).reindex(F.index)
        F['swap_partner'] = sw.swap_partner.reindex(F.index)
        F.to_parquet(f'{OUT}/F_{s}.parquet')
        print(s, F.shape, flush=True)


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which in ('all', 'base'):
        for s in ['train', 'unlabelled', 'test']:
            build(s, None)
    if which in ('all', 'pairs'):
        add_pairs()
