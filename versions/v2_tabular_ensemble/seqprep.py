"""Build per-ping sequence tensors + static vectors for the GPU sequence model.
Run from dark-fleet-round2:  python versions/v2_tabular_ensemble/seqprep.py
Writes artifacts/seq/{split}_x.npy   float16 [N, L, C]  per-ping channels (order in CH)
       artifacts/seq/{split}_txy.npy float32 [N, L, 3]  t (hours from first ping), x, y (km, local projection, BB scaled to train speed units)
       artifacts/seq/{split}_len.npy int16  [N]
       artifacts/seq/{split}_static.npy float32 [N, S]  quantile-normalised ship-level features
       artifacts/seq/{split}_ids.npy  ship ids (same order as artifacts/X_{split}.parquet)
"""
import sys, os
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from sklearn.preprocessing import QuantileTransformer
from features import load, mpa_flags, sector_of, licence_feats, circ_diff, R_EARTH

L = 320
OUT = 'artifacts/seq'
NAV = [0, 1, 2, 5, 7, 8, 15]
VT = ['fishing', 'cargo', 'tanker', 'research', 'reefer', 'bunker', 'tug']
CH = (['sog', 'cog_s', 'cog_c', 'hd_ok', 'hdd_s', 'hdd_c', 'rot_ok', 'rot'] + [f'nav{k}' for k in NAV] +
      ['msg18', 'msg3', 'T', 'rssi_res', 'clsB', 'dr_rel', 'dims_chg', 'dest_chg', 'shore', 'depth', 'mpa_in', 'mpa_d',
       'in_sector', 'sec_lic', 'lic_ok', 'night', 'nn_km', 'cnt2', 'nn_sog'] + [f'nn_{v}' for v in VT])
os.makedirs(OUT, exist_ok=True)


def nn_halfhour(hp, vt):
    """Nearest other ship per (ship, half-hour) inside one sea's pool."""
    hp = hp.sort_values('h').reset_index(drop=True)
    lat = np.radians(hp.lat.values); lon = np.radians(hp.lon.values)
    xyz = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)] * R_EARTH
    hv = hp.h.values
    st = np.r_[0, np.flatnonzero(np.diff(hv)) + 1, len(hv)]
    d1 = np.full(len(hp), 50.0); j1 = np.full(len(hp), -1); c2 = np.zeros(len(hp))
    for a, b in zip(st[:-1], st[1:]):
        if b - a < 2:
            continue
        t = cKDTree(xyz[a:b])
        dd, ii = t.query(xyz[a:b], k=2)
        d1[a:b] = np.minimum(dd[:, 1], 50.0); j1[a:b] = ii[:, 1] + a
        c2[a:b] = t.query_ball_point(xyz[a:b], r=2.0, return_length=True) - 1
    ok = j1 >= 0
    jj = np.clip(j1, 0, None)
    hp['nn_km'] = d1
    hp['cnt2'] = c2
    hp['nn_sog'] = np.where(ok, hp.sog.values[jj], 0.0)
    hp['nn_vt'] = np.where(ok, vt.reindex(hp.ship_id.values[jj]).values, '')
    hp.loc[hp.nn_km >= 20, ['nn_sog']] = 0.0
    hp.loc[hp.nn_km >= 20, 'nn_vt'] = ''
    return hp[['ship_id', 'h', 'nn_km', 'cnt2', 'nn_sog', 'nn_vt']]


def build(split, nn_tab):
    region = 'AS' if split == 'train' else 'BB'
    print('==', split, flush=True)
    p, _ = load(split)
    X = pd.read_parquet(f'artifacts/X_{split}.parquet', columns=['arch', 'speed_fac'])
    ids = X.index.values
    fac = X.speed_fac.reindex(p.ship_id).values.astype(float)
    fac = np.where(np.isfinite(fac), fac, 1.0)
    sid = p.ship_id.values
    first = np.r_[True, sid[1:] != sid[:-1]]
    fidx = np.maximum.accumulate(np.where(first, np.arange(len(p)), 0))
    C = {}
    C['sog'] = np.clip(p.sog.values * fac, 0, 30) / 10
    cog = np.radians(p.cog.values)
    C['cog_s'] = np.sin(cog); C['cog_c'] = np.cos(cog)
    hd = p.heading.values.astype(float); hok = hd != 511
    hdd = np.radians(circ_diff(np.where(hok, hd, 0), p.cog.values))
    C['hd_ok'] = hok.astype(float); C['hdd_s'] = np.where(hok, np.sin(hdd), 0); C['hdd_c'] = np.where(hok, np.cos(hdd), 0)
    rot = p.rot.values.astype(float); rok = rot != -128
    C['rot_ok'] = rok.astype(float); C['rot'] = np.where(rok, np.clip(rot, -127, 127) / 127, 0)
    for k in NAV:
        C[f'nav{k}'] = (p.nav_status.values == k).astype(float)
    C['msg18'] = (p.msg_type.values == 18).astype(float); C['msg3'] = (p.msg_type.values == 3).astype(float)
    T = (p.receiver.values == 'T')
    C['T'] = T.astype(float)
    exp_rssi = np.where(T, -60.0 - 0.35 * p.dist_shore_km.values, -104.0)
    C['rssi_res'] = np.clip((p.rssi.values - exp_rssi) / 10, -5, 5)
    C['clsB'] = (p.ais_class.values == 'B').astype(float)
    dr = p.draught.values.astype(float)
    C['dr_rel'] = np.clip(np.nan_to_num(dr - dr[fidx]) / 2, -3, 3)
    db = p.dim_bow.values; ds = p.dim_stern.values
    C['dims_chg'] = ((db != db[fidx]) | (ds != ds[fidx])).astype(float)
    dest = p.destination.astype(str).values
    C['dest_chg'] = (dest != dest[fidx]).astype(float)
    C['shore'] = np.log1p(np.clip(p.dist_shore_km.values, 0, None)) / 6
    C['depth'] = np.log1p(np.abs(np.nan_to_num(p.depth_m.values))) / 8
    inside, dmin = mpa_flags(p, region)
    C['mpa_in'] = inside.astype(float); C['mpa_d'] = np.clip(dmin / 50, -1, 2)
    sec = sector_of(p, region)
    C['in_sector'] = (sec != '').astype(float)
    lic = pd.read_csv('data/licences.csv')
    gear_mode = lic.groupby('ship_id').gear.agg(lambda x: x.mode().iloc[0])
    agg = licence_feats(p, sec, gear_mode)
    C['sec_lic'] = agg.sec_lic.values.astype(float)
    C['lic_ok'] = (agg.sec_lic.values & agg.date_ok.values).astype(float)
    C['night'] = p.is_night.values.astype(float)
    h = (p.ts.values // 1800).astype(np.int64)
    nn = pd.DataFrame({'ship_id': sid, 'h': h}).merge(nn_tab, on=['ship_id', 'h'], how='left')
    C['nn_km'] = np.log1p(nn.nn_km.fillna(50).values) / 4
    C['cnt2'] = np.clip(nn.cnt2.fillna(0).values, 0, 10) / 5
    C['nn_sog'] = np.clip(nn.nn_sog.fillna(0).values, 0, 30) / 10
    for v in VT:
        C[f'nn_{v}'] = (nn.nn_vt.fillna('').values == v).astype(float)
    M = np.column_stack([np.nan_to_num(C[c]).astype(np.float32) for c in CH])
    # time and local planar coordinates
    t = (p.ts.values - p.ts.values[fidx]) / 3600.0
    lat0 = p.lat.values[fidx]; lon0 = p.lon.values[fidx]
    x = (p.lon.values - lon0) * 111.32 * np.cos(np.radians(lat0)) * fac
    y = (p.lat.values - lat0) * 110.57 * fac
    TXY = np.column_stack([t, x, y]).astype(np.float32)
    # pack into [N, L, *] following X order
    starts = np.flatnonzero(first); ends = np.r_[starts[1:], len(p)]
    pos = pd.Series(np.arange(len(starts)), index=sid[starts])
    N = len(ids)
    out_x = np.zeros((N, L, len(CH)), np.float16)
    out_t = np.zeros((N, L, 3), np.float32)
    out_len = np.zeros(N, np.int16)
    for i, s in enumerate(ids):
        k = pos[s]; a, b = starts[k], ends[k]; n = b - a
        idx = np.arange(a, b) if n <= L else a + np.unique(np.linspace(0, n - 1, L).round().astype(int))
        m = len(idx)
        out_x[i, :m] = M[idx]; out_t[i, :m] = TXY[idx]; out_len[i] = m
    np.save(f'{OUT}/{split}_x.npy', out_x); np.save(f'{OUT}/{split}_txy.npy', out_t)
    np.save(f'{OUT}/{split}_len.npy', out_len); np.save(f'{OUT}/{split}_ids.npy', np.asarray(ids, dtype='U16'))  # plain numpy strings (pandas 3 indexes are not)
    print(split, out_x.shape, 'mean len', out_len.mean().round(1), flush=True)


def static():
    from model import load_all
    allx = load_all()
    cats = ['vessel_type', 'arch', 'pt_vtype']
    num = [c for c in allx.columns if not c.startswith('_') and c not in cats]
    Z = allx[num].astype(float).replace([np.inf, -np.inf], np.nan)
    miss = Z.columns[Z.isna().mean() > 0.01]
    qt = QuantileTransformer(n_quantiles=200, output_distribution='normal', subsample=100000, random_state=0)
    V = qt.fit_transform(Z.values)
    V = np.nan_to_num(V, nan=0.0)
    parts = [V, Z[miss].isna().values.astype(float)]
    for c in cats:
        parts.append(pd.get_dummies(allx[c].astype(str)).values.astype(float))
    S = np.hstack(parts).astype(np.float32)
    print('static dims', S.shape, flush=True)
    for split in ['train', 'unlabelled', 'test']:
        m = (allx._split == split).values
        ids = np.load(f'{OUT}/{split}_ids.npy')
        assert (np.asarray(allx.index[m], dtype='U16') == ids).all()
        np.save(f'{OUT}/{split}_static.npy', S[m])


if __name__ == '__main__':
    vt = pd.read_csv('data/vessels.csv').set_index('ship_id').vessel_type
    hp_tr = pd.read_parquet('artifacts/hp_train.parquet')
    tab_tr = nn_halfhour(hp_tr, vt)
    print('nn train done', flush=True)
    build('train', tab_tr)
    del tab_tr
    hp_bb = pd.concat([pd.read_parquet('artifacts/hp_unlabelled.parquet'), pd.read_parquet('artifacts/hp_test.parquet')])
    tab_bb = nn_halfhour(hp_bb, vt)
    print('nn bay done', flush=True)
    for s in ['unlabelled', 'test']:
        build(s, tab_bb)
    np.save(f'{OUT}/channels.npy', np.array(CH))
    static()
    y = np.load('artifacts/y_train.npy'); np.save(f'{OUT}/y_train.npy', y)
    print('done', flush=True)
