"""Extra signature features (own): track-start protected-zone position, gear-vs-licence mismatch.
python versions/v2_tabular_ensemble/sigfeats.py  -> artifacts/S_{split}.parquet
"""
import sys
import numpy as np, pandas as pd
from features import load, mpa_flags, hav_km, to_sec

GEAR = {'trawl': 'trawl', 'drift_f': 'trawl', 'longline': 'longline', 'purse': 'purse_seine'}


def zone_norm_dist(lat, lon, region):
    z = pd.read_csv('data/protected_zones.csv'); z = z[z.region == region]
    best = np.full(len(lat), np.inf)
    for _, g in z.groupby('zone_id'):
        clat, clon = g.lat.mean(), g.lon.mean()
        rad = hav_km(clat, clon, g.lat.values, g.lon.values).mean()
        best = np.minimum(best, hav_km(lat, lon, clat, clon) / rad)
    return best


def build(split):
    region = 'AS' if split == 'train' else 'BB'
    p, _ = load(split)
    inside, dmin = mpa_flags(p, region)
    p['mpa'] = inside; p['dz'] = dmin
    g = p.groupby('ship_id', sort=True)
    first = g.head(1).set_index('ship_id'); last = g.tail(1).set_index('ship_id')
    S = pd.DataFrame(index=first.index)
    S['mpa_first'] = first.mpa.astype(float); S['mpa_last'] = last.mpa.astype(float)
    S['mpa_d0'] = first.dz; S['mpa_dlast'] = last.dz
    S['mpa_r0'] = zone_norm_dist(first.lat.values, first.lon.values, region)
    S['mpa_rlast'] = zone_norm_dist(last.lat.values, last.lon.values, region)
    rk = g.cumcount() / g.ship_id.transform('size')
    e = p[rk < 0.2].groupby('ship_id')
    S['mpa_early'] = e.mpa.mean(); S['mpa_early_dmin'] = e.dz.min()
    l = p[rk >= 0.8].groupby('ship_id')
    S['mpa_late'] = l.mpa.mean()
    # gear vs licences
    X = pd.read_parquet(f'artifacts/X_{split}.parquet', columns=['arch'])
    S = S.reindex(X.index)
    ag = X.arch.map(GEAR)
    lic = pd.read_csv('data/licences.csv')
    lic['vf'] = to_sec(lic.valid_from); lic['vt'] = to_sec(lic.valid_to) + 86400
    lic = lic[lic.ship_id.isin(X.index)]
    lic['ag'] = ag.reindex(lic.ship_id).values
    lic['reg'] = lic.sector_id.str[:2] == region
    t0 = g.ts.min().reindex(X.index); t1 = g.ts.max().reindex(X.index)
    lic['t0'] = t0.reindex(lic.ship_id).values; lic['t1'] = t1.reindex(lic.ship_id).values
    lic['match'] = lic.gear == lic.ag
    lic['valid'] = (lic.vf <= lic.t1) & (lic.vt >= lic.t0)
    cnt = lambda m: lic[m].groupby('ship_id').size().reindex(X.index).fillna(0)
    S['lic_any'] = cnt(lic.ship_id.notna())
    S['lic_gear_match'] = cnt(lic.match)
    S['lic_gear_match_reg'] = cnt(lic.match & lic.reg)
    S['lic_gear_match_valid'] = cnt(lic.match & lic.reg & lic.valid)
    S['lic_valid_reg'] = cnt(lic.reg & lic.valid)
    S['is_fishing_arch'] = ag.notna().astype(float)
    S['gear_mismatch'] = (ag.notna() & (S.lic_any > 0) & (S.lic_gear_match == 0)).astype(float)
    S['no_licence'] = (ag.notna() & (S.lic_any == 0)).astype(float)
    S.to_parquet(f'artifacts/S_{split}.parquet')
    print(split, S.shape, flush=True)


if __name__ == '__main__':
    for s in ['train', 'unlabelled', 'test']:
        build(s)
