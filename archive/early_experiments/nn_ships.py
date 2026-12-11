import pandas as pd, numpy as np, sys
from scipy.spatial import cKDTree
# nearest other ship in same 30-min bin; per ship aggregate min/median distance and the best partner
def nn_feats(hp):
    hp = hp.sort_values('h').reset_index(drop=True)
    R = 6371.0
    lat = np.radians(hp.lat.values); lon = np.radians(hp.lon.values)
    xyz = np.c_[np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)]*R
    res_d = np.full(len(hp), np.inf); res_j = np.full(len(hp), -1)
    hv = hp.h.values
    starts = np.r_[0, np.flatnonzero(np.diff(hv))+1, len(hv)]
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a < 2: continue
        t = cKDTree(xyz[a:b]); dd, ii = t.query(xyz[a:b], k=2)
        res_d[a:b] = dd[:,1]; res_j[a:b] = ii[:,1] + a
    hp['nn_km'] = res_d; hp['nn_ship'] = np.where(res_j>=0, hp.ship_id.values[np.clip(res_j,0,None)], None)
    return hp
if __name__ == '__main__':
    which = sys.argv[1]
    hp = pd.read_parquet(f'mine/halfhour_{which}.parquet')
    hp = nn_feats(hp)
    hp.to_parquet(f'mine/halfhour_nn_{which}.parquet')
    g = hp.groupby('ship_id')
    f = pd.DataFrame({'nn_min': g.nn_km.min(), 'nn_med': g.nn_km.median(), 'nn_q10': g.nn_km.quantile(.1),
                      'nn_lt1_frac': g.nn_km.apply(lambda s: (s<1).mean()), 'nn_lt1_n': g.nn_km.apply(lambda s: (s<1).sum()),
                      'nn_lt5_frac': g.nn_km.apply(lambda s: (s<5).mean())})
    # dominant close partner
    close = hp[hp.nn_km < 2]
    top = close.groupby(['ship_id','nn_ship']).size().rename('cnt').reset_index().sort_values('cnt', ascending=False).drop_duplicates('ship_id').set_index('ship_id')
    f['partner'] = top.nn_ship.reindex(f.index); f['partner_cnt'] = top.cnt.reindex(f.index).fillna(0)
    f.to_parquet(f'mine/nn_{which}.parquet'); print(f.describe())
