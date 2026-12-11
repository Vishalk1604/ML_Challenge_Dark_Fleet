import pandas as pd, numpy as np
def basic(path):
    p = pd.read_parquet(path)
    p = p.drop_duplicates(['ship_id','ts']).sort_values(['ship_id','ts'])
    g = p.groupby('ship_id')
    s = p.sog
    f = pd.DataFrame({
        'n': g.size(), 'hours': (g.ts.max()-g.ts.min())/3600,
        'sog_med': g.sog.median(), 'sog_mean': g.sog.mean(), 'sog_std': g.sog.std(),
        'sog_q10': g.sog.quantile(.1), 'sog_q90': g.sog.quantile(.9),
    })
    for name, m in [('p_lt05', s<0.5), ('p_lt1', s<1), ('p_1_2', (s>=1)&(s<2)), ('p_2_5', (s>=2)&(s<5)), ('p_5_7', (s>=5)&(s<7)), ('p_7_10', (s>=7)&(s<10)), ('p_gt10', s>=10)]:
        f[name] = m.groupby(p.ship_id).mean()
    for k in [0,1,2,5,7,8,15]:
        f[f'nav{k}'] = (p.nav_status==k).groupby(p.ship_id).mean()
    f['T'] = (p.receiver=='T').groupby(p.ship_id).mean()
    f['clsB'] = (p.ais_class=='B').groupby(p.ship_id).mean()
    f['shore_med'] = g.dist_shore_km.median(); f['depth_med'] = g.depth_m.median()
    f['lat_med'] = g.lat.median(); f['lon_med'] = g.lon.median()
    f['lat_rng'] = g.lat.max()-g.lat.min(); f['lon_rng'] = g.lon.max()-g.lon.min()
    f['draught_med'] = g.draught.median(); f['draught_nuniq'] = g.draught.nunique()
    f['dimb_nuniq'] = g.dim_bow.nunique(); f['dims_nuniq'] = g.dim_stern.nunique()
    f['fw_nuniq'] = g.firmware.nunique(); f['dest_nuniq'] = g.destination.nunique(); f['cls_nuniq'] = g.ais_class.nunique()
    f['aislen'] = g.dim_bow.median()+g.dim_stern.median()
    # gaps
    dt = p.ts.diff(); dt[p.ship_id != p.ship_id.shift()] = np.nan
    p['dt'] = dt
    f['dt_med'] = p.groupby('ship_id').dt.median(); f['dt_max'] = p.groupby('ship_id').dt.max()
    f['gaps_2h'] = (p.dt > 7200).groupby(p.ship_id).sum()
    # implied speed jumps
    lat1 = np.radians(p.lat.values); lon1 = np.radians(p.lon.values)
    dlat = np.diff(lat1, prepend=np.nan); dlon = np.diff(lon1, prepend=np.nan)
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(np.roll(lat1,1))*np.sin(dlon/2)**2
    dist_nm = 2*6371*np.arcsin(np.sqrt(np.clip(a,0,1)))/1.852
    dist_nm[(p.ship_id != p.ship_id.shift()).values] = np.nan
    p['dist_nm'] = dist_nm
    p['impl_kn'] = p.dist_nm / (p.dt/3600)
    f['path_nm'] = p.groupby('ship_id').dist_nm.sum()
    f['jumps50'] = (p.impl_kn > 50).groupby(p.ship_id).sum()
    f['impl_max'] = p.groupby('ship_id').impl_kn.max()
    return f
if __name__ == '__main__':
    import sys
    for name in ['train','unlabelled','test']:
        f = basic(f'{name}_pings.parquet'); f.to_parquet(f'mine/basic_{name}.parquet'); print(name, f.shape)
