import pandas as pd, numpy as np
def circ_diff(a, b):
    d = (a - b + 180) % 360 - 180
    return d
def feats2(path):
    p = pd.read_parquet(path).drop_duplicates(['ship_id','ts']).sort_values(['ship_id','ts']).reset_index(drop=True)
    sid = p.ship_id.values
    same = np.r_[False, sid[1:] == sid[:-1]]
    dt = np.r_[np.nan, np.diff(p.ts.values)].astype(float); dt[~same] = np.nan
    lat = np.radians(p.lat.values); lon = np.radians(p.lon.values)
    dlat = np.r_[np.nan, np.diff(lat)]; dlon = np.r_[np.nan, np.diff(lon)]
    a = np.sin(dlat/2)**2 + np.cos(lat)*np.cos(np.r_[np.nan, lat[:-1]])*np.sin(dlon/2)**2
    dkm = 2*6371*np.arcsin(np.sqrt(np.clip(a,0,1))); dkm[~same] = np.nan
    p['dkm'] = dkm; p['dt'] = dt
    # displacement bearing
    y = np.sin(dlon)*np.cos(lat); x = np.cos(np.r_[np.nan, lat[:-1]])*np.sin(lat) - np.sin(np.r_[np.nan, lat[:-1]])*np.cos(lat)*np.cos(dlon)
    brg = (np.degrees(np.arctan2(y, x)) + 360) % 360; brg[~same] = np.nan
    p['brg'] = brg
    p['cog_vs_cur'] = np.abs(circ_diff(p.cog.values, p.current_dir.values))
    p['brg_vs_cog'] = np.abs(circ_diff(brg, p.cog.values))
    hd = p.heading.values.astype(float); hd[hd==511] = np.nan
    p['hd_vs_cog'] = np.abs(circ_diff(hd, p.cog.values))
    dcog = np.r_[np.nan, np.abs(circ_diff(p.cog.values[1:], p.cog.values[:-1]))]; dcog[~same] = np.nan
    p['dcog'] = dcog
    rot = p.rot.values.astype(float); rot[rot==-128] = np.nan; p['rotv'] = np.abs(rot)
    g = p.groupby('ship_id', sort=False)
    f = pd.DataFrame(index=g.size().index)
    f['cog_vs_cur_med'] = g.cog_vs_cur.median()
    f['brg_vs_cog_med'] = g.brg_vs_cog.median()
    f['hd_vs_cog_med'] = g.hd_vs_cog.median()
    f['dcog_med'] = g.dcog.median(); f['dcog_q90'] = g.dcog.quantile(.9)
    f['rot_med'] = g.rotv.median(); f['rot_na'] = g.rotv.apply(lambda s: s.isna().mean())
    f['hd_na'] = (p.heading==511).groupby(p.ship_id).mean()
    # net displacement
    fl = g.agg(lat0=('lat','first'), lon0=('lon','first'), lat1=('lat','last'), lon1=('lon','last'), t0=('ts','first'), t1=('ts','last'), cur=('current_speed','mean'), curdir=('current_dir', lambda s: np.degrees(np.arctan2(np.sin(np.radians(s)).mean(), np.cos(np.radians(s)).mean()))%360))
    la0, lo0, la1, lo1 = map(np.radians, [fl.lat0, fl.lon0, fl.lat1, fl.lon1])
    a = np.sin((la1-la0)/2)**2 + np.cos(la0)*np.cos(la1)*np.sin((lo1-lo0)/2)**2
    net_km = 2*6371*np.arcsin(np.sqrt(a))
    f['net_km'] = net_km.values
    f['path_km'] = g.dkm.sum()
    f['straight'] = f.net_km / f.path_km.clip(lower=1e-3)
    hrs = (fl.t1 - fl.t0)/3600
    f['net_kn'] = f.net_km/1.852/hrs.clip(lower=0.1)
    yb = np.sin(lo1-lo0)*np.cos(la1); xb = np.cos(la0)*np.sin(la1) - np.sin(la0)*np.cos(la1)*np.cos(lo1-lo0)
    netbrg = (np.degrees(np.arctan2(yb, xb)) + 360) % 360
    f['net_vs_cur'] = np.abs(circ_diff(netbrg.values, fl.curdir.values))
    f['net_over_cur'] = f.net_kn / fl.cur.clip(lower=0.05)
    f['cur_mean'] = fl.cur
    # radius of gyration (km)
    latc = g.lat.transform('mean'); lonc = g.lon.transform('mean')
    dy = (p.lat - latc)*111.0; dx = (p.lon - lonc)*111.0*np.cos(np.radians(latc))
    f['rgyr_km'] = np.sqrt((dx**2 + dy**2).groupby(p.ship_id).mean())
    return f
if __name__ == '__main__':
    for name in ['train','unlabelled','test']:
        f = feats2(f'{name}_pings.parquet'); f.to_parquet(f'mine/feats2_{name}.parquet'); print(name, f.shape)
