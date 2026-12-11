import pandas as pd, numpy as np, sys
def hourly(paths):
    ps = []
    for path in paths:
        p = pd.read_parquet(path, columns=['ship_id','ts','lat','lon','sog'])
        ps.append(p)
    p = pd.concat(ps).drop_duplicates(['ship_id','ts'])
    p['h'] = (p.ts // 1800).astype(np.int64)   # 30-min bins
    hp = p.groupby(['ship_id','h']).agg(lat=('lat','mean'), lon=('lon','mean'), sog=('sog','mean')).reset_index()
    return hp
def find_pairs(hp, cell=0.05, maxkm=3.0):
    hp = hp.copy()
    hp['ci'] = np.floor(hp.lat/cell).astype(np.int64); hp['cj'] = np.floor(hp.lon/cell).astype(np.int64)
    out = []
    base = hp[['ship_id','h','ci','cj','lat','lon','sog']]
    for di in (-1,0,1):
        for dj in (-1,0,1):
            o = base.copy(); o['ci'] += di; o['cj'] += dj
            m = base.merge(o, on=['h','ci','cj'], suffixes=('_a','_b'))
            m = m[m.ship_id_a < m.ship_id_b]
            out.append(m)
    m = pd.concat(out)
    lat1, lon1, lat2, lon2 = map(np.radians, [m.lat_a.values, m.lon_a.values, m.lat_b.values, m.lon_b.values])
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    m['km'] = 6371*2*np.arcsin(np.sqrt(np.clip(a,0,1)))
    m = m[m.km < maxkm].drop_duplicates(['ship_id_a','ship_id_b','h'])
    agg = m.groupby(['ship_id_a','ship_id_b']).agg(nbins=('h','size'), km_min=('km','min'), km_mean=('km','mean'), h_first=('h','min'), h_last=('h','max'), sog_a=('sog_a','mean'), sog_b=('sog_b','mean')).reset_index()
    return agg
if __name__ == '__main__':
    which = sys.argv[1]
    if which == 'train':
        hp = hourly(['train_pings.parquet'])
    else:
        hp = hourly(['unlabelled_pings.parquet','test_pings.parquet'])
    hp.to_parquet(f'mine/halfhour_{which}.parquet')
    agg = find_pairs(hp)
    agg.to_parquet(f'mine/pairs_{which}.parquet')
    print(which, len(hp), 'pairs', len(agg)); print(agg.describe())
