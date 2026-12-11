import pandas as pd, numpy as np
def side_feats(split):
    v = pd.read_csv('vessels.csv').set_index('ship_id')
    p = pd.read_parquet(f'{split}_pings.parquet', columns=['ship_id','ts','lat','lon','destination','firmware','msg_type','rssi','receiver','dist_shore_km'])
    p = p.drop_duplicates(['ship_id','ts']).sort_values(['ship_id','ts'])
    g = p.groupby('ship_id')
    f = pd.DataFrame(index=g.size().index)
    t0 = g.ts.min(); t1 = g.ts.max()
    f['t0'] = t0; f['t1'] = t1
    ports = pd.read_csv('ports.csv').set_index('port_id')
    dest = g.destination.agg(lambda s: s.mode().iloc[0])
    f['dest'] = dest
    f['dest_is_R'] = dest.str.startswith('R').astype(int)
    lat_end = g.lat.last(); lon_end = g.lon.last()
    dl = ports.lat.reindex(dest).values; dn = ports.lon.reindex(dest).values
    def hav(a,b,c,d):
        a,b,c,d = map(np.radians,[a,b,c,d]); x = np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2; return 6371*2*np.arcsin(np.sqrt(x))
    f['dest_km_end'] = hav(lat_end.values, lon_end.values, dl, dn)
    f['dest_km_start'] = hav(g.lat.first().values, g.lon.first().values, dl, dn)
    f['dest_closing'] = f.dest_km_start - f.dest_km_end
    # nearest port / anchorage to median position
    latm = g.lat.median().values; lonm = g.lon.median().values
    D = np.stack([hav(latm, lonm, r.lat, r.lon) for r in ports.itertuples()], 1)
    kinds = ports.kind.values
    for k in ['commercial','fishing','offshore_anchorage']:
        f[f'near_{k}_km'] = D[:, kinds==k].min(1)
    # port calls
    pc = pd.read_csv('port_calls.csv'); pc['arr'] = pd.to_datetime(pc.arrival).astype('int64')//10**9; pc['dep'] = pd.to_datetime(pc.departure).astype('int64')//10**9
    pc['kind'] = ports.kind.reindex(pc.port_id).values
    pc = pc[pc.ship_id.isin(f.index)]
    pc['t0'] = t0.reindex(pc.ship_id).values
    pc['days_before'] = (pc.t0 - pc.dep)/86400
    pcg = pc.groupby('ship_id')
    f['pc_n'] = pcg.size().reindex(f.index).fillna(0)
    for k in ['commercial','fishing','offshore_anchorage']:
        f[f'pc_{k}'] = pc[pc.kind==k].groupby('ship_id').size().reindex(f.index).fillna(0)
    f['pc_last_days'] = pcg.days_before.min().reindex(f.index)
    f['pc_dur_h_mean'] = ((pc.dep - pc.arr)/3600).groupby(pc.ship_id).mean().reindex(f.index)
    # registry history
    rh = pd.read_csv('registry_history.csv'); rh['t'] = pd.to_datetime(rh.date).astype('int64')//10**9
    rh = rh[rh.ship_id.isin(f.index)]
    rh['days_before'] = (t0.reindex(rh.ship_id).values - rh.t)/86400
    f['rh_flag_n'] = rh[rh.field=='flag'].groupby('ship_id').size().reindex(f.index).fillna(0)
    f['rh_name_n'] = rh[rh.field=='name'].groupby('ship_id').size().reindex(f.index).fillna(0)
    f['rh_last_days'] = rh.groupby('ship_id').days_before.min().reindex(f.index)
    f['rh_flag_365'] = rh[(rh.field=='flag') & (rh.days_before < 365)].groupby('ship_id').size().reindex(f.index).fillna(0)
    # vessel
    vv = v.reindex(f.index)
    f['length_m'] = vv.length_m; f['gt'] = vv.gross_tonnage; f['year_built'] = vv.year_built; f['has_imo'] = vv.has_imo
    own = v.groupby('owner_id').size(); f['owner_fleet'] = own.reindex(vv.owner_id).values
    foc = {'PA','LR','MH','KM','TG','CM','GA'}
    f['flag_foc'] = vv.flag.isin(foc).astype(int)
    f['vessel_type'] = vv.vessel_type; f['flag'] = vv.flag; f['owner_id'] = vv.owner_id
    # misc AIS
    f['msg3'] = (p.msg_type==3).groupby(p.ship_id).mean()
    f['rssi_med'] = g.rssi.median()
    f['fw'] = g.firmware.agg(lambda s: s.mode().iloc[0])
    return f
if __name__ == '__main__':
    for s in ['train','unlabelled','test']:
        f = side_feats(s); f.to_parquet(f'mine/side_{s}.parquet'); print(s, f.shape)
