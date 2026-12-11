from common import *
def assemble():
    x=pd.concat([pd.read_parquet(CACHE/f'track_{s}.parquet').assign(split=s) for s in SPLITS])
    v=read('vessels').set_index('ship_id')
    h=read('registry_history')
    calls=read('port_calls')
    v['flag_changes']=h[h.field=='flag'].groupby('ship_id').size()
    v['name_changes']=h[h.field=='name'].groupby('ship_id').size()
    v['port_calls']=calls.groupby('ship_id').size()
    v['port_distinct']=calls.groupby('ship_id').port_id.nunique()
    v['offshore_calls']=calls[calls.port_id.str.startswith('R')].groupby('ship_id').size()
    v['fishing_calls']=calls[calls.port_id.isin(read('ports').query("kind=='fishing'").port_id)].groupby('ship_id').size()
    v=v.fillna(0)
    v['flag_rare']=v.flag.map(v.flag.value_counts(normalize=True))<.04
    g=v.groupby('owner_id')
    v['fleet']=g.flag.transform('size')
    v['single']=v.fleet==1
    for c in ['flag_changes','name_changes','flag_rare','offshore_calls','year_built','has_imo']:
        v['owner_'+c]=(g[c].transform('sum')-v[c])/(v.fleet-1).clip(lower=1)
    v['history']=v.flag_changes+v.name_changes
    v['sanction_risk']=v.flag_rare.astype(int)+v.single.astype(int)+(v.history>1).astype(int)+(v.offshore_calls>0).astype(int)
    x=x.join(v)
    x['len_err']=abs(x.a_len-x.length_m)
    x['gt_ratio']=x.gross_tonnage/x.length_m**2
    x['gap_relative']=x.gap_h/x.gap90
    x['jump_ratio']=x.jump/x.jump_second.clip(lower=.01)
    x['double_jump']=x.jump_second/x.jump_third.clip(lower=.01)
    x['jump_balance']=x.jump_second/x.jump.clip(lower=.01)
    x['missing_permit']=x.licences-x.valid
    x['route_cross']=x.lon0.where(x.split=='train',-x.lon0+153.5)
    x['avg_effort']=x.n/x.hours
    x['gap_offset']=abs(x.gap_rate-x.gap_sog)*x.gap_h/3600
    x['lenratio']=x.dim_bow_m/x.a_len
    pairs=pd.concat([pd.read_parquet(CACHE/f'pair_{s}.parquet') for s in ['train','bay']])
    pairs=pd.concat([pairs,pairs.rename(columns={'u':'v','v':'u'})],ignore_index=True)
    m=pairs.sort_values('score',ascending=False).drop_duplicates('u').set_index('u')
    m['overlap']=(m['last']-m['first']+1)/3
    m['fast_frac']=m.fast/m.hits
    m['slow_frac']=m.slow/m.hits
    m['time_delta']=abs(m.index.map(x.start)-m.v.map(x.start))/3600
    m['duration_delta']=abs(m.index.map(x.hours)-m.v.map(x.hours))
    m['partner_speed']=m.v.map(x.speed_m)
    m['partner_sd']=m.v.map(x.speed_s)
    m['partner_draft']=m.v.map(x.draught_r)
    m['partner_nav2']=m.v.map(x.nav2)
    m['partner_length']=m.v.map(x.length_m)
    m['partner_type']=m.v.map(x.vessel_type)
    m['mutual']=(m.v.map(m.v)==m.index)
    m['paired']=((m.near>=3)|(m.hits>=5)) & m.mutual
    m=m.drop(columns=['first','last']).rename(columns={'v':'partner'})
    x=x.join(m.add_prefix('meet_'))
    for c in m.columns:
        if c in ('partner','partner_type'):continue
        x['meet_'+c]=pd.to_numeric(x['meet_'+c]).fillna(0.).astype(float)
    x['bloc']=x.start
    mask=x.meet_paired==1
    x.loc[mask,'bloc']=np.minimum(x.start[mask],x.meet_partner[mask].map(x.start)).astype('int64')
    assert x.index.is_unique and len(x)==65000
    x.to_parquet(CACHE/'data.parquet')
    return x

def load():
    return pd.read_parquet(CACHE/'data.parquet')

def design(x,full=False):
    t=x.drop(columns=['start','bloc','split','owner_id','meet_partner','lon0','lat0','flag'])
    if not full:
        drop=['fwv','owner_','wind_speed','wave_height','depth_m','rssi','current_speed','route_cross','short_gap','avg_effort','gap50','gap90','gap98','gap_m','gap_s','gap_count','night','rot_missing','head_missing','msg_type','port_distinct','fishing_calls','port_calls','fleet','year_built','dim_bow_m','dim_stern_m','zone_km_m','anchorage_m','meet_score','meet_dmean','meet_dmin']
        t=t.drop(columns=[c for c in t if any(c.startswith(d) for d in drop)])
    t=pd.get_dummies(t,columns=['vessel_type','meet_partner_type'],dtype=float)
    return t.astype(np.float32).replace([np.inf,-np.inf],np.nan).fillna(-1)
if __name__=='__main__':
    x=assemble()
    print(x.shape,design(x).shape)

