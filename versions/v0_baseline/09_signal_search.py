"""Use two time blocks to check whether a feature replicates within an ambiguous family."""
from dataset import load
from common import *
from scipy.stats import rankdata
from importlib import import_module
from scipy.spatial import cKDTree

def context(data):
    ports=read('port_calls')
    for c in ['arrival','departure']:
        ports[c]=pd.to_datetime(ports[c],format='ISO8601')
    ports['visit_days']=(ports.departure-ports.arrival).dt.total_seconds()/86400
    ports['days_since']=ports.ship_id.map(data.start)/86400-ports.departure.to_numpy('datetime64[s]').astype(int)/86400
    place=read('ports').set_index('port_id')
    ports['lat']=ports.port_id.map(place.lat)
    ports['lon']=ports.port_id.map(place.lon)
    ports['km_from_first']=111.12*np.hypot(ports.lat-ports.ship_id.map(data.lat0),(ports.lon-ports.ship_id.map(data.lon0))*np.cos(np.deg2rad(ports.lat)))
    prior=ports[ports.days_since>=0]
    tab=prior.groupby('ship_id')[['visit_days','days_since','km_from_first']].agg(['min','mean','max'])
    tab.columns=['_'.join(c) for c in tab.columns]
    x=pd.DataFrame(index=data.index).join(tab)
    reg=read('registry_history')
    reg['age_days']=reg.ship_id.map(data.start)/86400-pd.to_datetime(reg.date).to_numpy('datetime64[D]').astype(int)
    x['recent_change']=reg[reg.age_days>=0].groupby('ship_id').age_days.min()
    lic=read('licences').merge(read('sectors'),on='sector_id')
    t=lic.ship_id.map(data.start)/86400
    lic['issued_ago']=t-pd.to_datetime(lic.valid_from).to_numpy('datetime64[D]').astype(int)
    lic['remain']=pd.to_datetime(lic.valid_to).to_numpy('datetime64[D]').astype(int)-t
    lic['days_valid']=lic.issued_ago+lic.remain
    lat=lic.ship_id.map(data.lat0)
    lon=lic.ship_id.map(data.lon0)
    lic['sector_km']=111.12*np.hypot(np.maximum(0,np.maximum(lic.lat_min-lat,lat-lic.lat_max)),np.maximum(0,np.maximum(lic.lon_min-lon,lon-lic.lon_max))*np.cos(np.deg2rad(lat)))
    stats=lic.groupby('ship_id')[['issued_ago','remain','days_valid','sector_km']].agg(['min','max','mean'])
    stats.columns=['_'.join(c) for c in stats.columns]
    x=x.join(stats)
    # The first and last observations reflect different parts of an episode.
    for col in ['hours','speed_s','gap_h','straight','course_r2','nav2','nav7','under1','end_permit','start_permit','draught_r','jumpvec']:
        x['partner_'+col]=data.meet_partner.map(data[col]).where(data.meet_paired>0)
    return x

def scan(data,features,signature):
    y=labels()
    x=features.loc[y.index].select_dtypes(include=['number','bool']).astype(float).fillna(-999)
    groups=signature.loc[y.index]
    rows=[]
    for group in groups.value_counts().index:
        mask=groups==group
        if mask.sum()<90:continue
        splits=pd.qcut(data.start.loc[x.index[mask]],2,labels=False)
        cs=list(y[mask].value_counts().loc[lambda a:a>=15].index)
        if len(cs)<2:continue
        stats_by_fold=[]
        for i in range(2):
            idx=splits[splits==i].index
            ranks=rankdata(x.loc[idx].to_numpy(),axis=0)
            mean=ranks.mean(0)
            std=ranks.std(0).clip(.01)
            t=np.stack([((ranks[y.loc[idx].eq(c)]-mean)/std).sum(0)/np.sqrt(max(1,(y.loc[idx]==c).sum())*max(.001,1-(y.loc[idx]==c).mean())) for c in cs])
            stats_by_fold.append(t)
        first,second=stats_by_fold
        joint=np.minimum(abs(first),abs(second))*np.sign(first*second)
        for j,c in enumerate(cs):
            for k in np.argsort(joint[j])[-4:][::-1]:
                rows.append((group,c,int((y[mask]==c).sum()),x.columns[k],first[j,k],second[j,k],joint[j,k]))
    result=pd.DataFrame(rows,columns=['family','label','n','feature','first_z','second_z','replicated_z'])
    return result.sort_values('replicated_z',ascending=False)
if __name__=='__main__':
    data=load()
    signature=import_module('07_transfer').refined(data)
    features=context(data)
    features.to_parquet(CACHE/'09_context.parquet')
    result=scan(data,data.join(features,rsuffix='_context'),signature)
    result.to_csv(RUN/'09_replicated_associations.csv',index=False)
    print(result.head(65).round(2).to_string(index=False))

