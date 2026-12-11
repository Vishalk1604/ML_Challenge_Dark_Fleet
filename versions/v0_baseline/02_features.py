"""Extract per-track physics and context in contiguous numpy blocks."""
from common import *
import gc
def diff(a):
    return np.diff(a,prepend=a[0])
def wrap(a):
    return (a+180)%360-180
def polygon(x,y,v):
    """Ray crossing within the small polygon's bounding rectangle."""
    ax=v.lon.to_numpy()
    ay=v.lat.to_numpy()
    ok=(x>=ax.min())&(x<=ax.max())&(y>=ay.min())&(y<=ay.max())
    a,b=x[ok],y[ok]
    hit=np.zeros(len(a),bool)
    for i in range(len(ax)):
        if ay[i]==ay[i-1]: continue
        hit^=((ay[i]>b)!=(ay[i-1]>b))&(a<(ax[i-1]-ax[i])*(b-ay[i])/(ay[i-1]-ay[i])+ax[i])
    ok[ok]=hit
    return ok

def features(p,region):
    p=p.reset_index(drop=True)
    ids=p.ship_id.cat.codes.to_numpy()
    a=np.flatnonzero(np.r_[True,ids[1:]!=ids[:-1]])
    b=np.r_[a[1:],len(ids)]-1
    n=b-a+1
    idx=pd.Index(p.ship_id.iloc[a].astype(str),name='ship_id')
    F={'n':n}
    def ar(key):return p[key].to_numpy()
    def avg(z):return np.add.reduceat(z,a,dtype=float)/n
    def hi(z):return np.maximum.reduceat(z,a)
    def lo(z):return np.minimum.reduceat(z,a)
    def rng(z):return hi(z)-lo(z)
    def sd(z):return np.sqrt(np.maximum(0,avg(z*z)-avg(z)**2))
    def delta(z):
        t=diff(z)
        t[a]=0
        return t
    def stats(key,z,k='ms'):
        z=z.astype(float,copy=False)
        for suff,fn in [('m',avg),('s',sd),('h',hi),('l',lo),('r',rng)]:
            if suff in k:F[key+'_'+suff]=fn(z)
    def peak(z):
        return np.minimum.reduceat(np.where(z==np.repeat(hi(z),n),np.arange(len(z)),len(z)),a)
    def quant(key,z,q):
        g=pd.Series(z).groupby(ids,sort=False)
        mat=g.quantile(q).to_numpy().reshape(len(a),-1)
        for i,level in enumerate(q):F[key+str(int(level*100))]=mat[:,i]
    t=ar('ts')
    y,x=ar('lat'),ar('lon')
    cos=np.cos(np.radians(y))
    s=ar('sog')
    c=ar('cog')
    head=ar('heading').astype(float)
    rot=ar('rot').astype(float)
    dt=delta(t).astype(float)
    F.update(start=t[a],hours=(t[b]-t[a])/3600,lat0=y[a],lon0=x[a])
    stats('gap',dt,'msh')
    quant('gap',dt,[.5,.9,.98])
    j=peak(dt)
    dt2=dt.copy()
    dt2[j]=0
    F['second_gap']=hi(dt2)
    F['gap_ratio']=dt[j]/np.maximum(hi(dt2),1)
    F['gap_frac']=dt[j]/(t[b]-t[a])
    F['gap_pos']=(j-a)/n
    F['gap_night']=ar('is_night')[j]
    F['gap_sat']=(ar('receiver')[j]=='S').astype(int)
    F['gap_shore']=ar('dist_shore_km')[j]
    F['gap_sog']=s[j]
    F['gap_count']=np.add.reduceat(dt>7200,a)
    F['short_gap']=avg(dt<240)
    stats('speed',s,'mshl')
    quant('speed',s,[.05,.25,.5,.75,.95])
    stats('accel',abs(delta(s)),'msh')
    for lim in [.4,1,2,4,6,9]:
        F['under'+str(lim).replace('.','_')]=avg(s<lim)
    for lim in [1,3,6]:
        F['cross'+str(lim)]=avg(abs(delta((s>lim).astype(int))))
    for key,z in [('sog',s),('draft',ar('draught')),('shore',ar('dist_shore_km'))]:
        F[key+'_change']=z[b]-z[a]
        F[key+'_start']=z[a]
        F[key+'_end']=z[b]
    for code in [0,1,2,7,15]: F['nav'+str(code)]=avg(ar('nav_status')==code)
    F['terr']=avg(ar('receiver')=='T')
    F['classB']=avg(ar('ais_class')=='B')
    F['rot_missing']=avg(rot==-128)
    F['head_missing']=avg(head==511)
    F['night']=avg(ar('is_night'))
    for key in ['dim_bow','dim_stern','draught','dist_shore_km','depth_m','rssi','current_speed','wind_speed','wave_height']:
        stats(key,ar(key),'msr')
    F['a_len']=avg(ar('dim_bow')+ar('dim_stern'))
    F['stationary_nav']=avg((s<1)&(ar('nav_status')==0))
    F['dim_changes']=np.add.reduceat(delta(ar('dim_bow')+ar('dim_stern'))!=0,a)
    F['r_dest']=avg(p.destination.str.startswith('R').to_numpy())
    for col in ['destination','firmware','ais_class','msg_type']:
        v=pd.factorize(p[col])[0]
        F[col+'_changes']=np.add.reduceat(delta(v)!=0,a)
    for ver in ['v2.1','v3.0','v3.4','v4.0']:F['fw'+ver.replace('.','')]=avg(ar('firmware')==ver)
    for key,z in [('course',c),('head',np.where(head==511,c,head))]:
        turn=wrap(delta(z))
        for k in [1,2]:
            F[key+'_r'+str(k)]=np.hypot(avg(np.sin(np.radians(z*k))),avg(np.cos(np.radians(z*k))))
        stats(key+'_turn',abs(turn),'msh')
        F[key+'_loop']=abs(avg(turn))
        F[key+'_reverse']=avg(abs(turn)>135)
        F[key+'_large']=avg(abs(turn)>40)
    stats('rot',np.where(rot==-128,0,abs(rot)),'msh')
    stats('head_error',np.where(head==511,0,abs(wrap(head-c))),'msh')
    stats('current_error',abs(wrap(ar('current_dir')-c)),'ms')
    stats('drift',abs(ar('current_speed')-s),'ms')
    dy=delta(y)*60
    dx=delta(x)*cos*60
    dist=np.hypot(dx,dy)
    geom=dist*3600/np.maximum(1,dt)
    bearing=np.degrees(np.arctan2(dx,dy))
    err=abs(wrap(bearing-c))
    err[a]=0
    stats('heading_geom',err,'msh')
    stats('reported_error',abs(geom-s),'msh')
    stats('geom',geom,'msh')
    stats('dist',dist,'msh')
    quant('geom',geom,[.5,.95])
    F['net_nm']=np.hypot((x[b]-x[a])*cos[a],y[b]-y[a])*60
    F['straight']=F['net_nm']/np.maximum(avg(dist)*n,1e-5)
    F['net_rate']=F['net_nm']/F['hours']
    F['geom_ratio']=F['geom50']/np.maximum(avg(s),.1)
    F['gap_rate']=geom[j]
    F['gap_turn']=abs(wrap(delta(c)))[j]
    F['gap_dist']=dist[j]
    F['gap_error']=err[j]
    F['gap_speeddiff']=abs(delta(s))[j]
    F['span_nm']=np.hypot(rng(x)*cos[a],rng(y))*60
    for prefix,res in [('jump',abs(dist-dt*s/3600)),('jumpvec',np.hypot(dx-np.sin(np.radians(c))*dt*s/3600,dy-np.cos(np.radians(c))*dt*s/3600))]:
        i=peak(res)
        F[prefix]=res[i]
        F[prefix+'_t']=dt[i]
        F[prefix+'_rate']=geom[i]
        F[prefix+'_frac']=(i-a)/n
        F[prefix+'_count']=np.add.reduceat(res>2,a)
        res[i]=0
        k=peak(res)
        F[prefix+'_second']=res[k]
        F[prefix+'_separation']=abs(i-k)/n
        F[prefix+'_opposite']=abs(wrap(bearing[i]-bearing[k]))
        F[prefix+'_third']=hi(np.where(np.arange(len(res))==np.repeat(k,n),0,res))
    for lag in [3,8,16]:
        prev=np.maximum(np.arange(len(s))-lag,np.repeat(a,n))
        hours=np.maximum(1,t-t[prev])/3600
        rate=np.hypot((x-x[prev])*cos,y-y[prev])*60/hours
        stats('rate'+str(lag),rate,'msh')
        stats('turn'+str(lag),abs(wrap(c-c[prev])),'ms')
        stats('ds'+str(lag),abs(s-s[prev]),'msh')
    ports=read('ports').query('region==@region')
    km=lambda xx,yy:111.12*np.hypot((x-xx)*cos,y-yy)
    nearest=np.full(len(x),1e5)
    dest=np.full(len(x),1e5)
    for row in ports.itertuples():
        d=km(row.lon,row.lat)
        nearest=np.minimum(nearest,d)
        dest=np.where(ar('destination')==row.port_id,d,dest)
        if row.kind=='offshore_anchorage':stats('anchorage',d,'ml')
    for key,z in [('port',nearest),('dest',dest)]:
        stats(key,z,'mlh')
        F[key+'_start']=z[a]
        F[key+'_end']=z[b]
        F[key+'_trend']=(z[a]-z[b])/np.maximum(1,F['net_nm']*1.852)
    inside=np.zeros(len(x),bool)
    zone_dist=np.full(len(x),1e5)
    for _,v in read('protected_zones').query('region==@region').groupby('zone_id'):
        inside|=polygon(x,y,v.sort_values('vertex'))
        zone_dist=np.minimum(zone_dist,km(v.lon.mean(),v.lat.mean()))
    stats('zone_km',zone_dist,'ml')
    F['mpa']=avg(inside)
    F['mpa_start']=inside[a]
    F['mpa_slow']=avg(inside&(s<5))
    F['mpa_gap']=zone_dist[j]
    # The provided grid has regular 2-degree cells. Map each licence to its cell.
    sectors=read('sectors').query('region==@region')
    assert ((sectors.lat_max-sectors.lat_min==2)&(sectors.lon_max-sectors.lon_min==2)).all()
    base_x,base_y=sectors.lon_min.min(),sectors.lat_min.min()
    def cell(x,y):
        return np.floor((y-base_y)/2).astype(int)*100+np.floor((x-base_x)/2).astype(int)
    cellid=cell(x,y)
    L=read('licences').merge(sectors,on='sector_id')
    L=L[L.ship_id.isin(idx)].copy()
    L['cell']=cell(L.lon_min,L.lat_min)
    L['start']=pd.to_datetime(L.valid_from).to_numpy('datetime64[s]').astype('int64')
    L['stop']=pd.to_datetime(L.valid_to).to_numpy('datetime64[s]').astype('int64')+86400
    L['num']=idx.get_indexer(L.ship_id)
    L['active']=(L.start<=t[b][L.num])&(L.stop>t[a][L.num])
    def count(z):return np.bincount(z.num,minlength=len(n))
    F['licences']=count(L)
    F['valid']=count(L[L.active])
    F['expired']=count(L[L.stop<=t[a][L.num]])
    F['future']=count(L[L.start>t[b][L.num]])
    covered=np.zeros(len(t),bool)
    for gear in ['trawl','longline','purse_seine']:
        l=L[L.gear==gear]
        F[gear+'_permit']=count(l)
        F[gear+'_valid']=count(l[l.active])
        good=np.zeros(len(t),bool)
        for _,h in l.groupby(l.groupby('ship_id').cumcount()):
            ind=h.num.to_numpy()
            starts=np.full(len(n),-1)
            stops=starts.copy()
            cells=starts.copy()
            starts[ind],stops[ind],cells[ind]=h.start,h.stop,h.cell
            good|=(np.repeat(cells,n)==cellid)&(np.repeat(starts,n)<=t)&(np.repeat(stops,n)>t)
        F[gear+'_covered']=avg(good)
        covered|=good
    F['coverage']=avg(covered)
    F['start_permit']=covered[a]
    F['end_permit']=covered[b]
    F['cell_changes']=np.add.reduceat(delta(cellid)!=0,a)
    F['home_share']=avg(cellid==np.repeat(cellid[a],n))
    F['home_valid']=count(L[L.active&(L.cell==cellid[a][L.num])])
    return pd.DataFrame(F,index=idx)
def main(split):
    p=tracks(split)
    p[['ship_id','ts','lat','lon','sog','cog','draught','dim_bow','dim_stern']].to_parquet(CACHE/f'positions_{split}.parquet',index=False)
    codes=p.ship_id.cat.codes.to_numpy()
    cut=np.searchsorted(codes,np.arange(0,codes.max()+1,4000))
    chunks=[]
    for i,j in zip(cut,np.r_[cut[1:],len(p)]):
        chunks.append(features(p.iloc[i:j],'AS' if split=='train' else 'BB'))
        print(split,j,len(p),flush=True)
    x=pd.concat(chunks)
    assert x.index.is_unique
    x.to_parquet(CACHE/f'track_{split}.parquet')
if __name__=='__main__':
    import sys
    for split in sys.argv[1:] or SPLITS:
        main(split)
        gc.collect()

