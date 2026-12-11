"""Compare independent AIS measurements and investigate the low-speed phase of a trip."""
from common import *
from importlib import import_module
def physics(split):
    p=tracks(split,['ship_id','ts','lat','lon','sog','cog','heading','rssi','receiver','nav_status',
                    'dist_shore_km','current_speed','current_dir','is_night','draught','rot','dim_stern','dim_bow'])
    # Infer the synthetic coast from the median observed offshore position and distance.
    side=1 if split=='train' else -1
    y=p.lat.to_numpy()
    x=p.lon.to_numpy()
    observed=p.dist_shore_km.to_numpy()
    cos=np.cos(np.deg2rad(y))
    coast=np.median((x+side*observed/(111*cos))[observed>5])
    print(split,'estimated coast',coast,flush=True)
    derived=np.maximum(0,side*(coast-x)*111*cos)
    shore_err=abs(derived-observed)
    code=p.ship_id.cat.codes.to_numpy()
    a=np.r_[0,np.flatnonzero(np.diff(code))+1]
    b=np.r_[a[1:],len(p)]-1
    n=b-a+1
    def avg(v):return np.add.reduceat(v,a,dtype='float64')/n
    def maximum(v):return np.maximum.reduceat(v,a)
    def summary(name,z):
        result[name+'_mean']=avg(z)
        result[name+'_max']=maximum(z)
    result={}
    summary('shore_residual',shore_err)
    for cutoff in [.1,1,10]:result['shore_error_above_'+str(cutoff)]=avg(shore_err>cutoff)
    t=p.ts.to_numpy()
    dt=np.diff(t,prepend=t[0])
    dt[a]=0
    lat_step=np.diff(y,prepend=y[0])*60
    lon_step=np.diff(x,prepend=x[0])*cos*60
    lat_step[a]=lon_step[a]=0
    speed=p.sog.to_numpy()
    cog=np.deg2rad(p.cog.to_numpy())
    # Compare an interval with the trapezoidal integral of velocity at its endpoints.
    vx=speed*np.sin(cog)
    vy=speed*np.cos(cog)
    step_error=np.hypot(lon_step-(vx+np.roll(vx,1))*dt/7200,lat_step-(vy+np.roll(vy,1))*dt/7200)
    summary('trapezoid_error',step_error)
    summary('short_step_error',np.where(dt<1800,step_error,0))
    result['visible_error']=avg((dt>180)&(dt<1800)&(step_error>1))
    flow=np.deg2rad(p.current_dir.to_numpy())
    current=p.current_speed.to_numpy()
    fraction=(t-np.repeat(t[a],n))/np.maximum(1,np.repeat(t[b]-t[a],n))
    for name,mask in [('late',fraction>.66),('early',fraction<.33),('slow',speed<2),('distress',p.nav_status.to_numpy()==2)]:
        def masked(z):return avg(np.where(mask,z,0))/np.maximum(1/n,avg(mask))
        result[name+'_flow_speed_error']=masked(abs(speed-current))
        result[name+'_flow_angle']=masked(np.cos(cog-flow))
        result[name+'_flow_vector']=masked(np.hypot(vx-current*np.sin(flow),vy-current*np.cos(flow)))
        result[name+'_speed']=masked(speed)
        result[name+'_speed_std']=np.sqrt(np.maximum(0,masked(speed**2)-masked(speed)**2))
        result[name+'_heading']=np.hypot(masked(np.sin(cog)),masked(np.cos(cog)))
        result[name+'_head_status']=masked(p.heading.to_numpy()==511)
        result[name+'_drift_geo']=masked(np.hypot(lon_step-current*np.sin(flow)*dt/3600,lat_step-current*np.cos(flow)*dt/3600))
        result[name+'_rssi']=masked(p.rssi.to_numpy())
    # Cross-check local night indication using the longitude-dependent solar clock.
    hour=(t/3600+x/15)%24
    result['night_mismatch']=avg(((hour<6)|(hour>=18))!=p.is_night.to_numpy())
    result['unexpected_terrestrial']=avg((p.receiver.to_numpy()=='T')&(derived>100))
    result['unexpected_satellite']=avg((p.receiver.to_numpy()=='S')&(derived<10))
    return pd.DataFrame(result,index=pd.Index(p.ship_id.iloc[a].astype(str),name='ship_id'))
if __name__=='__main__':
    data=pd.concat([physics(s) for s in SPLITS])
    data.to_parquet(CACHE/'13_physics.parquet')
    ships=import_module('dataset').load()
    family=import_module('11_conditional').groups(ships)
    scan=import_module('09_signal_search').scan(ships,data,family)
    scan.to_csv(RUN/'13_replicated_physics.csv',index=False)
    print(scan.head(24).round(3).to_string(index=False))
    out=data.join(family).join(labels())
    print(out.query("signature=='cargo_route'").groupby('label')[['shore_residual_max','trapezoid_error_mean','night_mismatch']].mean().round(3).to_string())

