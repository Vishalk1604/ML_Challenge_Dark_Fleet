"""Time-resampled tracks and multiscale motion descriptors."""
from common import *
from importlib import import_module
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft

def resample(p,num=64):
    ship=p.ship_id.cat.codes.to_numpy()
    first=np.r_[0,np.flatnonzero(np.diff(ship))+1]
    last=np.r_[first[1:]-1,len(p)-1]
    t=p.ts.to_numpy()
    # Offset each ship to a separate interval on a single monotonic axis for searchsorted.
    step=t.max()-t.min()+1
    axis=t+ship.astype(np.int64)*step
    grid=axis[first,None]+(t[last]-t[first])[:,None]*np.linspace(0,1,num)
    right=np.minimum(np.searchsorted(axis,grid),last[:,None])
    left=np.maximum(right-1,first[:,None])
    ratio=(grid-axis[left])/np.maximum(1,axis[right]-axis[left])
    def interp(col):
        z=p[col].to_numpy()
        return z[left]+ratio*(z[right]-z[left])
    lat=interp('lat')
    lon=interp('lon')
    delta=np.hypot(np.diff(lat,axis=1),np.diff(lon,axis=1)*np.cos(np.deg2rad(lat[:,:-1])))*60
    heading=np.arctan2(np.diff(lon,axis=1)*np.cos(np.deg2rad(lat[:,:-1])),np.diff(lat,axis=1))
    speed=interp('sog')
    angle=np.deg2rad(p.cog.to_numpy())
    reported=np.arctan2(np.sin(angle)[left]*(1-ratio)+np.sin(angle)[right]*ratio,np.cos(angle)[left]*(1-ratio)+np.cos(angle)[right]*ratio)
    geom=delta*(num-1)*3600/(t[last]-t[first])[:,None]
    # Express weather and geodesic headings relative to the track, removing cardinal orientation.
    F={}
    for key,z in [('speed',speed),('logged_step',np.log1p(geom)),('turn',np.abs(np.angle(np.exp(1j*np.diff(reported,axis=1))))),('course_error',np.abs(np.angle(np.exp(1j*(reported[:,1:]-heading)))))]: 
        for j,segment in enumerate(np.array_split(z,8,axis=1)):
            F[f'{key}_m{j}']=segment.mean(axis=1)
            F[f'{key}_s{j}']=segment.std(axis=1)
        for lag in [1,2,4,8,16,24]:
            diff=z[:,lag:]-z[:,:-lag]
            F[f'{key}_mad{lag}']=abs(diff).mean(axis=1)
            F[f'{key}_span{lag}']=abs(diff).max(axis=1)
        centred=z-z.mean(axis=1,keepdims=True)
        spec=abs(rfft(centred,axis=1))**2
        total=np.maximum(1e-8,spec[:,1:].sum(axis=1))
        for k,(a,b) in enumerate([(1,3),(3,6),(6,12),(12,24)]):
            F[f'{key}_spectrum{k}']=spec[:,a:b].sum(axis=1)/total
    for w in [4,8,16,32]:
        v=sliding_window_view(speed,w,axis=1)
        stop=v.mean(axis=-1)
        F[f'slow_segment{w}']=stop.min(axis=1)
        F[f'fast_segment{w}']=stop.max(axis=1)
        F[f'slow_when{w}']=stop.argmin(axis=1)/(num-w+1)
        F[f'fast_when{w}']=stop.argmax(axis=1)/(num-w+1)
        F[f'min_deviation{w}']=v.std(axis=-1).min(axis=1)
        F[f'max_deviation{w}']=v.std(axis=-1).max(axis=1)
    for lag in [2,4,8,16,32]:
        chord=np.hypot(lat[:,lag:]-lat[:,:-lag],(lon[:,lag:]-lon[:,:-lag])*np.cos(np.deg2rad(lat[:,:-lag])))*60
        ratio=chord/np.maximum(sliding_window_view(delta,lag,axis=1).sum(axis=-1),1e-6)
        F[f'straight_min{lag}']=ratio.min(axis=1)
        F[f'straight_m{lag}']=ratio.mean(axis=1)
        F[f'straight_q{lag}']=np.quantile(ratio,.1,axis=1)
        F[f'course_persist{lag}']=np.cos(reported[:,lag:]-reported[:,:-lag]).mean(axis=1)
    return pd.DataFrame(F,index=pd.Index(p.ship_id.iloc[first].astype(str),name='ship_id')).astype('float32')
if __name__=='__main__':
    result=[]
    for split in SPLITS:
        p=tracks(split,['ts','ship_id','lat','lon','cog','sog'])
        code=p.ship_id.cat.codes.to_numpy()
        cuts=np.searchsorted(code,np.arange(0,code.max()+1,3000))
        result.extend(resample(p.iloc[a:b]) for a,b in zip(cuts,np.r_[cuts[1:],len(p)]))
        print(split,flush=True)
    pd.concat(result).to_parquet(CACHE/'10_motion.parquet')

