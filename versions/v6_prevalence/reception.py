"""Fleet reception checks using other ships in the same place and time window."""
import numpy as np
import pandas as pd
from fleet import ROOT, CACHE

COLS=["ship_id","ts","lat","lon","sog","cog","receiver","dist_shore_km","rssi","wind_speed","wave_height","ais_class"]


def extract(splits):
    p=pd.concat([pd.read_parquet(ROOT/"data"/f"{s}_pings.parquet",columns=COLS) for s in splits],ignore_index=True)
    p=p.drop_duplicates(["ship_id","ts"]).sort_values(["ship_id","ts"],ignore_index=True)
    ship,ids=pd.factorize(p.ship_id,sort=False)
    a=np.flatnonzero(np.r_[True,ship[1:]!=ship[:-1]])
    n=np.diff(np.r_[a,len(ship)])
    t=p.ts.to_numpy()
    dt=np.diff(t,prepend=t[0]).astype(float)
    dt[a]=np.nan
    cadence=pd.Series(dt).groupby(ship,sort=False).median().to_numpy()
    relative=dt/np.maximum(1,cadence[ship])
    # Normal transit intervals provide peers' cadence. Cap large gaps in the mean but
    # retain a separate tail frequency. Independent ship halves exclude self-evidence.
    h=(pd.util.hash_pandas_object(pd.Index(ids),index=False).to_numpy()%2).astype(int)[ship]
    lat=p.lat.to_numpy()
    lon=p.lon.to_numpy()
    hour=((t-np.nan_to_num(dt,nan=0)/2)//43200).astype("int64")
    latmid=(lat+np.roll(lat,1))*.5
    lonmid=(lon+np.roll(lon,1))*.5
    key=hour*20000+np.floor(latmid).astype(int)*160+np.floor(lonmid).astype(int)
    cells, _=pd.factorize(key,sort=False)
    valid=np.isfinite(relative)
    base=pd.DataFrame({"cell":cells,"h":h,"rel":np.minimum(relative,4),"log":np.log1p(relative),
                       "tail":np.where(valid,relative>4,np.nan)})
    means=base.groupby(["cell","h"],sort=False).agg(meanlog=("log","mean"),spread=("log","std"),rate=("tail","mean"),count=("tail","count"))
    lookup=pd.MultiIndex.from_arrays([cells,1-h],names=means.index.names)
    other=means.reindex(lookup)
    count=np.nan_to_num(other["count"].to_numpy())
    avg=np.nan_to_num(other.meanlog.to_numpy(),nan=.75)
    sd=np.nan_to_num(other.spread.to_numpy(),nan=.35)
    # A half-day cell can be empty. Shrink sparse cells to a sea-wide reference.
    w=count/(count+60)
    mu=w*avg+(1-w)*np.nanmean(np.log1p(relative))
    sigma=w*sd+(1-w)*np.nanstd(np.log1p(relative))
    score=(np.log1p(relative)-mu)/np.maximum(.15,sigma)
    def peak(z):
        z=np.nan_to_num(z,nan=-1e8)
        m=np.maximum.reduceat(z,a)
        return np.minimum.reduceat(np.where(z==np.repeat(m,n),np.arange(len(z)),len(z)),a)
    head=np.deg2rad(p.cog.to_numpy())
    speed=p.sog.to_numpy()
    tgap=peak(dt)
    suspicious=peak(score)
    data={}
    for prefix,idx in [("longest",tgap),("relative",suspicious)]:
        pre=idx-1
        dlat=(lat[idx]-lat[pre])*60
        dlon=(lon[idx]-lon[pre])*60*np.cos(np.deg2rad(latmid[idx]))
        vel=np.column_stack([np.cos(head)*speed,np.sin(head)*speed])
        residual=np.column_stack([dlat,dlon])-(vel[idx]+vel[pre])*.5*dt[idx,None]/3600
        data.update({prefix+"_peer_z":score[idx],prefix+"_peer_tail":np.nan_to_num(other.rate.to_numpy()[idx],nan=.03),
                     prefix+"_support":count[idx],prefix+"_relative":relative[idx],
                     prefix+"_nm_error":np.linalg.norm(residual,axis=1),prefix+"_turn":np.cos(head[idx]-head[pre]),
                     prefix+"_rssi_jump":np.abs(p.rssi.to_numpy()[idx]-p.rssi.to_numpy()[pre]),
                     prefix+"_receiver_switch":(p.receiver.to_numpy()[idx]!=p.receiver.to_numpy()[pre]).astype(float),
                     prefix+"_weather_change":abs(p.wind_speed.to_numpy()[idx]-p.wind_speed.to_numpy()[pre]),
                     prefix+"_shore":p.dist_shore_km.to_numpy()[idx],prefix+"_edge":(idx-a)/n})
    sorted_score=np.nan_to_num(score,nan=0)
    saved=sorted_score[suspicious].copy()
    sorted_score[suspicious]=0
    data["second_peer_z"]=np.maximum.reduceat(sorted_score,a)
    data["peer_z_margin"]=saved-data["second_peer_z"]
    data["large_gap_fraction"]=np.add.reduceat(np.nan_to_num(score)>4,a)/n
    return pd.DataFrame(data,index=pd.Index(ids,name="ship_id"))


if __name__=="__main__":
    t=extract(["train"])
    print("source tracks",len(t),flush=True)
    z=extract(["test","unlabelled"])
    assert len(t)==25000 and len(z)==40000
    pd.concat([t,z]).to_parquet(CACHE/"reception.parquet")
    print("Bay tracks",len(z),flush=True)
