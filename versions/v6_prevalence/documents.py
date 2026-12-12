"""Check whether permits and recent port calls could describe one coherent trip window."""
import numpy as np
import pandas as pd
from fleet import ROOT,CACHE,read_fleet


def extract(x):
    permits=pd.read_csv(ROOT/"data/licences.csv").merge(pd.read_csv(ROOT/"data/sectors.csv"),on="sector_id",validate="many_to_one")
    calls=pd.read_csv(ROOT/"data/port_calls.csv")
    epoch=x.groupby("split").t0.transform("min").floordiv(86400).astype(int)
    days=np.floor(x.t0/86400).astype(int)-epoch
    length=days.groupby(x.split).transform("max")
    permits["issued"]=pd.to_datetime(permits.valid_from).to_numpy("datetime64[D]").astype(int)-permits.ship_id.map(epoch)
    permits["end"]=pd.to_datetime(permits.valid_to).to_numpy("datetime64[D]").astype(int)-permits.ship_id.map(epoch)
    calls["arr"]=pd.to_datetime(calls.arrival,format="ISO8601").to_numpy("datetime64[D]").astype(int)-calls.ship_id.map(epoch)
    events=calls.groupby("ship_id").arr.agg(["min","max"]).reindex(x.index)
    first=np.maximum(0,events["max"].fillna(0).to_numpy()-1)
    last=np.minimum(length+2,events["min"].fillna(0).to_numpy()+92)
    ids=x.index.get_indexer(permits.ship_id)
    permits["recipient"]=ids
    # Intersect broad possible reference-day windows. Sensitivity to ±3 days
    # handles rounding and the indirect relation of reported track time to issuance.
    result=pd.DataFrame(index=x.index)
    n=np.bincount(ids,minlength=len(x))
    result["permit_count"]=n
    for slack in (0,3):
        lo=first.copy(); hi=np.asarray(last,dtype=float).copy()
        np.maximum.at(lo,ids,permits.issued.to_numpy()+30-slack)
        np.minimum.at(hi,ids,permits.issued.to_numpy()+300+slack)
        allowed_days=np.arange(int(length.max())+3)
        possible=(allowed_days[None,:]>=lo[:,None])&(allowed_days[None,:]<=hi[:,None])
        violations=np.zeros(possible.shape,dtype=np.uint8)
        for d in allowed_days:
            distance=permits.end.to_numpy()-d
            np.add.at(violations[:,d],ids,((distance<7-slack)|(distance>201+slack)).astype("uint8"))
        bad=np.where(possible,violations,250)
        result[f"least_invalid_{slack}"]=np.where(possible.any(1),bad.min(1),np.nan)
        result[f"valid_share_{slack}"]=((bad==0).sum(1)+.5)/(possible.sum(1)+1)
        result[f"reference_span_{slack}"]=possible.sum(1)
        result[f"invalid_day_share_{slack}"]=np.sum((bad>0)&possible,axis=1)/np.maximum(1,possible.sum(1))
    earliest=permits.groupby("ship_id").end.min().reindex(x.index)
    result["first_expiry"]=earliest
    result["expiry_after_latest_port"]=earliest-events["max"]
    result["all_expiries_before_port"]=permits.groupby("ship_id").end.max().reindex(x.index)-events["max"]
    result["min_interval"]=((permits.end-permits.issued).groupby(permits.ship_id).min()).reindex(x.index)
    result["different_region"]=permits.assign(miss=permits.region.ne(permits.ship_id.map(x.split).map({"train":"AS","test":"BB","unlabelled":"BB"}))).groupby("ship_id").miss.sum().reindex(x.index,fill_value=0)
    return result


if __name__=="__main__":
    x,y=read_fleet()
    d=extract(x)
    d.to_parquet(CACHE/"document_evidence.parquet")
    q=x[x.split=="train"].join(d).assign(label=y)
    from fleet import CLASSES
    q["label"]=np.array(CLASSES)[y]
    for f in [q.least_invalid_3.gt(0),q.first_expiry.lt(5),q.expiry_after_latest_port.lt(5)]:
        t=q[f & q.arch.isin(["trawl","longline","drift_f"])].label.value_counts()
        print("Fishing tracks flagged by date evidence",t.to_dict())
