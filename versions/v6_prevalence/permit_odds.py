"""Likelihood of observed documents under a valid permit or an expired permit."""
import numpy as np
import pandas as pd
from fleet import ROOT, CACHE, CI, MODES, SCENARIOS, base, read_fleet, scores


def likelihood(x):
    permits=pd.read_csv(ROOT/"data/licences.csv")
    ports=pd.read_csv(ROOT/"data/port_calls.csv")
    permits=permits.loc[permits.ship_id.isin(x.index)].copy()
    ports=ports.loc[ports.ship_id.isin(x.index)].copy()
    epoch=np.floor(x.groupby("split").t0.transform("min")/86400).astype(int)
    span=np.floor(x.t0/86400).astype(int).sub(epoch).groupby(x.split).transform("max")
    vf=pd.to_datetime(permits.valid_from).to_numpy("datetime64[D]").astype(int)-permits.ship_id.map(epoch).to_numpy()
    vt=pd.to_datetime(permits.valid_to).to_numpy("datetime64[D]").astype(int)-permits.ship_id.map(epoch).to_numpy()
    ports["day"]=pd.to_datetime(ports.arrival,format="ISO8601").to_numpy("datetime64[D]").astype(int)-ports.ship_id.map(epoch)
    visits=ports.groupby("ship_id").day.agg(["min","max"]).reindex(x.index)
    lo=np.maximum(0,visits["max"].fillna(0).to_numpy()-1)
    hi=np.minimum(span+2,visits["min"].fillna(0)+92).to_numpy()
    idx=x.index.get_indexer(permits.ship_id)
    n=np.bincount(idx,minlength=len(x))
    np.maximum.at(lo,idx,vf+27)
    np.minimum.at(hi,idx,vf+303)
    valid=np.zeros(len(x));one=valid.copy();all_expired=valid.copy()
    for day in range(int(span.max())+3):
        eligible=(day>=lo)&(day<=hi)&(n>0)
        regular=(vt>=day+4)&(vt<=day+204)
        expired=(vt>=day-65)&(vt<=day+1)
        nr=np.bincount(idx,weights=regular,minlength=len(x))
        ne=np.bincount(idx,weights=expired,minlength=len(x))
        valid+=eligible*(nr==n)
        # A single anomalous permit can be any of the listed records. Account
        # for the different widths of the two expiry distributions.
        one+=eligible*(nr==n-1)*(ne==1)*3/np.maximum(n,1)
        all_expired+=eligible*(ne==n)*(3.0**np.minimum(n,5))
    odds=(.7*one+.3*all_expired+.05)/(valid+.05)
    return pd.DataFrame({"odds":odds,"valid_days":valid,"one_expired_mass":one,"all_expired_mass":all_expired,
                         "records":n},index=x.index)


def run(x,y):
    doc=likelihood(x)
    doc.to_parquet(CACHE/"permit_likelihood.parquet")
    c0,_=base("time")
    tr=x.loc[c0["ids"]]
    train=tr.fam.isin(["b_trawl","b_longline","f_nolic","f_gear"]) & doc.loc[tr.index,"records"].gt(0)
    detail=pd.DataFrame({"odds":doc.loc[tr.index,"odds"],"unlicensed":y==CI["unlicensed_fishing"]})
    detail=detail[train].groupby(pd.cut(detail.odds,[0,.25,1,3,8,20,100,1e8]),observed=True).unlicensed.agg(["size","sum","mean"])
    detail.to_csv(CACHE/"permit_evidence_bins.csv")
    print(detail.round(3).to_string(),flush=True)
    for mode in MODES:
        c,b=base(mode);q=x.loc[c["ids"]]
        eligible=q.arch.isin(["trawl","longline","drift_f"]) & doc.loc[q.index,"records"].gt(0)
        out={"v5":b}; stats=[]
        for cutoff in [3,8,20,100]:
            d=b.copy()
            d[eligible & doc.loc[q.index,"odds"].gt(cutoff)]=CI["unlicensed_fishing"]
            name=f"odds_{cutoff}"
            out[name]=d
            if mode!="test":
                delta=(scores(y,d,c["weights"])-scores(y,b,c["weights"])).mean(1)
                stats.append(dict(model=name,changes=int((d!=b).sum()),**dict(zip(SCENARIOS,delta))))
        frame=pd.DataFrame(out,index=q.index)
        frame.to_parquet(CACHE/f"{mode}_permit.parquet")
        if stats:
            t=pd.DataFrame(stats)
            t.to_csv(CACHE/f"{mode}_permit_scores.csv",index=False)
            print(mode,t.round(5).to_string(index=False),flush=True)
        else:print("test changes",frame.ne(b,axis=0).sum().to_dict(),flush=True)


if __name__=="__main__":
    x,y=read_fleet()
    run(x,y)
