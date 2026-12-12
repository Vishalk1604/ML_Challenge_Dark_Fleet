"""Infer feasible voyage dates from reported port visits and licence records."""
import numpy as np
import pandas as pd
from common import ROOT,CACHE,ships

def days(series):
    return (pd.to_datetime(series,format="ISO8601")-pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy()/86400

def calculate(split):
    q=ships(split)
    origin=int(q.t0.min()//86400)
    span=int(q.t0.max()//86400-origin)+1
    calls=pd.read_csv(ROOT/"data/port_calls.csv")
    lic=pd.read_csv(ROOT/"data/licences.csv")
    calls=calls[calls.ship_id.isin(q.index)].copy()
    lic=lic[lic.ship_id.isin(q.index)].copy()
    calls["arr"]=days(calls.arrival)-origin
    port=calls.groupby("ship_id").arr.agg(["min","max","mean","size"]).reindex(q.index)
    lower=port["max"].fillna(-1).to_numpy()-1
    upper=port["min"].fillna(span).to_numpy()+91
    day=np.arange(span+1)[None,:]
    support=(day>=lower[:,None])&(day<=upper[:,None])
    date=q.t0.to_numpy()/86400-origin
    # A latent reference day is allowed by each permit's issue and expiry windows.
    # A small contamination mass accommodates genuinely expired documents.
    likelihood=np.log(np.where(support,1.,.003))
    idx=q.index.get_indexer(lic.ship_id)
    age=days(lic.valid_from)-origin
    end=days(lic.valid_to)-origin
    for j in range(span+1):
        ok=(age<=j-27)&(age>=j-303)&(end>=j+4)&(end<=j+204)
        np.add.at(likelihood[:,j],idx,np.log(np.where(ok,1.,.025)))
    post=np.exp(likelihood-likelihood.max(1,keepdims=True))
    post/=post.sum(1,keepdims=True)
    mid=(post*day).sum(1)
    spread=np.sqrt((post*(day-mid[:,None])**2).sum(1))
    out=pd.DataFrame({"reference_fraction":mid/span,"reference_width":spread/span,
                      "report_offset":(date-mid)/span,"calls":port["size"].fillna(0),
                      "port_early":lower/span,"port_late":upper/span,
                      "reference_concentration":(post**2).sum(1),
                      "document_agreement":post[np.arange(len(q)),date.astype(int).clip(0,span)]* (span+1),
                      "reference_early":post[:,0:span//3].sum(1),"reference_late":post[:,2*span//3:].sum(1)},index=q.index)
    out.to_parquet(CACHE/f"documents_{split}.parquet")
    return out

if __name__=="__main__":
    for split in ["train","test","unlabelled"]:calculate(split)
