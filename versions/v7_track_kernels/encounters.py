"""Synchronized two-track encounter classifier, with port-date consistency on both endpoints."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from common import ART,CACHE,ROOT,CI,MODES,SCENARIOS,anchor,ships,labels,scores

EVENTS=["catch_transshipment","fuel_transfer"]

def raw_tracks(splits,needed):
    parts=[]
    for split in splits:
        cols=["ship_id","ts","lat","lon","sog","draught"]
        p=pd.read_parquet(ROOT/"data"/f"{split}_pings.parquet",columns=cols)
        parts.append(p[p.ship_id.isin(needed)])
    raw=pd.concat(parts).drop_duplicates(["ship_id","ts"]).sort_values(["ship_id","ts"])
    return {k:d.iloc[:,1:].to_numpy(float) for k,d in raw.groupby("ship_id",observed=True)}

def trajectory(a,b,first,last):
    start=max(a[0,0],b[0,0],first*1200-1200)
    end=min(a[-1,0],b[-1,0],(last+1)*1200+1200)
    grid=np.arange(start,end+1,300)
    if len(grid)<2:return [np.nan]*12
    def at(v):
        pos=np.searchsorted(v[:,0],grid).clip(1,len(v)-1)
        reliable=(v[pos,0]-v[pos-1,0])<3600
        x=np.column_stack([np.interp(grid,v[:,0],v[:,i]) for i in [1,2,3,4]])
        return x,reliable
    u,ok=at(a);v,other=at(b);ok&=other
    if not np.any(ok):return [np.nan]*12
    east=(u[:,1]-v[:,1])*111*np.cos(np.deg2rad((u[:,0]+v[:,0])/2))
    north=(u[:,0]-v[:,0])*111
    km=np.hypot(east,north)
    sp=np.maximum(u[:,2],v[:,2]);ds=np.abs(u[:,2]-v[:,2])
    joint=ok&(km<1.5)
    velocity=np.hypot(np.diff(east),np.diff(north))*12/1.852
    dv=velocity[joint[1:]&joint[:-1]]
    ranges=np.diff(np.r_[False,joint,False].astype(int))
    longest=np.max(np.flatnonzero(ranges==-1)-np.flatnonzero(ranges==1),initial=0)
    return [km[ok].min(),np.quantile(km[ok],.25),np.sum(ok&(km<.5)),joint.sum(),longest,
            np.sum(joint&(sp<1.5)),np.sum(joint&(ds<1)),np.median(dv) if len(dv) else 50,
            np.sum(dv<1),np.ptp(u[ok,3]),np.ptp(v[ok,3]),np.mean(ok)]

def features(region):
    old=ROOT/"archive/v0_baseline_workspace/cache"
    if not (old/f"pair_{region}.parquet").exists():old=ROOT/"versions/v0_baseline/cache"
    edge=pd.read_parquet(old/f"pair_{region}.parquet").reset_index(drop=True)
    parts=["train"] if region=="train" else ["test","unlabelled"]
    q=pd.concat([ships(s).join(pd.read_parquet(CACHE/f"documents_{s}.parquet")) for s in parts])
    track=raw_tracks(parts,set(edge.u)|set(edge.v))
    z=edge[["hits","near","close","slow","aligned","fast","dmin","dmean","streak"]].copy()
    for col in ["nav7","nav2","sog_std","draught_changes","lic_trawl","reference_fraction","reference_width","document_agreement"]:
        a=edge.u.map(q[col]).to_numpy();b=edge.v.map(q[col]).to_numpy()
        z[col+"_lo"]=np.minimum(a,b);z[col+"_hi"]=np.maximum(a,b)
    for t in ["fishing","reefer","bunker","tanker","tug"]:
        z[t]=(edge.u.map(q.vessel_type)==t)|(edge.v.map(q.vessel_type)==t)
    names=["closest","q25","very_close","duration","continuous","slow_near","same_speed","relative_kn","comoving","draft_a","draft_b","coverage"]
    f=pd.DataFrame([trajectory(track[r.u],track[r.v],r.first,r.last) for r in edge.itertuples()],columns=names)
    z=z.join(f.drop(columns=["draft_a","draft_b"]))
    z["draft_hi"]=f[["draft_a","draft_b"]].max(axis=1)
    z["draft_lo"]=f[["draft_a","draft_b"]].min(axis=1)
    out=edge[["u","v"]].join(z.astype("float32").fillna(-1))
    out.to_parquet(CACHE/f"{region}_edges.parquet",index=False)
    return out

def target(e):
    reports=pd.read_csv(ROOT/"data/train_labels.csv").set_index("ship_id").label
    position=pd.Series(np.arange(len(reports)),index=reports.index)
    adj=e.u.map(position).sub(e.v.map(position)).abs().eq(1)
    a=e.u.map(reports);b=e.v.map(reports)
    y=np.zeros(len(e),int)
    for k,name in enumerate(EVENTS,1):y[adj&(a.eq(name)|b.eq(name))]=k
    y[adj & a.isin(EVENTS) & b.isin(EVENTS) & a.ne(b)]=-1
    return y

def run(mode,src,bay,targets):
    c,_,base=anchor(mode);test=mode=="test"
    ids=pd.Index(c["ids"]);q=ships("test" if test else "train")
    e=bay if test else src
    z=src.iloc[:,2:].to_numpy();ze=e.iloc[:,2:].to_numpy()
    p=np.zeros((len(ids),len(EVENTS)))
    if not test:
        folds=pd.Series(c["fold"],index=ids)
        left=src.u.map(folds);right=src.v.map(folds)
    for f in ([-1] if test else range(5)):
        fit=targets>=0 if test else (targets>=0)&left.ne(f)&right.ne(f)
        val=np.ones(len(e),bool) if test else left.eq(f)|right.eq(f)
        forest=ExtraTreesClassifier(n_estimators=160,max_features=.8,min_samples_leaf=2,n_jobs=4,random_state=717)
        forest.fit(z[fit],targets[fit])
        pred=forest.predict_proba(ze[val])[:,1:]
        query=np.arange(len(ids)) if test else np.flatnonzero(c["fold"]==f)
        for j in range(len(EVENTS)):
            s=pd.Series(np.tile(pred[:,j],2),index=np.r_[e.u[val],e.v[val]]).groupby(level=0).max()
            p[query,j]=s.reindex(ids[query],fill_value=0)
    out={}
    for threshold in [.35,.55,.75]:
        d=base.copy();event=p.argmax(1)
        mask=(p.max(1)>threshold)&~q.fam.isin(["f_dims","f_spoof","f_tow","f_distress"]).to_numpy()&(base!=CI["rescue_assist"])
        d[mask]=np.array([CI[n] for n in EVENTS])[event[mask]]
        out[str(threshold)]=d
        if not test:
            y=labels(ids);print(mode,threshold,sum(d!=base),np.round((scores(y,d,c["weights"])-scores(y,base,c["weights"])).mean(1),5),flush=True)
        else:print("test",threshold,sum(d!=base),flush=True)
    pd.DataFrame(p,index=ids,columns=EVENTS).to_parquet(CACHE/f"{mode}_edge_evidence.parquet")
    pd.DataFrame(out,index=ids).to_parquet(CACHE/f"{mode}_edge_predictions.parquet")

if __name__=="__main__":
    src=features("train");bay=features("bay")
    y=target(src)
    for mode in MODES:run(mode,src,bay,y)
