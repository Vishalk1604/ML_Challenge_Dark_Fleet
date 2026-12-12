"""Pairwise transfer-event model with time-aligned motion and a shared voyage-date likelihood."""
import importlib.util
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from inputs import ART,CACHE,CI,LOCK,MODES,ROOT,SCENARIOS,load_data,scores

# Reuse the physical interpolation from the v7 research branch. Redirect its intermediate
# outputs to v11; the scored v7 files are inputs only.
import sys
sys.path.append(str(ROOT/"versions/v7_track_kernels"))
spec=importlib.util.spec_from_file_location("v11_pair_geometry",ROOT/"versions/v7_track_kernels/encounters.py")
geometry=importlib.util.module_from_spec(spec)
spec.loader.exec_module(geometry)

def features(region):
    dates_cache=ART/"v7"
    old=ROOT/"archive/v0_baseline_workspace/cache"
    if not (old/f"pair_{region}.parquet").exists():old=ROOT/"versions/v0_baseline/cache"
    edge=pd.read_parquet(old/f"pair_{region}.parquet").reset_index(drop=True)
    edge[["u","v"]]=edge[["u","v"]].astype(str)
    parts=["train"] if region=="train" else ["test","unlabelled"]
    q=pd.concat([pd.read_parquet(ART/f"X_{s}.parquet").join(pd.read_parquet(dates_cache/f"documents_{s}.parquet")) for s in parts])
    track=geometry.raw_tracks(parts,set(edge.u)|set(edge.v))
    z=edge[["hits","near","close","slow","aligned","fast","dmin","dmean","streak"]].copy()
    for col in ["nav7","nav2","sog_std","draught_changes","lic_trawl","reference_fraction","reference_width","document_agreement","report_offset"]:
        a=edge.u.map(q[col]).to_numpy();b=edge.v.map(q[col]).to_numpy()
        z[col+"_lo"]=np.minimum(a,b);z[col+"_hi"]=np.maximum(a,b)
    for t in ["fishing","reefer","bunker","tanker","tug"]:
        z[t]=(edge.u.map(q.vessel_type)==t)|(edge.v.map(q.vessel_type)==t)
    z["date_z"]=(z.reference_fraction_hi-z.reference_fraction_lo)/np.hypot(z.reference_width_lo,z.reference_width_hi).clip(.015)
    z["offset_difference"]=z.report_offset_hi-z.report_offset_lo
    names=["closest","q25","very_close","duration","continuous","slow_near","same_speed","relative_kn","comoving","draft_a","draft_b","coverage"]
    values=[geometry.trajectory(track[r.u],track[r.v],r.first,r.last) for r in edge.itertuples()]
    f=pd.DataFrame(values,columns=names)
    z=z.join(f.drop(columns=["draft_a","draft_b"]))
    z["draft_hi"]=f[["draft_a","draft_b"]].max(axis=1);z["draft_lo"]=f[["draft_a","draft_b"]].min(axis=1)
    table=edge[["u","v"]].join(z.astype("float32").fillna(-1))
    table.to_parquet(CACHE/f"edges_{region}.parquet",index=False)
    return table

def run():
    def cached(region):
        path=CACHE/f"edges_{region}.parquet"
        return pd.read_parquet(path) if path.exists() else features(region)
    src=cached("train");bay=cached("bay")
    target=geometry.target(src)
    for mode in MODES:
        q,c,y,_,base,_=load_data(mode)
        test=mode=="test";e=bay if test else src
        probs=np.zeros((len(q),2))
        if not test:
            fold=pd.Series(c["fold"],index=q.index)
            left=src.u.map(fold);right=src.v.map(fold)
        for f in ([-1] if test else range(5)):
            fit=target>=0 if test else (target>=0)&left.ne(f)&right.ne(f)
            val=np.ones(len(e),bool) if test else left.eq(f)|right.eq(f)
            classifier=ExtraTreesClassifier(n_estimators=200,min_samples_leaf=2,max_features=.8,random_state=113,n_jobs=4)
            classifier.fit(src.iloc[:,2:].loc[fit],target[fit])
            raw=classifier.predict_proba(e.iloc[:,2:].loc[val])
            p=np.zeros((len(raw),2))
            for col,k in enumerate(classifier.classes_):
                if k>0:p[:,k-1]=raw[:,col]
            i=np.arange(len(q)) if test else np.flatnonzero(c["fold"]==f)
            for j in range(2):
                ep=pd.Series(np.tile(p[:,j],2),index=np.r_[e.u[val],e.v[val]]).groupby(level=0).max()
                probs[i,j]=ep.reindex(q.index[i],fill_value=0)
        df=pd.DataFrame(probs,index=q.index,columns=geometry.EVENTS)
        df.to_parquet(CACHE/f"{mode}_transfer.parquet")
        for t in [.35,.55,.75]:
            yes=(df.max(axis=1)>t)&~q.fam.isin(LOCK)&(base!=CI["rescue_assist"])
            d=np.where(yes,df.idxmax(axis=1).map(CI),base)
            print(mode,t,int(sum(d!=base)),np.round((scores(y,d,c["weights"])-scores(y,base,c["weights"])).mean(1),5) if y is not None else "",flush=True)

if __name__=="__main__":run()
