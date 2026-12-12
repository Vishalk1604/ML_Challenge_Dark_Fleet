"""Infer the underlying cargo/tanker hull template from unlabelled target-fleet transit controls."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from inputs import ART,CACHE,CI,MODES,load_data,scores

FEATURES=["length_m","gt","draught_first","draught_last","sog_q10","sog_q50","sog_q90","sog_std","hours","path_km","net_kn","straight","year_built"]
def frame(split):
    x=pd.read_parquet(ART/f"X_{split}.parquet",columns=FEATURES+["vessel_type"]).join(pd.read_parquet(ART/"families_v3.parquet",columns=["fam"]))
    x["tonnage_per_length"]=x.gt if False else x["gt"]/x.length_m.clip(1)**3
    return x

def predict(control,query):
    cols=FEATURES+["tonnage_per_length"]
    eligible=control.fam.isin(["b_transit_cargo","b_transit_tanker"])
    x=control.loc[eligible,cols].fillna(-100)
    y=control.loc[eligible,"vessel_type"].eq("tanker")
    z=query[cols].fillna(-100)
    models=[HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=12,min_samples_leaf=30,l2_regularization=5,random_state=111),
            ExtraTreesClassifier(n_estimators=220,max_features=.75,min_samples_leaf=6,random_state=111,n_jobs=4)]
    pp=[]
    for m in models:
        m.fit(x,y);pp.append(m.predict_proba(z)[:,1])
    return np.mean(pp,axis=0)

def run():
    tr=frame("train");tb=frame("test");un=frame("unlabelled")
    for mode in MODES:
        q,c,y,_,b,_=load_data(mode);test=mode=="test"
        source=tb if test else tr
        p=np.zeros(len(q))
        for j in ([-1] if test else range(5)):
            # The Bay fit learns from registry types only on the 25,000 separate unlabelled ships.
            fit=un if test else tr[c["fold"]!=j]
            idx=np.arange(len(q)) if test else np.flatnonzero(c["fold"]==j)
            p[idx]=predict(fit,source.iloc[idx])
        known=source.fam.isin(["b_transit_cargo","b_transit_tanker"])
        print(mode,"registry-type AUC on ordinary transit",round(roc_auc_score(source.loc[known,"vessel_type"]=="tanker",p[known]),5),flush=True)
        out={}
        for t in [.65,.80,.95]:
            # In ordinary labelled transit families, cargo-like hulls more often receive the
            # tanker-transit macro-F1 decision, and tanker-like hulls the cargo-transit decision.
            other=source.fam.eq("b_transit_other").to_numpy()
            d=b.copy()
            d[other & (p>t)]=CI["cargo_transit"]
            d[other & (p<1-t)]=CI["tanker_transit"]
            out[str(t)]=d
            print(mode,t,sum(d!=b),np.round((scores(y,d,c["weights"])-scores(y,b,c["weights"])).mean(1),5) if y is not None else "",flush=True)
        result=pd.DataFrame(out,index=q.index);result["tanker_template"]=p
        result.to_parquet(CACHE/f"{mode}_hull.parquet")

if __name__=="__main__":run()
