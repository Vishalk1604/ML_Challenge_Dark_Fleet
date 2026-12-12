"""Borrow v9 decisions from physically similar ordinary vessels for incidental encounters."""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from inputs import ART,CACHE,CI,CLASSES,K,LOCK,MODES,ROOT,SCENARIOS,load_data,scores

COLUMNS=["sog_q50","sog_std","nav1","nav7","straight","rh_flag_n","pc_commercial","lic_n",
         "licv_all_ok","near_port_km","mpa_dmin","length_m","gt","shore_med","dt_max","gap_impl_kn"]

def predict(q,base,geometry):
    g=q.fam.to_numpy()
    ordinary="b_"+q.arch.astype(str)
    transit=q.arch.eq("transit")
    ordinary.loc[transit]="b_transit_"+q.loc[transit,"vessel_type"].where(q.loc[transit,"vessel_type"].isin(["tanker","cargo"]),"other").astype(str)
    event=geometry.reindex(q.index).max(axis=1).to_numpy()
    # Distinct motion regimes override the coarse commercial-partner trigger.
    stationary=q.arch.isin(["anchor","drift","drift_f"])
    incidental=(q.fam.isin(["f_pair","f_fuel"]) | (q.fam.eq("f_mpa") & stationary)) & q.draught_changes.eq(0) & q.nav2_any.eq(0)
    incidental&=event<.18
    pred={k:base.copy() for k in ["relaxed","confirmed","stationary"]}
    nearest_score=np.zeros(len(q));alternative=base.copy()
    for fam in ordinary[incidental].unique():
        a=np.flatnonzero(g==fam);v=np.flatnonzero(incidental & ordinary.eq(fam))
        if len(a)<40:continue
        z=q[COLUMNS].to_numpy(float)
        # Use the empirical distribution among ordinary controls for every feature.
        variants=[]
        for width in [24,80]:
            transformed=np.empty((len(q),len(COLUMNS)))
            for k in range(len(COLUMNS)):
                sorted_=np.sort(z[a,k][np.isfinite(z[a,k])])
                transformed[:,k]=np.where(np.isfinite(z[:,k]),np.searchsorted(sorted_,z[:,k])/max(1,len(sorted_)),.5)
            neighbors=NearestNeighbors(n_neighbors=min(width,len(a)),algorithm="kd_tree").fit(transformed[a])
            dist,ix=neighbors.kneighbors(transformed[v])
            weights=1/(.15+dist)**2
            prob=(np.eye(K)[base[a[ix]]]*weights[:,:,None]).sum(1)/weights.sum(1,keepdims=True)
            variants.append(prob)
        p=np.mean(variants,axis=0)
        new=p.argmax(1);peak=p.max(1)
        won=(variants[0].argmax(1)==new)&(variants[1].argmax(1)==new)
        allow=won & (new!=CI["rescue_assist"]) & (base[v]!=CI["rescue_assist"])
        # Domain evidence for hidden violations applies to the existing unlicensed assignments.
        allow&=(base[v]!=CI["unlicensed_fishing"]) & (new!=CI["unlicensed_fishing"])
        nearest_score[v]=peak;alternative[v]=new
        for target,t,restrict in [("relaxed",.55,False),("confirmed",.78,False),("stationary",.63,True)]:
            choose=allow&(peak>=t)
            if restrict:choose&=stationary.to_numpy()[v]
            pred[target][v[choose]]=new[choose]
    return pred

def run():
    for mode in MODES:
        q,c,y,_,b,_=load_data(mode)
        pred=predict(q,b,pd.read_parquet(CACHE/f"{mode}_transfer.parquet"))
        pd.DataFrame(pred,index=q.index).to_parquet(CACHE/f"{mode}_controls.parquet")
        for name,d in pred.items():
            print(mode,name,int(sum(d!=b)),np.round((scores(y,d,c["weights"])-scores(y,b,c["weights"])).mean(1),5) if y is not None else "",flush=True)

if __name__=="__main__":run()
