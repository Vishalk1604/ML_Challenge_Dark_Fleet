"""Align the scored files and build a source-side analogue of the v9 decision policy."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/"artifacts"
RUN=ROOT/"runs/v11_quota_ensemble"
CACHE=ART/"v11"
for p in (RUN,CACHE):p.mkdir(exist_ok=True)
sys.dont_write_bytecode=True
sys.path.append(str(ROOT/"versions/v6_prevalence"))
from fleet import CI,CLASSES,K,SCENARIOS,base,scores

V9=ROOT/"runs/v9_family_probes/round1/submission.csv"
V9_HASH="20d8d8aa29a2f5dbaac8e85070076626d263ec7d25cddd57b0eb1cc72a6af08a"
MODES=["time","latitude","test"]
LOCK=["f_distress","f_tow","f_spoof","f_dims"]

def read_labels(path,ids):
    t=pd.read_csv(path)
    if list(t)!=["id","label"] or not t.id.is_unique or set(ids)!=set(t.id):raise ValueError(path)
    return t.set_index("id").label.loc[ids].map(CI).to_numpy(dtype=int)

def v9_ship_labels(ids):
    if hashlib.sha256(V9.read_bytes()).hexdigest()!=V9_HASH:raise ValueError("Wrong v9 reference file")
    return read_labels(V9,ids)

def version6(mode,q,b):
    cache=ART/"v6"
    swapped=pd.read_parquet(cache/f"{mode}_swap_nested.parquet").loc[q.index,"version"].to_numpy()
    permit=pd.read_parquet(cache/f"{mode}_permit.parquet").loc[q.index,"odds_100"].to_numpy()
    d=np.where(permit!=b,permit,swapped)
    speed=pd.read_parquet(cache/"distress_motion.parquet",columns=["finish_speed"]).finish_speed.reindex(q.index)
    eligible=q.fam.eq("f_distress") & (b==CI["drifting_breakdown"])
    d[eligible & speed.le(speed[eligible].quantile(.25))]=CI["rescue_assist"]
    return d

def shadow(source,family,p,te6,te9,target_family):
    # The scored policies have no training predictions. Transfer observed within-cell
    # changes using only target decisions and the source ships' existing v4 odds.
    out=source.copy()
    for g in np.unique(target_family):
        for old in np.unique(te6[target_family==g]):
            ts=(target_family==g)&(te6==old)
            ss=np.flatnonzero((family==g)&(source==old))
            changes=pd.Series(te9[ts & (te9!=old)]).value_counts()
            for target,n in changes.items():
                amount=int(np.rint(len(ss)*n/ts.sum()))
                free=ss[out[ss]==old]
                rank=np.log(p[free,target].clip(1e-8)/p[free,old].clip(1e-8))
                out[free[np.argsort(-rank,kind="stable")[:amount]]]=target
    return out

def load_data(mode):
    c,b=base(mode)
    split="test" if mode=="test" else "train"
    ids=c["ids"];q=pd.read_parquet(ART/f"X_{split}.parquet").join(pd.read_parquet(ART/"families_v3.parquet",columns=["fam"]))
    if not np.array_equal(q.index,ids):raise ValueError("Ship order mismatch")
    # The v8 arrays use the same per-split index as the v8 feature frame.
    v8ids=pd.read_parquet(ART/"v8/features_v8.parquet",columns=[]).index
    if not np.array_equal(v8ids[v8ids.isin(ids)],ids):raise ValueError("V8 score order mismatch")
    refids=np.load(ART/"seq/test_ids.npy").astype(str)
    te9=v9_ship_labels(refids)
    te6=read_labels(ROOT/"runs/v6_prevalence/submission.csv",refids)
    if split=="train":
        v6=version6(mode,q,b)
        tg=pd.read_parquet(ART/"families_v3.parquet").loc[refids,"fam"].to_numpy()
        v9=shadow(v6,q.fam.to_numpy(),c["v4"],te6,te9,tg)
        y=pd.read_csv(ROOT/"data/train_labels.csv").set_index("ship_id").label.loc[ids].map(CI).to_numpy()
    else:
        assert np.array_equal(ids,refids)
        v6,v9,y=te6,te9,None
    versions=[mode] if mode!="test" else ["time","latitude"]
    probabilities={}
    for model in ["pure","hybrid"]:
        key="p_cal_test" if split=="test" else "p_cal_oof"
        vals=[np.load(ART/"v8"/f"{s}_{model}_final.npz")[key] for s in versions]
        p=np.exp(np.mean([np.log(a.clip(1e-8)) for a in vals],axis=0))
        probabilities[model]=p/p.sum(1,keepdims=True)
    probabilities["v4"]=c["v4"]
    return q,c,y,v6,v9,probabilities
