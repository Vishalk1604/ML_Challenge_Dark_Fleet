"""Cross-fit physical evidence for illegal fishing and deliberate AIS silences."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import log_loss
from fleet import CACHE, CI, MODES, SCENARIOS, base, read_fleet, scores

SPECIAL=["going_dark","unlicensed_fishing","mpa_fishing"]
BASE="""sog_std sog_q50 nav7 straight dt_max gap_dkm gap_impl_kn gap_pos_frac gap_sog_before
gap_sog_after gap_shore_before gap_T_before mpa_frac mpa_dmin mpa_fish_n
lic_n lic_n_other_region lic_valid_now_region lic_purse_seine lic_longline lic_trawl licv_all_ok""".split()


def run(x,y,mode):
    c,original=base(mode)
    test=mode=="test"
    tr=np.flatnonzero(x.split=="train")
    q=x.loc[c["ids"]]
    b=x.index.get_indexer(q.index)
    fishing=x.arch.isin(["trawl","drift_f","longline","research","purse"]).to_numpy() | (x.nav7>.12).to_numpy()
    reception=pd.read_parquet(CACHE/"reception.parquet").loc[x.index]
    documents=pd.read_parquet(CACHE/"document_evidence.parquet").loc[x.index]
    xx=x[BASE].astype(float).copy()
    xx["scaled_gap_kn"]=x.gap_impl_kn*x.speed_fac.fillna(1)
    xx=xx.join(pd.get_dummies(x.arch.astype(str),prefix="arch")).join(pd.get_dummies(x.fam.astype(str),prefix="family"))
    cats=np.array([CI[c] for c in SPECIAL])
    events=np.zeros(len(y),int)
    for j,k in enumerate(cats,1):events[y==k]=j
    oof={}
    for variant in ["standard","with_reception","with_documents","both"]:
        design=xx.copy()
        if variant in ["with_reception","both"]: design=design.join(reception)
        if variant in ["with_documents","both"]: design=design.join(documents)
        z=design.fillna(-100).to_numpy(dtype="float32")
        pred=np.zeros((len(q),4));pred[:,0]=1
        for i in ([0] if test else range(5)):
            a=np.flatnonzero(fishing[tr] & (np.ones(len(y),bool) if test else c["fold"]!=i))
            v=np.flatnonzero(fishing[b] & (np.ones(len(q),bool) if test else c["fold"]==i))
            model=LGBMClassifier(n_estimators=100,num_leaves=7,min_child_samples=14,learning_rate=.055,
                                  colsample_bytree=.75,reg_lambda=4,n_jobs=4,random_state=417,verbosity=-1,force_col_wise=True)
            tree=ExtraTreesClassifier(n_estimators=140,max_features=.7,min_samples_leaf=4,n_jobs=4,random_state=419)
            for m in [model,tree]:m.fit(z[tr[a]],events[a])
            pred[v]=.55*model.predict_proba(z[b[v]])+.45*tree.predict_proba(z[b[v]])
        oof[variant]=pred
    np.savez_compressed(CACHE/f"{mode}_fishing.npz",**oof)
    if not test:
        mask=fishing[tr]
        stats=[{"variant":n,"log_loss":log_loss(events[mask],v[mask])} for n,v in oof.items()]
        print(mode,stats,flush=True)
        pd.DataFrame(stats).to_csv(CACHE/f"{mode}_fishing_loss.csv",index=False)
    outputs={"v5":original.copy()}
    # Use the learned specialist for concrete event conflicts; the ordinary fishing
    # families retain their baseline allocation unless there is substantial evidence.
    for variant,s in oof.items():
        old=c["v4"]
        for threshold in [.40,.65]:
            d=original.copy()
            strongest=s[:,1:].argmax(1)
            proposed=cats[strongest]
            p=s[np.arange(len(q)),strongest+1]
            mask=fishing[b] & (p>threshold) & (p>old[np.arange(len(q)),proposed]*1.35)
            d[mask]=proposed[mask]
            outputs[f"{variant}_{threshold}"]=d
    # A trip with no compatible day is an independent, interpretable positive signal.
    structural=fishing[b] & (documents.least_invalid_3.to_numpy()[b]>0) & (documents.permit_count.to_numpy()[b]>0)
    d=original.copy()
    d[structural]=CI["unlicensed_fishing"]
    outputs["document_conflict"]=d
    results=pd.DataFrame(outputs,index=q.index)
    results.to_parquet(CACHE/f"{mode}_fishing_decisions.parquet")
    if not test:
        start=scores(y,original,c["weights"]).mean(1)
        perf=pd.DataFrame([dict(model=n,changes=np.sum(v!=original),**dict(zip(SCENARIOS,scores(y,v,c["weights"]).mean(1)-start))) for n,v in outputs.items()])
        perf.to_csv(CACHE/f"{mode}_fishing_scores.csv",index=False)
        print(perf.round(5).to_string(index=False),flush=True)
    else:print("test",results.ne(original,axis=0).sum().to_dict(),flush=True)


if __name__=="__main__":
    x,y=read_fleet()
    for mode in MODES:run(x,y,mode)
