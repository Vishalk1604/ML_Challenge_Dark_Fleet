"""Combine recurrent fleet adjustments with conservative, physically supported event changes."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from challenger import CI, K, SCENARIOS, RESULT, data, labels_for, save
from rank_stack import apply_graph
from action_support import inputs


def run(x,y,mode):
    c=np.load(RESULT/f"{mode}_expert_scores.npz")
    q=x.loc[c["ids"]]
    base,sel,_=inputs(mode)
    base=base.to_numpy()
    sel=sel.to_numpy(copy=True)
    graph=pd.read_parquet(RESULT/f"{mode}_graph_evidence.parquet").loc[q.index]
    # Apply graph-specific calibration uniformly in source and target.
    # The global optimiser has little information for a new paired-event label on a pass-by.
    for name in ["catch_transshipment","fuel_transfer"]:
        new=(sel==CI[name]) & (sel!=base)
        physical=q.old_draught_r.gt(0).to_numpy() | graph[name].gt(.70).to_numpy()
        sel[new & ~physical]=base[new & ~physical]
    # The v4 jump detector was already validated on both rare discontinuity behaviours.
    frozen=(np.isin(base,[CI["identity_swap"],CI["gps_spoofing"]]) | np.isin(sel,[CI["identity_swap"],CI["gps_spoofing"]]))
    sel[frozen]=base[frozen]
    policy=pd.read_parquet(RESULT/f"{mode}_support_decisions.parquet")
    prior=pd.read_parquet(RESULT/f"{mode}_prior_decisions.parquet").prior_fish_expert.to_numpy()
    out={}; report=[]
    for name,recurrent in [("event_only",base),("hybrid",policy.broad_support.to_numpy()),("hybrid_strict",policy.supported.to_numpy())]:
        pred=np.where(recurrent!=base,recurrent,sel)
        # When an unobserved test class is already strongly predicted by v4, a different event needs corroboration.
        peak=c["v4"][np.arange(len(base)),base]
        weak=c["v4"][np.arange(len(base)),pred]
        reject=(peak>.65)&(weak<.10)&(prior!=pred)
        pred[reject|frozen]=base[reject|frozen]
        pred=apply_graph(c["v4"],pred,graph,c["weights"][:,-1])
        out[name]=pred
        if mode=="test":
            save(name,q.index,pred)
            print(name,"changed",int((pred!=base).sum()),flush=True)
        else:
            for i,sc in enumerate(SCENARIOS):
                report.append(dict(mode=mode,scenario=sc,model=name,macro=f1_score(y,pred,labels=np.arange(K),average="macro",sample_weight=c["weights"][:,i]),changed=int((pred!=base).sum())))
    pd.DataFrame(out,index=q.index).to_parquet(RESULT/f"{mode}_composed_decisions.parquet")
    if mode!="test":
        t=pd.DataFrame(report)
        t.to_csv(RESULT/f"{mode}_composed_scores.csv",index=False)
        print(mode,t.pivot(index="model",columns="scenario",values="macro").round(5).to_string(),flush=True)


if __name__=="__main__":
    x=data()
    y=labels_for(x)
    for mode in ["time","latitude","test"]:run(x,y,mode)
