"""Evaluate the same two-view action agreement used for the submitted-shaped predictions."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from challenger import RESULT, CI, K, SCENARIOS, data, labels_for, save
from action_support import inputs, keys, fold_policy
from rank_stack import apply_graph


def run(x,y,mode):
    c=np.load(RESULT/f"{mode}_expert_scores.npz")
    q=x.loc[c["ids"]]
    tr=x[x.split=="train"]
    initial,select,proposals=inputs(mode)
    fam_tr=keys(tr)
    fam_q=keys(q)
    test=mode=="test"
    readings=[]
    for source in ["time","latitude"]:
        train_inputs=inputs(source)
        cc=np.load(RESULT/f"{source}_expert_scores.npz")
        assert np.array_equal(cc["ids"],tr.index.to_numpy(dtype=str))
        weights=.55*cc["weights"][:,1]+.45*cc["weights"][:,2]
        d=initial.to_numpy(copy=True)
        for j in ([0] if test else range(5)):
            fit=np.ones(len(tr),bool) if test else c["fold"]!=j
            val=np.arange(len(q)) if test else np.flatnonzero(c["fold"]==j)
            res=fold_policy(train_inputs,(initial.iloc[val],select.iloc[val],proposals.iloc[val]),y,fit,
                            weights,fam_tr,fam_q[val],{"broad":12})
            d[val]=res["broad"]
        readings.append(d)
    base=initial.to_numpy()
    graph=pd.read_parquet(RESULT/f"{mode}_graph_evidence.parquet").loc[q.index]
    prior=pd.read_parquet(RESULT/f"{mode}_prior_decisions.parquet").prior_fish_expert.to_numpy()
    sel=select.to_numpy(copy=True)
    for event in ["catch_transshipment","fuel_transfer"]:
        weak=(sel==CI[event])&(sel!=base)&(q.old_draught_r==0).to_numpy()&(graph[event]<=.70).to_numpy()
        sel[weak]=base[weak]
    lock=np.isin(base,[CI["identity_swap"],CI["gps_spoofing"]])|np.isin(sel,[CI["identity_swap"],CI["gps_spoofing"]])
    sel[lock]=base[lock]
    agreement=np.where(readings[0]==readings[1],readings[0],base)
    agreement=apply_graph(c["v4"],agreement,graph,c["weights"][:,-1])
    d=np.where(agreement!=base,agreement,sel)
    strong=c["v4"][np.arange(len(base)),base]>.65
    weak=c["v4"][np.arange(len(base)),d]<.1
    reject=(strong&weak&(prior!=d))|lock
    d[reject]=base[reject]
    d=apply_graph(c["v4"],d,graph,c["weights"][:,-1])
    pd.DataFrame({"v4":base,"v5":d},index=q.index).to_parquet(RESULT/f"{mode}_final_decisions.parquet")
    if test:
        final=save("v5",q.index,d)
        assert final.equals(pd.read_csv(RESULT/"hybrid.csv"))
    else:
        records=[]
        for i,sc in enumerate(SCENARIOS):
            a,b=[f1_score(y,pred,labels=np.arange(K),average="macro",sample_weight=c["weights"][:,i]) for pred in [base,d]]
            records.append({"split":mode,"scenario":sc,"v4":a,"v5":b,"delta":b-a,"changed":np.sum(d!=base)})
        t=pd.DataFrame(records)
        t.to_csv(RESULT/f"{mode}_final_scores.csv",index=False)
        print(t.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    x=data()
    y=labels_for(x)
    for mode in ["time","latitude","test"]:run(x,y,mode)
