"""Cross-fit a decision policy on recurrent changes between the two classification pipelines."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from challenger import RESULT, CI, CLASSES, K, SCENARIOS, data, labels_for, save
from rank_stack import apply_graph, family_groups


def inputs(mode):
    base=pd.read_parquet(RESULT/f"{mode}_decisions.parquet").v4
    rank=pd.read_parquet(RESULT/f"{mode}_rank_decisions.parquet")
    robust=pd.read_parquet(RESULT/f"{mode}_robust_decisions.parquet")
    prior=pd.read_parquet(RESULT/f"{mode}_prior_decisions.parquet")
    graph=pd.read_parquet(RESULT/f"{mode}_graph_decisions.parquet")
    # Remove weak edge-type overrides made by the first graph prototype.
    selective=robust.selective.where(graph.graph_v4==base,base)
    return base,selective,pd.concat([selective,robust.stable,prior.prior_fish_expert,rank.rank_light,rank.rank_medium],axis=1)


def keys(x):
    g=family_groups(x).astype(str)
    g=g.where(~g.isin(["f_tow","f_distress"]),"distress")
    return g.to_numpy()


def evidence(base,proposals,y,fit,weight,family):
    # Each unique candidate action enters a training ship at most once.
    choices=np.unique(proposals)
    counts={}
    for old in np.unique(base):
        for new in choices:
            if old==new:continue
            m=fit & (base==old) & (proposals==new).any(1)
            if not m.any():continue
            for fam in np.unique(family[m]):
                i=m & (family==fam)
                w=weight[i]
                counts[(old,new,fam)]=(w.sum(),w[y[i]==old].sum(),w[y[i]==new].sum(),int(i.sum()))
    return counts


def fold_policy(tr_inputs,query_inputs,y,fit,w_train,train_fam,query_fam,versions):
    base,_,tr_prop=tr_inputs
    b,select,prop=query_inputs
    base=np.asarray(base); tr_prop=np.asarray(tr_prop)
    b=np.asarray(b); select=np.asarray(select); prop=np.asarray(prop)
    sw=w_train[fit]
    scale=sw.mean()
    sw=sw/scale
    weights=w_train/scale
    actual=np.bincount(y[fit],weights=sw,minlength=K)
    predicted=np.bincount(base[fit],weights=sw,minlength=K)
    tp=np.bincount(y[fit],weights=sw*(y[fit]==base[fit]),minlength=K)
    den=(actual+predicted)/sw.sum()
    offset=tp/np.maximum(actual+predicted,1)
    table=evidence(base,tr_prop,y,fit,weights,train_fam)
    result={}
    for name,minimum in versions.items():
        out=b.copy()
        for i in np.flatnonzero((prop!=b[:,None]).any(1)):
            old=b[i]
            best=0
            for new in np.unique(prop[i]):
                if old==new:continue
                entry=table.get((old,new,query_fam[i]))
                if entry is None:continue
                total,a,c,count=entry
                if count<minimum:continue
                # Compare local precision/recall contributions at the operating point of the submitted model.
                samples=((c/total-offset[new])/den[new]-(a/total-offset[old])/den[old])
                variance=(c/den[new]**2+a/den[old]**2)/max(total**2,1)
                # More evidence is required for moves lacking posterior consensus.
                votes=(prop[i]==new).sum()
                se=(.30 if select[i]==new or votes>=3 else .65)*np.sqrt(variance)
                utility=samples-se
                if utility>best:
                    best=utility
                    out[i]=new
        result[name]=out
    return result


def run(x,y,mode):
    test=mode=="test"
    cache=np.load(RESULT/f"{mode}_expert_scores.npz")
    q=x.loc[cache["ids"]]
    init,sel,props=inputs(mode)
    versions={"supported":24,"broad_support":12}
    estimates={name:[] for name in versions}
    # Independent policy fits on the time and latitude probability caches for deployment.
    for source in (["time","latitude"] if test else [mode]):
        tr=inputs(source)
        cc=np.load(RESULT/f"{source}_expert_scores.npz")
        fw=cc["weights"]
        fold=cc["fold"]
        fam=keys(x.loc[tr[0].index])
        pred={name:init.to_numpy().copy() for name in versions}
        for j in ([0] if test else range(5)):
            fit=np.ones(len(y),bool) if test else fold!=j
            val=np.arange(len(q)) if test else np.flatnonzero(fold==j)
            rr=fold_policy(tr,(init.iloc[val],sel.iloc[val],props.iloc[val]),y,fit,
                           .55*fw[:,1]+.45*fw[:,2],fam,keys(q)[val],versions)
            for name in versions:pred[name][val]=rr[name]
        for name in versions:estimates[name].append(pred[name])
    ev=pd.read_parquet(RESULT/f"{mode}_graph_evidence.parquet").loc[q.index]
    preds={};rows=[]
    for name,ensem in estimates.items():
        start=ensem[0]
        if len(ensem)>1:start=np.where(ensem[0]==ensem[1],ensem[0],init)
        # A corroborated physical event can still update a ship with few historical transitions.
        d=apply_graph(cache["v4"],start,ev,cache["weights"][:,-1])
        preds[name]=d
        if test:
            save(name,q.index,d)
            print(name,"changed",np.sum(d!=init),flush=True)
        else:
            for i,sc in enumerate(SCENARIOS):
                rows.append(dict(mode=mode,model=name,scenario=sc,macro=f1_score(y,d,average="macro",sample_weight=cache["weights"][:,i],labels=np.arange(K)),changed=int(np.sum(d!=init))))
    pd.DataFrame(preds,index=q.index).to_parquet(RESULT/f"{mode}_support_decisions.parquet")
    if not test:
        out=pd.DataFrame(rows)
        out.to_csv(RESULT/f"{mode}_support_scores.csv",index=False)
        print(mode,out.pivot(index="model",columns="scenario",values="macro").round(5).to_string(),flush=True)


if __name__=="__main__":
    x=data()
    y=labels_for(x)
    for mode in ["time","latitude","test"]:run(x,y,mode)
