"""Nested selection of motion families for capacity-preserving pairwise re-ranking."""
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from fleet import ART,CACHE,MODES,SCENARIOS,base,scores
from swaps import ranks,exchange,apply,read

MARGIN=.6


def family_support(y,ref,pred,weights,mask):
    if np.sum(mask & (pred!=ref))<20:return False
    # Re-score the entire represented fleet so rare classes retain their macro-F1 weight.
    action=np.where(mask,pred,ref)
    delta=(scores(y,action,weights)-scores(y,ref,weights)).mean(1)
    return min(delta[0],delta[1])>0


def fit_inner(train,old,y,folds,outer):
    fit_pool=(folds!=outer)
    _,groups,physical,expert=train
    proposals=[]
    for group in np.unique(groups):
        if not group.startswith("b_"):continue
        u=np.flatnonzero(groups==group)
        usable=fit_pool[u]
        classes,counts=np.unique(old[u][usable],return_counts=True)
        mz=np.nan_to_num(ranks(physical.iloc[u]))
        for a,b in combinations(classes[counts>=10],2):
            pa=np.nan_to_num(ranks(np.log(expert[u,a]/expert[u,b])))
            z=np.column_stack([pa,mz])
            yy=y[u]
            for inner in np.unique(folds[u][usable]):
                fit=usable & (folds[u]!=inner) & np.isin(yy,[a,b])
                if min((yy[fit]==a).sum(),(yy[fit]==b).sum())<25:continue
                model=LogisticRegression(C=.02,class_weight="balanced",max_iter=80).fit(z[fit],yy[fit]==a)
                inner_rows=np.flatnonzero(usable & (folds[u]==inner))
                for strength,i,j in exchange(model.decision_function(z),old[u],inner_rows,a,b,MARGIN):
                    proposals.append((strength,u[i],u[j]))
    return apply(proposals,old)


def test_decisions(ids,old,gates,inference):
    index=pd.Index(ids)
    proposals=[]
    for (family,a,b),frame in inference.groupby(["family","a","b"],sort=False):
        if family not in gates:continue
        ix=index.get_indexer(frame.id)
        if np.any(ix<0) or len(set(ix))!=len(ix):raise ValueError("Invalid inference ship IDs")
        for strength,i,j in exchange(frame.score.to_numpy(),old[ix],np.arange(len(ix)),a,b,MARGIN):
            proposals.append((strength,ix[i],ix[j]))
    return apply(proposals,old)


def run():
    train=read("train")
    y=np.load(ART/"y_train.npy")
    groups=train[1]
    all_gates=[]
    for mode in MODES[:2]:
        c,b=base(mode);w=c["weights"];folds=c["fold"]
        swap=pd.read_parquet(CACHE/f"{mode}_swaps.parquet")["physical_0.6"].to_numpy()
        pred=b.copy();results=[]
        for outer in range(5):
            tr=folds!=outer
            inner=fit_inner(train,b,y,folds,outer)
            for g in np.unique(groups):
                select=family_support(y[tr],b[tr],inner[tr],w[tr],groups[tr]==g)
                if select:
                    take=(~tr)&(groups==g)
                    pred[take]=swap[take]
                    results.append({"outer":outer,"family":g})
        gates={g for g in np.unique(groups) if family_support(y,b,swap,w,groups==g)}
        print(mode,"full gates",sorted(gates),flush=True)
        print(mode,"nested changes",int((pred!=b).sum()),np.round((scores(y,pred,w)-scores(y,b,w)).mean(1),5),flush=True)
        pd.DataFrame(results,columns=["outer","family"]).to_csv(CACHE/f"{mode}_swap_gate_folds.csv",index=False)
        pd.DataFrame({"version":pred},index=c["ids"]).to_parquet(CACHE/f"{mode}_swap_nested.parquet")
        all_gates.append(gates)
    gates=sorted(set.intersection(*all_gates))
    pd.DataFrame({"family":gates}).to_csv(CACHE/"swap_gate.csv",index=False)
    c,b=base("test")
    pred=test_decisions(c["ids"],b,gates,pd.read_parquet(CACHE/"swap_inference.parquet"))
    raw=pd.read_parquet(CACHE/"test_swaps.parquet")["physical_0.6"].to_numpy()
    fam=pd.read_parquet(ART/"families_v3.parquet").loc[c["ids"]].fam
    assert np.array_equal(pred,np.where(fam.isin(gates),raw,b))
    print("test gated swaps",int((pred!=b).sum()),flush=True)


if __name__=="__main__":run()
