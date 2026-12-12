"""Assign vessels to fixed family label counts using multiclass marginal F1 utility."""
import numpy as np
import pandas as pd
from common import ART,CACHE,CI,K,MODES,SCENARIOS,anchor,ships,labels,scores
from decisions import LOCK

def exchange(utility,d,limit,margin):
    # A swap changes two correct-class probabilities, with no change to either predicted denominator.
    labels,counts=np.unique(d,return_counts=True)
    pairs=[]
    for i,a in enumerate(labels):
        ia=np.flatnonzero(d==a)
        for b,n_b in zip(labels[i+1:],counts[i+1:]):
            ib=np.flatnonzero(d==b)
            delta=utility[:,a]-utility[:,b]
            size=max(1,int(min(len(ia),n_b)*limit))
            left=ia[np.argsort(delta[ia],kind="stable")[:size]]
            right=ib[np.argsort(-delta[ib],kind="stable")[:size]]
            gain=delta[right]-delta[left]
            pairs.extend((gain[j],left[j],right[j]) for j in np.flatnonzero(gain>margin))
    used=np.zeros(len(d),bool);new=d.copy()
    for _,i,j in sorted(pairs,reverse=True):
        if used[i] or used[j]:continue
        used[[i,j]]=True
        new[i],new[j]=d[j],d[i]
    return new

def run(mode):
    c,v5,base=anchor(mode);test=mode=="test";q=ships("test" if test else "train")
    tr=ships("train");y=labels(tr.index);cs,_,_=anchor("time" if test else mode)
    e=np.load(CACHE/f"{mode}_experts.npz");p=np.load(CACHE/f"{mode}_probabilities.npz")
    locked=q.fam.isin(LOCK).to_numpy()|(base==CI["rescue_assist"])
    groups=e["groups"]
    candidates={}
    for fold in ([-1] if test else range(5)):
        a=np.arange(len(y)) if test else np.flatnonzero(c["fold"]!=fold)
        v=np.arange(len(q)) if test else np.flatnonzero(c["fold"]==fold)
        ratio=np.bincount(y[a],weights=cs["weights"][a,1],minlength=K)/np.bincount(y[a],minlength=K).clip(1)
        # Source prevalence adjusted for class shift informs the relative value of correct rare assignments.
        true=np.bincount(y[a],weights=cs["weights"][a,1],minlength=K);true/=true.sum()
        den=true+np.bincount(base[v],minlength=K)/len(v)
        for group in np.unique(groups[v]):
            ids=v[(groups[v]==group)&~locked[v]]
            if len(np.unique(base[ids]))<2:continue
            for stage in ["calibration","family","sequence","document","physical","joint","operator"]:
                if stage in ["calibration","family"]:pr=p[stage][ids]
                else:pr=e[stage][ids]
                z=pr*ratio
                util=z/z.sum(1,keepdims=True)/den
                for rate,margin in [(.15,.03),(.35,.03),(.15,.25)]:
                    key=f"{stage}_{rate}_{margin}"
                    if key not in candidates:candidates[key]=base.copy()
                    candidates[key][ids]=exchange(util,base[ids],rate,margin)
    pd.DataFrame(candidates,index=q.index).to_parquet(CACHE/f"{mode}_matching.parquet")
    if not test:
        report=pd.DataFrame([dict(model=k,changed=int(sum(d!=base)),**dict(zip(SCENARIOS,(scores(y,d,c["weights"])-scores(y,base,c["weights"])).mean(1)))) for k,d in candidates.items()])
        report.to_csv(CACHE/f"{mode}_matching_metrics.csv",index=False)
        print(mode,report.sort_values("prior",ascending=False).head(12).round(5).to_string(index=False),flush=True)
    else:print("test",len(candidates),"matching variants",flush=True)

if __name__=="__main__":
    for mode in MODES:run(mode)
