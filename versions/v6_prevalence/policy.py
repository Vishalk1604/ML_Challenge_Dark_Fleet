"""Learn transferable changes to v5 by matching the target fleet's family and action mix."""
import numpy as np
import pandas as pd
from fleet import ROOT, CACHE, CI, K, MODES, SCENARIOS, base, scores, read_fleet
from mixture import fingerprint, tables, priors

MOVES = [
    ("f_distress","drifting_breakdown","rescue_assist"),
    ("b_drift_f","at_anchor","drifting_breakdown"),
    ("b_drift","at_anchor","drifting_breakdown"),
    ("b_anchor","at_anchor","rendezvous_wait"),
    ("b_transit_other","cargo_transit","tanker_transit"),
    ("b_trawl","longlining","research_survey"),
    ("b_trawl","research_survey","longlining"),
    ("b_longline","longlining","purse_seining"),
    ("b_longline","purse_seining","longlining"),
]
RATIOS=[.25,.5,.75,1.]
CONFIG={"matched":(.65,.35),"guarded":(.8,.75),"source_robust":(.25,.7)}


def rank_positions(p,mask,old,new):
    i=np.flatnonzero(mask)
    if len(i)==0:return i
    value=np.log(p[i,new].clip(1e-6))-np.log(p[i,old].clip(1e-6))
    return i[np.argsort(-value,kind="stable")]


def postweights(g,b,gt,bt,y,r):
    # Poststratify source records to the observed family AND v5 prediction counts.
    key=pd.Index(np.array([f"{f}|{v}" for f,v in zip(g,b)]))
    tk=pd.Series([f"{f}|{v}" for f,v in zip(gt,bt)]).value_counts()
    base=pd.Series(key).value_counts()
    # Avoid assigning huge importance to a source cell represented by a few rows.
    desired=(tk.reindex(base.index,fill_value=0)+8*base/len(b))/(len(bt)+8)
    class_w=r[y]
    group_weight=pd.Series(class_w).groupby(key).sum()
    return class_w*key.map(desired/group_weight).to_numpy(float)*len(b)


def fmean(tp,den):
    return (2*tp/den.clip(1e-12)).mean(axis=-1)


def fit_policy(x,y,s,sd,q,qd,tc,td,fit,label,mode,fold):
    tr=x.loc[s["ids"]];te=x.loc[tc["ids"]]
    g=tr.fam.to_numpy()[fit]; gt=te.fam.to_numpy()
    yy=y[fit];bb=sd[fit]
    cats,_,counts,target=tables(x,y,fit)
    ratio=priors(counts,target,2000)
    power,uncertainty=CONFIG[label]
    weights=postweights(g,bb,gt,td,yy,ratio**power)
    # Independent block perturbations estimate how sensitive a proposed action is to sample composition.
    block_key=tr.t0.to_numpy()[fit] if mode=="time" else tr.lat_med.to_numpy()[fit]
    block=pd.qcut(block_key,12,labels=False,duplicates="drop")
    rng=np.random.default_rng(589)
    multipliers=rng.multinomial(12,np.ones(12)/12,size=64)
    weights=np.vstack([weights,weights*multipliers[:,block]])
    tp=np.column_stack([weights[:,(bb==k)&(yy==k)].sum(1) for k in range(K)])
    den=np.column_stack([weights[:,bb==k].sum(1)+weights[:,yy==k].sum(1) for k in range(K)])
    possible=[]
    for group,oldname,newname in MOVES:
        old,new=CI[oldname],CI[newname]
        idx=rank_positions(s["v4"][fit],(g==group)&(bb==old),old,new)
        if len(idx)<22:continue
        best=None
        for fraction in RATIOS:
            rows=idx[:int(np.ceil(len(idx)*fraction))]
            if len(rows)<15:continue
            mass=weights[:,rows].sum(1)
            lose=weights[:,rows[yy[rows]==old]].sum(1)
            gain=weights[:,rows[yy[rows]==new]].sum(1)
            delta=(2*(tp[:,old]-lose)/(den[:,old]-mass).clip(1e-12)-2*tp[:,old]/den[:,old].clip(1e-12)
                  +2*(tp[:,new]+gain)/(den[:,new]+mass).clip(1e-12)-2*tp[:,new]/den[:,new].clip(1e-12))/K
            criterion=delta[0]-uncertainty*delta[1:].std()
            if best is None or criterion>best[0]:
                best=(criterion,delta[0],fraction)
        if best and best[0]>0:
            possible.append((best[0],best[1],group,old,new,best[2]))
    # Mutually reverse actions would trade away both sides of one fitted gain.
    accepted=[];seen=set()
    for benefit,delta,group,old,new,fraction in sorted(possible,reverse=True):
        pair=(group,min(old,new),max(old,new))
        if pair not in seen:
            seen.add(pair)
            accepted.append((group,old,new,fraction))
    return accepted


def apply(actions,families,prob,old):
    result=old.copy()
    for group,o,n,frac in actions:
        ix=rank_positions(prob,(families==group)&(old==o),o,n)
        result[ix[:int(np.ceil(len(ix)*frac))]]=n
    return result


def run(x,y,mode):
    c,b=base(mode);tc,td=base("test")
    test=mode=="test"
    q=x.loc[c["ids"]]
    views=["time","latitude"]
    outputs={"v5":b};rows=[]
    for config in CONFIG:
        proposals=[]
        for view in views:
            fit_scores,ref=base(view)
            d=b.copy()
            for j in ([0] if test else range(5)):
                fit=np.ones(len(y),bool) if test else c["fold"]!=j
                idx=np.arange(len(q)) if test else np.flatnonzero(c["fold"]==j)
                actions=fit_policy(x,y,fit_scores,ref,c,b,tc,td,fit,config,view,j)
                d[idx]=apply(actions,q.fam.to_numpy()[idx],c["v4"][idx],b[idx])
                rows.extend(dict(candidate=config,view=view,fold=j,family=g,original=o,new=n,fraction=f) for g,o,n,f in actions)
            proposals.append(d)
        outputs[config]=np.where(proposals[0]==proposals[1],proposals[0],b)
    pd.DataFrame(rows).to_csv(CACHE/f"{mode}_policy_rules.csv",index=False)
    out=pd.DataFrame(outputs,index=q.index)
    out.to_parquet(CACHE/f"{mode}_policy.parquet")
    if test:print("test changes",out.ne(b,axis=0).sum().to_dict(),flush=True)
    else:
        ref=scores(y,b,c["weights"]).mean(1)
        report=pd.DataFrame([dict(model=k,changes=int((v!=b).sum()),**dict(zip(SCENARIOS,scores(y,v,c["weights"]).mean(1)-ref))) for k,v in outputs.items()])
        report.to_csv(CACHE/f"{mode}_policy_scores.csv",index=False)
        print(mode,report.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    x,y=read_fleet()
    for mode in MODES:run(x,y,mode)
