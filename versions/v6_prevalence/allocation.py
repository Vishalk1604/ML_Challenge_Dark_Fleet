"""Calibrate ambiguous families to the independent Bay fleet, then compare actions with v5."""
import numpy as np
import pandas as pd
from fleet import CACHE, CI, K, CLASSES, MODES, SCENARIOS, base, normalize, read_fleet, scores
from mixture import fingerprint, priors, tables

CONFIGS = {
    "no_shift": (2000,0.,.65,.02), "half_shift": (2000,.5,.65,.02),
    "full_shift": (2000,1.,.65,.02), "weak_shrinkage": (350,1.,.65,.02),
    "conservative": (2000,.65,.30,.055), "weak_conservative": (350,.7,.30,.055)
}
DENSE = {"b_drift","b_drift_f","b_anchor","b_trawl","trawl_permit_inactive","b_longline",
         "b_research","b_transit_cargo","b_transit_tanker","b_transit_other"}


def calibrate(p, target, strength):
    # Multiplicative fitting preserves the order of same-class odds between ships.
    r = normalize(np.power(p.clip(1e-6),strength))
    for _ in range(50):
        ratio = target/r.mean(axis=0).clip(1e-12)
        r = normalize(r*ratio)
        if np.max(abs(ratio-1))<1e-6:
            break
    return r


def solve(p,original,allowed,weights,penalty):
    ans=original.copy()
    possible=allowed.sum(1)>1
    den=weights@p+np.bincount(ans,weights=weights,minlength=K)
    tp=np.bincount(ans,weights=weights*p[np.arange(len(p)),ans],minlength=K)
    rng=np.random.default_rng(2401)
    active=np.flatnonzero(possible)
    unit_cost=penalty*K/(2*weights.sum())
    for step in range(22):
        moved=0
        for i in rng.permutation(active):
            old=ans[i]
            wi=weights[i]
            den[old]-=wi
            tp[old]-=wi*p[i,old]
            gain=(p[i]-tp/den.clip(1e-12))/(den+wi)
            gain[original[i]]+=unit_cost
            new=np.where(allowed[i],gain,-np.inf).argmax()
            if gain[new]<=gain[old]+1e-12:new=old
            moved+=int(new!=old)
            ans[i]=new
            den[new]+=wi
            tp[new]+=wi*p[i,new]
        if moved==0:break
    return ans


def run(mode,x,y):
    c,original=base(mode)
    query=x.loc[c["ids"]]
    test=mode=="test"
    folds=np.zeros(len(y),int) if test else c["fold"]
    g=fingerprint(query).to_numpy()
    names=list(CONFIGS)
    post={name:np.array(c["v4"],copy=True) for name in names}
    allowed=np.zeros((len(query),K),bool)
    allowed[np.arange(len(query)),original]=True
    weight=np.ones(len(query))
    diagnostics=[]
    for j in ([0] if test else range(5)):
        train=np.ones(len(y),bool) if test else folds!=j
        b=np.arange(len(query)) if test else np.flatnonzero(folds==j)
        cats,_,count,target=tables(x,y,train)
        ratio={pen:priors(count,target,pen) for pen in [350,2000]}
        if test:
            for pen,r in ratio.items():
                diagnostics.extend({"penalty":pen,"class":cls,"ratio":float(ri)} for cls,ri in zip(CLASSES,r))
        source=(count.sum(0)+1)/(count.sum()+K)
        for group in np.unique(g[b]):
            idx=b[g[b]==group]
            k=cats.get_loc(group)
            row=count[k]
            freq=(row+source*2)/(row.sum()+2)
            if not test:
                # Weight the held-out decision population by observed features only.
                weight[idx]=(target[k]+.5)/(target.sum()+.5*len(target))/((row.sum()+.5)/(count.sum()+.5*len(target)))
            for name,(pen,power,slope,_) in CONFIGS.items():
                mix=freq*ratio[pen]**power
                mix/=mix.sum()
                post[name][idx]=calibrate(c["v4"][idx],mix,slope)
            if group in DENSE:
                actions=(freq>.045)&(row>=8)
                actions[[CI["gps_spoofing"],CI["identity_swap"],CI["rescue_assist"]]]=False
                allowed[np.ix_(idx,np.flatnonzero(actions))]=True
    fixed=np.isin(original,[CI["gps_spoofing"],CI["identity_swap"],CI["rescue_assist"]])
    allowed[fixed]=False
    allowed[np.arange(len(query)),original]=True
    outputs={"v5":original}
    for name,(_,_,_,cost) in CONFIGS.items():
        outputs[name]=solve(post[name],original,allowed,weight,cost)
    # Save calibrated evidence for subsequent confidence and quota comparisons.
    np.savez_compressed(CACHE/f"{mode}_calibration.npz",ids=c["ids"],weights=weight,allowed=allowed,
                        **{n:post[n].astype("float32") for n in ["no_shift","half_shift","full_shift","weak_shrinkage"]})
    if diagnostics:pd.DataFrame(diagnostics).to_csv(CACHE/"prevalence_ratios.csv",index=False)
    out=pd.DataFrame(outputs,index=query.index)
    out.to_parquet(CACHE/f"{mode}_allocation.parquet")
    if not test:
        reference=scores(y,original,c["weights"]).mean(1)
        rows=[]
        for name in names:
            delta=scores(y,out[name].to_numpy(),c["weights"]).mean(1)-reference
            rows.append(dict(candidate=name,changes=int((out[name]!=original).sum()),**dict(zip(SCENARIOS,delta))))
        report=pd.DataFrame(rows)
        report.to_csv(CACHE/f"{mode}_allocation_scores.csv",index=False)
        print(mode,report.round(5).to_string(index=False),flush=True)
    else:
        print("test changes", out.ne(original,axis=0).sum().to_dict(),flush=True)


if __name__=="__main__":
    x,y=read_fleet()
    for mode in MODES:run(mode,x,y)
