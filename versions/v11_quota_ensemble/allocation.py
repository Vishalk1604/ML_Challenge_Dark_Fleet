"""Maximum-utility assignment with exact v9 family-by-label counts and a cost for changes."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from inputs import ART,CACHE,CI,K,LOCK,MODES,SCENARIOS,load_data,scores

def fixed_counts(value,old):
    n,k=value.shape
    if k==2:
        margin=value[:,1]-value[:,0]
        order=np.argsort(-margin,kind="stable")
        d=np.zeros(n,int)
        d[order[:np.sum(old==1)]]=1
        return d
    # The transportation constraint matrix is totally unimodular; integer capacities
    # yield integral solutions. Drop one redundant column-total constraint.
    col=np.arange(n*k)
    ship=col//k
    label=col%k
    keep=label<k-1
    row=np.r_[ship,n+label[keep]]
    A=coo_matrix((np.ones(len(row)),(row,np.r_[col,col[keep]])),shape=(n+k-1,n*k)).tocsr()
    rhs=np.r_[np.ones(n),np.bincount(old,minlength=k)[:-1]]
    fit=linprog(-value.ravel(),A_eq=A,b_eq=rhs,bounds=(0,1),method="highs")
    if not fit.success:raise RuntimeError(fit.message)
    d=fit.x.reshape(n,k).argmax(1)
    if not np.array_equal(np.bincount(d,minlength=k),np.bincount(old,minlength=k)):raise ValueError("Fractional solution")
    return d

def allocate(g,old,p,penalty,protect,utility=None):
    d=old.copy()
    den=np.bincount(old,minlength=K)/len(old)+p.mean(0)
    u=p/den.clip(1e-6) if utility is None else utility
    for group in np.unique(g):
        if group in LOCK:continue
        ix=np.flatnonzero((g==group)&~protect)
        classes,inverse=np.unique(old[ix],return_inverse=True)
        if len(classes)<2:continue
        v=u[np.ix_(ix,classes)].copy()
        v[np.arange(len(ix)),inverse]+=penalty
        d[ix]=classes[fixed_counts(v,inverse)]
    return d

def run(mode):
    q,c,y,v6,b,ps=load_data(mode);g=q.fam.to_numpy()
    # V9b's large reduction concentrated in b_trawl. Keep the v9 unlicensed decisions protected.
    protect=(b==CI["rescue_assist"])|((g=="b_trawl")&(b==CI["unlicensed_fishing"]))
    options={"v4":ps["v4"],"hybrid":ps["hybrid"],"blend":.55*ps["v4"]+.45*ps["hybrid"],
             "pureblend":.55*ps["v4"]+.45*ps["pure"]}
    rows=[];outputs={}
    for name,p in options.items():
        for penalty in [.04,.16,.40]:
            key=f"{name}_{penalty:g}"
            d=allocate(g,b,p,penalty,protect)
            outputs[key]=d
            if y is not None:
                delta=(scores(y,d,c["weights"])-scores(y,b,c["weights"])).mean(1)
                rows.append(dict(policy=key,changed=int(sum(b!=d)),**dict(zip(SCENARIOS,delta))))
    frame=pd.DataFrame(outputs,index=q.index)
    frame.to_parquet(CACHE/f"{mode}_allocation.parquet")
    if rows:
        perf=pd.DataFrame(rows)
        perf.to_csv(CACHE/f"{mode}_allocation_scores.csv",index=False)
        print(mode,perf.round(5).to_string(index=False),flush=True)
    else:print(mode,frame.ne(b,axis=0).sum().to_dict(),flush=True)

if __name__=="__main__":
    for mode in MODES:run(mode)
