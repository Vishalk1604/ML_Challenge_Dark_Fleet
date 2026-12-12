"""Choose changes that improve expected macro-F1 across calibrated population scenarios."""
import numpy as np
import pandas as pd
from inputs import ART,CACHE,CI,CLASSES,K,LOCK,MODES,ROOT,RUN,load_data,scores
from mix_model import expected

def optimize(models,base,family,protect,fee,robust):
    n=len(base);r=np.arange(n);old=base.copy()
    possible=np.zeros((n,K),bool)
    for g in np.unique(family):
        if g in LOCK:continue
        m=family==g
        counts=np.bincount(base[m],minlength=K)
        possible[np.ix_(np.flatnonzero(m),np.flatnonzero(counts>=2))]=True
    # The scored second round directly cautions against expanding unlicensed predictions
    # throughout the common trawl fleet. Keep membership of that class fixed here.
    possible[family=="b_trawl",CI["unlicensed_fishing"]]=False
    possible[:,[CI[c] for c in ["identity_swap","gps_spoofing","rescue_assist"]]]=False
    possible[protect]=False
    possible[r,base]=True
    active=np.flatnonzero(possible.sum(axis=1)>1)
    p=np.stack(models)
    denom=p.sum(1)+np.bincount(base,minlength=K)
    hit=np.array([np.bincount(base,weights=q[r,base],minlength=K) for q in p])
    rng=np.random.default_rng(1102)
    # Small batches update the class totals throughout the decision pass.
    for _ in range(20):
        moves=0
        for ix in np.array_split(rng.permutation(active),max(1,len(active)//16)):
            cur=old[ix]
            grad=n*(p[:,ix,:]-hit[:,None,:]/denom[:,None,:])/(denom[:,None,:]+1)
            grad[:,np.arange(len(ix)),base[ix]]+=fee
            relative=grad-np.take_along_axis(grad,cur[None,:,None],axis=2)
            value=(1-robust)*relative.mean(0)+robust*relative.min(0)
            new=np.where(possible[ix],value,-np.inf).argmax(1)
            use=(new!=cur)&(value[np.arange(len(ix)),new]>1e-5)
            rows=ix[use];a=cur[use];b=new[use]
            if len(rows):
                denom+=np.bincount(b,minlength=K)-np.bincount(a,minlength=K)
                for j,q in enumerate(p):
                    np.add.at(hit[j],a,-q[rows,a]);np.add.at(hit[j],b,q[rows,b])
                old[rows]=b;moves+=len(rows)
        if moves==0:break
    return old

def protections(q,base,v6,p4):
    return q.fam.isin(LOCK).to_numpy()|(base==CI["rescue_assist"])|((q.fam=="b_trawl").to_numpy()&(base==CI["unlicensed_fishing"]))

def projected_posterior(p,q,fit,pt,gt):
    # Transfer the Bay log-odds adjustment by cohort while retaining source-specific evidence.
    out=np.zeros_like(p)
    for g in np.unique(q):
        m=q==g;mt=gt==g
        factors=fit[mt].mean(0)/pt[mt].mean(0).clip(1e-8)
        z=p[m]*factors
        out[m]=z/z.sum(axis=1,keepdims=True)
    return out

def run():
    te,c,_,_,_,pte=load_data("test")
    fitted=np.load(CACHE/"posterior.npz")
    assert np.array_equal(fitted["ids"],te.index)
    names=["v4_mean","balanced_mean","v8_heavy_mean"]
    from ensemble import make_view
    for mode in MODES:
        q,c,y,v6,base,ps=load_data(mode);g=q.fam.to_numpy()
        post=[]
        for name in names:
            view=name.removesuffix("_mean")
            if mode=="test":post.append(fitted[name].astype(float))
            else:
                prior=make_view(view,ps,g)
                pt=make_view(view,pte,te.fam.to_numpy())
                post.append(projected_posterior(prior,g,fitted[name],pt,te.fam.to_numpy()))
        scenarios=post
        protected=protections(q,base,v6,ps["v4"])
        outputs={};records=[]
        for tag,fee,robust in [("wide",.02,.1),("consensus",.08,.7),("strict",.22,1)]:
            d=optimize(scenarios,base,g,protected,fee,robust)
            outputs[tag]=d
            row={"mode":mode,"policy":tag,"changes":sum(d!=base)}
            for name,p in zip(names,scenarios):row[name]=float(np.diff(expected(p,[base,d]))[0])
            if y is not None:row.update(dict(zip(["source","prior","mixed","family"],(scores(y,d,c["weights"])-scores(y,base,c["weights"])).mean(1))))
            records.append(row)
        pd.DataFrame(outputs,index=q.index).to_parquet(CACHE/f"{mode}_cohort.parquet")
        report=pd.DataFrame(records)
        report.to_csv(CACHE/f"{mode}_cohort_scores.csv",index=False)
        print(report.round(5).to_string(index=False),flush=True)

if __name__=="__main__":run()
