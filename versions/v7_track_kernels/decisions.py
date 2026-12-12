"""Joint multiclass calibration and fleet macro-F1 decisions with a measured cost for changing v5."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp
from common import ART,CACHE,CI,K,MODES,SCENARIOS,anchor,ships,labels,scores

MODELS=["lgb2","lgb3","et1","nn1","nn2"]
# A strong physical signature or an ordinary family determines which labels a decision can revisit.
LOCK=["f_dims","f_spoof","f_tow","f_distress"]
STAGES=["raw","calibration","family","sequence","documents","operator","joint"]
def raw(split):
    stem="oof" if split=="train" else "ptest"
    return np.mean([np.load(ART/f"{stem}_{name}.npy") for name in MODELS],axis=0).astype(float)

def fit_calibration(p,y):
    z=np.log(p.clip(1e-6))
    mu=z.mean(0)
    centered=z-mu
    penalty=np.full((K,K),160.)
    np.fill_diagonal(penalty,40.)
    def objective(params):
        m=params[:K*K].reshape(K,K)
        b=params[K*K:]
        logits=z+centered@m+b
        ll=(logsumexp(logits,axis=1)-logits[np.arange(len(y)),y]).sum()
        residual=softmax(logits,axis=1)
        residual[np.arange(len(y)),y]-=1
        loss=ll+.5*(penalty*m*m).sum()+.5*(b@b)*4
        grad=np.r_[(centered.T@residual+penalty*m).ravel(),residual.sum(0)+4*b]
        return loss,grad
    result=minimize(objective,np.zeros(K*K+K),jac=True,method="L-BFGS-B",options={"maxiter":180,"ftol":1e-8})
    if not np.isfinite(result.fun):raise ValueError("Unstable calibration fit")
    return mu,result.x[:K*K].reshape(K,K),result.x[K*K:]

def calibrated(model,p):
    center,coef,bias=model
    z=np.log(p.clip(1e-6))
    return softmax(z+(z-center)@coef+bias,axis=1)

def reference(y,b,w):
    true=np.bincount(y,weights=w,minlength=K)
    n=np.bincount(b,weights=w,minlength=K)
    hit=np.bincount(y,weights=w*(y==b),minlength=K)
    return true/w.sum(),n/w.sum(),hit/w.sum()

def proposals(p,ref,allowed,w,target,penalty):
    # Empirical reference confusion provides the gradient at the current operating point.
    # Updating small batches accounts for changes in class denominators and true positives.
    true,n,hit=target
    den=(true+n).copy()
    h=hit.copy()
    answer=ref.copy()
    w=w/w.sum()
    rng=np.random.default_rng(707)
    active=np.flatnonzero(allowed.sum(1)>1)
    sticky=penalty*K/2
    for step in range(10):
        moved=0
        arr=rng.permutation(active)
        for idx in np.array_split(arr,max(1,int(np.ceil(len(arr)/64)))):
            util=(p[idx]-h/den.clip(1e-6))/den.clip(1e-6)
            util[np.arange(len(idx)),ref[idx]]+=sticky
            new=np.where(allowed[idx],util,-np.inf).argmax(1)
            old=answer[idx]
            m=(new!=old)
            ii=idx[m];a=old[m];b=new[m]
            np.add.at(den,a,-w[ii]);np.add.at(den,b,w[ii])
            np.add.at(h,a,-w[ii]*p[ii,a]);np.add.at(h,b,w[ii]*p[ii,b])
            answer[ii]=b
            moved+=len(ii)
        if not moved:break
    return answer

def run(mode):
    test=mode=="test"
    c,v5,base=anchor(mode)
    ref_c,_,ref_b=anchor("time" if test else mode)
    tr=ships("train");q=ships("test") if test else tr
    assert np.array_equal(q.index,c["ids"]) and np.array_equal(tr.index,ref_c["ids"])
    y=labels(tr.index)
    psource=raw("train");pquery=raw("test") if test else psource
    q_e=np.load(CACHE/f"{mode}_experts.npz")
    assert np.array_equal(q_e["ids"],q.index)
    groups=q_e["groups"]
    gtrain=np.load(CACHE/"time_experts.npz")["groups"]
    outputs={stage:np.zeros_like(pquery) for stage in STAGES}
    empirical={};allowed=np.zeros_like(pquery,dtype=bool)
    for j in ([-1] if test else range(5)):
        a=np.arange(len(y)) if test else np.flatnonzero(c["fold"]!=j)
        v=np.arange(len(q)) if test else np.flatnonzero(c["fold"]==j)
        cal=fit_calibration(psource[a],y[a])
        cp=calibrated(cal,pquery[v])
        family=q_e["family"][v].clip(1e-8)
        w=ref_c["weights"][a,1]
        ratio=np.bincount(y[a],weights=w,minlength=K)/np.bincount(y[a],minlength=K).clip(1)
        # Shrink globalcalibration towards conditional family estimates, and add weak local evidence.
        families=softmax(.65*np.log(cp)+.35*np.log(family),axis=1)
        table={"raw":pquery[v],"calibration":cp,"family":families}
        for stage,name in [("sequence","sequence"),("documents","document"),("operator","operator"),("joint","joint")]:
            table[stage]=softmax(np.log(families)+.32*np.log(q_e[name][v].clip(1e-8)/family),axis=1)
        for name,values in table.items():outputs[name][v]=values
        for group in np.unique(groups[v]):
            vv=v[groups[v]==group]
            hist=np.bincount(y[a[gtrain[a]==group]],minlength=K)
            common=(hist>=3)&(hist/max(hist.sum(),1)>.025)
            common[[CI[k] for k in ["identity_swap","gps_spoofing","rescue_assist"]]]=False
            allowed[np.ix_(vv,np.flatnonzero(common))]=True
        empirical[j]=(ratio,reference(y[a],ref_b[a],w))
    locked=np.isin(q.fam,LOCK)|(base==CI["rescue_assist"])
    allowed[locked]=False
    allowed[np.arange(len(base)),base]=True
    np.savez_compressed(CACHE/f"{mode}_probabilities.npz",ids=c["ids"],**{k:v.astype("float32") for k,v in outputs.items()})
    result={};report=[]
    for stage in STAGES:
        for cost in [.04,.12]:
            name=f"{stage}_{cost:g}";d=base.copy()
            for j,(ratio,hist) in empirical.items():
                v=np.arange(len(q)) if test else np.flatnonzero(c["fold"]==j)
                p=outputs[stage][v]*ratio
                p/=p.sum(1,keepdims=True)
                # Query weights use only observable family membership.
                wq=np.ones(len(v)) if test else c["weights"][v,3]
                # Anchor predicted class mass to this fleet. Keep source-calibrated precisions.
                source_true,source_pred,source_hit=hist
                pred_mass=np.bincount(base[v],weights=wq,minlength=K)/wq.sum()
                target=((wq@p)/wq.sum(),pred_mass,pred_mass*source_hit/source_pred.clip(1e-6))
                d[v]=proposals(p,base[v],allowed[v],wq,target,cost)
            result[name]=d
            if not test:
                delta=(scores(y,d,c["weights"])-scores(y,base,c["weights"])).mean(1)
                report.append({"stage":stage,"cost":cost,"new_changes":sum(d!=base),"log_loss":-np.log(outputs[stage][np.arange(len(y)),y].clip(1e-8)).mean(),**dict(zip(SCENARIOS,delta))})
    pd.DataFrame(result,index=q.index).to_parquet(CACHE/f"{mode}_proposals.parquet")
    if not test:
        df=pd.DataFrame(report)
        df.to_csv(CACHE/f"{mode}_stage_metrics.csv",index=False)
        print(mode,df.round(5).to_string(index=False),flush=True)
    else:print(mode,{n:int(sum(d!=base)) for n,d in result.items()},flush=True)

if __name__=="__main__":
    for mode in MODES:run(mode)
