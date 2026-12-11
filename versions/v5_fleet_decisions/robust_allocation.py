"""Allocate labels by expected macro-F1 averaged over competing target posteriors."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from challenger import RESULT, SCENARIOS, CI, K, data, labels_for, normalize, save
from prior_experiments import ratio_by_fold
from evaluate import restricted_decide


def multiple_decide(distributions, totals, initial, choices, w, penalty):
    """Coordinate ascent with a penalty for departing from the submitted baseline."""
    q=np.asarray(distributions)
    scenarios=len(q)
    n=len(initial)
    pred=initial.copy()
    den=np.asarray(totals)+np.bincount(pred,weights=w,minlength=K)
    case=np.arange(n)
    hit=np.stack([np.bincount(pred,weights=w*p[case,pred],minlength=K) for p in q])
    mask=np.zeros((n,K),bool)
    for candidate in choices:
        mask[case,candidate]=True
    uncertain=np.flatnonzero(mask.sum(1)>1)
    rng=np.random.default_rng(641)
    for _ in range(30):
        moved=0
        for i in rng.permutation(uncertain):
            c=pred[i]
            den[:,c]-=w[i]
            hit[:,c]-=w[i]*q[:,i,c]
            gain=((q[:,i]-hit/den)/(den+w[i])).mean(axis=0)
            # Express cost on the macro-F1 scale, per share of the fleet changed.
            gain[initial[i]]+=penalty*K/(2*w.sum())
            new=np.where(mask[i],gain,-np.inf).argmax()
            if gain[new]<=gain[c]+1e-12:new=c
            den[:,new]+=w[i]
            hit[:,new]+=w[i]*q[:,i,new]
            pred[i]=new
            moved+=int(c!=new)
        if not moved:break
    return pred


def run(x,y,mode):
    test=mode=="test"
    cache=np.load(RESULT/f"{mode}_expert_scores.npz")
    latent=np.load(RESULT/f"{mode}_latent.npz")
    raw,base=cache["raw"],cache["v4"]
    q=x.loc[cache["ids"]]
    w=pd.DataFrame(cache["weights"],columns=SCENARIOS+["decision"])
    decision=w.decision.to_numpy()
    ratios,_=ratio_by_fold(x,y,cache["fold"],len(q),test)
    rescue=CI["rescue_assist"]
    initial=pd.read_parquet(RESULT/f"{mode}_decisions.parquet").v4.to_numpy()
    prev=pd.read_parquet(RESULT/f"{mode}_prior_decisions.parquet")
    evidence=pd.read_parquet(RESULT/f"{mode}_graph_evidence.parquet").loc[q.index]
    expert=.55*raw+.45*cache["fish"]
    cases=[]; totals=[]
    for power,clean,restore in [(0,0,0),(.5,0,.5),(1,0,.8),(.5,.4,.3)]:
        p=(1-clean)*expert+clean*latent["clean"]
        r=(ratios if not clean else latent["ratio"])**power
        r[:,rescue]=1
        prob=normalize(p*(base/np.maximum(raw,1e-12))*r)
        total=decision@prob
        full=normalize(p*r)
        for name,allowed in {"gps_spoofing":["f_dims","f_spoof"],"identity_swap":["f_dims"],"rescue_assist":["f_distress","f_tow"]}.items():
            k=CI[name]
            outside=~q.fam.isin(allowed).to_numpy()
            total[k]+=restore*np.sum(decision[outside]*np.maximum(0,full[outside,k]-prob[outside,k]))
        cases.append(prob)
        totals.append(total)
    candidates=[initial,prev.prior_quarter,prev.prior_full,prev.prior_fish_expert,prev.prior_expert_mass,
                pd.read_parquet(RESULT/f"{mode}_latent_decisions.parquet").latent_light]
    candidates=[np.asarray(c) for c in candidates]
    preds={}; rows=[]
    # Apply graph messages only to the six or so changed physically well-supported vessels.
    for name,penalty in [("multi",0),("stable",.01),("selective",.025)]:
        choice=multiple_decide(cases,totals,initial,candidates,decision,penalty)
        active=evidence.confidence.to_numpy()>.70
        cols=[CI[c] for c in ["catch_transshipment","fuel_transfer","rescue_assist"]]
        event=evidence.iloc[:,:3].to_numpy()[active].argmax(axis=1)
        mix=.75*evidence.iloc[:,:3].to_numpy()[active].max(axis=1)
        updated=cases[1].copy()
        changed=updated[active]*(1-mix[:,None])
        changed[np.arange(len(mix)),np.array(cols)[event]]+=mix
        updated[active]=changed
        choice=restricted_decide(updated,choice,active,decision)
        preds[name]=choice
        if test:
            save(name,q.index,choice)
            print(name,"changes",np.sum(choice!=initial),flush=True)
        else:
            for sc in SCENARIOS:
                rows.append(dict(mode=mode,model=name,scenario=sc,macro=f1_score(y,choice,average="macro",sample_weight=w[sc],labels=np.arange(K)),changed=int((choice!=initial).sum())))
    pd.DataFrame(preds,index=q.index).to_parquet(RESULT/f"{mode}_robust_decisions.parquet")
    if not test:
        out=pd.DataFrame(rows)
        out.to_csv(RESULT/f"{mode}_robust_scores.csv",index=False)
        print(mode,out.pivot(index="model",columns="scenario",values="macro").round(5).to_string(),flush=True)


if __name__=="__main__":
    x=data()
    y=labels_for(x)
    for mode in ["time","latitude","test"]:run(x,y,mode)
