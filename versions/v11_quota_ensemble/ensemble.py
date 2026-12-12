"""Retrospective forecast checks and aggregate calibration of three independent probability views."""
import numpy as np
import pandas as pd
from inputs import ART,CACHE,CI,ROOT,RUN,load_data
from mix_model import FILES,REF,CohortFit,covariance,expected,fit,historical,relative_family

def make_view(kind,ps,family):
    if kind=="v4":return ps["v4"].copy()
    partner=relative_family(ps["hybrid"],family,ps["v4"])
    if kind=="balanced":return .65*ps["v4"]+.35*partner
    return .35*ps["v4"]+.65*partner

def evidence(q,p):
    # Rank across trawl-like ships. Combining posterior and document support lets the
    # model distinguish a concentrated licence signal from a shift across the whole fleet.
    m=q.fam.eq("b_trawl")
    lic=(1-q.licv_all_ok.fillna(.5)).clip(0,1)
    risk=pd.Series(p[:,CI["unlicensed_fishing"]],index=q.index)
    strength=.8*risk[m].rank(pct=True)+.2*lic[m].rank(pct=True)
    out=np.zeros(len(q))
    out[m]=np.clip((strength-.60)*4,0,1)
    return out

def run():
    q,_,_,_,_,ps=load_data("test")
    ds,obs=historical(q.index)
    cov=covariance(ps["v4"],ds)
    group=q.fam.to_numpy();rows=[];posterior={};parameter=[]
    for kind in ["v4","balanced","v8_heavy"]:
        p=make_view(kind,ps,group)
        model=CohortFit(p,group,evidence(q,p))
        # Historical forward checks never include the evaluated score. Related submissions
        # are evaluated as a batch when they became available together.
        for name,train,hold in [
            ("first_probes",list(range(11)),[11,12,13]),
            ("round_one",list(range(14)),[16]),
            ("second_probes",list(range(14))+[16],[14,15]),
            ("round_two",list(range(17)),[17]),
            ("deployment",list(range(18)),[])]:
            theta,uncertainty=fit(model,ds,obs,cov,train)
            qp=model.probs(theta)
            if hold:
                val=expected(qp,ds[hold])-expected(qp,ds[REF])[0]
                for i,v in zip(hold,val):
                    rows.append(dict(view=kind,phase=name,file=FILES[i][0],forecast=obs[REF]+v,observed=obs[i],
                                     error=obs[REF]+v-obs[i]))
            else:
                posterior[kind]=qp.astype("float32")
                rng=np.random.default_rng(1109)
                # Integrate parameter uncertainty for the deployment posterior.
                acc=np.zeros_like(qp)
                for draw in rng.multivariate_normal(theta,uncertainty,size=48):acc+=model.probs(draw)
                posterior[kind+"_mean"]=(acc/48).astype("float32")
                names=[f"class_{k}" for k in range(18)]+["sharpness"]+[n for n,_,_ in model.features]
                parameter.extend(dict(view=kind,parameter=n,estimate=v,sd=s) for n,v,s in zip(names,theta,np.sqrt(np.diag(uncertainty))))
        print(kind,"done",flush=True)
    np.savez_compressed(CACHE/"posterior.npz",ids=q.index.to_numpy(dtype=str),**posterior)
    table=pd.DataFrame(rows)
    table.to_csv(RUN/"historical_forecasts.csv",index=False)
    pd.DataFrame(parameter).to_csv(CACHE/"parameters.csv",index=False)
    print(table.pivot(index="file",columns="view",values="forecast").round(4).to_string(),flush=True)

if __name__=="__main__":run()
