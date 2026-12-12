"""Fit conservative changes to the incumbent using the marginal macro-F1 of held-out cohorts."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from inputs import ART,CACHE,CI,CLASSES,K,LOCK,MODES,SCENARIOS,load_data,scores

# The five abundant ambiguous groups allow repeatable action estimates in blocked source data.
PAIRS={
    "b_trawl":[("longlining","research_survey")],
    "b_drift":[("at_anchor","drifting_breakdown")],
    "b_drift_f":[("at_anchor","drifting_breakdown")],
    "b_longline":[("purse_seining","longlining")],
    "b_anchor":[("at_anchor","rendezvous_wait")],
    "b_transit_other":[("cargo_transit","tanker_transit")],
}

def panel(q,b,ps):
    groups=q.fam.to_numpy();table={}
    for g,pairs in PAIRS.items():
        for a,z in pairs:
            for old,new in [(CI[a],CI[z]),(CI[z],CI[a])]:
                rows=np.flatnonzero((groups==g)&(b==old))
                if not len(rows):continue
                ranks=[]
                for name in ["v4","pure","hybrid"]:
                    p=ps[name]
                    odds=np.log(p[rows,new].clip(1e-8)/p[rows,old].clip(1e-8))
                    ranks.append((rankdata(odds)-.5)/len(rows))
                direction=np.zeros(len(q));direction[rows]=.45*ranks[0]+.275*(ranks[1]+ranks[2])
                table[g,old,new]=(rows,direction)
    return table

def strategy(q,c,y,b,ps,fit,query_q,query_b,query_ps,tune):
    train=panel(q,b,ps);query=panel(query_q,query_b,query_ps)
    # Reweight the training action cells to the observed Bay population. Limit
    # importance weights to keep sparsely represented cells from controlling a move.
    w=c["weights"][:,1].copy()
    ids=np.flatnonzero(fit)
    # The fitting population and its class denominators are independent of the query labels.
    sub=y[ids];old=b[ids];weight=w[ids]
    tt=np.bincount(sub,weights=weight,minlength=K)
    pp=np.bincount(old,weights=weight,minlength=K)
    hits=np.bincount(old,weights=weight*(sub==old),minlength=K)
    den=tt+pp
    pred=query_b.copy();accepted=[]
    for key,(rows,rank) in train.items():
        if key not in query:continue
        g,a,n=key
        cell=rows[fit[rows]]
        if len(cell)<65:continue
        ordered=cell[np.argsort(-rank[cell],kind="stable")]
        best=None
        # Approximate the sampling error of a net F1 change by resampling the
        # individual contributions to the two affected class numerators jointly.
        for frac in [.10,.25,.50]:
            chosen=ordered[:int(len(cell)*frac)]
            if len(chosen)<18:continue
            mass=w[chosen].sum();oldhits=w[chosen]*(y[chosen]==a);newhits=w[chosen]*(y[chosen]==n)
            delta=2/K*((hits[a]-oldhits.sum())/(den[a]-mass)-hits[a]/den[a]+
                       (hits[n]+newhits.sum())/(den[n]+mass)-hits[n]/den[n])
            contributions=2/K*(newhits/(den[n]+mass)-oldhits/(den[a]-mass))
            se=np.std(contributions,ddof=1)*np.sqrt(len(chosen))
            value=delta-tune*se
            if best is None or value>best[0]:best=(value,frac)
        if best and best[0]>0:
            ids2,rank2=query[key]
            use=ids2[np.argsort(-rank2[ids2],kind="stable")[:int(len(ids2)*best[1])]]
            pred[use]=n;accepted.append((g,CLASSES[a],CLASSES[n],best[1],len(use)))
    return pred,accepted

def run():
    source={m:load_data(m) for m in MODES[:2]}
    te,_,_,_,tb,tp=load_data("test")
    decisions={m:{} for m in MODES}
    records=[]
    for z in [.6,1.,1.6]:
        bay=[]
        for m,(q,c,y,_,b,ps) in source.items():
            pred=b.copy()
            for fold in range(5):
                fit=c["fold"]!=fold;idx=np.flatnonzero(~fit)
                v,_=strategy(q,c,y,b,ps,fit,q.iloc[idx],b[idx],{k:p[idx] for k,p in ps.items()},z)
                pred[idx]=v
            candidate,rules=strategy(q,c,y,b,ps,np.ones(len(q),bool),te,tb,tp,z)
            bay.append(candidate)
            records.extend(dict(split=m,z=z,family=f,original=a,proposed=n,frac=r,count=k) for f,a,n,r,k in rules)
            decisions[m][str(z)]=pred
            print(m,z,sum(pred!=b),np.round((scores(y,pred,c["weights"])-scores(y,b,c["weights"])).mean(1),5),flush=True)
        out=np.where(bay[0]==bay[1],bay[0],tb)
        decisions["test"][str(z)]=out
        print("test",z,sum(out!=tb),flush=True)
    for m,cols in decisions.items():
        index=te.index if m=="test" else source[m][0].index
        pd.DataFrame(cols,index=index).to_parquet(CACHE/f"{m}_actions.parquet")
    pd.DataFrame(records).to_csv(CACHE/"action_rules.csv",index=False)

if __name__=="__main__":run()
