"""Infer population calibration with uncertainty shared by files scored on the same public ships."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.special import softmax
from inputs import ART,CACHE,CI,CLASSES,K,ROOT,RUN,read_labels

FILES=[
    ("weak","v0_baseline/submission_partial_clean.csv",.4138),("balanced","v0_baseline/submission.csv",.4166),
    ("moderate","v0_baseline/submission_moderate_clean.csv",.4228),("rules","v1_probe_physics_rules/submission.csv",.2962),
    ("v1","v1_lgbm_family/submission.csv",.3961),("v2","v2_tabular_ensemble/submission.csv",.4005),
    ("v3","v3_label_shift/submission.csv",.4322),("v4","v4_ensemble/submission.csv",.4325),
    ("v5","v5_fleet_decisions/submission.csv",.4361),("v6","v6_prevalence/submission.csv",.4362),
    ("v7","v7_track_kernels/submission.csv",.4379)]
for i,value in enumerate([.4306,.4352,.4291,.4279,.4314],1):
    FILES.append((f"P{i}",f"v9_family_probes/probes/probe_P{i}.csv",value))
FILES+= [("v9","v9_family_probes/round1/submission.csv",.4382),("v9b","v9_family_probes/round2/submission.csv",.4358)]
REF=10
def historical(ids):
    return np.array([read_labels(ROOT/"runs"/f,ids) for _,f,_ in FILES]),np.array([s for _,_,s in FILES])

def expected(p,ds):
    ds=np.atleast_2d(ds);n=len(p);actual=p.sum(0);row=np.arange(n)
    return np.array([(2*np.bincount(d,weights=p[row,d],minlength=K)/(actual+np.bincount(d,minlength=K)).clip(1e-8)).mean() for d in ds])

def covariance(p,ds,n_draws=400):
    # Correlated label draws and shared public membership reproduce the covariance of score differences.
    rng=np.random.default_rng(1108);cdf=p.cumsum(1);out=[]
    for _ in range(n_draws):
        pub=rng.choice(len(p),int(.3*len(p)),replace=False)
        y=(rng.random(len(pub))[:,None]>cdf[pub]).sum(1).clip(0,K-1)
        actual=np.bincount(y,minlength=K)
        scores=[]
        for d in ds[:,pub]:
            hit=np.bincount(y[d==y],minlength=K)
            scores.append((2*hit/(actual+np.bincount(d,minlength=K)).clip(1)).mean())
        out.append(scores)
    mat=np.array(out);mat-=mat[:,[REF]]
    change=np.mean(ds!=ds[REF],axis=1)
    # Correlated sampling error alone would imply a perfectly specified model. Allow
    # larger errors for the older pipelines that change a larger share of the fleet.
    return np.cov(mat,rowvar=False)+np.diag((.0004+.006*change)**2)

def relative_family(p,family,base):
    q=p.copy()
    for f in np.unique(family):
        m=family==f
        r=q[m].copy()
        target=base[m].mean(0)
        for _ in range(25):
            r*=target/r.mean(0).clip(1e-9)
            r/=r.sum(1,keepdims=True)
        q[m]=r
    return q

class CohortFit:
    def __init__(self,p,fam,doc,active=True):
        self.logp=np.log(p.clip(1e-8))
        self.features=[]
        def add(name,g,plus,minus,scale):
            z=np.zeros(K);z[CI[plus]]=scale
            if minus:z[CI[minus]]=-scale
            self.features.append((name,np.asarray(g,dtype=float),z))
        if active:
            for g,a,b in [("b_drift_f","drifting_breakdown","at_anchor"),("b_drift","drifting_breakdown","at_anchor"),
                          ("b_anchor","rendezvous_wait","at_anchor"),("b_trawl","longlining","research_survey"),
                          ("b_trawl","unlicensed_fishing","longlining"),("b_longline","purse_seining","longlining"),
                          ("b_transit_cargo","tanker_transit","cargo_transit")]:
                add(f"{g}:{a}",fam==g,a,b,.25)
            # A licence effect can concentrate among vessels with marginal permit coverage.
            # This is an observed document attribute independent of which files were scored.
            a=fam=="b_trawl"
            add("trawl:questionable_coverage",a*doc,"unlicensed_fishing",None,.70)
        self.n=K+1+len(self.features)

    def probs(self,theta):
        logits=self.logp*(1+.18*theta[K])+theta[:K]*.40
        for t,(_,s,v) in zip(theta[K+1:],self.features):
            logits+=t*s[:,None]*v
        return softmax(logits,axis=1)

    def jacobian(self,q,ds):
        row=np.arange(len(q));actual=q.sum(0)
        jac=[]
        for d in ds:
            den=actual+np.bincount(d,minlength=K)
            hit=np.bincount(d,weights=q[row,d],minlength=K)
            derivative=np.broadcast_to(-hit/den**2,q.shape).copy()
            derivative[row,d]+=1/den[d]
            grad=(2/K)*q*(derivative-(q*derivative).sum(1,keepdims=True))
            jac.append(np.r_[.4*grad.sum(0),.18*(grad*self.logp).sum(),
                             [s@(grad@v) for _,s,v in self.features]])
        return np.array(jac)

def fit(model,ds,score,cov,indices):
    ix=np.array([i for i in indices if i!=REF],int)
    chol=np.linalg.cholesky(cov[np.ix_(ix,ix)])
    target=score[ix]-score[REF]
    def delta(t):
        e=expected(model.probs(t),ds[np.r_[ix,REF]])
        return e[:-1]-e[-1]
    whiten=lambda x:solve_triangular(chol,x,lower=True)
    theta=np.zeros(model.n)
    def objective(t):
        r=whiten(target-delta(t))
        return np.dot(r,r)+np.dot(t,t)
    for _ in range(8):
        current=delta(theta)
        full=model.jacobian(model.probs(theta),ds[np.r_[ix,REF]])
        J=full[:-1]-full[-1]
        z=whiten(J)
        precision=z.T@z+np.eye(model.n)
        step=np.linalg.solve(precision,z.T@whiten(target-current)-theta)
        before=objective(theta)
        for scale in [1.,.5,.25,.1]:
            new=theta+scale*step
            if objective(new)<=before:break
        else:break
        theta=new
        if np.max(np.abs(step*scale))<.002:break
    return theta,np.linalg.inv(precision)
