"""Estimate a behaviour mixture using observable event fingerprints in the two seas."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from fleet import CI, K


def fingerprint(x):
    # Remove incidental meetings from the base motion classification. A draught change
    # or distress signal keeps the evidence for a genuine paired event.
    h=x.fam.astype(str).copy()
    normal=h.eq("f_pair") & x.draught_changes.eq(0) & x.nav2_any.eq(0) & x.sog_std.lt(.8)
    motion="b_"+x.arch.astype(str)
    transit=x.arch.eq("transit")
    motion.loc[transit]="b_transit_"+x.loc[transit,"vessel_type"].where(x.loc[transit,"vessel_type"].isin(["cargo","tanker"]),"other").astype(str)
    h.loc[normal]=motion[normal]
    # Separate mixed fishing licences from evidence of genuine gear/region conflict.
    fishing=x.arch.isin(["trawl","drift_f","longline","purse","research"])
    ordinary=h.isin(["b_trawl","b_longline","f_gear","f_nolic","b_other"])
    dark=fishing & x.dt_max.gt(4*3600) & (x.gap_impl_kn*x.speed_fac.fillna(1)).gt(5.5)
    h.loc[ordinary & dark]="f_dark"
    h.loc[h.eq("b_trawl") & x.lic_valid_now_region.eq(0)]="trawl_permit_inactive"
    return h


def priors(count, target, penalty):
    # Penalized multinomial mixture likelihood. Shrink weakly identifiable combinations
    # of classes towards their source prevalence.
    source=(count.sum(0)+.5)/(count.sum()+K*.5)
    q=(target+.2)/(target.sum()+.2*len(target))
    marginal=(count.sum(1)+.1)/(count.sum()+.1*len(count))
    cond=(count+1.5*marginal[:,None])/(count.sum(0)+1.5)
    def objective(s):
        p=(cond@s).clip(1e-12)
        diff=s-source
        value=-(target.sum()*q)@np.log(p)+.5*penalty*np.sum(diff**2/source)
        grad=-(cond.T@(target.sum()*q/p))+penalty*diff/source
        return value,grad
    fit=minimize(objective,source,jac=True,method="SLSQP",constraints={"type":"eq","fun":lambda z:z.sum()-1,"jac":lambda z:np.ones_like(z)},
                 bounds=[(.0001,1)]*K,options={"maxiter":150,"ftol":1e-9})
    # SLSQP can return an infeasible late iterate on large objective scales. Use
    # the same constrained likelihood in per-observation units if that happens.
    if not fit.success or abs(fit.x.sum()-1)>.00001:
        def scaled(s):
            loss, grad=objective(s)
            return loss/target.sum(),grad/target.sum()
        fit=minimize(scaled,source,jac=True,method="SLSQP",constraints={"type":"eq","fun":lambda z:z.sum()-1,"jac":lambda z:np.ones_like(z)},bounds=[(.0001,1)]*K,options={"maxiter":300,"ftol":1e-12})
        if not fit.success:raise RuntimeError(fit.message)
    return fit.x/source


def tables(x,y,train_mask):
    ref=x.split.eq("train").to_numpy()
    bay=x.split.eq("unlabelled").to_numpy()
    group=fingerprint(x)
    cats=pd.Index(group.unique()).sort_values()
    code=cats.get_indexer(group)
    train=code[ref][train_mask]
    observed=y[train_mask]
    count=np.zeros((len(cats),K))
    np.add.at(count,(train,observed),1)
    target=np.bincount(code[bay],minlength=len(cats))
    return cats,code,count,target
