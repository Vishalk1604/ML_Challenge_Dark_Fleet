"""Compare hierarchical Bay prior adaptation and decisions that retain hidden-event mass."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from challenger import (ROOT, RESULT, SCENARIOS, K, CLASSES, CI, data, labels_for, fit_prior,
                        normalize, save, decide)
from evaluate import restricted_decide


def emission_families(x):
    """Split imprecise encounter families and combine very small low-evidence families."""
    f=x.fam.astype(str).copy()
    # Some archetypes cross a signature boundary because of a casual neighbour.
    paired=x.fam.isin(["f_pair","f_fuel","f_catch","f_sanction"]) | (x.old_speed_s>.7)
    catch=paired & x.old_draught_r.gt(0) & (x.old_trawl_permit.gt(0) | x.old_meet_partner.map(x.old_trawl_permit).gt(0))
    fuel=paired & x.old_draught_r.gt(0) & ~catch
    f.loc[x.fam.eq("f_pair")]="base_"+x.arch.astype(str)
    f.loc[catch]="physical_catch"
    f.loc[fuel]="physical_fuel"
    fishing=x.arch.isin(["trawl","longline","research","drift_f"]) | x.nav7.gt(.12)
    dark=fishing & x.old_gap_h.gt(4*3600) & x.old_nav7.lt(.435) & (x.old_jumpvec.gt(30) | (x.old_jumpvec.gt(12) & x.old_course_r1.lt(.98)))
    f.loc[dark | x.fam.eq("f_dark")]="silence_displacement"
    licence=fishing & (x.gear_mismatch.gt(0)|x.no_licence.gt(0)|x.old_sector_km_min.gt(5)|x.old_valid.eq(0))
    f.loc[licence & f.isin(["b_trawl","f_nolic","f_gear","b_longline"])]="permit_exception"
    return f.to_numpy()


def ratio_by_fold(x, y, folds, val_len, test):
    tr=x.split.eq("train").to_numpy()
    # Independently supplied unlabelled ships provide the target distribution.
    bay=x.split.eq("unlabelled").to_numpy()
    richer=emission_families(x)
    families=x.fam.to_numpy()
    ratios=np.ones((val_len,K))
    old=np.ones_like(ratios)
    for i in ([0] if test else range(5)):
        a=np.full(len(y),True) if test else folds!=i
        b=np.full(val_len,True) if test else folds==i
        w1=fit_prior(families[tr][a],y[a],families[bay],2000)
        w2=fit_prior(richer[tr][a],y[a],richer[bay],2000)
        # Geometric mean shrinks the result when the two views disagree.
        ratios[b]=np.sqrt(w1*w2)
        old[b]=w1
    return ratios,old


CONFIGS={
    "balanced_mass": (0, .0, 1.0, "all"),
    "prior_quarter": (.25, .0, .0, "all"),
    "prior_half": (.5, .0, .0, "all"),
    "prior_full": (1, .0, .0, "all"),
    "prior_common": (.65, .0, .0, "common"),
    "prior_with_mass": (.5, .0, 1.0, "all"),
    "prior_fish_expert": (.5, .45, .0, "all"),
    "prior_expert_mass": (.5, .45, 1.0, "all"),
}


def optimize(p, initial, eligible, weights, population):
    """Expected macro-F1 with separately estimated numbers of true positives possible in each class."""
    pred=initial.copy()
    den=population+np.bincount(pred,weights=weights,minlength=K)
    tp=np.bincount(pred,weights=weights*p[np.arange(len(pred)),pred],minlength=K)
    rng=np.random.default_rng(0)
    for _ in range(18):
        moved=0
        for i in rng.permutation(len(pred)):
            c=pred[i]
            wi=weights[i]
            den[c]-=wi
            tp[c]-=wi*p[i,c]
            gains=np.where(eligible[i],(p[i]-tp/den)/(den+wi),-np.inf)
            new=gains.argmax()
            if gains[new]<=gains[c]+1e-12:new=c
            den[new]+=wi
            tp[new]+=wi*p[i,new]
            pred[i]=new
            moved+=int(new!=c)
        if not moved:break
    return pred


def run(x,y,mode):
    test=mode=="test"
    cache=np.load(RESULT/f"{mode}_expert_scores.npz")
    raw,base=cache["raw"],cache["v4"]
    q=x.loc[cache["ids"]]
    initial=pd.read_parquet(RESULT/f"{mode}_decisions.parquet").v4.to_numpy()
    w=pd.DataFrame(cache["weights"],columns=SCENARIOS+["decision"])
    decision=w.decision.to_numpy()
    ratios,_=ratio_by_fold(x,y,cache["fold"],len(q),test)
    if test:pd.DataFrame({"label":CLASSES,"target_source_ratio":ratios[0]}).to_csv(RESULT/"target_priors.csv",index=False)
    allowed=np.ones(raw.shape,bool)
    for c,groups in {"identity_swap":["f_dims"],"gps_spoofing":["f_spoof","f_dims"],"rescue_assist":["f_tow","f_distress"]}.items():
        allowed[:,CI[c]]=q.fam.isin(groups)
    rows=[]; pred_frame={}
    common_names=["at_anchor","cargo_transit","tanker_transit","trawling","research_survey","purse_seining","longlining","rendezvous_wait","unlicensed_fishing","going_dark","mpa_fishing"]
    common_ids=[CI[c] for c in common_names]
    for name,(strength,special,mass,subset) in CONFIGS.items():
        r=ratios**strength
        r[:,CI["rescue_assist"]]=1
        if subset=="common":
            r[:,np.setdiff1d(np.arange(K),common_ids)]=1
        proposed=(1-special)*raw+special*cache["fish"]
        p=normalize(proposed*(base/np.maximum(raw,1e-12))*r)
        # Preserve rescue adaptation while restoring suppressed event probabilities for the population denominator.
        full=normalize(proposed*ratios**strength)
        total=decision@p
        for c in ["identity_swap","gps_spoofing","rescue_assist"]:
            k=CI[c]
            unobservable=~allowed[:,k]
            total[k]+=mass*np.sum(decision[unobservable]*np.maximum(0,full[unobservable,k]-p[unobservable,k]))
        pred=optimize(p,initial,allowed,decision,total)
        pred_frame[name]=pred
        if test:
            save(name,q.index,pred)
            print(name,"changed",np.sum(initial!=pred),flush=True)
        else:
            for sc in SCENARIOS:
                score=f1_score(y,pred,average="macro",sample_weight=w[sc],labels=np.arange(K))
                rows.append(dict(mode=mode,scenario=sc,model=name,macro=score,changed=np.sum(initial!=pred)))
    pd.DataFrame(pred_frame,index=q.index).to_parquet(RESULT/f"{mode}_prior_decisions.parquet")
    if not test:
        table=pd.DataFrame(rows)
        table.to_csv(RESULT/f"{mode}_prior_scores.csv",index=False)
        print(mode,table.pivot(index="model",columns="scenario",values="macro").round(5).to_string(),flush=True)


if __name__=="__main__":
    x=data()
    y=labels_for(x)
    for mode in ["time","latitude","test"]:run(x,y,mode)
