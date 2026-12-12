"""Estimate the distressed-vessel mixture from visibly towed pairs and hidden pair reports."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from fleet import ROOT, CACHE, CI, K, CLASSES, MODES, SCENARIOS, base, read_fleet, scores

RESCUE=CI["rescue_assist"]
BREAKDOWN=CI["drifting_breakdown"]


def motion(x):
    cached=CACHE/"distress_motion.parquet"
    if cached.exists():return pd.read_parquet(cached)
    cols=["ship_id","ts","lat","lon","sog","cog","heading","nav_status","current_dir","current_speed","dist_shore_km","wind_speed"]
    records=[]
    for split in ["train","test","unlabelled"]:
        eligible=x.index[(x.split==split)&x.fam.isin(["f_tow","f_distress"])]
        p=pd.read_parquet(ROOT/"data"/f"{split}_pings.parquet",columns=cols)
        p=p[p.ship_id.isin(eligible)].drop_duplicates(["ship_id","ts"]).sort_values(["ship_id","ts"])
        for ship,d in p.groupby("ship_id",observed=True):
            speed=d.sog.to_numpy()
            signal=(d.nav_status.to_numpy()==2)
            ts=d.ts.to_numpy()
            age=(ts-ts[0])/(ts[-1]-ts[0])
            onset=np.flatnonzero(signal)
            row={"ship_id":ship,"onset":age[onset[0]] if len(onset) else 1,
                 "last_signal":age[onset[-1]] if len(onset) else 0,
                 "transitions":np.count_nonzero(np.diff(signal))/len(d),"distress_fraction":signal.mean()}
            for tag,mask in [("start",age<.2),("middle",(age>.35)&(age<.65)),("finish",age>.80),("distress",signal)]:
                if not mask.any():continue
                v=speed[mask]
                flow=d.current_speed.to_numpy()[mask]
                angle=np.deg2rad(d.cog.to_numpy()[mask]-d.current_dir.to_numpy()[mask])
                drift=np.sqrt(np.maximum(0,v*v+flow*flow-2*v*flow*np.cos(angle)))
                row[tag+"_speed"]=v.mean()
                row[tag+"_variability"]=v.std()
                row[tag+"_flow_residual"]=np.median(drift)
                row[tag+"_alignment"]=np.mean(np.cos(angle))
                row[tag+"_stopped"]=(v<1.5).mean()
            records.append(row)
    out=pd.DataFrame(records).set_index("ship_id")
    out.to_parquet(cached)
    return out


def positive_source(x,y):
    seq=pd.read_csv(ROOT/"data/train_labels.csv").set_index("ship_id")
    fam=x.fam.reindex(seq.index)
    previous=fam.shift(1);following=fam.shift(-1)
    matched=fam.eq(previous)|fam.eq(following)
    # On the source sequence, two adjacent distressed ships and a rescue report
    # give auxiliary event supervision. Test predictions never use row neighbours.
    rescue_report=seq.label.eq("rescue_assist")
    pair_positive=matched & (rescue_report | (fam.eq(previous)&rescue_report.shift(1,fill_value=False)) |
                             (fam.eq(following)&rescue_report.shift(-1,fill_value=False)))
    # Groups of two avoid one member's diagnosis training a model for its held-out partner.
    row=np.arange(len(seq))
    left=np.where(fam.eq(previous),row-1,row)
    right=np.where(fam.eq(following),row+1,row)
    tr=x.index[x.split=="train"]
    return pd.DataFrame({"positive":pair_positive,"left":seq.index[left],"right":seq.index[right]},index=seq.index).loc[tr]


def run(x,y,features,match,mode):
    c,original=base(mode)
    tr=x[x.split=="train"];q=x.loc[c["ids"]]
    test=mode=="test"
    ft=tr.fam.to_numpy()
    fq=q.fam.to_numpy()
    zz=features.reindex(x.index).join(x[["sog_std","nav7","partner_cnt","partner_own_sog","partner_sog","pt_nav2"]])
    z=zz.fillna(-1).to_numpy()
    tx=x.index.get_indexer(tr.index);qx=x.index.get_indexer(q.index)
    uq=x[x.split.eq("unlabelled")]
    records=[];conditional=np.zeros(len(q)); source_p=np.zeros(len(q));bay_values=np.zeros(len(q))
    for j in ([0] if test else range(5)):
        fit=np.ones(len(y),bool) if test else c["fold"]!=j
        val=np.arange(len(q)) if test else np.flatnonzero(c["fold"]==j)
        fit_by_id=pd.Series(fit,index=tr.index)
        isolated=fit & match.left.map(fit_by_id).to_numpy() & match.right.map(fit_by_id).to_numpy()
        a=np.flatnonzero(isolated & (ft=="f_distress"))
        trusted=match.positive.to_numpy()[a]
        rf=LogisticRegression(C=.035,max_iter=300)
        scaler=StandardScaler().fit(z[tx[a]])
        train_z=np.clip(scaler.transform(z[tx[a]]),-4,4)
        rf.fit(train_z,trusted.astype(int))
        b=val[fq[val]=="f_distress"]
        pred=rf.predict_proba(np.clip(scaler.transform(z[qx[b]]),-4,4))[:,1]
        conditional[b]=pred
        share=(trusted.sum()+1)/(len(trusted)+2)
        source_p[b]=share
        # Count independent event pairs. A Jeffreys correction moderates the tiny source tow count.
        hidden=(match.positive.to_numpy() & isolated & (ft=="f_distress")).sum()/2
        visible=(match.positive.to_numpy() & isolated & (ft=="f_tow")).sum()/2
        # Using isolated rows removes more paired positives than singletons. Count only
        # complete represented pair events for BOTH categories in the ratio.
        target_tows=uq.fam.eq("f_tow").sum()
        target_distress=uq.fam.eq("f_distress").sum()
        bay_prob=np.clip(target_tows*(hidden+.5)/(visible+.5)/target_distress,.05,.95)
        bay_values[b]=bay_prob
        records.append({"fold":j,"source_distressed":len(a),"hidden_pairs":hidden,"tow_pairs":visible,"source_rescue_share":share,"bay_rescue_share":bay_prob})
    pd.DataFrame(records).to_csv(CACHE/f"{mode}_rescue_prevalence.csv",index=False)
    dmask=fq=="f_distress"
    probabilities=c["v4"].copy()
    source_conditional=conditional[dmask]
    transfer=bay_values[dmask]
    ratio=source_conditional.clip(.01,.99)/(1-source_conditional.clip(.01,.99))
    s=source_p[dmask]
    relative=ratio/(s/(1-s))
    outputs={"v5":original.copy()}
    for name,slope in [("flat",0),("physical",.6)]:
        hidden=(transfer/(1-transfer))*relative**slope
        hidden=hidden/(1+hidden)
        p=probabilities.copy()
        share=(p[dmask,RESCUE]+p[dmask,BREAKDOWN]).clip(.75,1)
        p[dmask,RESCUE]=share*hidden
        p[dmask,BREAKDOWN]=share*(1-hidden)
        from allocation import solve
        allowed=np.zeros_like(p,dtype=bool)
        allowed[np.arange(len(q)),original]=True
        allowed[dmask,RESCUE]=True
        allowed[dmask,BREAKDOWN]=True
        for cost in [.00,.04]:
            key=f"rescue_{name}_{cost}"
            outputs[key]=solve(p,original,allowed,c["weights"][:,-1],cost)
    out=pd.DataFrame(outputs,index=q.index)
    out.to_parquet(CACHE/f"{mode}_rescue.parquet")
    if not test:
        m=dmask & np.isin(y,[RESCUE,BREAKDOWN])
        print(mode,"cross-fitted physical AUC",round(roc_auc_score(y[m]==RESCUE,conditional[m]),4),flush=True)
        ref=scores(y,original,c["weights"]).mean(1)
        report=pd.DataFrame([dict(model=k,changes=int((v!=original).sum()),**dict(zip(SCENARIOS,scores(y,v,c["weights"]).mean(1)-ref))) for k,v in outputs.items()])
        report.to_csv(CACHE/f"{mode}_rescue_scores.csv",index=False)
        print(report.round(5).to_string(index=False))
    else:print("test rescue changes",out.ne(original,axis=0).sum().to_dict())


if __name__=="__main__":
    x,y=read_fleet()
    features=motion(x)
    match=positive_source(x,y)
    for mode in MODES:run(x,y,features,match,mode)
