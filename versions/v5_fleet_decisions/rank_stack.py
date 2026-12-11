"""Learn how much each pipeline can distinguish ships within a shared motion family."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtri, softmax
from scipy.stats import rankdata
from sklearn.metrics import f1_score
from challenger import ART, ARCHIVE, RESULT, MODELS, CI, CLASSES, K, SCENARIOS, data, labels_for, normalize, save
from prior_experiments import optimize, ratio_by_fold
from evaluate import restricted_decide


def rank_features(scores):
    # Conditional percentiles prevent a score offset in one sea from turning into an apparent behaviour.
    r=rankdata(scores,axis=0)
    return ndtri(np.clip((r-.5)/len(scores),.015,.985))


def stack_ranks(i,j,group,scores,y,query_start):
    rows=[]
    for family in np.unique(group[j]):
        a=i[group[i]==family]
        b=j[group[j]==family]
        if len(a)<65:
            continue
        obs=y[a]
        count=np.bincount(obs,minlength=K)
        prior=(count+.8*(np.bincount(y[i],minlength=K)+1)/(len(i)+K))/(len(a)+.8)
        # Source and target features are ranked in their respective unlabelled populations.
        a_z=rank_features(scores[a])
        if query_start:
            pool=np.flatnonzero((group==family)&(np.arange(len(group))>=query_start))
        else:
            pool=np.flatnonzero((group==family)&(np.arange(len(group))<len(y)))
        b_z=rank_features(scores[pool])[np.searchsorted(pool,b)]
        priorlog=np.log(prior)[None,:]
        onehot=np.eye(K)[obs]
        def objective(w):
            logit=priorlog+np.einsum("nkj,j->nk",a_z,w,optimize=False)
            p=softmax(logit,axis=1)
            reg=12.
            loss=-np.log(p[np.arange(len(a)),obs].clip(1e-20)).sum()+.5*reg*(w@w)
            grad=np.einsum("nk,nkj->j",p-onehot,a_z,optimize=False)+reg*w
            return loss,grad
        w=minimize(objective,np.zeros(scores.shape[-1]),jac=True,method="L-BFGS-B",
                   bounds=[(0,.9)]*scores.shape[-1],options={"maxiter":70}).x
        post=softmax(priorlog+np.einsum("nkj,j->nk",b_z,w,optimize=False),axis=1)
        rows.append((b,post,w,family))
    return rows


def make_scores(x,mode):
    tr=x[x.split.eq("train")].index
    te=x[x.split.eq("test")].index
    ids=tr.append(te)
    array=[]
    for name in MODELS:
        array.append(np.concatenate([np.load(ART/f"oof_{name}.npy"),np.load(ART/f"ptest_{name}.npy")]))
    for name in ["core","et","lgb"]:
        t=pd.read_parquet(ARCHIVE/"runs"/f"04_{name}.parquet")
        v=t if mode!="latitude" else pd.read_parquet(ARCHIVE/"runs"/f"07_lat_{name}.parquet")
        array.append(np.vstack([v.loc[tr,CLASSES],t.loc[te,CLASSES]]))
    t=pd.read_parquet(ARCHIVE/"runs/11_time_prob.parquet")
    v=t if mode!="latitude" else pd.read_parquet(ARCHIVE/"runs/11_latitude_prob.parquet")
    array.append(np.vstack([v.loc[tr,CLASSES],t.loc[te,CLASSES]]))
    return ids,np.stack(array,axis=2)


def family_groups(x):
    g=x.fam.astype(str).copy()
    incidental=g.eq("f_pair") & x.old_draught_r.eq(0) & x.old_speed_s.lt(.70)
    supported=x.arch.isin(["drift","trawl","research","anchor","longline"])
    g.loc[incidental&supported]="b_"+x.arch[incidental&supported].astype(str)
    uncertain=g.eq("b_trawl") & (x.old_sector_km_min.gt(5)|x.old_valid.eq(0))
    g.loc[uncertain]="questionable_permit"
    return g


def apply_graph(p,initial,evidence,w):
    # An edge can be certainly an encounter while its particular event type is ambiguous.
    # Require high probability for the proposed event type itself.
    probs=evidence[["catch_transshipment","fuel_transfer","rescue_assist"]].to_numpy()
    confidence=probs.max(1)
    active=confidence>.7
    cols=np.array([CI[c] for c in ["catch_transshipment","fuel_transfer","rescue_assist"]])
    target=cols[probs.argmax(1)]
    proposed=p.copy()
    frac=.75*confidence[active]
    rows=np.flatnonzero(active)
    proposed[active]*=(1-frac[:,None])
    proposed[rows,target[active]]+=frac
    opt=restricted_decide(proposed,initial,active,w)
    return np.where(active & (opt==target),opt,initial)


def run(x,y,mode):
    test=mode=="test"
    cache=np.load(RESULT/f"{mode}_expert_scores.npz")
    ids,scores=make_scores(x,mode)
    group=family_groups(x.loc[ids]).to_numpy()
    raw,base=cache["raw"],cache["v4"]
    q=x.loc[cache["ids"]]
    w=pd.DataFrame(cache["weights"],columns=SCENARIOS+["decision"])
    weight=w.decision.to_numpy()
    out=raw.copy()
    learned=[]
    fold=cache["fold"]
    n=len(y)
    for f in ([0] if test else range(5)):
        a=np.arange(n) if test else np.flatnonzero(fold!=f)
        b=np.arange(n,len(ids)) if test else np.flatnonzero(fold==f)
        for idx,pr,coef,fam in stack_ranks(a,b,group,scores,y,n if test else 0):
            out[idx-(n if test else 0)]=pr
            learned.append([f,fam,len(idx),*coef])
    pd.DataFrame(learned,columns=["fold","family","rows",*MODELS,"old_core","old_et","old_lgb","old_conditional"]).to_csv(RESULT/f"{mode}_rank_weights.csv",index=False)
    np.save(RESULT/f"{mode}_rank.npy",out)
    ratios,_=ratio_by_fold(x,y,fold,len(q),test)
    r=ratios**.5
    r[:,CI["rescue_assist"]]=1
    initial=pd.read_parquet(RESULT/f"{mode}_decisions.parquet").v4.to_numpy()
    graph=pd.read_parquet(RESULT/f"{mode}_graph_evidence.parquet").loc[q.index]
    allowed=np.ones(raw.shape,bool)
    for c,fs in {"identity_swap":["f_dims"],"gps_spoofing":["f_dims","f_spoof"],"rescue_assist":["f_tow","f_distress"]}.items():
        allowed[:,CI[c]]=q.fam.isin(fs)
    # In ambiguous families combine independently trained pipelines. Distinct signatures still use v4 and the physical expert.
    eligible=np.isin(group[ids.get_indexer(q.index)],["b_trawl","b_longline","b_drift","b_anchor","b_transit_tanker","b_transit_cargo","b_research","questionable_permit"])
    rows=[]; preds={}
    for tag,strength in [("light",.25),("medium",.55),("strong",.85)]:
        p=.55*raw+.45*cache["fish"]
        p[eligible]=(1-strength)*p[eligible]+strength*out[eligible]
        p=normalize(p*(base/np.maximum(raw,1e-12))*r)
        choice=optimize(p,initial,allowed,weight,weight@p)
        choice=apply_graph(p,choice,graph,weight)
        tag="rank_"+tag
        preds[tag]=choice
        if test:
            save(tag,q.index,choice)
            print(tag,"changed",int((choice!=initial).sum()),flush=True)
        else:
            for sc in SCENARIOS:
                rows.append(dict(mode=mode,model=tag,scenario=sc,macro=f1_score(y,choice,average="macro",sample_weight=w[sc],labels=np.arange(K)),changed=int((choice!=initial).sum())))
    pd.DataFrame(preds,index=q.index).to_parquet(RESULT/f"{mode}_rank_decisions.parquet")
    if not test:
        table=pd.DataFrame(rows)
        table.to_csv(RESULT/f"{mode}_rank_scores.csv",index=False)
        print(mode,table.pivot(index="model",columns="scenario",values="macro").round(5).to_string(),flush=True)


if __name__=="__main__":
    x=data()
    y=labels_for(x)
    for mode in ["time","latitude","test"]:run(x,y,mode)
