"""Re-rank pairs of labels within each family while preserving the v5 class counts."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from fleet import ART, ROOT, CACHE, CI, K, MODES, SCENARIOS, base, scores

METHODS = ["seeds", "stack", "physical"]
MARGINS = [0.15, 0.6]
PHYSICAL = """sog_q10 sog_q50 sog_q90 sog_std net_kn dt_max gap_impl_kn nav7 nav2 near_port_km
mpa_frac mpa_dmin lic_valid_now_region lic_n pc_commercial rh_flag_n draught_changes partner_cnt
pt_nav2 dest_closing_rel length_m sog_cv straight""".split()


def ranks(a):
    a=np.asarray(a,dtype=float)
    return ndtri(np.clip((rankdata(a,axis=0,nan_policy="omit")-.5)/np.isfinite(a).sum(0).clip(1),.015,.985))


def read(split):
    ids=np.load(ART/"v5"/f"{'test' if split=='test' else 'time'}_expert_scores.npz")["ids"]
    q=pd.read_parquet(ART/f"X_{split}.parquet",columns=PHYSICAL).loc[ids]
    families=pd.read_parquet(ART/"families_v3.parquet").loc[ids].fam.to_numpy()
    stem="ptest" if split=="test" else "oof"
    # The second pair of networks comes from the repository's independent GPU rebuild.
    for path in (ART,ROOT/"full_rebuild/artifacts"):
        if not np.array_equal(pd.read_parquet(path/f"X_{split}.parquet",columns=[]).index,ids):
            raise ValueError(f"Ship ordering differs in {path} for {split}")
    raw=[np.load(path/f"{stem}_{model}.npy") for path,model in
         [(ART,m) for m in ["lgb2","lgb3","et1","nn1","nn2"]]+
         [(ROOT/"full_rebuild/artifacts",m) for m in ["nn1","nn2"]]]
    return ids,families,q,np.stack(raw,axis=-1).clip(1e-6)


def pair_scores(train,query,a,b,y,fold):
    za,ma=train
    zb,mb=query
    eligible=np.isin(y,[a,b]) & fold
    outcome=y[eligible]==a
    predicted={"seeds":zb[:,-4:].mean(1)}
    for method,pa,pb in [("stack",za,zb),("physical",np.column_stack([za,ma]),np.column_stack([zb,mb]))]:
        model=LogisticRegression(C=.02,class_weight="balanced",max_iter=80)
        model.fit(pa[eligible],outcome)
        predicted[method]=model.decision_function(pb)
    return predicted


def exchange(order,old,idx,a,b,margin):
    left=idx[old[idx]==a]
    right=idx[old[idx]==b]
    if not len(left) or not len(right):
        return []
    left=left[np.argsort(order[left],kind="stable")]
    right=right[np.argsort(-order[right],kind="stable")]
    count=max(1,int(np.floor(min(len(left),len(right))*.25)))
    left,right=left[:count],right[:count]
    strength=order[right]-order[left]
    return [(float(s),int(i),int(j)) for s,i,j in zip(strength,left,right) if s>margin]


def apply(proposals,b):
    decision=b.copy()
    used=set()
    for s,i,j in sorted(proposals,reverse=True):
        if i in used or j in used:continue
        decision[i],decision[j]=b[j],b[i]
        used.update([i,j])
    return decision


def run(mode,train,target,y):
    c,old=base(mode);g=train[1];test=mode=="test"
    target=target if test else train
    qc=target[1]
    ids=target[0]
    folds=np.full(len(y),-1) if test else c["fold"]
    configs=[(method,margin) for method in METHODS for margin in MARGINS]
    plans={key:[] for key in configs}
    events=[]
    deployment=[]
    for group in np.unique(qc):
        if not group.startswith("b_"):continue
        u=np.flatnonzero(g==group);v=np.flatnonzero(qc==group)
        classes,counts=np.unique(old[v],return_counts=True)
        present=classes[counts>=10]
        ma=np.nan_to_num(ranks(train[2].iloc[u]))
        mb=np.nan_to_num(ranks(target[2].iloc[v]))
        for a,b in combinations(present,2):
            labels=y[u]
            pa=np.nan_to_num(ranks(np.log(train[3][u,a]/train[3][u,b])))
            pb=np.nan_to_num(ranks(np.log(target[3][v,a]/target[3][v,b])))
            for j in ([-1] if test else range(5)):
                fit=np.ones(len(u),bool) if test else folds[u]!=j
                if min(np.sum(labels[fit]==a),np.sum(labels[fit]==b))<35:continue
                query=np.arange(len(v)) if test else np.flatnonzero(folds[v]==j)
                estimate=pair_scores((pa,ma),(pb,mb),a,b,labels,fit)
                if test:
                    relevant=np.isin(old[v],[a,b])
                    deployment.append(pd.DataFrame({"id":ids[v[relevant]],"family":group,"a":int(a),"b":int(b),
                                                    "score":estimate["physical"][relevant]}))
                for method,margin in configs:
                    for s,i,k in exchange(estimate[method],old[v],query,a,b,margin):
                        left,right=v[i],v[k]
                        plans[method,margin].append((s,left,right))
                        events.append((group,int(a),int(b),method,margin,j,left,right,s))
    frame=pd.DataFrame(events,columns=["family","a","b","model","margin","fold","i","j","strength"])
    frame.to_parquet(CACHE/f"{mode}_exchanges.parquet")
    if test:pd.concat(deployment,ignore_index=True).to_parquet(CACHE/"swap_inference.parquet",index=False)
    decisions={"v5":old}
    for (method,margin),moves in plans.items():
        decisions[f"{method}_{margin}"]=apply(moves,old)
    out=pd.DataFrame(decisions,index=ids)
    out.to_parquet(CACHE/f"{mode}_swaps.parquet")
    if test:print("test",out.ne(old,axis=0).sum().to_dict(),flush=True);return
    report=pd.DataFrame([dict(model=n,changes=int((p!=old).sum()),**dict(zip(SCENARIOS,(scores(y,p,c["weights"])-scores(y,old,c["weights"])).mean(1)))) for n,p in decisions.items()])
    report.to_csv(CACHE/f"{mode}_swap_scores.csv",index=False)
    print(mode,report.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    train,target=read("train"),read("test")
    y=np.load(ART/"y_train.npy")
    for mode in MODES:run(mode,train,target,y)
