"""Family-conditional time-series, document and operator evidence."""
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from common import ART,CACHE,CI,K,MODES,anchor,ships,labels

# The transform uses per-sea ranks so speed scale and sampling density do not set the ranking.
STATIC="""sog_q50 sog_std nav7 nav2 straight net_kn state_changes_per_h
gap_impl_kn gap_pos_frac dt_max mpa_frac mpa_dmin licv_all_ok lic_n_region
pc_commercial pc_fishing pc_offshore_anchorage pc_dur_h rh_flag_n rh_name_n
length_m gt year_built has_imo partner_cnt partner_dmean partner_sog
draught_changes nav1 near_port_km sog_cv""".split()

def groups(q):
    g=q.fam.astype(str).copy()
    # Passing encounters should share the ordinary model if their physical signatures are weak.
    ordinary="b_"+q.arch.astype(str)
    transit=q.arch.eq("transit")
    ordinary.loc[transit]="b_transit_"+q.loc[transit,"vessel_type"].where(q.loc[transit,"vessel_type"].isin(["tanker","cargo"]),"other").astype(str)
    use=g.eq("f_pair") & q.draught_changes.eq(0) & q.partner_cnt.lt(6)
    return g.where(~use,ordinary).to_numpy(dtype=str)

def quantiles(values,g):
    output=np.zeros(values.shape,"float32")
    for group in np.unique(g):
        mask=g==group
        a=values[mask].astype(float)
        valid=np.isfinite(a)
        # Missing data receive the group median rank.
        a=np.where(valid,a,np.nan)
        ranked=(rankdata(a,axis=0,nan_policy="omit")-.5)/valid.sum(0).clip(1)
        output[mask]=np.nan_to_num((ranked-.5)*3.46)
    return output

def features(split):
    q=ships(split);g=groups(q)
    kernel=pd.read_parquet(CACHE/f"kernel_{split}.parquet").loc[q.index].to_numpy()
    doc=pd.read_parquet(CACHE/f"documents_{split}.parquet").loc[q.index]
    return q,g,quantiles(kernel,g),quantiles(doc.to_numpy(),g),quantiles(q[STATIC].to_numpy(),g)

def embeddings(tr,target):
    # Unsupervised directions depend only on unlabelled features. Equal sampling of the two seas.
    rng=np.random.default_rng(71)
    sample=np.vstack([x[rng.choice(len(x),4000,replace=False)] for x in [tr,target]])
    encoder=PCA(n_components=64,svd_solver="randomized",random_state=71).fit(sample)
    scale=np.sqrt(encoder.explained_variance_+.20)
    return (encoder.transform(tr)/scale).clip(-4,4),(encoder.transform(target)/scale).clip(-4,4)

def ridge(z,znew,y,prior,penalty):
    # Regularised least squares on centred one-hot residuals. The bounded log-ratio
    # converts the fitted local deviations into a conservative probability update.
    mean=z.mean(0)
    a=z-mean
    red=np.eye(K)[y]-prior
    gram=a.T@a
    gram.flat[::gram.shape[0]+1]+=penalty
    beta=np.linalg.solve(gram,a.T@red)
    delta=(znew-mean)@beta
    return softmax(np.log(prior)+np.clip(delta/(prior+.015),-1.8,1.8),axis=1)

def fit(tr,te,y,fitrows,query,views):
    g=tr[1];h=te[1]
    out={n:np.zeros((len(query),K)) for n in ["family","sequence","document","physical","joint","operator"]}
    source=(np.bincount(y[fitrows],minlength=K)+1)/(len(fitrows)+K)
    owner=tr[0].owner_id.to_numpy();target_owner=te[0].owner_id.to_numpy()
    for group in np.unique(h[query]):
        a=fitrows[g[fitrows]==group]
        dest=np.flatnonzero(h[query]==group);v=query[dest]
        p=(np.bincount(y[a],minlength=K)+3*source)/(len(a)+3)
        for name in out:out[name][dest]=p
        if len(a)<12:continue
        for name,(z,znew) in views.items():
            penalty=max(180.,len(a)*.38)
            out[name][dest]=ridge(z[a],znew[v],y[a],p,penalty)
        # Estimate each operator's deviations only within matching motion families.
        owners,reverse=np.unique(owner[a],return_inverse=True)
        c=np.zeros((len(owners),K))
        np.add.at(c,(reverse,y[a]),1)
        prob=(c+28*p)/(c.sum(1,keepdims=True)+28)
        pos=pd.Index(owners).get_indexer(target_owner[v]);exists=pos>=0
        out["operator"][dest[exists]]=prob[pos[exists]]
    return out

def run():
    tr=features("train");te=features("test");y=labels(tr[0].index)
    kt,ke=embeddings(tr[2],te[2])
    for mode in MODES:
        c,_,_=anchor(mode);test=mode=="test";q=te if test else tr
        assert np.array_equal(c["ids"],q[0].index)
        pair=lambda a,b:(a,b if test else a)
        views={"sequence":pair(kt,ke),"document":pair(tr[3],te[3]),"physical":pair(tr[4],te[4]),
               "joint":pair(np.column_stack([kt,tr[3],tr[4]]),np.column_stack([ke,te[3],te[4]]))}
        outputs={}
        for j in ([-1] if test else range(5)):
            fitrows=np.arange(len(y)) if test else np.flatnonzero(c["fold"]!=j)
            query=np.arange(len(q[0])) if test else np.flatnonzero(c["fold"]==j)
            estimates=fit(tr,q,y,fitrows,query,views)
            for name,p in estimates.items():
                if name not in outputs:outputs[name]=np.zeros((len(q[0]),K),"float32")
                outputs[name][query]=p
        np.savez_compressed(CACHE/f"{mode}_experts.npz",ids=c["ids"],groups=q[1],**outputs)
        if not test:print(mode,{name:round(float(-np.log(p[np.arange(len(y)),y].clip(1e-9)).mean()),6) for name,p in outputs.items()},flush=True)

if __name__=="__main__":run()
