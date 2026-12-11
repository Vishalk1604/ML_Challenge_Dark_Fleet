"""Learn a shared event from two vessels and propagate its evidence to both endpoints."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from challenger import ARCHIVE, ROOT, RESULT, CI, K, CLASSES, SCENARIOS, data, labels_for, normalize, save
from evaluate import restricted_decide

EVENTS = ["catch_transshipment","fuel_transfer","rescue_assist"]


def graph(x, region):
    e=pd.read_parquet(ARCHIVE/"cache"/f"pair_{region}.parquet")
    for col in ["u","v"]:
        e[col]=e[col].astype(str)
    f=e[["hits","near","close","slow","aligned","fast","dmin","dmean","streak"]].copy()
    f["fraction_near"]=e.near/e.hits
    f["fraction_aligned"]=e.aligned/e.hits
    f["span"]=(e["last"]-e["first"]+1)/3
    for col in ["old_speed_s","old_draught_r","old_nav2","old_sog_end","old_sog_start",
                "old_trawl_permit","old_nav7","old_under1","old_sog_change","old_draft_change"]:
        a=e.u.map(x[col]).to_numpy()
        b=e.v.map(x[col]).to_numpy()
        f[col+"_min"]=np.minimum(a,b)
        f[col+"_max"]=np.maximum(a,b)
    for kind in ["tug","fishing","reefer","bunker"]:
        f[kind]=e.u.map(x.vessel_type).eq(kind)|e.v.map(x.vessel_type).eq(kind)
    return e,f.astype("float32").fillna(-100)


def source_edge_labels(e, x):
    lab=pd.read_csv(ROOT/"data/train_labels.csv").set_index("ship_id")
    lab["pos"]=np.arange(len(lab))
    adjacent=np.abs(e.u.map(lab.pos)-e.v.map(lab.pos))==1
    a,b=e.u.map(lab.label),e.v.map(lab.label)
    # An adjacent report and a contemporaneous encounter jointly identify the teaching event.
    # Disagreeing pair-event reports are ambiguous and omitted from this supervised signal.
    target=np.zeros(len(e),dtype=int)
    for k,c in enumerate(EVENTS,1):
        target[adjacent & (a.eq(c)|b.eq(c))]=k
    conflict=adjacent & ((a.isin(EVENTS)&b.isin(EVENTS)&a.ne(b))|(~a.isin(EVENTS)&~b.isin(EVENTS)))
    target[conflict]=-1
    return target


def predict_edges(train_x,query_x,t,fit):
    m=ExtraTreesClassifier(n_estimators=240,min_samples_leaf=2,max_features=.75,n_jobs=4,random_state=152)
    m.fit(train_x.loc[fit],t[fit])
    return m.predict_proba(query_x)


def node_evidence(e,prob,idx):
    # A vessel can encounter many passing ships. Only its most probable event is used.
    pairs=pd.DataFrame(prob[:,1:],columns=EVENTS)
    pairs["confidence"]=1-prob[:,0]
    both=pd.concat([pairs.assign(ship_id=e.u.values),pairs.assign(ship_id=e.v.values)],ignore_index=True)
    return both.sort_values("confidence",ascending=False).drop_duplicates("ship_id").set_index("ship_id").reindex(idx).fillna(0)


def run(x,y,mode,source,bay,edge_y):
    test=mode=="test"
    cache=np.load(RESULT/f"{mode}_expert_scores.npz")
    q=x.loc[cache["ids"]]
    tr=x[x.split.eq("train")]
    base=cache["v4"]
    w=pd.DataFrame(cache["weights"],columns=SCENARIOS+["decision"])
    edge,features=source
    ev=pd.DataFrame(0.,index=q.index,columns=EVENTS+["confidence"])
    if test:
        prob=predict_edges(features,bay[1],edge_y,edge_y>=0)
        ev=node_evidence(bay[0],prob,q.index)
    else:
        folds=pd.Series(cache["fold"],index=tr.index)
        ua=edge.u.map(folds);va=edge.v.map(folds)
        for i in range(5):
            eligible=((ua!=i)&(va!=i)&(edge_y>=0)).to_numpy()
            # Neither endpoint of a training edge belongs to the held-out fold.
            query=((ua==i)|(va==i)).to_numpy()
            val=q.index[cache["fold"]==i]
            prob=predict_edges(features,features.loc[query],edge_y,eligible)
            ev.loc[val]=node_evidence(edge.loc[query].reset_index(drop=True),prob,val)
    ev.to_parquet(RESULT/f"{mode}_graph_evidence.parquet")
    old=pd.read_parquet(RESULT/f"{mode}_decisions.parquet").v4.to_numpy()
    prior_choices=pd.read_parquet(RESULT/f"{mode}_prior_decisions.parquet")
    indices=[CI[c] for c in EVENTS]
    rows=[]; preds={}
    for anchor in ["v4","prior_fish_expert","prior_expert_mass"]:
        start=old if anchor=="v4" else prior_choices[anchor].to_numpy()
        p=base.copy()
        # Only change a decision when the graph strongly supports one shared event.
        active=ev.confidence.to_numpy()>.70
        event=ev[EVENTS].to_numpy()[active].argmax(axis=1)
        v=ev[EVENTS].to_numpy()[active].max(axis=1)
        current=p[active]
        target=np.array(indices)[event]
        mix=.75*v
        current*=(1-mix[:,None])
        current[np.arange(len(current)),target]+=mix
        p[active]=current
        # Reopen only high-evidence event decisions, preserving anchor's allocations elsewhere.
        choice=restricted_decide(p,start,active,w.decision.to_numpy())
        name="graph_"+anchor
        preds[name]=choice
        if test:
            save(name,q.index,choice)
            print(name,"changed by graph",int((choice!=start).sum()),"of",int(active.sum()),flush=True)
        else:
            for sc in SCENARIOS:
                rows.append(dict(mode=mode,model=name,scenario=sc,macro=f1_score(y,choice,average="macro",labels=np.arange(K),sample_weight=w[sc]),changed=(choice!=old).sum()))
    pd.DataFrame(preds,index=q.index).to_parquet(RESULT/f"{mode}_graph_decisions.parquet")
    if not test:
        out=pd.DataFrame(rows)
        out.to_csv(RESULT/f"{mode}_graph_scores.csv",index=False)
        print(mode,out.pivot(index="model",columns="scenario",values="macro").round(5).to_string(),flush=True)


if __name__=="__main__":
    x=data()
    y=labels_for(x)
    source=graph(x,"train")
    bay=graph(x,"bay")
    edge_y=source_edge_labels(source[0],x)
    print("Training edges by class",np.unique(edge_y,return_counts=True),flush=True)
    for mode in ["time","latitude","test"]:run(x,y,mode,source,bay,edge_y)
