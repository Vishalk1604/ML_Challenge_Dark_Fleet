"""Reconstruct issued permit coverage over complete, signed grid cells observed in AIS."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from inputs import ART,CACHE,CI,LOCK,MODES,ROOT,load_data,scores

FISH=["b_trawl","b_longline","f_gear","f_nolic","b_purse","f_pair","f_mpa","b_other","f_dark"]

def extract(split):
    region="AS" if split=="train" else "BB"
    fam=pd.read_parquet(ART/"families_v3.parquet")
    eligible=fam.index[(fam.split==split)&fam.fam.isin(FISH)]
    sectors=pd.read_csv(ROOT/"data/sectors.csv").query("region==@region")
    lat0,lon0=sectors.lat_min.min(),sectors.lon_min.min()
    lic=pd.read_csv(ROOT/"data/licences.csv")
    parts=lic.sector_id.str.extract(r"^(AS|BB)(-?\d+)-(-?\d+)$")
    if parts.isna().any().any():raise ValueError("Unexpected sector identifier")
    lic["row"]=parts[1].astype(int);lic["col"]=parts[2].astype(int)
    lic["foreign"]=parts[0]!=region
    lic["outside"]=~lic.sector_id.isin(sectors.sector_id)
    lic["issued"]=pd.to_datetime(lic.valid_from).to_numpy("datetime64[D]").astype(int)
    lic["expiry"]=pd.to_datetime(lic.valid_to).to_numpy("datetime64[D]").astype(int)
    docs={ship:v for ship,v in lic[lic.ship_id.isin(eligible)].groupby("ship_id",observed=True)}
    p=pd.read_parquet(ROOT/"data"/f"{split}_pings.parquet",columns=["ship_id","ts","lat","lon","nav_status","sog"])
    p=p[p.ship_id.isin(eligible)].drop_duplicates(["ship_id","ts"]).sort_values(["ship_id","ts"])
    rows=[]
    for ship,v in p.groupby("ship_id",observed=True):
        t=v.ts.to_numpy();fish=(v.nav_status.to_numpy()==7)
        x=(v.lat.to_numpy()-lat0)/2;y=(v.lon.to_numpy()-lon0)/2
        r=np.floor(x).astype(int);c=np.floor(y).astype(int)
        sec=r*10000+c
        record={"id":ship,"cells":len(set(sec)),"records":0,"missing":1.,"fish_status":fish.mean()}
        if ship not in docs:
            rows.append(record);continue
        d=docs[ship]
        record.update(records=len(d),trawl_permits=(d.gear=="trawl").sum(),off_table=d.outside.sum(),other_region=d.foreign.sum())
        d=d[~d.foreign]
        if d.empty:rows.append(record);continue
        pr=d.row.to_numpy();pc=d.col.to_numpy()
        dist_x=np.maximum(np.maximum(pr[None,:]-x[:,None],x[:,None]-pr[None,:]-1),0.)
        dist_y=np.maximum(np.maximum(pc[None,:]-y[:,None],y[:,None]-pc[None,:]-1),0.)
        km=222*np.hypot(dist_x,dist_y*np.cos(np.deg2rad(v.lat.to_numpy()))[:,None])
        geometric=km.min(1)
        covers=km<1e-8
        date=t[:,None]/86400
        valid=(date>=d.issued.to_numpy())&(date<d.expiry.to_numpy()+1)
        trawl=(d.gear.to_numpy()=="trawl")[None,:]
        miss=~covers.any(1)
        # An interior point remains in its observed cell after plausible GPS noise.
        boundary=np.minimum.reduce([x-r,1-x+r,y-c,1-y+c])*222
        mass=np.diff(t,prepend=t[0]).clip(60,3600)
        early=t<(t[0]+.2*(t[-1]-t[0]))
        late=t>(t[0]+.8*(t[-1]-t[0]))
        record.update(missing=miss.mean(),missing_time=np.average(miss,weights=mass),
                      missing_fish=miss[fish].mean() if fish.any() else np.nan,
                      missing_interior=np.mean(miss & (boundary>1)),missing_far=np.mean(geometric>10),
                      missing_far_fish=np.mean((geometric>10)&fish),missing_first=miss[early].mean(),
                      missing_last=miss[late].mean(),missing_home=miss[0],missing_end=miss[-1],
                      missing_unique=len(set(sec)-set(pr*10000+pc)),unused=len(set(pr*10000+pc)-set(sec)),
                      closest_issued=geometric.min(),middle_distance=np.median(geometric),
                      farthest_issued=km.min(0).max(),worst_distance=geometric.max(),
                      licensed_fraction=np.mean((covers & valid & trawl).any(1)),
                      length_min=(d.expiry-d.issued).min(),length_max=(d.expiry-d.issued).max(),
                      expiry_tail=(d.expiry.max()-date[-1,0]),expiry_head=(d.expiry.min()-date[0,0]))
        rows.append(record)
    out=pd.DataFrame(rows).set_index("id").astype(float)
    out.to_parquet(CACHE/f"permit_{split}.parquet")
    return out

def run():
    tr=extract("train");te=extract("test")
    names=list(tr.columns)
    new_features=["missing_far","missing_interior","missing_far_fish","missing_first","missing_last",
                  "missing_fish","closest_issued","middle_distance","missing_time","length_min","length_max",
                  "expiry_tail","expiry_head","off_table","farthest_issued","missing_unique","unused","records","cells","trawl_permits"]
    for mode in MODES:
        q,c,y,_,b,ps=load_data(mode);test=mode=="test"
        train_q=pd.read_parquet(ART/"X_train.parquet",columns=["arch","dt_max","nav7","licv_all_ok"]).join(pd.read_parquet(ART/"families_v3.parquet",columns=["fam"]))
        truth=pd.read_csv(ROOT/"data/train_labels.csv").set_index("ship_id").label.loc[train_q.index].eq("unlicensed_fishing").to_numpy()
        def design(frame,e):
            z=frame[["nav7","dt_max","licv_all_ok"]].join(e[new_features])
            z=z.join(pd.get_dummies(frame.fam,prefix="fam",dtype=float))
            return z
        a=design(train_q,tr);v=design(q,te if test else tr).reindex(columns=a.columns,fill_value=0)
        tr_fit=train_q.fam.isin(FISH).to_numpy()
        yy=q.fam.isin(FISH).to_numpy()
        predict=np.zeros(len(q))
        X=a.fillna(-100).to_numpy(dtype=np.float32);Z=v.fillna(-100).to_numpy(dtype=np.float32)
        for j in ([-1] if test else range(5)):
            fit=tr_fit if test else tr_fit&(c["fold"]!=j)
            val=yy if test else yy&(c["fold"]==j)
            models=[ExtraTreesClassifier(n_estimators=180,min_samples_leaf=9,max_features=.8,n_jobs=4,random_state=118),
                    HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,min_samples_leaf=22,l2_regularization=8,random_state=119)]
            for model in models:
                model.fit(X[fit],truth[fit])
                predict[val]+=.5*model.predict_proba(Z[val])[:,1]
        pd.Series(predict,index=q.index,name="risk").to_frame().to_parquet(CACHE/f"{mode}_permit_risk.parquet")
        for t in [.25,.40,.55,.70]:
            mask=q.fam.isin(["b_trawl","b_longline","f_gear","f_nolic"]).to_numpy()&(b!=CI["rescue_assist"])&(predict>t)
            d=np.where(mask,CI["unlicensed_fishing"],b)
            print(mode,t,int(sum(d!=b)),np.round((scores(y,d,c["weights"])-scores(y,b,c["weights"])).mean(1),5) if y is not None else "",flush=True)

if __name__=="__main__":run()
