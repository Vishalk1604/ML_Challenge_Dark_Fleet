"""Rebuild v6 using v5, the saved pairwise scores, and competition data."""
import numpy as np
import pandas as pd
from fleet import ART, CACHE, CI, CLASSES, ROOT, RUN
from permit_odds import likelihood
from swap_gate import test_decisions


def input_frame(split):
    q=pd.read_parquet(ART/f"X_{split}.parquet",columns=["t0","arch","lat_med"]).assign(split=split)
    q=q.join(pd.read_parquet(ART/"families_v3.parquet",columns=["fam"]),validate="one_to_one")
    if q.fam.isna().any():raise ValueError("Missing fleet family")
    q=q.join(likelihood(q)[["odds","records"]])
    eligible=q.index[q.fam.eq("f_distress")]
    p=pd.read_parquet(ROOT/"data"/f"{split}_pings.parquet",columns=["ship_id","ts","sog"],
                      filters=[("ship_id","in",eligible.tolist())])
    p=p.drop_duplicates(["ship_id","ts"]).sort_values(["ship_id","ts"])
    group=p.groupby("ship_id",observed=True).ts
    first=group.transform("min")
    elapsed=(p.ts-first)/(group.transform("max")-first)
    tail=p.loc[elapsed>.8].groupby("ship_id",observed=True).sog.mean()
    q["finish_speed"]=tail.reindex(q.index)
    if q.loc[eligible,"finish_speed"].isna().any():raise ValueError("Missing speed on a distressed track")
    return q


def physical_changes(q,v5,swapped,rescue_band=None,rescue_fraction=.25):
    distress=q.fam.eq("f_distress")
    eligible=distress & (v5==CI["drifting_breakdown"])
    speed_rank=q.finish_speed.where(distress).rank(pct=True)
    if rescue_band is None:
        rescue=eligible & q.finish_speed.le(q.loc[eligible,"finish_speed"].quantile(rescue_fraction))
    else:
        rescue=eligible & speed_rank.between(*rescue_band)
    fishing=q.arch.isin(["trawl","longline","drift_f"])
    permit=fishing & q.records.gt(0) & q.odds.gt(100)
    d=swapped.copy()
    d[rescue]=CI["rescue_assist"]
    d[permit]=CI["unlicensed_fishing"]
    band=(speed_rank[rescue].min(),speed_rank[rescue].max())
    return d,band


def rebuild():
    sample=pd.read_csv(ROOT/"data/sample_submission.csv")
    v5=pd.read_csv(ROOT/"runs/v5_fleet_decisions/submission.csv")
    if list(v5)!=["id","label"] or not v5.id.equals(sample.id) or not v5.id.is_unique:
        raise ValueError("V5 and sample ship IDs must match exactly")
    q=input_frame("test").loc[v5.id]
    b=v5.label.map(CI).to_numpy(dtype=int)
    gates=set(pd.read_csv(CACHE/"swap_gate.csv").family)
    swapped=test_decisions(q.index,b,gates,pd.read_parquet(CACHE/"swap_inference.parquet"))
    for family in gates:
        group=q.fam.eq(family)
        if not np.array_equal(np.sort(b[group]),np.sort(swapped[group])):
            raise ValueError("A pairwise swap changed the family class counts")
    pred,band=physical_changes(q,b,swapped)
    result=pd.DataFrame({"id":sample.id,"label":np.asarray(CLASSES)[pred]})
    assert len(result)==15000 and result.label.isin(CLASSES).all()
    return result,b,swapped,pred,band


if __name__=="__main__":
    result,b,swapped,pred,band=rebuild()
    result.to_csv(RUN/"submission.csv",index=False,lineterminator="\n")
    print(f"{len(result)} ships, {sum(swapped!=b)} re-ranked, {sum(pred!=b)} changes from v5")
