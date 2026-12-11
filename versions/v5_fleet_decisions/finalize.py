"""Verify the selected CSV, quantify paired uncertainty, and reconcile training-label reviews."""
import hashlib
import json
import numpy as np
import pandas as pd
from challenger import (OUT, ROOT, RESULT, ORIGINAL, CI, K, CLASSES, SCENARIOS, data, labels_for)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blocks(x,mode):
    if mode=="time":
        key=np.floor((x.old_bloc-x.old_bloc.min())/(3*86400)).astype(int)
    else:
        lat=x.old_lat0.copy()
        mutual=x.old_meet_paired.eq(1)&x.old_meet_partner.isin(x.index)
        lat.loc[mutual]=(lat[mutual]+x.old_meet_partner[mutual].map(lat))/2
        key=np.floor(2*lat).astype(int)
    return np.unique(key,return_inverse=True)[1]


def units(y,p,weights,block):
    b=block.max()+1
    actual=np.bincount(K*block+y,weights=weights,minlength=b*K).reshape(b,K)
    predicted=np.bincount(K*block+p,weights=weights,minlength=b*K).reshape(b,K)
    hit=np.bincount(K*block+y,weights=weights*(p==y),minlength=b*K).reshape(b,K)
    return hit,actual+predicted


def validation(x,y,test):
    tr=x[x.split.eq("train")]
    summary=[];per_class=[];per_fold=[]
    for mode in ["time","latitude"]:
        q=pd.read_parquet(RESULT/f"{mode}_final_decisions.parquet").loc[tr.index]
        cache=np.load(RESULT/f"{mode}_expert_scores.npz")
        b=blocks(tr,mode)
        nb=b.max()+1
        rng=np.random.default_rng(319)
        draws=rng.multinomial(nb,np.ones(nb)/nb,size=2000)
        for j,sc in enumerate(SCENARIOS):
            w=cache["weights"][:,j]
            hist=[units(y,q[c].to_numpy(),w,b) for c in ["v4","v5"]]
            classes=[2*h.sum(0)/np.maximum(1e-12,d.sum(0)) for h,d in hist]
            boot=[(2*(draws@h)/np.maximum(1e-12,draws@d)).mean(1) for h,d in hist]
            delta=boot[1]-boot[0]
            r={"split":mode,"scenario":sc,"v4":classes[0].mean(),"v5":classes[1].mean(),
               "delta":(classes[1]-classes[0]).mean(),"paired_95_low":np.quantile(delta,.025),
               "paired_95_high":np.quantile(delta,.975),"blocks":nb,"changed_train":int(q.v4.ne(q.v5).sum())}
            feasible=[]
            for k,name in enumerate(CLASSES):
                changed=int(((test.v4==k)!=(test.v5==k)).sum())
                change=classes[1][k]-classes[0][k]
                feasible.append(change if changed else 0.)
                per_class.append({"split":mode,"scenario":sc,"class":name,"v4":classes[0][k],"v5":classes[1][k],
                                  "delta":change,"test_class_membership_changes":changed})
            r["delta_active_test_classes"]=np.mean(feasible)
            summary.append(r)
            for fold in np.unique(cache["fold"]):
                mask=cache["fold"]==fold
                by=[units(y[mask],q[c].to_numpy()[mask],w[mask],np.zeros(mask.sum(),int)) for c in ["v4","v5"]]
                v=[(2*h/np.maximum(1e-12,d)).mean() for h,d in by]
                per_fold.append(dict(split=mode,fold=fold,scenario=sc,v4=v[0],v5=v[1],delta=v[1]-v[0]))
    pd.DataFrame(summary).to_csv(OUT/"validation.csv",index=False)
    pd.DataFrame(per_class).to_csv(RESULT/"validation_by_class.csv",index=False)
    pd.DataFrame(per_fold).to_csv(RESULT/"validation_by_fold.csv",index=False)
    print(pd.DataFrame(summary).round(5).to_string(index=False))


def review():
    train=pd.read_csv(ROOT/"data/train_labels.csv").set_index("ship_id").label
    old=pd.read_csv(ORIGINAL/"outputs/suspected_label_errors.csv").set_index("ship_id")
    v4=pd.read_csv(ROOT/"runs/label_errors/suspected_label_errors.csv").set_index("ship_id")
    seq=pd.read_csv(RESULT/"paired_report_suspects.csv").set_index("ship_id")
    for frame,col in [(old,"reported_label"),(v4,"given_label"),(seq,"reported")]:
        assert frame.index.is_unique and (train.loc[frame.index]==frame[col]).all()
    ids=old.index.union(v4.index).union(seq.index)
    table=pd.DataFrame({"reported":train.loc[ids], "v0_alternative":old.suggested_label.reindex(ids),
                        "v4_alternative":v4.likely_label.reindex(ids), "paired_model_alternative":seq.alternative.reindex(ids),
                        "v0_evidence":old.evidence.reindex(ids),"v4_evidence":v4.reason.reindex(ids),
                        "paired_model_score":seq.prob_alternative.reindex(ids)})
    common=[];agree=[]
    for vals in table[["v0_alternative","v4_alternative","paired_model_alternative"]].itertuples(index=False,name=None):
        count=pd.Series([v for v in vals if pd.notna(v)],dtype="str").value_counts()
        n=0 if count.empty else int(count.iloc[0])
        agree.append(n)
        common.append(count.index[0] if n>=2 else None)
    table["agreeing_methods"]=agree
    table["corroborated_alternative"]=common
    table.sort_values(["agreeing_methods","paired_model_score"],ascending=False).to_csv(ROOT/"runs/label_errors/label_review.csv")
    return {"review_union":len(table),"agreeing_alternatives":sum(v>=2 for v in agree),"paired_model_flags":len(seq)}


def main():
    sample=pd.read_csv(ROOT/"data/sample_submission.csv")
    final=pd.read_csv(RESULT/"v5.csv")
    official=pd.read_csv(ROOT/"runs/v4_ensemble/submission.csv")
    assert list(final)==list(sample)==["id","label"]
    assert len(final)==15000 and final.id.is_unique and final.id.equals(sample.id) and final.label.isin(CLASSES).all()
    test=pd.read_parquet(RESULT/"test_final_decisions.parquet").loc[final.id]
    assert np.array_equal(test.v5.map(dict(enumerate(CLASSES))),final.label)
    assert np.array_equal(test.v4.map(dict(enumerate(CLASSES))),official.set_index("id").label.loc[final.id])
    assert pd.read_csv(RESULT/"v4.csv").equals(official)
    path=OUT/"submission.csv"
    path.write_bytes((RESULT/"v5.csv").read_bytes())
    delta=pd.DataFrame({"id":final.id,"v4":np.array(CLASSES)[test.v4],"v5":final.label})
    delta=delta[delta.v4!=delta.v5]
    delta.to_csv(RESULT/"changes_from_v4.csv",index=False)
    x=data()
    y=labels_for(x)
    validation(x,y,test)
    report={"selected":"hybrid","rows":len(final),"distinct_ids":int(final.id.nunique()),
            "classes_used":int(final.label.nunique()),"changes_from_v4":len(delta),
            "submission_sha256":digest(path),"v4_file_sha256":digest(ROOT/"runs/v4_ensemble/submission.csv"),
            "v4_predictions_reproduced":True,"sample_order_verified":True,**review()}
    (OUT/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(report)


if __name__=="__main__":
    main()
