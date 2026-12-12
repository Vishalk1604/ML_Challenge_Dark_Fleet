"""Paired comparisons with v5 on time and latitude blocks, including Bay support sensitivity."""
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from fleet import ART, CACHE, CI, CLASSES, K, MODES, ROOT, RUN, SCENARIOS, base, scores
from final import input_frame, physical_changes, rebuild


def paired_interval(y,b,d,w,block):
    ng=int(block.max()+1)
    rng=np.random.default_rng(615)
    n=rng.multinomial(ng,np.full(ng,1/ng),size=2000)
    def group_total(key,weight):
        return np.bincount(block*K+key,weights=weight,minlength=ng*K).reshape(ng,K)
    actual=group_total(y,w)
    def boot(action):
        both=n@(actual+group_total(action,w))
        return (2*(n@group_total(y,w*(y==action)))/both.clip(1e-12)).mean(1)
    return np.quantile(boot(d)-boot(b),[.025,.975])


def validate():
    replay,btest,dtest,pred,band=rebuild()
    candidate=RUN/"submission.csv"
    assert pd.read_csv(candidate).equals(replay)
    assert candidate.read_bytes()==replay.to_csv(index=False,lineterminator="\n").encode("utf-8")
    assert replay.id.is_unique and replay.id.equals(pd.read_csv(ROOT/"data/sample_submission.csv").id)
    tr=input_frame("train")
    truth=pd.read_csv(ROOT/"data/train_labels.csv").set_index("ship_id").label.map(CI)
    rows=[];detail=[]
    for mode in MODES[:2]:
        c,b=base(mode);q=tr.loc[c["ids"]];y=truth.loc[q.index].to_numpy()
        assert np.array_equal(y,np.load(ART/"y_train.npy"))
        swapped=pd.read_parquet(CACHE/f"{mode}_swap_nested.parquet").loc[q.index,"version"].to_numpy()
        physical,_=physical_changes(q,b,b)
        pred_oof,_=physical_changes(q,b,swapped)
        matched,_=physical_changes(q,b,swapped,rescue_band=band)
        permit=np.where(q.arch.isin(["trawl","longline","drift_f"]) & q.odds.gt(100) & q.records.gt(0),CI["unlicensed_fishing"],b)
        block_key=np.floor((q.t0-q.t0.min())/(3*86400)) if mode=="time" else np.floor(q.lat_med*2)
        _,groups=np.unique(block_key,return_inverse=True)
        reference=scores(y,b,c["weights"])
        policies=[("swaps",swapped),("permit",permit),("physical",physical),("v6",pred_oof),("v6_bay_speed_band",matched)]
        for frac in (.25,.5,.75,1.0):
            variant,_=physical_changes(q,b,b,rescue_fraction=frac)
            rescue_only=np.where(q.fam.eq("f_distress"),variant,b)
            policies.append((f"rescue_fraction_{frac:g}",rescue_only))
        for name,d in policies:
            score=scores(y,d,c["weights"])
            for k,scenario in enumerate(SCENARIOS):
                lo,hi=paired_interval(y,b,d,c["weights"][:,k],groups)
                rows.append(dict(split=mode,policy=name,scenario=scenario,v5=reference[k].mean(),
                                 v6=score[k].mean(),delta=(score[k]-reference[k]).mean(),paired_95_low=lo,
                                 paired_95_high=hi,changed_source=int((d!=b).sum())))
                if name.startswith("v6"):
                    for label,original,updated in zip(CLASSES,reference[k],score[k]):
                        detail.append(dict(split=mode,policy=name,scenario=scenario,label=label,v5=original,v6=updated))
    report=pd.DataFrame(rows)
    report.to_csv(RUN/"validation.csv",index=False)
    pd.DataFrame(detail).to_csv(CACHE/"validation_by_class.csv",index=False)
    change=pd.DataFrame({"id":replay.id,"v5":np.array(CLASSES)[btest],"v6":np.array(CLASSES)[pred],
                         "reason":np.where(btest!=dtest,"rank swap",np.where(pred==CI["rescue_assist"],"distress speed","permit dates"))})
    change[change.v5!=change.v6].to_csv(CACHE/"test_changes.csv",index=False)
    def digest(path):return sha256(path.read_bytes()).hexdigest()
    verification={"reference":"v5_fleet_decisions","v5_public_macro_f1":.4361,"v6_public_macro_f1":None,
                  "rows":len(replay),"unique_ids":replay.id.nunique(),"observed_labels":replay.label.nunique(),
                  "sha256":digest(candidate),"v5_sha256":digest(ROOT/"runs/v5_fleet_decisions/submission.csv"),
                  "changed_from_v5":int(sum(pred!=btest)),"changes_by_reason":change[change.v5!=change.v6].reason.value_counts().to_dict(),
                  "distress_test_percentiles":list(band)}
    (RUN/"verification.json").write_text(json.dumps(verification,indent=2)+"\n",encoding="utf-8")
    print(report[report.policy.str.startswith("v6") & report.scenario.eq("prior")].round(5).to_string(index=False))
    print(json.dumps(verification,indent=2))


if __name__=="__main__":validate()
