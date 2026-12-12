"""Compare prespecified target-mixture hypotheses against earlier aggregate public results."""
import numpy as np
import pandas as pd
from fleet import CACHE, ROOT, CI, K, base, normalize

FILES={
    "physics":("v1_probe_physics_rules/submission.csv",.2962),
    "v1":("v1_lgbm_family/submission.csv",.3961),"v2":("v2_tabular_ensemble/submission.csv",.4005),
    "v0_partial":("v0_baseline/submission_partial_clean.csv",.4138),
    "v0_balanced":("v0_baseline/submission.csv",.4166),"v0_moderate":("v0_baseline/submission_moderate_clean.csv",.4228),
    "v3":("v3_label_shift/submission.csv",.4322),"v4":("v4_ensemble/submission.csv",.4325),
    "v5":("v5_fleet_decisions/submission.csv",.4361)
}


def expected(p,decision):
    h=np.bincount(decision,weights=p[np.arange(len(p)),decision],minlength=K)
    return (2*h/(p.sum(0)+np.bincount(decision,minlength=K)).clip(1e-9)).mean()


def run():
    c,b=base("test"); ids=c["ids"]
    calibration=np.load(CACHE/"test_calibration.npz")
    fam=pd.read_parquet(ROOT/"artifacts/families_v3.parquet").loc[ids].fam
    requested=pd.read_csv(ROOT/"runs/v6_prevalence/submission.csv").set_index("id").label.loc[ids].map(CI).to_numpy()
    preds={name:pd.read_csv(ROOT/"runs"/file).set_index("id").label.loc[ids].map(CI).to_numpy() for name,(file,score) in FILES.items()}
    actual={name:v[1] for name,v in FILES.items()}
    rows=[]
    for scenario in ["no_shift","half_shift","full_shift","weak_shrinkage"]:
        source=calibration[scenario].astype(float)
        for rescue_share in [None,.40,.60,.80]:
            p=source.copy()
            if rescue_share:
                mask=fam.eq("f_distress").to_numpy()
                rs=[CI["rescue_assist"],CI["drifting_breakdown"]]
                mass=p[np.ix_(mask,rs)].sum(1)
                p[mask,rs[0]]=mass*rescue_share
                p[mask,rs[1]]=mass*(1-rescue_share)
            est={name:expected(p,d) for name,d in preds.items()}
            early=["v0_partial","v0_balanced","v0_moderate","v1","v3","v4"]
            err=[(est[n]-est["v2"])-(actual[n]-actual["v2"]) for n in early]
            rows.append({"scenario":scenario,"rescue_share":rescue_share,"early_relative_RMSE":np.mean(np.square(err))**.5,
                         "v5_minus_v4_expected":est["v5"]-est["v4"],"v5_minus_v4_observed":actual["v5"]-actual["v4"],
                         "v6_minus_v5_expected":expected(p,requested)-est["v5"]})
    t=pd.DataFrame(rows)
    t.to_csv(CACHE/"history_sensitivity.csv",index=False)
    print(t.sort_values("early_relative_RMSE").head(6).round(5).to_string(index=False))


if __name__=="__main__":run()
