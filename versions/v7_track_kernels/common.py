"""Versioned inputs, the scored baseline, and fleet-level evaluation."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/"artifacts"
CACHE=ART/"v7"
RUN=ROOT/"runs/v7_track_kernels"
CACHE.mkdir(exist_ok=True)
RUN.mkdir(exist_ok=True)
sys.dont_write_bytecode=True
sys.path.append(str(ROOT/"versions/v6_prevalence"))
from fleet import CLASSES,CI,K,SCENARIOS,base,scores

MODES=["time","latitude","test"]
def ships(split):
    q=pd.read_parquet(ART/f"X_{split}.parquet")
    q=q.join(pd.read_parquet(ART/"families_v3.parquet",columns=["fam"]))
    if q.fam.isna().any() or not q.index.is_unique:raise ValueError("Invalid family or ship index")
    return q

def labels(index):
    return pd.read_csv(ROOT/"data/train_labels.csv").set_index("ship_id").label.loc[index].map(CI).to_numpy()

def anchor(mode):
    c,v5=base(mode)
    if mode=="test":
        v6=pd.read_csv(ROOT/"runs/v6_prevalence/submission.csv").set_index("id").label.loc[c["ids"]].map(CI).to_numpy()
        rescue=(v6==CI["rescue_assist"])|(v5==CI["rescue_assist"])
        return c,v5,np.where(rescue,v5,v6)
    prev=ART/"v6"
    swapped=pd.read_parquet(prev/f"{mode}_swap_nested.parquet").loc[c["ids"],"version"].to_numpy()
    permit=pd.read_parquet(prev/f"{mode}_permit.parquet").loc[c["ids"],"odds_100"].to_numpy()
    return c,v5,np.where(permit!=v5,permit,swapped)
