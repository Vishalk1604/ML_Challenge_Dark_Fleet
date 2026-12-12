"""Shared versioned inputs and the v5 reference comparison."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
V5 = ART / "v5"
CACHE = ART / "v6"
RUN = ROOT / "runs/v6_prevalence"
CACHE.mkdir(parents=True, exist_ok=True)
RUN.mkdir(parents=True, exist_ok=True)
sys.dont_write_bytecode = True
sys.path.append(str(ROOT / "versions/v4_ensemble"))
from model import CLASSES

K = len(CLASSES)
CI = {name: k for k, name in enumerate(CLASSES)}
SCENARIOS = ["source", "prior", "mixed", "family"]
MODES = ["time", "latitude", "test"]


def read_fleet():
    # The prevalence experiments compare both competition fleets with the labelled source.
    x = pd.concat([pd.read_parquet(ART / f"X_{s}.parquet").assign(split=s)
                   for s in ["train", "test", "unlabelled"]])
    f = pd.read_parquet(ART/"families_v3.parquet")
    assert x.index.is_unique and set(x.index)==set(f.index)
    x["fam"] = f.fam.reindex(x.index)
    y = pd.read_csv(ROOT/"data/train_labels.csv").set_index("ship_id").label.reindex(x.index[x.split=="train"]).map(CI).to_numpy()
    assert np.array_equal(y, np.load(ART/"y_train.npy"))
    return x,y


def base(mode):
    scores = np.load(V5 / f"{mode}_expert_scores.npz")
    labels = pd.read_parquet(V5 / f"{mode}_final_decisions.parquet").loc[scores["ids"], "v5"].to_numpy()
    if mode=="test":
        ref=pd.read_csv(ROOT/"runs/v5_fleet_decisions/submission.csv").set_index("id").label
        assert np.array_equal(labels,ref.loc[scores["ids"]].map(CI))
    return scores,labels


def scores(y, decision, weights):
    result=[]
    for j,name in enumerate(SCENARIOS):
        w=weights[:,j]
        total=np.bincount(y,weights=w,minlength=K)+np.bincount(decision,weights=w,minlength=K)
        hits=np.bincount(y,weights=w*(y==decision),minlength=K)
        result.append(2*hits/total.clip(1e-12))
    return np.asarray(result)


def normalize(p):
    return p / p.sum(axis=1,keepdims=True).clip(1e-16)
