"""Rebuild v4, fit conditional specialists, and compare candidates on paired out-of-fold predictions."""
import argparse
import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from challenger import (RESULT, ROOT, CI, K, CLASSES, SCENARIOS, baseline,
                        data, decide, groups, labels_for, save)
from experts import attach, blend

CONFIGS = {
    "v4": {},
    "fish": {"fish": .65},
    "pairs": {"pair": .65},
    "tanker": {"tanker": .65},
    "joint": {"fish": .65, "pair": .65, "tanker": .65},
    "conservative": {"fish": .4, "pair": .4, "tanker": .4},
}


def restricted_decide(p, initial, active, weights):
    """Allow changed evidence to move a ship, holding the other v4 decisions fixed."""
    choice = initial.copy()
    den = weights @ p + np.bincount(choice, weights=weights, minlength=K)
    tp = np.bincount(choice, weights=weights*p[np.arange(len(choice)),choice], minlength=K)
    rng = np.random.default_rng(73)
    for _ in range(20):
        changes = 0
        for i in rng.permutation(np.flatnonzero(active)):
            old, w = choice[i], weights[i]
            den[old] -= w
            tp[old] -= w*p[i,old]
            gain = (p[i] - tp/den) / (den+w)
            new = gain.argmax()
            if gain[new] <= gain[old] + 1e-12:
                new = old
            den[new] += w
            tp[new] += w*p[i,new]
            choice[i] = new
            changes += int(new != old)
        if changes == 0:
            break
    return choice


def build(mode, x, y):
    test = mode == "test"
    tr = x[x.split.eq("train")]
    fold = np.zeros(len(y), int) if test else groups(tr,mode)
    qx = x[x.split.eq("test")] if test else tr
    file = RESULT / f"{mode}_expert_scores.npz"
    if file.exists() and os.environ.get("DARK_FLEET_REFIT") != "1":
        cache = np.load(file,allow_pickle=False)
        assert np.array_equal(cache["ids"], qx.index.to_numpy(dtype=str))
        assert np.array_equal(cache["fold"], fold)
        raw, v4 = cache["raw"], cache["v4"]
        weights = pd.DataFrame(cache["weights"],columns=SCENARIOS + ["decision"])
        experts = {name:cache[name] for name in ("fish","pair","tanker")}
    else:
        raw, v4, weights = baseline(x,y,fold,test)
        experts = attach(x,y,fold,raw,test)
        np.savez_compressed(file,raw=raw,v4=v4,weights=weights.to_numpy(),ids=qx.index.to_numpy(dtype=str),fold=fold,**experts)
    if test:
        frozen = np.load(ROOT / "runs/v4_ensemble/test_probabilities.npy")
        error = float(abs(v4-frozen).max())
        print("Reconstructed v4 maximum probability deviation",error,flush=True)
        if error > 1e-6:
            raise ValueError("Reconstructed probabilities disagree with v4")
        v4 = frozen
    # This exactly transports a change to the raw model through v4's rare-class safeguards and rescue shift.
    correction = v4 / np.maximum(raw,1e-12)
    w = weights.decision.to_numpy()
    initial = decide(v4,w)
    # Saving CSV and checking published labels by ID avoids dependence on line endings.
    if test:
        official = pd.read_csv(ROOT / "runs/v4_ensemble/submission.csv").set_index("id").label.loc[qx.index].map(CI)
        assert np.array_equal(initial,official)
    summary, by_class, predictions = [], [], {}
    for name,strengths in CONFIGS.items():
        proposal = blend(raw,experts,strengths)
        p = proposal*correction
        p /= p.sum(1,keepdims=True)
        active = np.max(abs(proposal-raw),axis=1) > 0.012
        d = restricted_decide(p,initial,active,w) if strengths else initial
        predictions[name] = d
        if test:
            save(name, qx.index, d)
            print(mode,name,"diff from v4",int((d!=initial).sum()),flush=True)
            continue
        for sc in SCENARIOS:
            sw = weights[sc].to_numpy()
            f = f1_score(y,d,labels=np.arange(K),average=None,sample_weight=sw,zero_division=0)
            summary.append(dict(mode=mode,scenario=sc,model=name,macro=f.mean(),changed=int((d!=initial).sum())))
            by_class.extend([dict(mode=mode,scenario=sc,model=name,label=c,f1=v) for c,v in zip(CLASSES,f)])
    pd.DataFrame(predictions,index=qx.index).to_parquet(RESULT/f"{mode}_decisions.parquet")
    if not test:
        pd.DataFrame(summary).to_csv(RESULT/f"{mode}_scores.csv",index=False)
        pd.DataFrame(by_class).to_csv(RESULT/f"{mode}_class_scores.csv",index=False)
        pprint = pd.DataFrame(summary).pivot(index="model",columns="scenario",values="macro")
        print(mode,pprint.round(5).to_string(),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("modes",nargs="*",default=["time","latitude","test"])
    args = parser.parse_args()
    x = data().join(pd.read_parquet(RESULT/"gap_evidence.parquet"),validate="one_to_one")
    y = labels_for(x)
    for mode in args.modes:
        build(mode,x,y)
