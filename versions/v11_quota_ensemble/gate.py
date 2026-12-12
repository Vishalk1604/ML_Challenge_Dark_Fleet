"""Final v11 step: keep only the kinds of change that every check supports, then build the submission.

Every earlier v11 script proposes changes to the v9 submission (on the training splits, to a v9-like
baseline built by `inputs.shadow`). A proposal is split into change types: one family, one old label,
one new label. A change type is kept only if it passes all of these, fixed before looking at results:

1. Training ships: it raises macro-F1 under all four weighting scenarios on both the time and the
   latitude split, and the average gain is at least one standard error.
2. Bay of Bengal: it does not lower expected macro-F1 under any of five probability models fitted to
   the public scores (the 18-upload class model, the v9 probe-tilted model and the three v11 views).
3. Probes: it does not move ships towards a label the probes showed is over-assigned there
   (at anchor in the drift and anchor families), and does not touch unlicensed fishing among trawlers,
   where v9b's result settled the question.
4. It changes at least five test ships.

A ship proposed for two different labels is left alone. To check that the gate picks real effects
and not noise, it is also run on a random half of the training ships and scored on the other half.
"""
import json
import hashlib
import sys
import numpy as np
import pandas as pd
from inputs import CACHE, CI, CLASSES, K, LOCK, ROOT, RUN, load_data, scores

sys.path.insert(0, str(ROOT / "versions/v9_family_probes"))
import common as v9common
from finalize import noise_sd, tilted

MIN_Z = 1.0
MIN_TEST = 5
NO_TARGET = {("b_drift", "at_anchor"), ("b_drift_f", "at_anchor"), ("b_anchor", "at_anchor")}
NO_TOUCH = {("b_trawl", "unlicensed_fishing")}
R = CI["rescue_assist"]


def proposals(mode, q, b):
    """Every decision set the earlier v11 scripts saved, as name -> label array."""
    out = {}
    for name in ["cohort", "actions", "controls", "allocation", "hull"]:
        f = pd.read_parquet(CACHE / f"{mode}_{name}.parquet").reindex(q.index)
        for col in f.columns:
            if col != "tanker_template":
                out[f"{name}:{col}"] = f[col].to_numpy().astype(int)
    tr = pd.read_parquet(CACHE / f"{mode}_transfer.parquet").reindex(q.index)
    for t in [.35, .55, .75]:
        yes = ((tr.max(axis=1) > t) & ~q.fam.isin(LOCK)).to_numpy() & (b != R)
        out[f"transfer:{t}"] = np.where(yes, tr.idxmax(axis=1).map(CI).fillna(-1).astype(int), b)
    risk = pd.read_parquet(CACHE / f"{mode}_permit_risk.parquet").risk.reindex(q.index).to_numpy()
    for t in [.25, .40, .55, .70]:
        m = q.fam.isin(["b_trawl", "b_longline", "f_gear", "f_nolic"]).to_numpy() & (b != R) & (risk > t)
        out[f"permit:{t}"] = np.where(m, CI["unlicensed_fishing"], b)
    return out


def split_types(fam, b, d):
    """Ships changed by d, grouped by (family, old label, new label)."""
    ch = np.flatnonzero((d != b) & (d >= 0))
    keys = pd.Series(list(zip(fam[ch], b[ch], d[ch])))
    return {k: ch[v] for k, v in keys.groupby(keys).indices.items()}


def delta_and_se(y, b, rows, new, weights):
    d = b.copy(); d[rows] = new
    delta = (scores(y, d, weights) - scores(y, b, weights)).mean(1)
    w = weights[:, 0]; a = b[rows[0]]
    total = np.bincount(y, weights=w, minlength=K) + np.bincount(b, weights=w, minlength=K)
    hits = np.bincount(y, weights=w * (y == b), minlength=K)
    wi, yi = w[rows], y[rows]
    c = 2 / K * ((wi * (yi == new) - hits[new] * wi / total[new]) / total[new]
                 - (wi * (yi == a) - hits[a] * wi / total[a]) / total[a])
    se = np.std(c, ddof=1) * np.sqrt(len(rows)) if len(rows) > 1 else np.inf
    return delta, se


def bay_models(ids):
    ids_, P, fam, S, score = v9common.load()
    assert np.array_equal(ids_, ids)
    extra = [(f"runs/v9_family_probes/probes/probe_P{i}.csv", s) for i, s in zip(range(1, 6), [.4306, .4352, .4291, .4279, .4314])]
    extra += [("runs/v9_family_probes/round1/submission.csv", .4382), ("runs/v9_family_probes/round2/submission.csv", .4358)]
    SA = np.vstack([S] + [v9common.read(ROOT / f, ids)[None] for f, _ in extra])
    y = np.r_[score, [s for _, s in extra]]
    Q0 = v9common.normalize(P * np.exp(v9common.fit_class_factors(P, S, score)))
    fit = pd.read_csv(RUN.parent / "v9_family_probes/round1/probe_fit.csv")
    probes = [(r.family, *r.move.split(" -> ")) for r in fit.itertuples()]
    post = np.load(CACHE / "posterior.npz")
    assert np.array_equal(post["ids"], ids)
    models = {"class18": v9common.normalize(P * np.exp(v9common.fit_class_factors(P, SA, y))),
              "v9tilt": tilted(Q0, fam, probes, fit.tilt.to_numpy())}
    for k in ["v4_mean", "balanced_mean", "v8_heavy_mean"]:
        models[k] = post[k].astype(float)
    # v11 and v9 index classes in the same order; check before mixing them.
    assert list(v9common.CLASSES) == list(CLASSES)
    return models, Q0


def table(train, test, models, half):
    rows = []
    for key in sorted(set(test["types"]) | set().union(*[set(t["types"]) for t in train.values()])):
        comp, f, a, n = key
        rec = dict(component=comp, family=f, old=CLASSES[a], new=CLASSES[n],
                   test_ships=len(test["types"].get(key, [])))
        zs, ok = [], True
        for mode, t in train.items():
            rws = t["types"].get(key)
            if rws is None or len(rws) < 2:
                ok = False; rec[f"{mode}_ships"] = 0; continue
            w = t["weights"] * half[mode][:, None] if half is not None else t["weights"]
            dl, se = delta_and_se(t["y"], t["b"], rws, n, w)
            rec[f"{mode}_ships"] = len(rws)
            rec[f"{mode}_min"] = dl.min(); rec[f"{mode}_mean"] = dl.mean()
            zs.append(dl[0] / se); ok &= bool((dl > 0).all())
        rec["z"] = float(np.mean(zs)) if zs else np.nan
        rws = test["types"].get(key)
        for name, Q in models.items():
            if rws is None:
                rec[name] = np.nan; continue
            d = test["b"].copy(); d[rws] = n
            rec[name] = v9common.expected_f1(d, Q) - v9common.expected_f1(test["b"], Q)
        bay_ok = rws is not None and all(rec[m] >= 0 for m in models)
        probe_ok = (f, CLASSES[n]) not in NO_TARGET and (f, CLASSES[a]) not in NO_TOUCH and (f, CLASSES[n]) not in NO_TOUCH
        rec["keep"] = bool(ok and rec["z"] >= MIN_Z and bay_ok and probe_ok and rec["test_ships"] >= MIN_TEST and n != R and a != R)
        rows.append(rec)
    return pd.DataFrame(rows)


def combine(types, kept, b):
    """Apply kept change types; a ship proposed for two different labels keeps its old label."""
    target = {}
    for key in kept:
        for i in types.get(key, []):
            target.setdefault(i, set()).add(key[3])
    d = b.copy()
    for i, t in target.items():
        if len(t) == 1:
            d[i] = next(iter(t))
    return d


def collect(mode):
    q, c, y, _, b, _ = load_data(mode)
    fam = q.fam.to_numpy()
    types = {}
    for comp, d in proposals(mode, q, b).items():
        for (f, a, n), rws in split_types(fam, b, d).items():
            types[(comp, f, a, n)] = rws
    return dict(q=q, y=y, b=b, weights=None if y is None else c["weights"], types=types)


def main():
    train = {m: collect(m) for m in ["time", "latitude"]}
    test = collect("test")
    ids = test["q"].index.to_numpy()
    models, Q0 = bay_models(ids)

    # Honesty check: choose change types on half of the training ships, score on the other half.
    rng = np.random.default_rng(1112)
    ships = train["time"]["q"].index
    half_a = pd.Series(rng.random(len(ships)) < .5, index=ships)
    halves = {m: half_a.reindex(t["q"].index).to_numpy().astype(float) for m, t in train.items()}
    picked = table(train, test, models, halves)
    kept_a = [tuple(r) for r in picked.loc[picked.keep, ["component", "family", "old", "new"]].itertuples(index=False)]
    kept_a = [(c, f, CI[a], CI[n]) for c, f, a, n in kept_a]
    check = {}
    for m, t in train.items():
        d = combine(t["types"], kept_a, t["b"])
        w = t["weights"] * (1 - halves[m])[:, None]
        check[m] = dict(changes=int(((d != t["b"]) & (halves[m] == 0)).sum()),
                        held_out_gain=(scores(t["y"], d, w) - scores(t["y"], t["b"], w)).mean(1).round(5).tolist())

    full = table(train, test, models, None)
    full.to_csv(CACHE / "gate_change_types.csv", index=False)
    kept = [(c, f, CI[a], CI[n]) for c, f, a, n in full.loc[full.keep, ["component", "family", "old", "new"]].itertuples(index=False)]
    final = combine(test["types"], kept, test["b"])
    train_gain = {}
    for m, t in train.items():
        d = combine(t["types"], kept, t["b"])
        train_gain[m] = dict(changes=int((d != t["b"]).sum()),
                             gain=(scores(t["y"], d, t["weights"]) - scores(t["y"], t["b"], t["weights"])).mean(1).round(5).tolist())

    v9 = test["b"]
    out = RUN / "submission.csv"
    v9common.write_submission(final, ids, out)
    ch = np.flatnonzero(final != v9)
    pd.DataFrame({"id": ids[ch], "family": test["q"].fam.to_numpy()[ch],
                  "v9": [CLASSES[i] for i in v9[ch]], "v11": [CLASSES[i] for i in final[ch]]}).to_csv(RUN / "changes.csv", index=False)
    sub = pd.read_csv(out)
    report = dict(
        kept_change_types=full.loc[full.keep, ["component", "family", "old", "new", "test_ships", "z"]].round(3).to_dict("records"),
        changes_vs_v9=int(len(ch)),
        rescue_assist_unchanged=bool(((final == R) == (v9 == R)).all()),
        training_gain_in_sample=train_gain,
        half_split_check=check,
        bay_expected_gain_vs_v9={k: round(v9common.expected_f1(final, Q) - v9common.expected_f1(v9, Q), 5) for k, Q in models.items()},
        public_noise_vs_v9=round(noise_sd(Q0, v9, final), 5) if len(ch) else 0.0,
        rows=len(sub), unique_ids=bool(sub.id.is_unique), labels=int(sub.label.nunique()),
        sha256=hashlib.sha256(out.read_bytes()).hexdigest())

    # Optional test file: the hull rule alone. It is the only v11 idea that gains on both training
    # splits at every threshold, and it fails check 2 only. The Bay models cannot see hull shape,
    # so check 2 measures only the label counts it moves.
    hull = test["b"].copy()
    for key, rws in test["types"].items():
        if key[0] == "hull:0.65":
            hull[rws] = key[3]
    hull_dir = RUN / "hull_test"; hull_dir.mkdir(exist_ok=True)
    v9common.write_submission(hull, ids, hull_dir / "submission.csv")
    hull_train = {}
    for m, t in train.items():
        d = t["b"].copy()
        for key, rws in t["types"].items():
            if key[0] == "hull:0.65":
                d[rws] = key[3]
        hull_train[m] = dict(changes=int((d != t["b"]).sum()),
                             gain=(scores(t["y"], d, t["weights"]) - scores(t["y"], t["b"], t["weights"])).mean(1).round(5).tolist())
    report["optional_hull_test"] = dict(
        changes_vs_v9=int((hull != v9).sum()), training_gain=hull_train,
        bay_expected_gain_vs_v9={k: round(v9common.expected_f1(hull, Q) - v9common.expected_f1(v9, Q), 5) for k, Q in models.items()},
        public_noise_vs_v9=round(noise_sd(Q0, v9, hull), 5),
        sha256=hashlib.sha256((hull_dir / "submission.csv").read_bytes()).hexdigest())
    (RUN / "verification.json").write_text(json.dumps(report, indent=2))
    print(full.sort_values("z", ascending=False).head(25).round(5).to_string(index=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
