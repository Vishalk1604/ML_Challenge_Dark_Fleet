"""Compare visited grid cells with every issued fishing permit, regardless of validity."""
from importlib import import_module

import numpy as np
import pandas as pd

from common import CACHE, RUN, SPLITS, labels, read, save_submission
from dataset import load
from optimization import folds

shift = import_module("12_shift")
decisions = import_module("15_decisions")
family_model = import_module("11_conditional")


def footprint(split):
    region = "AS" if split == "train" else "BB"
    sectors = read("sectors").query("region == @region")
    positions = pd.read_parquet(CACHE / f"positions_{split}.parquet", columns=["ship_id", "lat", "lon"])
    lat0, lon0 = sectors.lat_min.min(), sectors.lon_min.min()

    def grid(lat, lon):
        # Encode signed cell coordinates separately to handle observations outside the grid.
        row = np.floor((lat - lat0) / 2).astype("int32")
        col = np.floor((lon - lon0) / 2).astype("int32")
        return row.astype("int64") * 65536 + col

    positions["cell"] = grid(positions.lat, positions.lon)
    visits = positions.groupby(["ship_id", "cell"], observed=True).size().rename("pings").reset_index()
    permits = read("licences").merge(sectors, on="sector_id", validate="many_to_one")
    permits["cell"] = grid(permits.lat_min, permits.lon_min)
    permits = permits[permits.ship_id.isin(positions.ship_id.cat.categories)]
    pairs = permits[["ship_id", "cell"]].drop_duplicates().assign(issued=True)
    union = visits.merge(pairs, on=["ship_id", "cell"], how="outer", validate="one_to_one")
    union["visited"] = union.pings.notna()
    union["matched"] = union.visited & union.issued.eq(True)
    union["covered_pings"] = union.pings.where(union.matched, 0)
    union["unused"] = ~union.visited
    agg = union.groupby("ship_id", observed=True)[["visited", "matched", "unused", "covered_pings", "pings"]].sum()
    agg["overlap"] = agg.matched / (agg.visited + agg.unused)
    agg["share_covered"] = agg.covered_pings / agg.pings
    return agg


def groups(data, coverage):
    original = family_model.groups(data)
    family = original.copy()
    fishing = original.isin(["slow_fishing", "licence_question", "licence_short", "gear_slow"])
    # An issued permit exists, yet none of its sectors contains even one observed ping.
    misplaced = fishing & coverage.matched.eq(0) & coverage.unused.gt(0)
    family.loc[misplaced] = "all_permits_elsewhere"
    return family


def predict(data, family, y, bay, ids, mode, core, specialist, power, strength, validation):
    prior, mix, _ = shift.transfer_joint(family, y, bay)
    p = decisions.probabilities(family, y, ids, core, specialist, prior, power, strength)
    weights = family.loc[ids].map(mix) if validation else np.ones(len(ids))
    return decisions.allocate(p, family, weights)


CONFIGS = {"partial_clean": (0.25, 0.6), "balanced_clean": (0.375, 0.6), "moderate_clean": (0.5, 0.6)}


def main():
    data = load()
    coverage = pd.concat([footprint(split) for split in SPLITS]).loc[data.index]
    coverage.to_parquet(CACHE / "16_permits.parquet")
    family = groups(data, coverage)
    original = family_model.groups(data)
    y = labels().loc[data.index[data.split == "train"]]
    bay = data.index[data.split == "unlabelled"]
    test = data.index[data.split == "test"]
    table = pd.crosstab([original.loc[y.index], family.loc[y.index]], y)
    table.to_csv(RUN / "16_permit_family_counts.csv")
    print("All issued permits outside the track, by region and split", data[family == "all_permits_elsewhere"].split.value_counts().to_dict(), flush=True)
    for mode in ["time", "latitude"]:
        fold = folds(data.loc[y.index], mode)
        core = pd.read_parquet(RUN / ("04_core.parquet" if mode == "time" else "07_lat_core.parquet"))
        specialist = pd.read_parquet(RUN / f"11_{mode}_prob.parquet")
        reference = pd.read_csv(RUN / f"12_{mode}_predictions.csv", index_col="ship_id").loc[y.index]
        result = pd.DataFrame({"reported": y, "fold": fold, "family": family.loc[y.index]})
        for name, (power, strength) in CONFIGS.items():
            for i in range(5):
                ids = fold.index[fold == i]
                result.loc[ids, name] = predict(data, family, y[fold != i], bay, ids, mode, core, specialist, power, strength, True)
            if mode == "time":
                pred = predict(data, family, y, bay, test, mode, core, specialist, power, strength, False)
                save_submission(pred, RUN / f"16_{name}_submission.csv")
        result.to_csv(RUN / f"16_{mode}_predictions.csv")
        rows = []
        for name in CONFIGS:
            row = {"candidate": name, "ordinary": shift.reference(y, result[name], None)}
            for scenario in ["0", "0.5", "1"]:
                row[f"scenario_{scenario}"] = shift.reference(y, result[name], reference["w" + scenario])
            rows.append(row)
        scores = pd.DataFrame(rows)
        scores.to_csv(RUN / f"16_{mode}_scores.csv", index=False)
        print(mode, scores.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

