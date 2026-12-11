"""Save the small set of inputs that final.py needs, so v5 can be rebuilt without the large v0 caches.
Run by run_pipeline.py. Writes artifacts/v5/decision_features.parquet and trims the saved score files."""
import numpy as np
from challenger import RESULT, data

x = data()
x = x[x.split.isin(["train", "test"])]
x[["split", "arch", "fam", "old_draught_r", "old_speed_s", "old_sector_km_min", "old_valid"]].to_parquet(RESULT / "decision_features.parquet")
for mode in ["time", "latitude", "test"]:
    c = dict(np.load(RESULT / f"{mode}_expert_scores.npz"))
    np.savez_compressed(RESULT / f"{mode}_expert_scores.npz", **{k: c[k] for k in ["ids", "fold", "v4", "weights"]})
print("exported inputs for final.py")
