"""Run v5 (public macro-F1 0.4361, the best): rebuild the submission from the committed inputs in artifacts/v5/.
python versions/v5_fleet_decisions/final.py      (from the repository root, under a minute)

This is the last decision step of the pipeline (deployment_check.py): each change away from v4 must be supported
by both the time-trained and the latitude-trained policy, or by direct physical evidence.
Writes runs/v5_fleet_decisions/submission.csv. run_pipeline.py rebuilds the inputs themselves.
"""
import numpy as np
import pandas as pd
from challenger import ART, OUT, RESULT
from deployment_check import run

x = pd.read_parquet(RESULT / "decision_features.parquet")
y = np.load(ART / "y_train.npy")
assert np.array_equal(x.index[x.split == "train"].to_numpy(dtype=str), np.load(RESULT / "time_expert_scores.npz")["ids"])
run(x, y, "test")
(OUT / "submission.csv").write_bytes((RESULT / "v5.csv").read_bytes())
print("runs/v5_fleet_decisions/submission.csv written")
