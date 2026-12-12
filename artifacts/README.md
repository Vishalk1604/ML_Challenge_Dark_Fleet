# artifacts/

Intermediate outputs written by the code in `versions/`. Only what `final.py` needs to rebuild every submission without retraining is committed:

| File | Written by | Content |
|---|---|---|
| `X_train.parquet`, `X_test.parquet` | `prep.py` | ship-level features (also define the row order) |
| `y_train.npy` | `labels.py` | training labels as class ids |
| `families_v1.parquet`, `families_v2.parquet`, `families_v3.parquet` | each version's `families.py` | signature family of every ship (v3 rules are used by runs v3 and v4) |
| `oof_<model>.npy` | model scripts | 5-fold out-of-fold class probabilities on the training ships |
| `ptest_<model>.npy` | model scripts | test probabilities (refit or fold average) |
| `seq/test_ids.npy` | `seqprep.py` | test ship order of the sequence tensors |
| `logs/log_nn*.txt` | `seqnn.py` | per-epoch training logs of the GPU runs |

Models: `lgb2`, `lgb3` (LightGBM), `et1` (ExtraTrees), `nn1`, `nn2` (sequence network, seeds 0 and 1), `nn3` (sequence-only network, not used in the final blend).
Everything else here (`F_*`, `hp_*`, `jumps_*`, `S_*`, `seq/*_x.npy`, ...) is rebuilt by `versions/v4_ensemble/run_all.sh`.

`v5/` holds the small inputs of `versions/v5_fleet_decisions/final.py` (per-split decisions, v4 probabilities and weights, encounter evidence, a few ship features). `run_pipeline.py` writes it.

`v6/swap_inference.parquet` contains test scores for pairs of candidate labels. `v6/swap_gate.csv` lists the motion families selected on both source splits. V6 reads these two files to reproduce its pairwise exchanges. [V6 pipeline](../versions/v6_prevalence/README.md)
