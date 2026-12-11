# v0 baseline pipeline (public 0.4228 at best)

The first full pipeline for this problem, kept as a separate code version. The final solution (later folders in `versions/`) replaced it (see the main README).

**Approach:** ship-level features (motion, ports, licences, protected zones, registry history, encounters), LightGBM / ExtraTrees with group hold-outs, a behaviour-family posterior, a prior-shift adjustment towards the Bay of Bengal, noisy-label handling, and expected-F1 decisions.

## Run (from this folder)

Needs only `requirements.txt` and the competition files in `../../data/`. Writes caches to `cache/` and outputs to `runs/`. About 5 to 12 minutes on a laptop CPU.

```bash
cd versions/v0_baseline
python 02_features.py            # track features + positions             -> cache/track_*.parquet, cache/positions_*.parquet
python 03_encounters.py          # ship-to-ship encounters                 -> cache/pair_*.parquet
python dataset.py                # joined ship table                       -> cache/data.parquet
python 04_models.py lgb et core  # LightGBM, ExtraTrees, signature model   -> runs/04_*.parquet
python 07_transfer.py            # behaviour families, latitude hold-out   -> runs/07_lat_*.parquet
python 09_signal_search.py       # context signals                         -> cache/09_context.parquet
python 10_motion.py              # motion spectra                          -> cache/10_motion.parquet
python 11_conditional.py         # family-conditional specialist models    -> runs/11_*_prob.parquet
python 12_shift.py               # Bay of Bengal prior shift               -> runs/12_*_predictions.csv
python 16_permits.py             # permit coverage + final decisions       -> runs/16_balanced_clean_submission.csv
```

`16_permits.py` also imports `14_noise.py` and `15_decisions.py` (no separate run needed). The other scripts (`00`, `01`, `08`, `13`) are side experiments. `16_permits.py` writes all three uploaded variants (`16_partial_clean`, `16_balanced_clean`, `16_moderate_clean`); the uploaded copies are in [`runs/v0_baseline/`](../../runs/v0_baseline). Rebuilt from a clean folder, they differ from the uploads on 10 (balanced), 8 (moderate) and 16 (partial) of 15,000 ships.

**Reproducibility:** run in this order from a clean folder, the chain gives 14,990 of the 15,000 uploaded labels (99.93%), and the same result on every rerun. The 10 that differ trace back to last-bit floating-point differences (< 1e-15) in encounter distances between the original run and now. Those tip a few ExtraTrees splits in `11_conditional.py`.
