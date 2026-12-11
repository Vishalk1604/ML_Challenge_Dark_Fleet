# Dark Fleet solution

## Goal and plan

Predict one of 18 behaviours per test ship. Macro-F1 averages each class's F1 equally. The public subset covers about 30% of ships. A score on the training sea cannot establish the final rank.

1. Check the three splits, duplicates, missing fields and distribution shifts. Train a small baseline.
2. Reconstruct motion, proximity to ports, licences, protected-zone overlap, registration history and encounters between ships. Use only the supplied data.
3. Hold out complete groups. Score on untouched field reports. Use independent predictions for each training ship to rank possible label errors. Preserve the original labels.
4. Compare model families, investigate the main confusions, and test whether handling noisy reports improves held-out macro-F1.
5. Verify every prediction against the sample format. Keep each experiment under this directory.

