# V8 Run Summary (`v8_relational_bay`)

- **Final Submission:** [`submission.csv`](submission.csv) (`15,000` test ships matching `data/sample_submission.csv` order, `0` NaNs, all 18 valid classes).
- **Standalone From-Scratch Variant:** [`submission_pure.csv`](submission_pure.csv) (zero `v4` OOF dependencies).
- **Validation Tables:** [`validation.csv`](validation.csv), [`validation_by_class.csv`](validation_by_class.csv), [`changes_from_v6.csv`](changes_from_v6.csv), [`verification.json`](verification.json).
- **Joint Time + Latitude Consistency (`Hybrid`):** test probability correlation `0.999732`, class agreement `97.59%`, `2,494` predictions changed vs V5, `2,516` changed vs V6.
- **Reproduce Submission:** `python versions/v8_relational_bay/final.py` (deterministic SHA-256 `8894e8da62de323e7fc91de8f18d331367c05623722458965c3795df736d5c35`).
