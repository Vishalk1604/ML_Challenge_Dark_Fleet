"""Probe submission: label each test ship by its physically natural behaviour (ignores training-label proportions).
python versions/v1_lgbm_family/probe_physics.py -> runs/v1_probe_physics_rules/submission.csv
"""
import os
import numpy as np, pandas as pd
F = pd.read_parquet('artifacts/families_v1.parquet'); F = F[F.split == 'test'].fam
X = pd.read_parquet('artifacts/X_test.parquet', columns=['vessel_type', 'near_port_km', 'shore_med'])
MAP = {'f_dims': 'identity_swap', 'f_spoof': 'gps_spoofing', 'f_tow': 'rescue_assist', 'f_distress': 'drifting_breakdown',
       'f_catch': 'catch_transshipment', 'f_fuel': 'fuel_transfer', 'f_dark': 'going_dark', 'f_mpa': 'mpa_fishing',
       'f_gear': 'unlicensed_fishing', 'f_nolic': 'unlicensed_fishing', 'f_sanction': 'sanctions_tanker',
       'b_trawl': 'trawling', 'b_longline': 'longlining', 'b_purse': 'purse_seining', 'b_transit_cargo': 'cargo_transit',
       'b_transit_tanker': 'tanker_transit', 'b_transit_other': 'cargo_transit', 'b_drift': 'drifting_breakdown',
       'b_drift_f': 'drifting_breakdown', 'b_other': 'fuel_transfer'}
lab = F.map(MAP)
res = F == 'b_research'
lab[res] = np.where(X.vessel_type.reindex(F.index)[res] == 'research', 'research_survey', 'trawling')
anc = F.isin(['b_anchor', 'f_pair'])
lab[anc] = np.where(X.near_port_km.reindex(F.index)[anc] < 30, 'at_anchor', 'rendezvous_wait')
sub = pd.read_csv('data/sample_submission.csv')
sub['label'] = sub.id.map(lab)
assert sub.label.notna().all() and len(sub) == 15000
os.makedirs('runs/v1_probe_physics_rules', exist_ok=True)
sub.to_csv('runs/v1_probe_physics_rules/submission.csv', index=False)
print(sub.label.value_counts().to_string())
