"""Rebuild every uploaded submission from the committed model outputs and check it matches the file in runs/
(probabilities to within 1e-9, CSV files exactly apart from line endings).
python verify_runs.py
Runs the exact commands from the README. A rebuilt file that differs is saved next to the original as <name>.rebuilt,
and the committed original is put back.
"""
import io, os, subprocess, sys
import numpy as np

V9 = 'versions/v9_family_probes'
RUNS = [
    ('v9_family_probes (final, 0.4382)', f'{V9}/finalize.py --scores runs/v9_family_probes/round1/probe_scores.csv '
     '--out runs/v9_family_probes/round1', ['runs/v9_family_probes/round1/submission.csv']),
    ('v9 round 2, uploaded as v9b (0.4358)', f'{V9}/finalize.py --scores runs/v9_family_probes/round2/probe_scores.csv '
     '--out runs/v9_family_probes/round2', ['runs/v9_family_probes/round2/submission.csv']),
    ('v9 probes P1-P5 (0.4306, 0.4352, 0.4291, 0.4279, 0.4314)', f'{V9}/make_probes.py',
     [f'runs/v9_family_probes/probes/probe_P{i}.csv' for i in range(1, 6)]),
    ('v7_track_kernels (0.4379)', 'versions/v7_track_kernels/leaderboard_mix.py', ['runs/v7_track_kernels/submission.csv']),
    ('v6_prevalence (0.4362)', 'versions/v6_prevalence/final.py', ['runs/v6_prevalence/submission.csv']),
    ('v5_fleet_decisions (0.4361)', 'versions/v5_fleet_decisions/final.py', ['runs/v5_fleet_decisions/submission.csv']),
    ('v4_ensemble (0.4325)', 'versions/v4_ensemble/final.py',
     ['runs/v4_ensemble/submission.csv', 'runs/v4_ensemble/test_probabilities.npy']),
    ('v3_label_shift (0.4322)', 'versions/v3_label_shift/final.py',
     ['runs/v3_label_shift/submission.csv', 'runs/v3_label_shift/test_probabilities.npy']),
    ('v2_tabular_ensemble (0.4005)', 'versions/v2_tabular_ensemble/final.py',
     ['runs/v2_tabular_ensemble/submission.csv', 'runs/v2_tabular_ensemble/test_probabilities.npy']),
    ('v1_lgbm_family (0.3961)', 'versions/v1_lgbm_family/final.py',
     ['runs/v1_lgbm_family/submission.csv', 'runs/v1_lgbm_family/test_probabilities.npy']),
    ('v1_probe_physics_rules (0.2962)', 'versions/v1_lgbm_family/probe_physics.py', ['runs/v1_probe_physics_rules/submission.csv']),
    ('label_errors (617 ships)', 'versions/v4_ensemble/label_errors.py', ['runs/label_errors/suspected_label_errors.csv']),
]



def matches(path, original):
    """Same content: CSV line endings may differ between systems; probabilities may differ in the last decimals."""
    new = open(path, 'rb').read()
    if path.endswith('.npy'):
        a, b = np.load(io.BytesIO(original)), np.load(path)
        return a.shape == b.shape and np.allclose(a, b, rtol=0, atol=1e-9)
    return new.replace(b'\r\n', b'\n') == original.replace(b'\r\n', b'\n')


if not os.path.isdir('versions') or not os.path.isdir('runs'):
    sys.exit('Run this from the repository root: python verify_runs.py')
for f in ['data/sample_submission.csv', 'data/train_labels.csv']:
    if not os.path.exists(f):
        sys.exit(f'Missing {f}: put the competition files in data/ (see data/README.md)')

ok = True
for name, cmd, files in RUNS:
    orig = {f: open(f, 'rb').read() for f in files}
    r = subprocess.run([sys.executable] + cmd.split(), capture_output=True, text=True)
    if r.returncode != 0:
        print(f'FAILED     {name}\n  python {cmd}\n{r.stderr[-2000:]}')
        ok = False
        for f, b in orig.items():
            open(f, 'wb').write(b)
        continue
    for f in files:
        same = matches(f, orig[f])
        if not same:
            os.replace(f, f + '.rebuilt')
        open(f, 'wb').write(orig[f])   # leave runs/ exactly as committed
        if not same:
            ok = False
        print(f"{'SAME' if same else 'DIFFERENT':10s} {f}" + ('' if same else f'  (rebuilt copy: {f}.rebuilt)'))
print('\nAll uploaded files reproduced.' if ok else '\nSome files did not reproduce; see above.')
sys.exit(0 if ok else 1)
