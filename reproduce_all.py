"""Rebuild EVERYTHING from the raw competition data and compare it with the uploaded files.

    python reproduce_all.py                    full retrain, including the two GPU networks (about 2 hours)
    python reproduce_all.py --no-gpu           everything except network training: uses the saved network outputs (about 30 min)
    python reproduce_all.py --resume           continue after an interruption (add the same options as before)
    python reproduce_all.py --gpu-python PATH  use another Python environment (with torch + CUDA) for the networks

The work happens in a separate folder, full_rebuild/, which starts with only the code and data/. No saved model
output, feature table or submission is reused (except the network outputs with --no-gpu), and nothing in the
repository is changed. At the end, full_rebuild/REPORT.md lists how each rebuilt file compares with the upload.
"""
import argparse, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'full_rebuild'
DATA = ['train_pings.parquet', 'test_pings.parquet', 'unlabelled_pings.parquet', 'train_labels.csv', 'sample_submission.csv',
        'vessels.csv', 'registry_history.csv', 'port_calls.csv', 'licences.csv', 'ports.csv', 'protected_zones.csv', 'sectors.csv']
VERSIONS = ['v0_baseline', 'v1_lgbm_family', 'v2_tabular_ensemble', 'v3_label_shift', 'v4_ensemble', 'v5_fleet_decisions']
V0, V1, V2, V3, V4, V5 = [f'versions/{v}' for v in VERSIONS]
NN_OUTPUTS = [f'{k}_{n}.npy' for k in ['oof', 'ptest'] for n in ['nn1', 'nn2']]

# (uploaded file, public score, where the rebuild writes it)
UPLOADS = [
    ('runs/v0_baseline/submission_partial_clean.csv', '0.4138', f'{V0}/runs/16_partial_clean_submission.csv'),
    ('runs/v0_baseline/submission.csv', '0.4166', f'{V0}/runs/16_balanced_clean_submission.csv'),
    ('runs/v0_baseline/submission_moderate_clean.csv', '0.4228', f'{V0}/runs/16_moderate_clean_submission.csv'),
    ('runs/v1_probe_physics_rules/submission.csv', '0.2962', 'runs/v1_probe_physics_rules/submission.csv'),
    ('runs/v1_lgbm_family/submission.csv', '0.3961', 'runs/v1_lgbm_family/submission.csv'),
    ('runs/v2_tabular_ensemble/submission.csv', '0.4005', 'runs/v2_tabular_ensemble/submission.csv'),
    ('runs/v3_label_shift/submission.csv', '0.4322', 'runs/v3_label_shift/submission.csv'),
    ('runs/v4_ensemble/submission.csv', '0.4325', 'runs/v4_ensemble/submission.csv'),
    ('runs/v5_fleet_decisions/submission.csv', '0.4361', 'runs/v5_fleet_decisions/submission.csv'),
]


def steps(use_gpu):
    """(name, folder to run in, which python, arguments)"""
    s = []
    def add(name, args, cwd='.', py='cpu'):
        s.append((name, cwd, py, args.split()))
    # 1. features
    add('features', f'{V4}/features.py')
    add('prepare', f'{V4}/prep.py')
    add('labels', f'{V4}/labels.py')
    add('signature_features', f'{V4}/sigfeats.py')
    add('families_v1', f'{V1}/families.py')
    add('families_v2', f'{V2}/families.py')
    add('families_v3', f'{V4}/families.py')
    # 2. training
    add('train_lightgbm', f'{V4}/model2.py lgb2')
    add('network_inputs', f'{V4}/seqprep.py')
    add('train_lightgbm_family', f'{V4}/model3.py lgb3')
    add('train_extratrees', f'{V4}/model3.py et1')
    if use_gpu:
        add('train_network_seed0_GPU', f'{V4}/seqnn.py --tag nn1 --seed 0', py='gpu')
        add('train_network_seed1_GPU', f'{V4}/seqnn.py --tag nn2 --seed 1', py='gpu')
    # 3. submissions v1-v4 and wrong labels
    add('submission_v1', f'{V1}/final.py')
    add('submission_v1_probe', f'{V1}/probe_physics.py')
    add('submission_v2', f'{V2}/final.py')
    add('submission_v3', f'{V3}/final.py')
    add('submission_v4', f'{V4}/final.py')
    add('wrong_labels', f'{V4}/label_errors.py')
    # 4. v0 baseline (its own features and models; v5 also needs them)
    for script in ['02_features.py', '03_encounters.py', 'dataset.py', '04_models.py lgb et core', '07_transfer.py',
                   '09_signal_search.py', '10_motion.py', '11_conditional.py', '12_shift.py', '16_permits.py']:
        add('v0_' + script.split('.py')[0], script, cwd=V0)
    # 5. v5, the best submission
    add('submission_v5', f'{V5}/run_pipeline.py')
    return s


def prepare_workspace(use_gpu, resume):
    missing = [f for f in DATA if not (ROOT / 'data' / f).exists()]
    if missing:
        sys.exit('Missing in data/: ' + ', '.join(missing))
    if WORK.exists() and not resume:
        sys.exit(f'{WORK} already exists. Delete that folder for a fresh run, or add --resume to continue it.')
    if WORK.exists():
        return
    for sub in ['data', 'artifacts', 'logs', 'done']:
        (WORK / sub).mkdir(parents=True)
    for v in VERSIONS:   # code only
        shutil.copytree(ROOT / 'versions' / v, WORK / 'versions' / v,
                        ignore=shutil.ignore_patterns('__pycache__', 'cache', 'runs', 'outputs'))
    for f in DATA:
        shutil.copy2(ROOT / 'data' / f, WORK / 'data' / f)
    # a list of suspected labels from v0, used only for the merged label review (not for any prediction)
    ref = 'archive/v0_baseline_workspace/outputs/suspected_label_errors.csv'
    (WORK / ref).parent.mkdir(parents=True)
    shutil.copy2(ROOT / ref, WORK / ref)
    if not use_gpu:
        for f in NN_OUTPUTS:
            shutil.copy2(ROOT / 'artifacts' / f, WORK / 'artifacts' / f)


def report(use_gpu, seconds):
    import pandas as pd
    lines = ['# Full rebuild report', '',
             f"Mode: {'full retrain including the GPU networks' if use_gpu else 'no GPU (saved network outputs reused)'}",
             f'Time spent in this session: {seconds / 60:.0f} minutes', '',
             '| Uploaded file | Public F1 | Ships that differ (of 15,000) |', '|---|---|---|']
    for up, score, new in UPLOADS:
        a = pd.read_csv(ROOT / up).set_index('id').label
        b = pd.read_csv(WORK / new).set_index('id').label.reindex(a.index)
        n = int((a != b).sum())
        lines.append(f"| `{up}` | {score} | {'0 (identical labels)' if n == 0 else n} |")
    a = pd.read_csv(ROOT / 'runs/label_errors/suspected_label_errors.csv').ship_id
    b = pd.read_csv(WORK / 'runs/label_errors/suspected_label_errors.csv').ship_id
    lines += ['', f'Suspected wrong labels: uploaded list {len(a)}, rebuilt list {len(b)}, {len(set(a) & set(b))} ships in both.']
    text = '\n'.join(lines) + '\n'
    (WORK / 'REPORT.md').write_text(text, encoding='utf-8')
    print('\n' + text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--no-gpu', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--gpu-python', default=sys.executable)
    args = ap.parse_args()
    use_gpu = not args.no_gpu
    if use_gpu:
        check = 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
        if subprocess.run([args.gpu_python, '-c', check], capture_output=True).returncode != 0:
            sys.exit(f'No usable CUDA GPU from {args.gpu_python}. Install the CUDA build of torch (see README), '
                     'pass --gpu-python, or run with --no-gpu.')
    prepare_workspace(use_gpu, args.resume)
    python = {'cpu': sys.executable, 'gpu': args.gpu_python}
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    todo = steps(use_gpu)
    start = time.time()
    for i, (name, cwd, py, cmd) in enumerate(todo, 1):
        marker = WORK / 'done' / name
        if marker.exists():
            print(f'[{i:2d}/{len(todo)}] {name}: already done', flush=True)
            continue
        log = WORK / 'logs' / f'{i:02d}_{name}.log'
        print(f'[{i:2d}/{len(todo)}] {name} ... (started {time.strftime("%H:%M")}, log: {log.relative_to(ROOT)})', flush=True)
        t = time.time()
        with open(log, 'w', encoding='utf-8') as out:
            code = subprocess.run([python[py], '-B'] + cmd, cwd=WORK / cwd, env=env, stdout=out, stderr=subprocess.STDOUT).returncode
        if code != 0:
            print(log.read_text(encoding='utf-8', errors='replace')[-3000:])
            sys.exit(f'Step "{name}" failed. After fixing it, rerun with --resume.')
        marker.touch()
        print(f'          done in {(time.time() - t) / 60:.1f} min', flush=True)
    report(use_gpu, time.time() - start)


if __name__ == '__main__':
    main()
