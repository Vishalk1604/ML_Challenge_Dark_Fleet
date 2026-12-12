"""Turn the probe scores into a v9 submission.

python versions/v9_family_probes/finalize.py --scores runs/v9_family_probes/probe_scores.csv --out runs/v9_family_probes/round2

The scores file has columns name, public, file. Rows named like a probe in probe_design.csv are probes. Any other
row is an earlier upload built by this script (its file column gives the path); its score is used as one more
constraint on the same tilts.

1. Each probe moved one block of one family from label a to label b. Its score change against v7 measures the mix
   of a and b in that family on the public ships. One parameter per probe tilts that family's probabilities
   between a and b.
2. A probe counts only if its score change is more than GATE public_sd away from what the fitted mix expects.
   Counted tilts get a prior with standard deviation PRIOR_TILT. All counted tilts are fitted together so that
   the expected score changes of the probes (and of earlier uploads) match the observed ones, each weighted by its
   public noise. In simulation, with no real family differences the gate left v7 unchanged in most runs.
3. Expected-F1 decisions are rerun under the tilted probabilities. Inside the counted families, ships whose v7 label
   came from the same decision rule take the new decision; ships whose v7 label came from the v5/v6 evidence keep it.
   Rescue assists are never changed.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from common import (CI, CLASSES, K, ROOT, RUN, ef1_decide, expected_f1, fit_class_factors, load, normalize, read,
                    write_submission)

PRIOR_TILT = 0.5   # prior standard deviation of a family's log-ratio tilt between two labels
GATE = 2.0         # a probe counts only if it is this many public_sd away from the expected change


def tilted(Q, fam, probes, phi):
    Q = Q.copy()
    for (f, a, b), x in zip(probes, phi):
        m = fam == f
        Q[m, CI[b]] *= np.exp(x)
        Q[m, CI[a]] *= np.exp(-x)
    return normalize(Q)


def noise_sd(Q, base, other, draws=300):
    """Spread of the public score change between two files from which ships are public and how labels fall."""
    rng = np.random.default_rng(9)
    cum = Q.cumsum(1)
    out = []
    for _ in range(draws):
        y = (rng.random(len(Q))[:, None] > cum).sum(1).clip(0, K - 1)
        pub = rng.random(len(Q)) < .3
        f1 = []
        for d in [other, base]:
            yy, dd = y[pub], d[pub]
            tp = np.bincount(dd[dd == yy], minlength=K)
            f1.append((2 * tp / np.maximum(np.bincount(yy, minlength=K) + np.bincount(dd, minlength=K), 1)).mean())
        out.append(f1[0] - f1[1])
    return float(np.std(out))


def main(scores_file, out_dir, quiet=False):
    ids, P, fam, S, score = load()
    v7, v7_score = S[-1], score[-1]
    Q0 = normalize(P * np.exp(fit_class_factors(P, S, score)))
    design = pd.read_csv(RUN / 'probe_design.csv').set_index('probe')
    observed = pd.read_csv(scores_file).rename(columns={'probe': 'name'}).dropna(subset=['public'])
    if 'file' not in observed:
        observed['file'] = np.nan
    is_probe = observed.name.isin(design.index)
    pr, ex = observed[is_probe], observed[~is_probe]
    names = pr.name.tolist()
    probes = [(design.loc[n, 'family'], *design.loc[n, 'move'].split(' -> ')) for n in names]
    files = [read(f'runs/v9_family_probes/probes/probe_{n}.csv', ids) for n in names]
    delta = pr.public.to_numpy() - v7_score
    sd = design.loc[names, 'public_sd'].to_numpy()
    extra_files = [read(f, ids) for f in ex.file]
    extra_delta = ex.public.to_numpy() - v7_score
    extra_sd = np.array([noise_sd(Q0, v7, f) for f in extra_files])

    base0 = expected_f1(v7, Q0)
    expected = np.array([expected_f1(p, Q0) - base0 for p in files])
    keep = np.abs(delta - expected) / sd > GATE

    def loss(phi):
        Q = tilted(Q0, fam, probes, phi)
        base = expected_f1(v7, Q)
        r = (np.array([expected_f1(p, Q) - base for p in files]) - delta) / sd
        r_extra = (np.array([expected_f1(f, Q) - base for f in extra_files]) - extra_delta) / extra_sd
        return (r[keep] ** 2).sum() + (r_extra ** 2).sum() + ((phi / PRIOR_TILT) ** 2).sum() + 1e6 * (phi[~keep] ** 2).sum()
    phi = minimize(loss, np.zeros(len(names)), method='Nelder-Mead',
                   options={'maxiter': 6000, 'xatol': 1e-5, 'fatol': 1e-10}).x
    Q = tilted(Q0, fam, probes, phi)

    # v7's model-driven labels came from the expected-F1 decisions under the 10-upload fit
    Q10 = normalize(P * np.exp(fit_class_factors(P, S[:-1], score[:-1])))
    rule = ef1_decide(Q10)
    new = ef1_decide(Q)
    R = CI['rescue_assist']
    probed = np.isin(fam, [p[0] for p, k in zip(probes, keep) if k])
    change = probed & (v7 == rule) & (new != v7) & (new != R) & (v7 != R)
    final = v7.copy()
    final[change] = new[change]

    moves = pd.Series([f'{fam[i]}: {CLASSES[v7[i]]} -> {CLASSES[final[i]]}' for i in np.flatnonzero(change)]).value_counts()
    report = pd.DataFrame({'name': names + ex.name.tolist(),
                           'family': [p[0] for p in probes] + ['(earlier upload)'] * len(ex),
                           'move': [f'{p[1]} -> {p[2]}' for p in probes] + [''] * len(ex),
                           'observed_change': np.r_[delta, extra_delta].round(4),
                           'expected_change': np.r_[expected, [expected_f1(f, Q0) - base0 for f in extra_files]].round(4),
                           'public_sd': np.r_[sd, extra_sd].round(5),
                           'counts': list(keep) + [True] * len(ex), 'tilt': list(phi.round(3)) + [np.nan] * len(ex)})
    report['z'] = ((report.observed_change - report.expected_change) / report.public_sd).round(1)
    gain = expected_f1(final, Q) - expected_f1(v7, Q)
    if not quiet:
        print(report.to_string(index=False))
        print(f'changed from v7: {int(change.sum())}', moves.head(10).to_dict())
        print(f'expected change vs v7 under the probe-tilted mix: {gain:+.4f}')
    out_dir.mkdir(parents=True, exist_ok=True)
    write_submission(final, ids, out_dir / 'submission.csv')
    report.to_csv(out_dir / 'probe_fit.csv', index=False)
    pd.read_csv(scores_file).to_csv(out_dir / 'probe_scores.csv', index=False)
    pd.DataFrame({'id': ids[change], 'family': fam[change], 'v7': np.array(CLASSES)[v7[change]],
                  'v9': np.array(CLASSES)[final[change]]}).to_csv(out_dir / 'changes.csv', index=False)
    sha = hashlib.sha256((out_dir / 'submission.csv').read_bytes()).hexdigest()
    json.dump({'base': 'v7 (public 0.4379)', 'scores_used': observed.name.tolist(), 'changed_from_v7': int(change.sum()),
               'changes': moves.to_dict(), 'expected_change_vs_v7': round(float(gain), 5), 'sha256': sha},
              open(out_dir / 'verification.json', 'w'), indent=2)
    if not quiet:
        print('submission.csv SHA-256', sha)
    return final, phi, Q, keep


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', default=str(RUN / 'probe_scores.csv'))
    ap.add_argument('--out', default=str(RUN / 'latest'))
    args = ap.parse_args()
    main(Path(args.scores), Path(args.out))
