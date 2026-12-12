"""Build the v9 probe files: v7 with one family block relabelled, to measure that family's label mix in the Bay of Bengal.

python versions/v9_family_probes/make_probes.py
Writes runs/v9_family_probes/probes/probe_<n>.csv and probes.csv (which ships each probe moves).
"""
import numpy as np
import pandas as pd
from common import K, CI, CLASSES, PROBES, RUN, ROOT, expected_f1, fit_class_factors, load, normalize, write_submission

# family, label in v7, new label, how many ships (None = all of them), order: ships most likely to be the new label first
DESIGN = [('P1', 'b_drift_f', 'drifting_breakdown', 'at_anchor', None),
          ('P2', 'b_drift', 'at_anchor', 'drifting_breakdown', 500),
          ('P3', 'b_anchor', 'rendezvous_wait', 'at_anchor', 430),
          ('P4', 'b_trawl', 'unlicensed_fishing', 'longlining', None),
          ('P5', 'b_transit_cargo', 'tanker_transit', 'cargo_transit', 1000)]


def macro_f1(y, d):
    tp = np.bincount(d[d == y], minlength=K)
    return (2 * tp / np.maximum(np.bincount(y, minlength=K) + np.bincount(d, minlength=K), 1)).mean()


def public_noise(Q, v7, probe, fam, f, a, b, draws=300):
    """How much the probe's public score change varies from which ships are public and how their labels fall,
    and how much it moves per unit of tilt between a and b in the family."""
    rng = np.random.default_rng(9)
    cum = Q.cumsum(1)
    out = []
    for _ in range(draws):
        y = (rng.random(len(Q))[:, None] > cum).sum(1).clip(0, K - 1)
        pub = rng.random(len(Q)) < .3
        out.append(macro_f1(y[pub], probe[pub]) - macro_f1(y[pub], v7[pub]))
    def change(x):
        Qx = Q.copy(); m = fam == f
        Qx[m, CI[b]] *= np.exp(x); Qx[m, CI[a]] *= np.exp(-x); Qx = normalize(Qx)
        return expected_f1(probe, Qx) - expected_f1(v7, Qx)
    return float(np.std(out)), (change(.1) - change(-.1)) / .2


def main():
    ids, P, fam, S, score = load()
    Q = normalize(P * np.exp(fit_class_factors(P, S, score)))
    v7 = S[-1]
    PROBES.mkdir(parents=True, exist_ok=True)
    rows, members = [], []
    for name, f, a, b, n in DESIGN:
        pool = np.flatnonzero((fam == f) & (v7 == CI[a]))
        odds = Q[pool, CI[b]] / Q[pool, CI[a]]
        block = pool[np.argsort(-odds, kind='stable')][:n]
        probe = v7.copy()
        probe[block] = CI[b]
        write_submission(probe, ids, PROBES / f'probe_{name}.csv')
        # what the score change would be if the family's mix of the two labels were as fitted, or tilted either way
        tilt = {}
        for k in [-1.0, 0.0, 1.0]:
            Qk = Q.copy()
            m = fam == f
            Qk[m, CI[b]] *= np.exp(k)
            Qk[m, CI[a]] *= np.exp(-k)
            Qk = normalize(Qk)
            tilt[k] = expected_f1(probe, Qk) - expected_f1(v7, Qk)
        sd, slope = public_noise(Q, v7, probe, fam, f, a, b)
        rows.append({'probe': name, 'family': f, 'move': f'{a} -> {b}', 'ships': len(block),
                     'public_sd': round(sd, 5), 'slope_per_tilt': round(slope, 5),
                     'expected_change_if_fitted_mix': round(tilt[0.0], 4),
                     f'if_{b}_much_rarer': round(tilt[-1.0], 4), f'if_{b}_much_commoner': round(tilt[1.0], 4)})
        members.append(pd.DataFrame({'probe': name, 'id': ids[block], 'family': f, 'from': a, 'to': b}))
    pd.concat(members).to_csv(RUN / 'probes.csv', index=False)
    table = pd.DataFrame(rows)
    table.to_csv(RUN / 'probe_design.csv', index=False)
    pd.set_option('display.width', 250)
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
