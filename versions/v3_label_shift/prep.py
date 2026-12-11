"""Archetype assignment (sea-specific thresholds) + speed features rescaled to train units.
Writes artifacts/X_{train,unlabelled,test}.parquet
"""
import pandas as pd, numpy as np

OUT = 'artifacts'


def archetype(F, dom):
    q50 = F.sog_q50; sd = F.sog_std; n7 = F.nav7; n1 = F.nav1
    slow = F['p_sog_0_0.3'] + F['p_sog_0.3_1.5']
    fast = F['p_sog_7.5_9.0'] + F['p_sog_9.0_20']
    a = pd.Series('other', index=F.index)
    if dom == 'AS':
        research = (n7 < 0.05) & q50.between(3.8, 5.6) & (sd < 0.3)
        trawl = n7.between(0.25, 0.95) & q50.between(2.4, 5.0)
        transit = (n7 < 0.05) & (q50 >= 8.8) & (sd < 0.33)
    else:
        research = (n7 < 0.05) & q50.between(2.6, 4.9) & (sd < 0.5)
        trawl = n7.between(0.25, 0.95) & q50.between(1.7, 4.0)
        transit = (n7 < 0.05) & (q50 >= 7.2) & (sd < 0.33)
    longline = (n7 < 0.05) & q50.between(7.4, 9.0) & sd.between(0.34, 0.85)
    purse = (slow > 0.2) & (fast > 0.2) & n7.between(0.05, 0.5)
    anchor = (n1 > 0.3) & (q50 < 0.5)
    drift = q50.between(0.4, 1.3) & sd.between(0.15, 0.6) & (n7 < 0.1) & (n1 < 0.1)
    drift_f = q50.between(0.4, 1.3) & sd.between(0.15, 0.6) & (n7 >= 0.25)
    for name, m in [('transit', transit), ('research', research), ('trawl', trawl), ('longline', longline), ('purse', purse), ('anchor', anchor), ('drift', drift), ('drift_f', drift_f)]:
        a[m & (a == 'other')] = name
    return a


SPEED_ARCH = ['transit', 'research', 'trawl']


def speed_feats(p, fac):
    s = p.sog.values * fac.reindex(p.ship_id).values
    p = p.assign(s=s)
    g = p.groupby('ship_id', sort=True)
    F = pd.DataFrame(index=g.size().index)
    for q in [5, 10, 25, 50, 75, 90, 95]:
        F[f'sog_q{q}'] = g.s.quantile(q / 100)
    F['sog_mean'] = g.s.mean(); F['sog_std'] = g.s.std(); F['sog_max'] = g.s.max()
    F['sog_cv'] = F.sog_std / F.sog_mean.clip(lower=0.05)
    same = np.r_[False, p.ship_id.values[1:] == p.ship_id.values[:-1]]
    ds = np.r_[np.nan, np.abs(np.diff(s))]; ds[~same] = np.nan
    p['ds'] = ds
    F['dsog_med'] = p.groupby('ship_id').ds.median(); F['dsog_q90'] = p.groupby('ship_id').ds.quantile(.9)
    bins = [(0, 0.3), (0.3, 1.5), (1.5, 2.2), (2.2, 3.0), (3.0, 4.0), (4.0, 5.5), (5.5, 7.5), (7.5, 9.0), (9.0, 11.0), (11.0, 13.0), (13.0, 30)]
    B = pd.DataFrame({f'ps_{lo}_{hi}': ((s >= lo) & (s < hi)).astype(float) for lo, hi in bins})
    B['ship_id'] = p.ship_id.values
    F = F.join(B.groupby('ship_id').mean())
    mv = s > 5; st = s < 1
    state = np.where(mv, 2, np.where(st, 0, 1))
    chg = np.r_[False, state[1:] != state[:-1]] & same
    hours = (g.ts.max() - g.ts.min()) / 3600
    F['state_changes_per_h'] = pd.Series(chg, index=p.index).groupby(p.ship_id).sum() / hours.clip(lower=0.5)
    # fishing-speed share in train units
    F['p_fishspeed'] = p.assign(x=((s > 2.5) & (s < 5.0)).astype(float)).groupby('ship_id').x.mean()
    return F


def main():
    Fs = {s: pd.read_parquet(f'{OUT}/F_{s}.parquet') for s in ['train', 'unlabelled', 'test']}
    dom = {'train': 'AS', 'unlabelled': 'BB', 'test': 'BB'}
    for s in Fs:
        Fs[s]['arch'] = archetype(Fs[s], dom[s])
    # reference medians per archetype & domain
    tr = Fs['train']; bb = pd.concat([Fs['unlabelled'], Fs['test']])
    ref = {}
    for a in SPEED_ARCH:
        ref[a] = (tr[tr.arch == a].sog_q50.median(), bb[bb.arch == a].sog_q50.median())
        print(a, 'train med', round(ref[a][0], 3), 'BB med', round(ref[a][1], 3), 'factor', round(ref[a][0] / ref[a][1], 3))
    # other moving ships in BB: use transit factor for fast part? keep 1.0 (conservative)
    sd_ref = {}
    for a in ['transit', 'research', 'trawl', 'longline', 'drift', 'anchor', 'purse', 'drift_f', 'other']:
        sd_ref[a] = (tr[tr.arch == a].sog_std.median(), bb[bb.arch == a].sog_std.median())
    for s in ['train', 'unlabelled', 'test']:
        F = Fs[s]
        fac = pd.Series(1.0, index=F.index)
        if dom[s] == 'BB':
            for a in SPEED_ARCH:
                fac[F.arch == a] = ref[a][0] / ref[a][1]
        p = pd.read_parquet(f'data/{s}_pings.parquet', columns=['ship_id', 'ts', 'sog']).drop_duplicates(['ship_id', 'ts']).sort_values(['ship_id', 'ts']).reset_index(drop=True)
        SF = speed_feats(p, fac)
        drop = [c for c in F.columns if c.startswith('sog_') or c.startswith('p_sog_') or c in ('dsog_med', 'dsog_q90', 'state_changes_per_h')]
        F = F.drop(columns=drop).join(SF)
        F['speed_fac'] = fac
        F['net_kn'] = F.net_kn * fac
        for c in ['gap_sog_before', 'gap_sog_after', 'partner_sog', 'partner_own_sog', 'pt_sog_q50']:
            if c in F:
                F[c] = F[c] * fac
        # relative std within archetype & domain
        d = 0 if dom[s] == 'AS' else 1
        F['sog_std_rel'] = F.sog_std / F.arch.map({a: sd_ref[a][d] for a in sd_ref}).astype(float)
        F.to_parquet(f'{OUT}/X_{s}.parquet')
        print(s, F.shape, F.arch.value_counts().to_dict())


if __name__ == '__main__':
    main()
