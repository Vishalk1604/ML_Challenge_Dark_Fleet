import sys; sys.path[:0] = ['versions/v4_ensemble', 'versions/v4_ensemble/analysis']
import numpy as np, pandas as pd
from model import CLASSES
pd.set_option('display.width', 250)
lab = pd.read_csv('data/train_labels.csv').set_index('ship_id').label
A = {}
for s in ['train', 'unlabelled', 'test']:
    A[s] = pd.read_parquet(f'artifacts/X_{s}.parquet').join(pd.read_parquet(f'artifacts/S_{s}.parquet'))
tr = A['train'].join(lab)
def show(name, f):
    m = {s: f(A[s]).fillna(False).astype(bool) for s in A}
    hit = tr[m['train'].values]
    vc = hit.label.value_counts()
    print(f'{name:28s} train {m["train"].sum():5d} unl {m["unlabelled"].sum():5d} test {m["test"].sum():5d} | ' + ', '.join(f'{k}:{v}' for k, v in vc.head(5).items()))
fish = lambda d: d.arch.isin(['trawl', 'longline', 'purse', 'drift_f'])
show('mpa_first&fish', lambda d: fish(d) & (d.mpa_first > 0))
for r in [1.0, 1.3, 1.65, 2.0]:
    show(f'mpa_r0<{r}&fish', lambda d, r=r: fish(d) & (d.mpa_r0 < r))
show('mpa_early>0&fish', lambda d: fish(d) & (d.mpa_early > 0))
show('mpa_last&fish', lambda d: fish(d) & (d.mpa_last > 0))
show('mpa_rlast<1.3&fish', lambda d: fish(d) & (d.mpa_rlast < 1.3))
show('gear_mismatch', lambda d: d.gear_mismatch > 0)
show('no_licence&fish', lambda d: d.no_licence > 0)
show('lic_any&no_valid_reg&fish', lambda d: fish(d) & (d.lic_any > 0) & (d.lic_valid_reg == 0))
show('match but none valid', lambda d: fish(d) & (d.lic_gear_match > 0) & (d.lic_gear_match_valid == 0))
show('dims_changes>0', lambda d: d.dims_changes > 0)
show('nav2_any', lambda d: d.nav2_any > 0)
show('T_far>0', lambda d: d.T_far > 0)
show('jump_km_max>30', lambda d: d.jump_km_max > 30)
show('jumps60>=1', lambda d: d.jumps60 >= 1)
show('swap_score>0', lambda d: d.swap_score > 0)
show('gap>4h & gap_dkm>20', lambda d: (d.dt_max > 4 * 3600) & (d.gap_dkm > 20))
show('rh_flag_n>=2', lambda d: d.rh_flag_n >= 2)
show('tanker no imo', lambda d: (d.vessel_type == 'tanker') & (d.has_imo == 0))
show('tanker single owner foc', lambda d: (d.vessel_type == 'tanker') & (d.owner_fleet == 1) & (d.flag_foc > 0))
show('partner_cnt>=3', lambda d: d.partner_cnt >= 3)
show('draught_changes>0', lambda d: d.draught_changes > 0)
print('---- going dark')
f = tr[fish(tr)]
f = f.assign(gd=(f.label == 'going_dark'))
for thr in [3, 4, 6, 8, 12]:
    for dk in [0, 10, 30]:
        m = (f.dt_max > thr * 3600) & (f.gap_dkm > dk)
        print(f'gap>{thr}h dkm>{dk}: n={m.sum():5d} gd={f.gd[m].sum():4d} prec={f.gd[m].mean():.3f}  | test n={(fish(A["test"]) & (A["test"].dt_max > thr*3600) & (A["test"].gap_dkm > dk)).sum()}')
print(f.groupby('gd')[['dt_max', 'gap_dkm', 'gap_impl_kn', 'gap_sog_before', 'gap_sog_after', 'gaps_4h', 'gap_time_frac']].describe(percentiles=[.5, .9]).T.round(2).to_string())
