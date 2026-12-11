"""Signature families (rule-based, physically motivated). First matching rule wins.
python versions/v3_label_shift/families.py -> artifacts/families_v3.parquet
Rule set v3: tow = both ships moving together; going-dark gap speed converted to training speed units
"""
import numpy as np, pandas as pd

FISH = ['trawl', 'longline', 'purse', 'drift_f']
SLOW = ['trawl', 'drift_f', 'research']


def families(d):
    vt, pv = d.vessel_type.astype(str), d.pt_vtype.astype(str)
    fish = d.arch.isin(FISH)
    paired = (d.partner_cnt >= 3) | (d.draught_changes > 0)
    rules = [
        ('f_dims', d.dims_changes > 0),
        ('f_spoof', (d.T_far > 0) | (d.jump_km_max > 30)),
        # tow = both ships moving together: dense Bay of Bengal traffic makes mere proximity unreliable
        ('f_tow', ((d.nav2_any > 0) & (d.partner_cnt >= 3) & (d.partner_own_sog > 2) & (d.partner_sog > 2))
                  | ((d.pt_nav2 > 0) & (vt == 'tug') & (d.partner_cnt >= 2))),
        ('f_distress', d.nav2_any > 0),
        ('f_catch', paired & (d.draught_changes > 0) & (((vt == 'fishing') & (pv == 'reefer')) | ((vt == 'reefer') & (pv == 'fishing')))),
        ('f_fuel', paired & (((vt == 'bunker') & pv.isin(['cargo', 'tanker'])) | ((pv == 'bunker') & vt.isin(['cargo', 'tanker'])))),
        # gap speed converted to training speed units (Bay of Bengal ships are slower)
        ('f_dark', d.arch.isin(SLOW) & (d.dt_max > 4 * 3600) & (d.gap_impl_kn * d.speed_fac.fillna(1.0) > 5.5)),
        ('f_mpa', fish & (d.mpa_r0 < 1.3)),
        ('f_gear', fish & (d.gear_mismatch > 0)),
        ('f_nolic', fish & (d.no_licence > 0)),
        ('f_sanction', (vt == 'tanker') & (d.sog_std > 1) & (d.sog_q50 > 6) & (d.partner_cnt < 2)),
        ('f_pair', d.partner_cnt >= 3),
    ]
    base = 'b_' + d.arch.astype(str)
    tr = d.arch == 'transit'
    base = base.where(~tr, 'b_transit_' + vt.where(vt.isin(['cargo', 'tanker']), 'other'))
    fam = pd.Series(np.select([m.fillna(False).values.astype(bool) for _, m in rules], [n for n, _ in rules], default='_'), index=d.index)
    return fam.where(fam != '_', base)


if __name__ == '__main__':
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    out = []
    for s in ['train', 'unlabelled', 'test']:
        d = pd.read_parquet(f'artifacts/X_{s}.parquet').join(pd.read_parquet(f'artifacts/S_{s}.parquet'))
        out.append(pd.DataFrame({'fam': families(d), 'split': s}))
    F = pd.concat(out)
    F.to_parquet('artifacts/families_v3.parquet')
    lab = pd.read_csv('data/train_labels.csv').set_index('ship_id').label
    t = F[F.split == 'train'].join(lab)
    ct = pd.crosstab(F.fam, F.split)
    top = t.groupby('fam').label.agg(lambda x: ', '.join(f'{k}:{v}' for k, v in x.value_counts().head(4).items()))
    print(ct.join(top).to_string())
