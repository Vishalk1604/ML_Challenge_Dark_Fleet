"""Train LightGBM on domain-normalised features; OOF CV + test prediction.
python versions/v2_tabular_ensemble/model.py [tag]
"""
import pandas as pd, numpy as np, lightgbm as lgb, sys, json
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

OUT = 'artifacts'
CLASSES = ['at_anchor', 'cargo_transit', 'catch_transshipment', 'drifting_breakdown', 'fuel_transfer', 'going_dark', 'gps_spoofing',
           'identity_swap', 'longlining', 'mpa_fishing', 'purse_seining', 'rendezvous_wait', 'rescue_assist', 'research_survey',
           'sanctions_tanker', 'tanker_transit', 'trawling', 'unlicensed_fishing']

DROP = ['lat_med', 'lon_med', 't0', 't1', 'wind_med', 'wave_med', 'cur_med', 'owner_id', 'partner_id', 'swap_partner', 'fw', 'flag',
        'speed_fac', 'pt_is_test']
RANK_ARCH = ['dt_med', 'dt_q90', 'dt_max', 'dt_max_rel', 'gaps_1h', 'gaps_2h', 'gaps_4h', 'gaps_8h', 'gap_time_frac', 'msgs_per_h', 'n', 'n_raw',
             'n_halfhours', 'fishing_pings', 'near_n', 'nav_changes', 'sog_std', 'sog_cv', 'dsog_med', 'dsog_q90', 'sog_std_rel',
             'nn_min', 'nn_med', 'nn_q10', 'nn_lt05_n', 'nn_lt1_n', 'nn_lt2_n', 'nn_lt5_n', 'cnt2_mean', 'cnt10_mean', 'cnt10_max',
             'impl_ratio_iqr', 'impl_ratio_med', 'dkm_max', 'jump_km_max', 'gap_dkm', 'gap_impl_kn', 'path_km', 'net_km', 'rgyr_km',
             'lat_rng', 'lon_rng', 'dup_frac', 'depth_med', 'depth_min', 'dcog_med', 'dcog_q90', 'dcog_mean', 'mpa_n', 'impl_max', 'mpa_dmin']
RANK_VT = ['length_m', 'aislen', 'gt']


def load_all():
    X = {s: pd.read_parquet(f'{OUT}/X_{s}.parquet') for s in ['train', 'unlabelled', 'test']}
    dom = {'train': 'AS', 'unlabelled': 'BB', 'test': 'BB'}
    allx = pd.concat([X[s].assign(_dom=dom[s], _split=s) for s in X])
    # rank-normalise within (domain, archetype)
    for c in RANK_ARCH:
        if c in allx:
            allx[c] = allx.groupby(['_dom', 'arch'])[c].rank(pct=True)
    for c in RANK_VT:
        allx[c] = allx.groupby(['_dom', 'vessel_type'])[c].rank(pct=True)
    if 'pt_length_m' in allx:
        allx['pt_length_m'] = allx.groupby(['_dom', 'pt_vtype'])['pt_length_m'].rank(pct=True)
    allx = allx.drop(columns=[c for c in DROP if c in allx])
    for c in ['vessel_type', 'arch', 'pt_vtype']:
        allx[c] = allx[c].astype('category')
    return allx


def fit_predict(Xtr, ytr, Xte, params, seeds=(0,), w=None):
    P = np.zeros((len(Xte), len(CLASSES)))
    for sd in seeds:
        m = lgb.LGBMClassifier(**params, random_state=sd, verbose=-1)
        m.fit(Xtr, ytr, sample_weight=w)
        P += m.predict_proba(Xte)
    return P / len(seeds), m


PARAMS = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.6, reg_lambda=1.0)


def main(tag='v1'):
    allx = load_all()
    feats = [c for c in allx.columns if not c.startswith('_')]
    lab = pd.read_csv('data/train_labels.csv').set_index('ship_id').label
    tr = allx[allx._split == 'train']
    te = allx[allx._split == 'test']
    y = lab.reindex(tr.index).map({c: i for i, c in enumerate(CLASSES)}).values
    oof = np.zeros((len(tr), len(CLASSES)))
    for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(tr, y)):
        P, m = fit_predict(tr[feats].iloc[a], y[a], tr[feats].iloc[b], PARAMS)
        oof[b] = P
        print('fold', k, round(f1_score(y[b], P.argmax(1), average='macro'), 4), flush=True)
    print('OOF macro-F1 argmax', round(f1_score(y, oof.argmax(1), average='macro'), 4))
    np.save(f'{OUT}/oof_{tag}.npy', oof)
    P, m = fit_predict(tr[feats], y, te[feats], PARAMS, seeds=(0, 1, 2))
    np.save(f'{OUT}/ptest_{tag}.npy', P)
    pd.Series(te.index).to_csv(f'{OUT}/test_ids.csv', index=False)
    imp = pd.Series(m.booster_.feature_importance('gain'), feats).sort_values(ascending=False)
    imp.to_csv(f'{OUT}/imp_{tag}.csv')
    print(imp.head(40).round(0).to_string())


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'v1')
