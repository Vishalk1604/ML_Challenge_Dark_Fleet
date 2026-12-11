"""Conditional evidence models for three groups of AIS events."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from lightgbm import LGBMClassifier

from challenger import CI, K, normalize

FISH = ["going_dark", "unlicensed_fishing", "mpa_fishing"]
PAIR = ["catch_transshipment", "fuel_transfer", "rescue_assist", "drifting_breakdown"]
TANKER = ["sanctions_tanker"]
CLASS_SETS = {"fish": FISH, "pair": PAIR, "tanker": TANKER}

FEATURES = {
    "fish": """old_jumpvec old_jumpvec_second old_gap_h old_gap_ratio old_course_r1 old_course_r2
               old_straight nav7 sog_mean sog_std old_gap_frac old_gap_error old_gap_turn old_gap_speeddiff
               gap_window_nm gap_window_kn gap_window_noise gap_speed_ratio gap_cross_nm gap_velocity_change
               gap_edge_speed max_long_residual gap_excess_nm gaps_over_two_hours mpa_r0 mpa_rlast mpa_frac
               mpa_first mpa_early old_valid old_expired old_licences old_coverage old_start_permit old_end_permit
               old_sector_km_min old_sector_km_max old_remain_max old_days_valid_min old_unused old_matched old_overlap
               gear_mismatch lic_n_other_region lic_gear_match_valid no_licence old_trawl_permit old_longline_permit
               old_purse_seine_permit old_draught_r""".split(),
    "pair": """old_meet_near old_meet_close old_meet_fast old_meet_slow old_meet_paired old_meet_streak
               old_meet_partner_draft old_meet_partner_nav2 old_meet_partner_sd old_meet_duration_delta
               old_nav2 old_draft_change old_draught_r old_trawl_permit old_speed_s old_sog_start old_sog_end
               partner_cnt partner_own_sog partner_sog partner_span pt_draught_changes nav1 nav7
               sog_cv old_course_r1 old_meet_time_delta""".split(),
    "tanker": """old_flag_rare old_single old_history old_name_changes old_flag_changes old_speed_s
                 old_meet_near old_draught_r flag_foc has_imo owner_fleet old_r_dest old_offshore_calls
                 old_sog_change old_course_r1 sog_cv old_nav7 old_days_since_min""".split(),
}


def gates(x):
    fish = x.arch.isin(["trawl", "drift_f", "longline", "research", "purse"]) | (x.nav7 > .10)
    fishing_evidence = ((x.old_gap_h > 3*3600) & (x.old_jumpvec > 7)) | (x.mpa_r0 < 3) | (
        x.gear_mismatch.gt(0) | x.no_licence.gt(0) | x.old_valid.eq(0) | x.old_sector_km_min.gt(2)
        | x.old_coverage.lt(.5) | x.old_remain_max.lt(0))
    pair = (x.nav2_any > 0) | x.draught_changes.gt(0) | (x.old_speed_s > .7) | (
        x.old_meet_near.ge(2) & ((x.old_meet_partner_sd > .7) | (x.pt_nav2 > 0)))
    tanker = x.vessel_type.eq("tanker") & ((x.old_single & x.old_flag_rare) | (x.old_speed_s > .55))
    return {"fish": (fish.to_numpy(), (fish & fishing_evidence).to_numpy()),
            "pair": (pair.to_numpy(), pair.to_numpy()), "tanker": (tanker.to_numpy(), tanker.to_numpy())}


def matrix(x, name):
    z = x[FEATURES[name]].astype(float).copy()
    z["speed_units"] = x.speed_fac.fillna(1) * x.old_speed_m
    z["gap_units"] = x.speed_fac.fillna(1) * x.gap_impl_kn
    for col in ["arch", "vessel_type", "pt_vtype", "fam"]:
        z = z.join(pd.get_dummies(x[col].astype(str), prefix=col, dtype=float))
    if name == "pair":
        z["partner_permit"] = x.old_meet_partner.map(x.old_trawl_permit)
        z["partner_endspeed"] = x.old_meet_partner.map(x.old_sog_end)
    return z.replace([np.inf, -np.inf], np.nan).fillna(-100).to_numpy(dtype="float32")


def expert(train_x, query_x, truth, query_raw, columns, seed):
    # Pool the other behaviours into one class. Both shallow boosting and a
    # regularised randomized forest must generalise across the two seas.
    local = np.zeros(K, dtype=int)
    local[columns] = np.arange(1, len(columns)+1)
    target = local[truth]
    common = np.unique(target)
    model_a = LGBMClassifier(n_estimators=78, num_leaves=7, min_child_samples=18,
                             reg_lambda=6, learning_rate=.065, colsample_bytree=.82,
                             random_state=seed, n_jobs=4, verbosity=-1, force_col_wise=True)
    model_b = ExtraTreesClassifier(n_estimators=140, max_features=.70, min_samples_leaf=4,
                                   n_jobs=4, random_state=seed+11)
    model_a.fit(train_x, target)
    model_b.fit(train_x, target)
    pr = np.zeros((len(query_x),len(columns)+1))
    pr[:, common] = .50 * model_a.predict_proba(query_x) + .50 * model_b.predict_proba(query_x)
    # Preserve v4's conditional distribution within the undifferentiated remainder.
    base = query_raw.copy()
    other = np.setdiff1d(np.arange(K), columns)
    base[:,other] = normalize(base[:,other]) * pr[:,[0]]
    base[:,columns] = pr[:,1:]
    return normalize(base)


def attach(x, y, folds, raw, test=False):
    tr = np.flatnonzero(x.split.eq("train"))
    te = np.flatnonzero(x.split.eq("test")) if test else tr
    splits = [(np.arange(len(tr)),np.arange(len(te)))] if test else [
        (np.flatnonzero(folds != i), np.flatnonzero(folds == i)) for i in range(5)]
    signals = gates(x)
    proposals = {}
    for name, names in CLASS_SETS.items():
        col = [CI[c] for c in names]
        z = matrix(x, name)
        pool, gate = signals[name]
        proposal = raw.copy()
        for i, (a,b) in enumerate(splits):
            a = a[pool[tr[a]]]
            b = b[gate[te[b]]]
            if len(b):
                proposal[b] = expert(z[tr[a]], z[te[b]], y[a], raw[b], col, 831+i)
        proposals[name] = proposal
    return proposals


def blend(raw, proposals, strengths):
    result = raw.copy()
    # Blend distributions only when the corresponding expert is active.
    for name, strength in strengths.items():
        if strength:
            p = proposals[name]
            active = np.max(abs(p - raw), axis=1) > 1e-8
            result[active] = (1-strength)*result[active] + strength*p[active]
    return normalize(result)
