import sys; sys.path.insert(0, 'mine')
import numpy as np, pandas as pd
from famblend import *
Pf = oof_fampost()
g = lambda f: pd.read_parquet(f).reindex(ids)[CLASSES].to_numpy()
v0core, gspec = g('archive/v0_baseline_workspace/runs/04_core.parquet'), g('archive/v0_baseline_workspace/runs/11_time_prob.parquet')
glgb, get = g('archive/v0_baseline_workspace/runs/04_lgb.parquet'), g('archive/v0_baseline_workspace/runs/04_et.parquet')
mine_ = np.load('artifacts/oof_v1.npy'); mineb = np.load('artifacts/oof_b_l7_m200.npy')
def run(tag, P):
    print(tag, round(macro_f1(y, ef1_decide(P), K), 4), flush=True)
for wf, parts in [
    (0.75, [(v0core, .5), (mineb, .5)]),
    (0.75, [(v0core, .5), (mine_, .5)]),
    (0.65, [(v0core, .5), (mineb, .5)]),
    (0.75, [(v0core, .34), (mineb, .33), (get, .33)]),
    (0.5, [(gspec, 1.0)]),
    (0.0, [(gspec, 1.0)]),
    (0.6, [(gspec, .5), (v0core, .25), (mineb, .25)]),
    (0.75, [(gspec, .4), (v0core, .3), (mineb, .3)]),
]:
    Pt = sum(p * w for p, w in parts)
    for pr in [None, 0.15]:
        run(f'wf {wf} parts {[w for _, w in parts]} protect {pr}', combine(Pf, Pt, 1 - wf, fam, pr))
