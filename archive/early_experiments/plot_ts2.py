import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, sys
pt = pd.read_parquet('mine/train_with_pat.parquet')
nn = pd.read_parquet('mine/nn_train.parquet')
tr = pd.read_parquet('train_pings.parquet')
hp = pd.read_parquet('mine/halfhour_nn_train.parquet')
pat = sys.argv[1]; labels = sys.argv[2].split(','); seed = int(sys.argv[3]) if len(sys.argv)>3 else 0
for L in labels:
    ids = pt[(pt.pat==pat) & (pt.label==L)]
    sel = ids.sample(min(len(ids), 6), random_state=seed)
    fig, axes = plt.subplots(6, 3, figsize=(22, 22))
    for row_ax, (sid, row) in zip(axes, sel.iterrows()):
        p = tr[tr.ship_id==sid].sort_values('ts').drop_duplicates('ts')
        t0 = p.ts.min(); t = (p.ts - t0)/3600
        a0, a1, a2 = row_ax
        a0.plot(t, p.sog, '.-', ms=2, lw=0.5); a0.set_ylabel('sog')
        a0b = a0.twinx(); a0b.plot(t, p.nav_status, 'r.', ms=3); a0b.set_ylim(-1, 16)
        a0.set_title(f"{sid} {row.vessel_type} L={row.length_m:.0f} n={len(p)} shore={row.shore_med:.0f}", fontsize=9)
        h = hp[hp.ship_id==sid]
        a1.plot((h.h*1800 - t0)/3600, np.clip(h.nn_km, 0, 30), 'k.-', ms=2, lw=0.5); a1.set_ylabel('nn km'); a1.set_ylim(0, 30)
        a1b = a1.twinx(); a1b.plot(t, p.receiver.map({'T':1,'S':0}), 'g.', ms=2); a1b.plot(t, p.draught/15, 'm-', lw=1); a1b.set_ylim(-0.1,1.1)
        a2.scatter(p.lon, p.lat, c=t, s=4); a2.set_aspect('equal', 'datalim')
    fig.suptitle(f'{pat} / {L}'); fig.tight_layout(); fig.savefig(f'mine/plots/ts2_{pat}_{L}.png', dpi=55); plt.close(fig)
