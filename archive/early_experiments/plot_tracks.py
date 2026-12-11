import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, sys
lab = pd.read_csv('train_labels.csv').set_index('ship_id')
v = pd.read_csv('vessels.csv').set_index('ship_id')
tr = pd.read_parquet('train_pings.parquet')
d = lab.join(v)
labels = sys.argv[1].split(',')
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 0)
for L in labels:
    ids = d[d.label==L]
    # sample by vessel type groups
    sel = pd.concat([x.sample(min(len(x),3), random_state=1) for _, x in ids.groupby("vessel_type")])
    sel = sel.sample(min(len(sel), 12), random_state=1)
    fig, axes = plt.subplots(3, 4, figsize=(20, 14))
    for ax, (sid, row) in zip(axes.ravel(), sel.iterrows()):
        p = tr[tr.ship_id==sid].sort_values('ts')
        t = (p.ts - p.ts.min())/3600
        sc = ax.scatter(p.lon, p.lat, c=t, s=6, cmap='viridis')
        ax.plot(p.lon, p.lat, lw=0.3, c='gray')
        nav = p.nav_status.value_counts().to_dict()
        ax.set_title(f"{sid} {row.vessel_type} L={row.length_m:.0f}\nsog med {p.sog.median():.1f} n={len(p)} nav={nav}", fontsize=8)
    fig.suptitle(L); fig.tight_layout(); fig.savefig(f'mine/plots/{L}.png', dpi=60); plt.close(fig)
