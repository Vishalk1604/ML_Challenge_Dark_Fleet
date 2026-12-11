import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, sys
lab = pd.read_csv('train_labels.csv').set_index('ship_id')
v = pd.read_csv('vessels.csv').set_index('ship_id')
tr = pd.read_parquet('train_pings.parquet')
d = lab.join(v)
labels = sys.argv[1].split(',')
for L in labels:
    ids = d[(d.label==L)]
    if len(sys.argv) > 2 and sys.argv[2] == 'fish':
        ids = ids[ids.vessel_type=='fishing']
    sel = ids.sample(min(len(ids), 6), random_state=3)
    fig, axes = plt.subplots(6, 3, figsize=(22, 22))
    for row_ax, (sid, row) in zip(axes, sel.iterrows()):
        p = tr[tr.ship_id==sid].sort_values('ts').drop_duplicates('ts')
        t = (p.ts - p.ts.min())/3600
        a0, a1, a2 = row_ax
        a0.plot(t, p.sog, '.-', ms=2, lw=0.5); a0.set_ylabel('sog')
        a0b = a0.twinx(); a0b.plot(t, p.nav_status, 'r.', ms=2); a0b.set_ylim(-1, 16)
        a0.set_title(f"{sid} {row.vessel_type} L={row.length_m:.0f} n={len(p)}", fontsize=9)
        a1.plot(t, p.cog, 'g.', ms=2); a1.plot(t, np.where(p.heading==511, np.nan, p.heading), 'k.', ms=1); a1.set_ylabel('cog/heading')
        a1b = a1.twinx(); a1b.plot(t, p.current_dir, 'm-', lw=0.5)
        # zoom on middle 6 hours
        m = (t > t.median()-3) & (t < t.median()+3)
        q = p[m.values]
        a2.plot(q.lon, q.lat, '.-', ms=3, lw=0.5); a2.set_title('zoom 6h mid', fontsize=8); a2.set_aspect('equal', 'datalim')
    fig.suptitle(L); fig.tight_layout(); fig.savefig(f'mine/plots/ts_{L}.png', dpi=55); plt.close(fig)
