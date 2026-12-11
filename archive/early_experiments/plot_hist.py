import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
v = pd.read_csv('vessels.csv').set_index('ship_id')
lic = pd.read_csv('licences.csv'); gear = lic.groupby('ship_id').gear.agg(lambda s: s.mode().iloc[0])
fs = {s: pd.read_parquet(f'mine/basic_{s}.parquet').join(v) for s in ['train','unlabelled','test']}
for s in fs: fs[s]['gear'] = gear.reindex(fs[s].index).fillna('none')
groups = [('research','vessel_type','research'),('fishing-trawl',None,('fishing','trawl')),('fishing-longline',None,('fishing','longline')),('fishing-purse',None,('fishing','purse_seine')),('cargo','vessel_type','cargo'),('tanker','vessel_type','tanker'),('reefer','vessel_type','reefer'),('bunker','vessel_type','bunker'),('tug','vessel_type','tug')]
fig, axes = plt.subplots(len(groups), 3, figsize=(20, 4*len(groups)))
for ax_row, (name, col, val) in zip(axes, groups):
    for s, c in zip(['train','unlabelled','test'], ['b','r','g']):
        f = fs[s]
        if col: m = f[col]==val
        else: m = (f.vessel_type==val[0]) & (f.gear==val[1])
        ax_row[0].hist(f[m].sog_med, bins=np.arange(0, 16, 0.1), histtype='step', color=c, density=True, label=s)
        ax_row[1].hist(f[m].sog_std, bins=np.arange(0, 3, 0.02), histtype='step', color=c, density=True)
        ax_row[2].hist(f[m].nav7, bins=np.arange(0, 1.01, 0.02), histtype='step', color=c, density=True)
    ax_row[0].set_title(f'{name} sog_med'); ax_row[1].set_title('sog_std'); ax_row[2].set_title('nav7'); ax_row[0].legend()
fig.tight_layout(); fig.savefig('mine/plots/hist_domain.png', dpi=50)
