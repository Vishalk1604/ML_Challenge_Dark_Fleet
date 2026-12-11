"""Record source distributions without changing the competition files."""
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent
for d in ('cache','outputs','runs'):
    (ROOT/d).mkdir(exist_ok=True)
v=pd.read_csv(DATA/'vessels.csv').set_index('ship_id',verify_integrity=True)
y=pd.read_csv(DATA/'train_labels.csv').set_index('ship_id',verify_integrity=True).label
sub=pd.read_csv(DATA/'sample_submission.csv')
print(y.value_counts(), pd.crosstab(y,v.vessel_type).to_string(),sep='\n')
seen=set()
for split in ['train','test','unlabelled']:
    f=pq.ParquetFile(DATA/(split+'_pings.parquet'))
    print(split,f.metadata.num_rows,f.num_row_groups)
    if split=='train':
        print(f.schema)
        print(next(f.iter_batches(batch_size=8)).to_pandas().to_string())
    p=f.read(columns=['ship_id','ts','sog','lat','lon','nav_status','firmware','destination','ais_class','receiver','heading','rot','draught','rssi','cog','wind_speed','wave_height','dim_bow','dim_stern']).to_pandas()
    print(p.isna().mean().round(3).to_dict())
    for c in ['firmware','destination','ais_class','receiver','nav_status']:
        print(c,p[c].value_counts().head(12).to_dict())
    print(p.describe().round(2).to_string())
    n=len(p)
    p=p.drop_duplicates(['ship_id','ts']).sort_values(['ship_id','ts'])
    g=p.groupby('ship_id',observed=True)
    t=g.ts.min()
    ids=set(t.index)
    assert len(ids)==(15000 if split=='test' else 25000) and not seen.intersection(ids)
    seen.update(ids)
    if split=='train': assert ids==set(y.index)
    if split=='test': assert ids==set(sub.id)
    print('duplicates',n-len(p),'counts',g.size().describe().round(2).to_dict())
    print('gaps',g.ts.diff().quantile([.01,.1,.5,.9,.99,.999,1]).to_dict())
    print('shared starts',t.duplicated(keep=False).sum(), 'max', t.value_counts().max())
    print('types',v.loc[t.index].vessel_type.value_counts().to_dict())
    if split=='train':
        x=pd.DataFrame({'n':g.size(),'sog':g.sog.mean(),'sd':g.sog.std(),'hrs':(g.ts.max()-t)/3600,'gap':g.ts.diff().groupby(p.ship_id).max()/3600,'draft':g.draught.mean(),'dim':g.dim_bow.nunique(),'tsdup':t.duplicated(keep=False)})
        print(x.groupby(y).median().round(2).to_string())
        print(pd.crosstab(y,t.duplicated(keep=False)))
    del p,g
assert seen==set(v.index)

