from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parents[1]/'data'   # repo-root data/ folder
CACHE=ROOT/'cache'
OUT=ROOT/'outputs'
RUN=ROOT/'runs'
for _directory in (CACHE,OUT,RUN):
    _directory.mkdir(exist_ok=True)
SPLITS=['train','test','unlabelled']
def read(name):
    return pd.read_csv(DATA/(name+'.csv'))
def labels():
    return read('train_labels').set_index('ship_id',verify_integrity=True).label
def tracks(split,cols=None):
    p=pd.read_parquet(DATA/(split+'_pings.parquet'),columns=cols)
    p['ship_id']=p.ship_id.astype('category')
    return p.drop_duplicates(['ship_id','ts']).sort_values(['ship_id','ts']).reset_index(drop=True)
def save_submission(pred,path):
    ref=read('sample_submission')
    assert ref.id.is_unique and len(ref)==15000 and pred.index.is_unique and set(ref.id)==set(pred.index)
    ref['label']=ref.id.map(pred)
    assert ref.label.isin(labels().unique()).all()
    ref.to_csv(path,index=False)
    assert pd.read_csv(path).equals(ref)

