"""Starter-style model with chronological validation."""
from common import *
from sklearn.metrics import f1_score
from lightgbm import LGBMClassifier

def build(split):
    p=tracks(split,['ship_id','ts','sog','nav_status','dist_shore_km','depth_m','receiver'])
    p['slow']=p.sog.lt(1)
    p['fishing']=p.nav_status.eq(7)
    p['terrestrial']=p.receiver.eq('T')
    g=p.groupby('ship_id',observed=True)
    x=g.agg(n=('ts','size'),start=('ts','min'),end=('ts','max'),speed=('sog','mean'),
            sd=('sog','std'),peak=('sog','max'),slow=('slow','mean'),fish=('fishing','mean'),
            shore=('dist_shore_km','mean'),depth=('depth_m','mean'),terrestrial=('terrestrial','mean'))
    x['hours']=(x.pop('end')-x.start)/3600
    v=read('vessels').set_index('ship_id')
    x=x.join(pd.get_dummies(v[['vessel_type','length_m']],dtype=int))
    x.index=x.index.astype(str)
    x.to_parquet(CACHE/f'base_{split}.parquet')
    return x

if __name__=='__main__':
    x=build('train')
    z=build('test').drop(columns='start')
    y=labels().loc[x.index]
    val=x.start>=x.start.quantile(.8)
    x=x.drop(columns='start')
    model=LGBMClassifier(n_estimators=115,learning_rate=.065,num_leaves=24,class_weight='balanced',random_state=37,verbosity=-1,n_jobs=6)
    model.fit(x[~val],y[~val])
    pred=model.predict(x[val])
    print('Last 20% by start time',f1_score(y[val],pred,average='macro'))
    pd.DataFrame({'reported':y[val],'predicted':pred}).to_csv(RUN/'01_holdout.csv')
    model.fit(x,y)
    save_submission(pd.Series(model.predict(z),index=z.index),RUN/'01_submission.csv')

