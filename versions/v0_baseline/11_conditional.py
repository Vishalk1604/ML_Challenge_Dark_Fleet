"""Fit separate, regularized classifiers within the ambiguous movement families."""
from common import CACHE, RUN, labels, save_submission
from dataset import load
from optimization import folds, posterior, decide, calculate, trees
from importlib import import_module
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
import numpy as np
import pandas as pd

transfer=import_module('07_transfer')
def groups(data):
    family=transfer.refined(data)
    context=pd.read_parquet(CACHE/'09_context.parquet').reindex(data.index)
    f=family.copy()
    fishing=family.eq('slow_fishing')
    f.loc[fishing & ((context.sector_km_min>5)|(data.valid==0))]='licence_question'
    f.loc[fishing & ((context.days_valid_min<30)|(context.remain_max<-60))]='licence_short'
    # Restrict the subdivision to features observable in both regions.
    return f

def fit_specialists(data,features,family,fit,query):
    names=np.sort(fit.unique())
    base=posterior(family,fit,query,False)
    result=base.copy()
    for group in ['stationary','loitering','survey_lines','slow_fishing','fast_fishing','cargo_route','tanker_route','distress','other_route']:
        train_ids=fit.index[family.loc[fit.index]==group]
        ids=query[family.loc[query]==group]
        if len(train_ids)<65 or not len(ids):continue
        y=fit.loc[train_ids]
        common=y.value_counts().loc[lambda p:p>=6].index
        y=y.where(y.isin(common),'remaining')
        if y.nunique()<2: continue
        a=features.loc[train_ids]
        b=features.loc[ids]
        cols=a.columns[a.nunique()>1]
        encoder=QuantileTransformer(n_quantiles=min(100,len(a)),output_distribution='uniform',random_state=37)
        z=encoder.fit_transform(a[cols])
        w=encoder.transform(b[cols])
        # Regularize the within-family logits heavily. Many distinct labels share one track pattern.
        lr=LogisticRegression(C=.012,max_iter=300,random_state=37).fit(z,y)
        forest=ExtraTreesClassifier(n_estimators=96,max_features=.35,min_samples_leaf=max(6,len(a)//100),random_state=440,n_jobs=5).fit(z,y)
        pred=.55*lr.predict_proba(w)+.45*forest.predict_proba(w)
        cols=lr.classes_
        result.loc[ids,common]=pred[:,pd.Index(cols).get_indexer(common)]
        if 'remaining' in cols:
            rare=base.columns.difference(common)
            r=base.loc[ids,rare]
            frac=r.div(r.sum(axis=1),axis=0).fillna(1/len(rare))
            result.loc[ids,rare]=frac.mul(pred[:,list(cols).index('remaining')],axis=0)
        result.loc[ids]=result.loc[ids].div(result.loc[ids].sum(axis=1),axis=0)
    return result
def features_for(data):
    motion=pd.read_parquet(CACHE/'10_motion.parquet')
    ctx=pd.read_parquet(CACHE/'09_context.parquet')
    cols='speed_m speed_s straight nav1 nav2 nav7 draught_m draught_r course_r1 course_r2 current_error_m head_r2 head_error_m net_rate drift_m home_valid valid expired future licences coverage trawl_permit classB r_dest has_imo history single flag_rare port_calls offshore_calls gt_ratio lenratio length_m meet_near meet_fast meet_partner_nav2 end_permit start_permit'.split()
    return pd.concat([data[cols],ctx,motion],axis=1).reindex(data.index).astype('float32').fillna(-1000)
def validate(data,feat,s,y,mode):
    fd=folds(data.loc[y.index],mode)
    test=data.index[data.split=='test']
    q=pd.DataFrame(0.,index=data.index,columns=np.sort(y.unique()))
    choices=pd.DataFrame({'fold':fd,'reported':y})
    for i in range(5):
        tr=fd.index[fd!=i]
        va=fd.index[fd==i]
        query=va.append(test) if mode=='time' else va
        pred=fit_specialists(data,feat,s,y.loc[tr],query)
        q.loc[va]=pred.loc[va]
        if mode=='time':q.loc[test]+=pred.loc[test]/5
        print(mode,i,flush=True)
    q.to_parquet(RUN/f'11_{mode}_prob.parquet')
    prob=trees() if mode=='time' else {k:pd.read_parquet(RUN/f'07_lat_{k}.parquet') for k in ['core','et','lgb']}
    for i in range(5):
        tr=fd.index[fd!=i]
        va=fd.index[fd==i]
        a=transfer.blend(s,y.loc[tr],va,prob,'compact')
        for weight in [0,.2,.5]:
            p=(1-weight)*a+weight*q.loc[va]
            choices.loc[va,str(weight)]=decide(p)
    choices.to_csv(RUN/f'11_{mode}_validation.csv')
    print(mode,{c:round(calculate(y,choices[c]),5) for c in choices.columns[2:]},flush=True)
    if mode=='time':
        a=transfer.blend(s,y,test,prob,'compact')
        for weight in [0,.2,.5]:
            save_submission(decide((1-weight)*a+weight*q.loc[test]),RUN/f'11_{weight}_submission.csv')
if __name__=='__main__':
    data=load()
    s=groups(data)
    y=labels().reindex(data.index[data.split=='train'])
    feat=features_for(data)
    for mode in ['time','latitude']:
        validate(data,feat,s,y,mode)

