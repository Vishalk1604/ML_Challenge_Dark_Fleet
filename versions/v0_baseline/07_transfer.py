"""Improve encounter consistency and test transfer across time and latitude."""
from optimization import *
from signatures import prepare
from importlib import import_module
from sklearn.metrics import classification_report
from time import perf_counter
make_model=import_module("04_models").model

def refined(x):
    s=signature(x)
    # A fishing permit on either side is stronger evidence than the declared vessel type.
    pair=x.meet_near.ge(2)&x.meet_mutual.eq(1)&x.meet_partner_sd.gt(.65)
    permit=x.trawl_permit.gt(0)|x.meet_partner.map(x.trawl_permit).gt(0)
    transfer=s.isin(['catch_pair','fuel_pair'])&pair
    s.loc[transfer&permit]='catch_pair'
    s.loc[transfer&~permit]='fuel_pair'
    # A tow can start late. Sparse pings can obscure the meeting.
    tow=((x.nav2>0)&(x.sog_end>2.5)&(x.speed_m>3))|((x.vessel_type=='tug')&(x.draught_r==0)&x.sog_end.between(2.5,5)&(x.sog_start>7))
    s.loc[tow&s.isin(['distress','fuel_pair','catch_pair'])]='tow'
    s.loc[(s=='tanker_risk')&(x.meet_near>=1)&(x.meet_partner_draft>0)&(x.meet_partner_sd>1)]='fuel_pair'
    # Merge very small groups with the closest analogue.
    return s.replace({'wrong_sector':'gear_slow','other':'slow_fishing'})

def other_folds(x,y):
    fold=folds(x.loc[y.index],'latitude')
    probs={}
    for name in ['core','et','lgb']:
        z=prepare(x) if name=='core' else design(x)
        p=pd.DataFrame(0.,index=y.index,columns=np.sort(y.unique()))
        for i in range(5):
            fit=fold.index[fold!=i]
            idx=fold.index[fold==i]
            model=make_model(name,418+i)
            model.fit(z.loc[fit],y.loc[fit])
            p.loc[idx]=model.predict_proba(z.loc[idx])
            print(name,i,flush=True)
        p.to_parquet(RUN/f'07_lat_{name}.parquet')
        probs[name]=p
    return probs

def blend(s,fit,idx,probs,variant):
    base=posterior(s,fit,idx,clean=variant!='raw')
    # Trees break ties in large, mixed groups. Keep class frequency estimates dominant.
    ens=sum(p.loc[idx] for p in probs.values())/len(probs)
    w={'raw':.12,'robust':.12,'compact':.1,'strong':.35,'freq':0}[variant]
    if variant=='compact':ens=probs['core'].loc[idx]
    p=(1-w)*base+w*ens
    # Protect rare paired and discontinuity classes from false positives.
    for c,grp in [('identity_swap','dimension_jump'),('gps_spoofing','double_jump'),('rescue_assist','tow')]:
        p.loc[s.loc[idx]!=grp,c]*=.15
    return p.div(p.sum(axis=1),axis=0)

def validate(x,s,y,mode,probs):
    fold=folds(x.loc[y.index],mode)
    out=pd.DataFrame({'reported':y,'fold':fold,'signature':s.loc[y.index]})
    perf={}
    for variant in ['raw','robust','compact','strong','freq']:
        for i in range(5):
            idx=fold.index[fold==i]
            p=blend(s,y[fold!=i],idx,probs,variant)
            out.loc[idx,variant]=decide(p)
        pred=out[variant]
        perf[variant]={'pooled':calculate(y,pred),**{f'fold_{i}':calculate(y[fold==i],pred) for i in range(5)}}
    out.to_csv(RUN/f'07_{mode}_validation.csv')
    pd.DataFrame(perf).T.to_csv(RUN/f'07_{mode}_scores.csv')
    print(mode,pd.DataFrame(perf).T.round(5).to_string(),flush=True)
    print(classification_report(y,out.robust,digits=4,zero_division=0),flush=True)
if __name__=='__main__':
    x=load()
    s=refined(x)
    y=labels().reindex(x.index[x.split=='train'])
    pd.crosstab(s,x.split).join(pd.crosstab(s,y)).to_csv(RUN/'07_families.csv')
    probs=trees()
    validate(x,s,y,'time',probs)
    idx=x.index[x.split=='test']
    for name in ['raw','robust','compact','strong','freq']:
        p=blend(s,y,idx,probs,name)
        save_submission(decide(p),RUN/f'07_{name}_submission.csv')
    lat=other_folds(x,y)
    validate(x,s,y,'latitude',lat)

