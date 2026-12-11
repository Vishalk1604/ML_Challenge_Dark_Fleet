"""Keep ambiguous class mass when computing the denominator of macro-F1."""
from common import labels, RUN, save_submission
from dataset import load
from optimization import folds, trees, posterior, decide
from importlib import import_module
import numpy as np
import pandas as pd

shift=import_module('12_shift')
noise=import_module('14_noise')
families=import_module('11_conditional').groups
def probabilities(s,fit,idx,core,special,prior,power,noise_strength=0):
    # Count raw reports within families. Strongly regularized learners resolve ambiguous cases.
    p=.74*posterior(s,fit,idx)+.10*core.loc[idx]+.16*special.loc[idx]
    p=noise.correct(p,noise.transition(s,fit,p.columns),noise_strength)
    p=p.mul(prior**power,axis=1)
    return p.div(p.sum(axis=1),axis=0)
def allocate(p,s,w):
    """Keep expected counts of hidden events. Restrict only the individual decisions."""
    a=p.to_numpy()
    w=np.asarray(w,dtype=float)
    mask=np.ones_like(a,dtype=bool)
    groups=s.loc[p.index].to_numpy()
    for cls,allowed in {'identity_swap':['dimension_jump'],'gps_spoofing':['double_jump'],
                        'rescue_assist':['tow','distress']}.items():
        mask[:,p.columns.get_loc(cls)]=np.isin(groups,allowed)
    choice=np.where(mask,a,-np.inf).argmax(axis=1)
    den=w@a+np.bincount(choice,weights=w,minlength=a.shape[1])
    tp=np.bincount(choice,weights=w*a[np.arange(len(a)),choice],minlength=a.shape[1])
    rng=np.random.default_rng(331)
    for step in range(15):
        moved=0
        for i in rng.permutation(len(a)):
            k=choice[i]
            den[k]-=w[i]
            tp[k]-=w[i]*a[i,k]
            gain=(a[i]-tp/den)/(den+w[i])
            new=np.where(mask[i],gain,-np.inf).argmax()
            if gain[new]<=gain[k]+1e-12:new=k
            choice[i]=new
            den[new]+=w[i]
            tp[new]+=w[i]*a[i,new]
            moved+=int(new!=k)
        if moved==0:break
    return pd.Series(p.columns.to_numpy()[choice],index=p.index)
CONFIGS={'native':(0,0),'partial':(.25,0),'moderate':(.5,0),'partial_clean':(.25,.6),'moderate_clean':(.5,.6)}
def validate(data,s,y,bay,mode):
    fd=folds(data.loc[y.index],mode)
    core=pd.read_parquet(RUN/('04_core.parquet' if mode=='time' else '07_lat_core.parquet'))
    special=pd.read_parquet(RUN/f'11_{mode}_prob.parquet')
    ref=pd.read_csv(RUN/f'12_{mode}_predictions.csv').set_index('ship_id').loc[y.index]
    out=pd.DataFrame({'reported':y,'fold':fd,'family':s.loc[y.index]})
    for i in range(5):
        fit=y[fd!=i]
        val=y[fd==i]
        prior,mix,_=shift.transfer_joint(s,fit,bay)
        for name,(power,strength) in CONFIGS.items():
            p=probabilities(s,fit,val.index,core,special,prior,power,strength)
            out.loc[val.index,name]=allocate(p,s,s.loc[val.index].map(mix))
    rows=[]
    for name in CONFIGS:
        pred=out[name]
        r={'candidate':name,'ordinary':shift.reference(y,pred,None)}
        for severity in [0,.5,1]:
            r[f'scenario_{severity}']=shift.reference(y,pred,ref['w'+str(severity)])
        rows.append(r)
    out.to_csv(RUN/f'15_{mode}_predictions.csv')
    scores=pd.DataFrame(rows)
    scores.to_csv(RUN/f'15_{mode}_scores.csv',index=False)
    print(mode,scores.round(5).to_string(index=False),flush=True)
if __name__=='__main__':
    data=load()
    s=families(data)
    y=labels().reindex(data.index[data.split=='train'])
    bay=data.index[data.split=='unlabelled']
    test=data.index[data.split=='test']
    for mode in ['time','latitude']:
        validate(data,s,y,bay,mode)
    prior,_,_=shift.transfer_joint(s,y,bay)
    core=pd.read_parquet(RUN/'04_core.parquet')
    special=pd.read_parquet(RUN/'11_time_prob.parquet')
    for name,(power,strength) in CONFIGS.items():
        p=probabilities(s,y,test,core,special,prior,power,strength)
        save_submission(allocate(p,s,np.ones(len(p))),RUN/f'15_{name}_submission.csv')

