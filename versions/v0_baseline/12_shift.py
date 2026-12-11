"""Compare two assumptions about the target fleet using only supplied unlabelled features."""
from importlib import import_module
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from common import RUN, OUT, labels, save_submission
from dataset import load
from optimization import folds, trees, decide, calculate
transfer=import_module('07_transfer')
group_module=import_module('11_conditional')

def transfer_joint(signature,fit,bay):
    """Fit P(family | label) on source and regularized EM class proportions on target."""
    cols=np.sort(fit.unique())
    groups=pd.Index(signature.unique()).sort_values()
    count=pd.crosstab(signature.loc[fit.index],fit).reindex(index=groups,columns=cols,fill_value=0).astype(float)
    count+=.03
    joint=count/count.to_numpy().sum()
    source_prior=joint.sum(axis=0)
    cond=joint.div(source_prior,axis=1).to_numpy()
    target_mix=signature.loc[bay].value_counts().reindex(groups,fill_value=0)+.5
    target_mix=target_mix/target_mix.sum()
    prior=source_prior.to_numpy().copy()
    # Shrink toward the source prior. Eight source identity-swap tracks show a dimension jump.
    for _ in range(600):
        posterior=cond*prior
        posterior/=posterior.sum(axis=1,keepdims=True)
        new=(target_mix.to_numpy()@posterior+.025*source_prior.to_numpy())/1.025
        if abs(new-prior).max()<1e-9:break
        prior=new
    prior_ratio=pd.Series(prior,index=cols)/source_prior
    g_ratio=target_mix/joint.sum(axis=1)
    # Every scenario matches the measured unlabelled family mix. The conditional class
    # proportions interpolate between stable family posteriors and EM-adjusted ones.
    ratios={}
    for alpha in [0,.5,1]:
        J=joint.mul(prior_ratio**alpha,axis=1)
        J=J.div(J.sum(axis=1),axis=0).mul(target_mix,axis=0)
        ratios[alpha]=J/joint
    return prior_ratio,g_ratio,ratios

def weighted_decide(prob,weight,seed=331):
    """Maximize the sum of per-class expected F1 on a reweighted validation fleet."""
    p=prob.to_numpy()
    w=np.asarray(weight,dtype=float)
    choice=p.argmax(axis=1)
    n,k=p.shape
    den=w@p+np.bincount(choice,weights=w,minlength=k)
    tp=np.bincount(choice,weights=w*p[np.arange(n),choice],minlength=k)
    rng=np.random.default_rng(seed)
    for _ in range(15):
        moved=0
        for i in rng.permutation(n):
            k0=choice[i]
            den[k0]-=w[i]
            tp[k0]-=w[i]*p[i,k0]
            gain=(p[i]-tp/den)/(den+w[i])
            k1=gain.argmax()
            if gain[k1]<=gain[k0]+1e-12:k1=k0
            den[k1]+=w[i]
            tp[k1]+=w[i]*p[i,k1]
            choice[i]=k1
            moved+=int(k1!=k0)
        if not moved:break
    return pd.Series(prob.columns.to_numpy()[choice],index=prob.index)
def candidate(s,fit,idx,probs,special,prior_ratio,alpha):
    p=.8*transfer.blend(s,fit,idx,probs,'compact')+.2*special.loc[idx]
    p=p.mul(prior_ratio**alpha,axis=1)
    return p.div(p.sum(axis=1),axis=0)
def reference(y,pred,w):
    return f1_score(y,pred,labels=np.sort(y.unique()),average='macro',sample_weight=w,zero_division=0)
def validate(data,s,y,bay,mode):
    fd=folds(data.loc[y.index],mode)
    probs=trees() if mode=='time' else {k:pd.read_parquet(RUN/f'07_lat_{k}.parquet') for k in ['core','et','lgb']}
    special=pd.read_parquet(RUN/f'11_{mode}_prob.parquet')
    out=pd.DataFrame({'reported':y,'fold':fd,'family':s.loc[y.index]})
    for i in range(5):
        fit=y[fd!=i]
        val=y[fd==i]
        ratio,mix,weights=transfer_joint(s,fit,bay)
        for scenario,w in weights.items():
            out.loc[val.index,f'w{scenario}']=w.to_numpy()[w.index.get_indexer(s.loc[val.index]),w.columns.get_indexer(val)]
        for alpha in [0,.25,.5,1]:
            p=candidate(s,fit,val.index,probs,special,ratio,alpha)
            # The decisions see only family frequencies and model scores.
            out.loc[val.index,f'p{alpha}']=weighted_decide(p,s.loc[val.index].map(mix))
    out.to_csv(RUN/f'12_{mode}_predictions.csv')
    result=[]
    for alpha in [0,.25,.5,1]:
        pred=out[f'p{alpha}']
        r={'prior_power':alpha,'unweighted_after_transfer':reference(y,pred,None)}
        for scenario in [0,.5,1]:
            w=out[f'w{scenario}']
            r[f'scenario_{scenario}']=reference(y,pred,w)
            r[f'effective_n_{scenario}']=w.sum()**2/(w@w)
        result.append(r)
    result=pd.DataFrame(result)
    result.to_csv(RUN/f'12_{mode}_sensitivity.csv',index=False)
    print(mode,result.round(5).to_string(index=False),flush=True)
    return result
if __name__=='__main__':
    data=load()
    s=group_module.groups(data)
    y=labels().reindex(data.index[data.split=='train'])
    bay=data.index[data.split=='unlabelled']
    test=data.index[data.split=='test']
    for mode in ['time','latitude']:
        validate(data,s,y,bay,mode)
    prior,mix,weights=transfer_joint(s,y,bay)
    prior.rename('relative_to_source').to_csv(RUN/'12_prior_ratios.csv')
    mix.rename('bay_to_train').to_csv(RUN/'12_family_weights.csv')
    probs=trees()
    special=pd.read_parquet(RUN/'11_time_prob.parquet')
    for alpha in [0,.25,.5,1]:
        p=candidate(s,y,test,probs,special,prior,alpha)
        save_submission(decide(p),RUN/f'12_prior_{alpha}_submission.csv')
    print('Bay label-shift sensitivity',prior.round(2).to_dict())

