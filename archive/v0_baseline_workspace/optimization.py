"""Smoothed posterior by movement family and expected macro-F1 decisions."""
from signatures import signature
from dataset import *
from sklearn.metrics import f1_score

def folds(x,mode='time'):
    if mode=='time': return pd.qcut(x.bloc,5,labels=False)
    # Assign mutual encounter partners to the same geographic block.
    lat=x.lat0.copy()
    pair=(x.meet_paired==1)&x.meet_partner.isin(x.index)
    lat.loc[pair]=(lat[pair]+x.meet_partner[pair].map(lat))*.5
    return pd.qcut(lat,5,labels=False)

def posterior(s,y,idx,clean=False):
    """Only use labels of the fit partition. Downweight rare conflicting reports optionally."""
    groups=s.loc[y.index]
    table=pd.crosstab(groups,y)
    if clean:
        # Leave out the ship itself when measuring how typical its reported label is.
        row=table.index.get_indexer(groups)
        col=table.columns.get_indexer(y)
        counts=table.to_numpy()
        size=counts.sum(1)[row]
        rate=(counts[row,col]-1)/(size-1).clip(min=1)
        strength=(counts[row].max(1)-1)/(size-1).clip(min=1)
        w=np.where((strength>.68)&(rate<.2),.28,np.where(rate<.018,.45,1.))
        table=pd.crosstab(groups,y,values=w,aggfunc='sum').fillna(0.)
    prior=y.value_counts(normalize=True).reindex(table.columns)
    approx=(table+prior*.5).div(table.sum(axis=1)+.5,axis=0)
    p=approx.reindex(s.loc[idx]).fillna(prior)
    p.index=idx
    return p

def decide(p,seed=331):
    """Coordinate ascent on the ratio of expected counts. Each accepted move improves it."""
    rng=np.random.default_rng(seed)
    a=p.to_numpy(dtype=float)
    choice=a.argmax(axis=1)
    n,k=a.shape
    total=a.sum(axis=0)+np.bincount(choice,minlength=k)
    tp=np.bincount(choice,weights=a[np.arange(n),choice],minlength=k)
    for step in range(12):
        moved=0
        for i in rng.permutation(n):
            old=choice[i]
            total[old]-=1
            tp[old]-=a[i,old]
            gain=(a[i]-tp/total)/(total+1)
            j=gain.argmax()
            if gain[j]<=gain[old]+1e-12: j=old
            total[j]+=1
            tp[j]+=a[i,j]
            choice[i]=j
            moved+=int(j!=old)
        if not moved:break
    return pd.Series(p.columns.to_numpy()[choice],index=p.index,name='prediction')

def calculate(y,pred):
    return f1_score(y,pred.loc[y.index],labels=np.sort(y.unique()),average='macro',zero_division=0)
def trees():
    return {k:pd.read_parquet(RUN/f'04_{k}.parquet') for k in ['lgb','et','core']}
def validation(x,s,y,mode,probs):
    fold=folds(x.loc[y.index],mode)
    save=pd.DataFrame({'fold':fold,'label':y,'signature':s.loc[y.index]})
    all_p=[]
    for i in range(5):
        fit=y[fold!=i]
        idx=fold.index[fold==i]
        base=posterior(s,fit,idx)
        clean=posterior(s,fit,idx,True)
        all_p.append(base)
        choices={'family':base,'denoised':clean}
        if mode=='time':
            ensemble=sum(t.loc[idx] for t in probs.values())/len(probs)
            choices.update(trees=ensemble,blend=base*.85+ensemble*.15,robust=clean*.85+ensemble*.15)
            for name,t in probs.items():save.loc[idx,name]=t.loc[idx].idxmax(axis=1)
        for name,p in choices.items():
            save.loc[idx,name+'_max']=p.idxmax(axis=1)
            save.loc[idx,name+'_f1']=decide(p)
    save.to_csv(RUN/f'06_{mode}_validation.csv')
    pd.concat(all_p).loc[y.index].to_parquet(RUN/f'06_{mode}_posterior.parquet')
    scores={}
    for name in save.columns[3:]:
        col=save[name]
        scores[name]={'pooled':calculate(y,col),**{f'fold_{i}':calculate(y[fold==i],col) for i in range(5)}}
    results=pd.DataFrame(scores).T
    print(mode,results.round(5).to_string(),flush=True)
    results.to_csv(RUN/f'06_{mode}_scores.csv')
    return save
if __name__=='__main__':
    x=load()
    s=signature(x)
    y=labels().reindex(x.index[x.split=='train'])
    probs=trees()
    validation(x,s,y,'time',probs)
    validation(x,s,y,'latitude',{})
    test=x.index[x.split=='test']
    for name,clean in [('family',False),('denoised',True)]:
        p=posterior(s,y,test,clean)
        save_submission(decide(p),RUN/f'06_{name}_submission.csv')

