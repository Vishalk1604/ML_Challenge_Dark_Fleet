"""Cross-fit two learners on contiguous blocks of departure times."""
from dataset import *
from sklearn.metrics import f1_score,classification_report
from sklearn.ensemble import ExtraTreesClassifier
from lightgbm import LGBMClassifier
import time

def model(name,seed):
    if name=='et':
        return ExtraTreesClassifier(n_estimators=220,max_features=.18,min_samples_leaf=4,n_jobs=6,random_state=seed)
    return LGBMClassifier(n_estimators=95,learning_rate=.075,num_leaves=13,max_bin=75,
        min_child_samples=20,reg_lambda=2,subsample=.85,subsample_freq=1,colsample_bytree=.72,
        random_state=seed,verbosity=-1,n_jobs=6,force_col_wise=True)

def run(name):
    x=load()
    tr=x.split=='train'
    y=labels().loc[x.index[tr]]
    classes=np.sort(y.unique())
    z=design(x,full=(name=='full'))
    if name=='core':
        from signatures import prepare
        z=prepare(x)
    fold=pd.qcut(x.loc[tr,'bloc'],5,labels=False)
    p=pd.DataFrame(0.,index=x.index,columns=classes)
    imp=[]
    for i in [4,0,1,2,3]:
        start=time.time()
        train=fold.index[fold!=i]
        valid=fold.index[fold==i]
        m=model(name,418+i)
        m.fit(z.loc[train],y.loc[train])
        assert np.array_equal(m.classes_,classes)
        p.loc[valid]=m.predict_proba(z.loc[valid])
        p.loc[~tr]+=m.predict_proba(z.loc[~tr])/5
        imp.append(m.feature_importances_)
        print(name,i,round(f1_score(y.loc[valid],p.loc[valid].idxmax(axis=1),average='macro'),5),round(time.time()-start,1),flush=True)
    p.to_parquet(RUN/f'04_{name}.parquet')
    pd.Series(np.mean(imp,axis=0),index=z.columns).sort_values(ascending=False).to_csv(RUN/f'04_{name}_importance.csv')
    print(classification_report(y,p.loc[tr].idxmax(axis=1),digits=4,zero_division=0))
    print('predicted test',p.loc[x.split=='test'].idxmax(axis=1).value_counts())
    save_submission(p.loc[x.split=='test'].idxmax(axis=1),RUN/f'04_{name}_submission.csv')
if __name__=='__main__':
    import sys
    for name in sys.argv[1:] or ['lgb','et']:
        run(name)

