"""Sensitivity to errors in field reports. Estimate only rows with a physical reference."""
from common import labels, OUT, RUN, save_submission
from dataset import load
from optimization import folds, trees, decide
from importlib import import_module
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

shift=import_module('12_shift')
group_module=import_module('11_conditional')
REFERENCE={
    'double_jump':'gps_spoofing','dimension_jump':'identity_swap','catch_pair':'catch_transshipment',
    'fuel_pair':'fuel_transfer','tow':'rescue_assist','tanker_risk':'sanctions_tanker',
    'gap_displacement':'going_dark','zone_origin':'mpa_fishing','purse':'purse_seining',
    'gear_fast':'unlicensed_fishing'
}
def transition(s,y,classes):
    """Empirical P(report | reference behaviour), shrunk toward retaining the report."""
    matrix=pd.DataFrame(np.eye(len(classes)),index=classes,columns=classes)
    for family,c in REFERENCE.items():
        reports=y[s.loc[y.index]==family].value_counts().reindex(classes,fill_value=0).astype(float)
        reports[c]+=25
        matrix.loc[c]=reports/reports.sum()
    return matrix
def correct(p,matrix,strength):
    if strength==0:return p
    T=np.eye(len(matrix))*(1-strength)+strength*matrix.to_numpy()
    corrected=np.maximum(.00001,np.linalg.solve(T.T,p.to_numpy().T).T)
    corrected/=corrected.sum(axis=1,keepdims=True)
    return pd.DataFrame(corrected,index=p.index,columns=p.columns)
def evaluate(data,s,y,bay,mode):
    fd=folds(data.loc[y.index],mode)
    probs=trees() if mode=='time' else {k:pd.read_parquet(RUN/f'07_lat_{k}.parquet') for k in ['core','et','lgb']}
    special=pd.read_parquet(RUN/f'11_{mode}_prob.parquet')
    base_output=pd.read_csv(RUN/f'12_{mode}_predictions.csv').set_index('ship_id').loc[y.index]
    out=pd.DataFrame({'reported':y,'fold':fd,'family':s.loc[y.index]})
    for i in range(5):
        fit=y[fd!=i]
        val=y[fd==i]
        ratio,mix,_=shift.transfer_joint(s,fit,bay)
        p=shift.candidate(s,fit,val.index,probs,special,ratio,.25)
        T=transition(s,fit,p.columns)
        for strength in [.4,.8]:
            c=correct(p,T,strength)
            out.loc[val.index,str(strength)]=shift.weighted_decide(c,s.loc[val.index].map(mix))
    result=[]
    for k in ['0.4','0.8']:
        pred=out[k]
        r={'strength':k,'unweighted':shift.reference(y,pred,None)}
        for severity in [0,.5,1]:
            r[f'scenario_{severity}']=shift.reference(y,pred,base_output['w'+str(severity)])
        result.append(r)
    out.to_csv(RUN/f'14_{mode}_predictions.csv')
    result=pd.DataFrame(result)
    result.to_csv(RUN/f'14_{mode}_scores.csv',index=False)
    print(mode,result.round(5).to_string(index=False))
if __name__=='__main__':
    data=load()
    s=group_module.groups(data)
    y=labels().reindex(data.index[data.split=='train'])
    bay=data.index[data.split=='unlabelled']
    test=data.index[data.split=='test']
    for mode in ['time','latitude']:
        evaluate(data,s,y,bay,mode)
    m=transition(s,y,np.sort(y.unique()))
    m.to_csv(RUN/'14_noise_matrix.csv')
    ratio,_,_=shift.transfer_joint(s,y,bay)
    p=shift.candidate(s,y,test,trees(),pd.read_parquet(RUN/'11_time_prob.parquet'),ratio,.25)
    for strength in [.4,.8]:
        save_submission(decide(correct(p,m,strength)),RUN/f'14_noise_{strength}_submission.csv')

