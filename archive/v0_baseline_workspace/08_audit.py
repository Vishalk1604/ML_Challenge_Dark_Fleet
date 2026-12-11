"""Out-of-fold review, independent of macro-F1 allocation. Original reports stay intact."""
from optimization import *
from importlib import import_module
from signatures import extra
from sklearn.metrics import roc_auc_score
refined=import_module('07_transfer').refined

def pick(frame,labels):
    return frame.to_numpy()[np.arange(len(frame)),frame.columns.get_indexer(labels)]
def score(y,p,family,tree_votes,s):
    model=p.idxmax(axis=1)
    alt=p.max(axis=1)
    reported=pick(p,y)
    ratio=pick(family,y)
    votes=tree_votes.eq(model,axis=0).sum(axis=1)
    conflict=y!=model
    # Avoid "correcting" common ambiguities such as research ships labelled trawling.
    structured=s.isin(['catch_pair','double_jump','fuel_pair','gap_displacement','gear_fast',
                  'purse','tanker_risk','tow','zone_origin','dimension_jump'])
    strong=conflict&structured&(alt>=.70)&(reported<=.17)&(votes>=4)&(family.max(axis=1)>=.72)
    unusual=conflict&(reported<.03)&(ratio<.018)
    # Review the report even if two replacements seem equally plausible.
    tier=np.select([strong,unusual],['strong_alternative','unusual_report'],default='unresolved')
    return pd.DataFrame({'reported_label':y,'review_tier':tier,'model_top_label':model,
            'suggested_label':model.where(strong),'reported_score':reported,'top_score':alt,
            'family_reported_share':ratio,'top_votes_of_6':votes,'signature':s,
            'review_score':np.maximum(0,alt-reported)*(1-reported)},index=y.index)
def explanation(r):
    h=r.gap_h/3600
    msg={
      'dimension_jump':f'Antenna dimensions change and the largest step error is {r.jump:.0f} nautical miles.',
      'double_jump':f'Two step errors of {r.jump:.0f} and {r.jump_second:.0f} nautical miles on a fast track.',
      'tow':f'{r.meet_fast:.0f} matched moving intervals with a partner. A vessel reports distress.',
      'distress':f'{r.nav2:.0%} of pings report not under command. Final speed is {r.sog_end:.1f} knots.',
      'tanker_risk':f'Uncommon flag and single-vessel owner with {r.history:.0f} registry changes and variable speed.',
      'purse':f'{r.purse_seine_permit:.0f} purse seine licence records. Speed standard deviation is {r.speed_s:.1f} knots.',
      'catch_pair':f'{r.meet_near:.0f} matched intervals within 500 m. Draught change is {r.draft_change:+.1f} m.',
      'fuel_pair':f'{r.meet_near:.0f} matched intervals within 500 m. Speed standard deviation is {r.speed_s:.1f} knots.',
      'gap_displacement':f'{h:.1f} h maximum silence with a maximum motion residual of {r.jumpvec:.0f} nautical miles.',
      'zone_origin':f'Track begins {r.origin:.2f} zone radii from the nearest centre. {r.mpa:.0%} of pings are inside a zone.',
      'gear_fast':f'Fast fishing pattern with {r.longline_permit:.0f} longline licences and {r.licences:.0f} total licences.',
      'gear_slow':f'Slow fishing pattern. Valid trawl licences cover {r.trawl_covered:.0%} of pings.',
      'slow_fishing':f'Mean speed {r.speed_m:.1f} knots. {r.nav7:.0%} of pings report fishing.',
      'fast_fishing':f'Mean speed {r.speed_m:.1f} knots. {r.longline_permit:.0f} longline licence records.',
      'survey_lines':f'Consistent speed of {r.speed_m:.1f} knots on a straight track. Several reports fit this pattern.',
      'stationary':f'Mean speed {r.speed_m:.2f} knots. {r.nav1:.0%} of pings report anchoring.',
      'loitering':f'Mean speed {r.speed_m:.2f} knots. Net displacement is {r.net_nm:.1f} nautical miles.'}
    return msg.get(r.signature,f'Fast route averaging {r.speed_m:.1f} knots with straightness {r.straight:.3f}. Registry type is {r.vessel_type}.')
def main():
    data=load()
    x=data.query("split=='train'").copy()
    y=labels().loc[x.index]
    s=refined(data).loc[x.index]
    matrices=[]
    for mode in ['time','latitude']:
        fd=folds(x,mode)
        matrices.append(pd.concat([posterior(s,y[fd!=i],fd.index[fd==i]) for i in range(5)]).loc[x.index])
    family=sum(matrices)/2
    pred={k:v.loc[x.index] for k,v in trees().items()}
    pred.update({k+'_lat':pd.read_parquet(RUN/f'07_lat_{k}.parquet').loc[x.index] for k in pred})
    votes=pd.DataFrame({k:v.idxmax(axis=1) for k,v in pred.items()})
    p=.5*family+.5*sum(pred.values())/len(pred)
    assert np.allclose(p.sum(axis=1),1.)
    p.to_parquet(RUN/'08_audit_scores.parquet')
    table=score(y,p,family,votes,s)
    table['time_fold']=folds(x)
    table['latitude_fold']=folds(x,'latitude')
    x['origin']=extra(x)
    x['signature']=s
    flagged=table.review_tier!='unresolved'
    table.loc[flagged,'evidence']=[explanation(r) for r in x[flagged].itertuples()]
    table['partner_id']=x.meet_partner.where(x.meet_near>=2)
    table['partner_report']=table.partner_id.map(y)
    table=table.sort_values(['review_tier','review_score'],ascending=[True,False])
    table.to_csv(OUT/'all_training_audit.csv',float_format='%.6f')
    issues=table[table.review_tier!='unresolved']
    issues.to_csv(OUT/'suspected_label_errors.csv',float_format='%.6f')
    high=issues[issues.review_tier=='strong_alternative']
    high.to_csv(OUT/'strong_alternatives.csv',float_format='%.6f')
    print(table.review_tier.value_counts())
    print(pd.crosstab(issues.signature,issues.review_tier).to_string())
    print(high[['reported_label','suggested_label','reported_score','top_score','evidence']].head(6).to_string())
    # Challenge the audit with known additional corruptions. Do not interpret AUC as real precision.
    rng=np.random.default_rng(4901)
    results=[]
    for name in ['uniform','within_family']:
        if name=='uniform':
            changed=p.columns[(p.columns.get_indexer(y)+rng.integers(1,len(p.columns),len(y)))%len(p.columns)]
            fake=pd.Series(changed,index=y.index)
        else:
            fake=y.groupby(s).transform(lambda a:rng.permutation(a.to_numpy()))
        mask=(y!=fake)
        synthetic=score(fake,p,family,votes,s)
        orig=score(y,p,family,votes,s)
        test=pd.concat([orig[mask],synthetic[mask]])
        target=np.repeat([0,1],mask.sum())
        flagged=synthetic.review_tier!='unresolved'
        results.append(dict(corruption=name,changed=mask.sum(),flagged=(flagged&mask).sum(),
                    flagged_rate=flagged[mask].mean(),original_flag_rate=(orig.review_tier[mask]!='unresolved').mean(),
                    auc=roc_auc_score(target,test.review_score)))
    pd.DataFrame(results).to_csv(RUN/'08_stress_test.csv',index=False)
    print(results)
if __name__=='__main__':main()

