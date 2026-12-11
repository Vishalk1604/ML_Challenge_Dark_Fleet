"""Observable track families. The map from each family to labels is learned inside a fold."""
from dataset import *

def extra(x):
    # Distance of the first ping to the nearest zone centre, normalized by polygon radius.
    dist=np.full(len(x),1e6)
    for _,z in read('protected_zones').groupby('zone_id'):
        y0,x0=z.lat.mean(),z.lon.mean()
        cos=np.cos(np.deg2rad(y0))
        radius=np.hypot((z.lon-x0)*cos,z.lat-y0).mean()
        dist=np.minimum(dist,np.hypot((x.lon0-x0)*cos,x.lat0-y0)/radius)
    return pd.Series(dist,index=x.index)
def signature(x):
    zone=extra(x)
    fast_line=x.speed_m.between(7.7,8.7)&x.speed_s.between(.33,.7)&(x.nav7<.15)
    slow_line=(x.nav7>.12)&(x.speed_m>1.6)&(x.speed_s<.7)
    fish=fast_line|slow_line
    paired=(x.meet_near>=2)&(x.meet_mutual==1)
    tow=paired&(x.meet_fast>=2)&(x.meet_fast_frac>.45)&((x.nav2>0)|(x.meet_partner_nav2>0))&(x.speed_s>.65)
    # A long gap alone is very common. Require a motion inconsistency too.
    dark=fish&(x.gap_h>14500)&(x.nav7<.435)&((x.jumpvec>30)|((x.jumpvec>12)&(x.course_r1<.98)))
    # Draft gain and a fishing partner separate catch transfers from bunkering.
    catch=(x.trawl_permit>0)|(x.draft_change<0)|((x.meet_near>=2)&((x.meet_partner_type=='fishing')|(x.meet_partner_type=='reefer')|(x.vessel_type=='reefer')|((x.meet_slow>16)&(x.speed_m<7.5))))
    risk=x.flag_rare & x.single & (x.speed_m>5) & (x.speed_s>.55) & (x.draught_r==0)&(x.meet_near<2)
    survey=(x.speed_m.between(3.1,5.1))&(x.nav7<.1)&(x.speed_s<.36)
    variable=(x.speed_s>.7)
    types=[
        ((x.dim_bow_r+x.dim_stern_r>0)&(x.jump>3),'dimension_jump'),
        ((x.speed_m>7)&(x.speed_s<.34)&(x.jump_second>35)&(x.straight<.85),'double_jump'),
        (tow,'tow'),
        (x.nav2>0,'distress'),
        ((x.purse_seine_permit>0),'purse'),
        (risk,'tanker_risk'),
        (variable&catch,'catch_pair'),
        (variable,'fuel_pair'),
        (dark,'gap_displacement'),
        (fish & ((x.mpa_start)|(zone<1.65)),'zone_origin'),
        (fast_line&(x.longline_permit==0),'gear_fast'),
        (slow_line&(x.trawl_permit==0),'gear_slow'),
        (slow_line&(x.valid>0)&(x.coverage==0),'wrong_sector'),
        (slow_line,'slow_fishing'),
        (fast_line,'fast_fishing'),
        (survey,'survey_lines'),
        (x.speed_m<.35,'stationary'),
        (x.speed_m<1.5,'loitering'),
        ((x.vessel_type=='tanker'),'tanker_route'),
        ((x.vessel_type=='cargo'),'cargo_route'),
        (x.speed_m>6,'other_route')
    ]
    return pd.Series(np.select([np.asarray(m.fillna(False),bool) for m,k in types],[k for m,k in types],default='other'),index=x.index,name='signature')
def prepare(x):
    # Compact representation that avoids absolute speed, hull size, or raw coordinates.
    cols='nav1 nav2 nav7 classB history single flag_rare offshore_calls r_dest trawl_permit longline_permit purse_seine_permit mpa_start valid licences coverage start_permit end_permit draught_r draft_change dim_changes jump_ratio double_jump jump_balance gap_frac gap_ratio meet_near meet_fast meet_slow meet_paired meet_partner_nav2 meet_partner_draft'.split()
    out=x[cols].copy()
    out['origin']=extra(x)
    out['jump_log']=np.log1p(x.jumpvec)
    out['sog_ratio']=x.sog_end/(x.sog_start+.1)
    out['moving']=x.speed_m>1.6
    out['slow']=x.speed_m<.4
    out['high_variance']=x.speed_s>.7
    out['two_jumps']=x.jump_second>35
    for col in ['vessel_type','meet_partner_type']:
        out=out.join(pd.get_dummies(x[col],prefix=col))
    out=out.join(pd.get_dummies(signature(x),prefix='family'))
    return out.fillna(0).astype('float32')
if __name__=='__main__':
    x=load()
    s=signature(x)
    tab=pd.crosstab(s,x.split)
    counts=pd.crosstab(s,labels())
    tab.join(counts).to_csv(RUN/'05_signatures.csv')
    print(tab)
    for k,row in counts.iterrows():
        print(k,row.nlargest(5).to_dict())

