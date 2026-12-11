"""Match ships on a common time grid. Never read labels to select partners."""
from common import *
from scipy.spatial import cKDTree

def match(splits,tag):
    p=pd.concat([pd.read_parquet(CACHE/f'positions_{s}.parquet',columns=['ship_id','ts','lat','lon','sog']) for s in splits],ignore_index=True)
    ids,names=pd.factorize(p.ship_id)
    t=p.ts.to_numpy()
    tick=1200
    left=np.flatnonzero((ids[:-1]==ids[1:])&(np.diff(t)<5401)&(np.diff(t//tick)>0))
    n=np.diff(t//tick)[left]
    i=np.repeat(left,n)
    times=t[i]//tick+1+np.arange(len(i))-np.repeat(np.cumsum(n)-n,n)
    alpha=(times*tick-t[i])/(t[i+1]-t[i])
    def interp(col):
        z=p[col].to_numpy()
        return z[i]+alpha*(z[i+1]-z[i])
    lat=interp('lat')
    lon=interp('lon')
    speed=interp('sog')
    coord=np.column_stack([lat*111.12,lon*107.])
    ship=ids[i]
    del p
    order=np.argsort(times,kind='stable')
    edges=np.r_[0,np.flatnonzero(np.diff(times[order]))+1,len(i)]
    chunks=[]
    for a,b in zip(edges,edges[1:]):
        ix=order[a:b]
        pair=cKDTree(coord[ix]).query_pairs(2.0,output_type='ndarray')
        if len(pair):chunks.append(ix[pair])
    j,k=np.concatenate(chunks).T
    d=np.linalg.norm(coord[j]-coord[k],axis=1)
    assert np.all(ship[j]<ship[k])
    q=pd.DataFrame(dict(u=ship[j],v=ship[k],time=times[j],dist=d,near=d<.5,close=d<.25,
                        slow=(speed[j]<3)&(speed[k]<3),aligned=abs(speed[j]-speed[k])<.6,fast=(speed[j]>2)&(speed[k]>2)))
    q=q.sort_values(['u','v','time'])
    q['streak']=q.groupby(['u','v']).time.diff().ne(1).cumsum()
    m=q.groupby(['u','v']).agg(hits=('time','size'),first=('time','min'),last=('time','max'),
                               near=('near','sum'),close=('close','sum'),slow=('slow','sum'),
                               aligned=('aligned','sum'),fast=('fast','sum'),dmin=('dist','min'),dmean=('dist','mean'))
    m['streak']=q.groupby(['u','v','streak']).size().groupby(level=[0,1]).max()
    m=m.reset_index()
    m['u']=names.take(m.u)
    m['v']=names.take(m.v)
    m['score']=m.hits+m.near*2+m.close*4+m.streak*.5-m.dmean*.1
    print(tag,len(m),m.describe().round(2).to_string())
    m.to_parquet(CACHE/f'pair_{tag}.parquet',index=False)
    return m
if __name__=='__main__':
    for splits,tag in [(['train'],'train'),(['test','unlabelled'],'bay')]:
        match(splits,tag)

