"""Encode track segments with multiscale convolutions on elapsed-time rather than ping index."""
import numpy as np
import pandas as pd
from common import ART,CACHE

LENGTH=96
N_KERNELS=160
CHANNELS=["sog","cog_s","cog_c","nav7","nav1","nav2","T","rssi_res","dr_rel","mpa_in","sec_lic",
          "nn_km","nn_sog","rot","hdd_c","turn","log_gap","implied","motion_mismatch","lic_ok","nn_fishing","nn_reefer","nn_bunker"]

def sequences(split,selection=None):
    seq=ART/"seq"
    ids=np.load(seq/f"{split}_ids.npy")
    data=np.load(seq/f"{split}_x.npy",mmap_mode="r")
    txy=np.load(seq/f"{split}_txy.npy",mmap_mode="r")
    lengths=np.load(seq/f"{split}_len.npy")
    names=np.load(seq/"channels.npy").tolist()
    if selection is None:selection=np.arange(len(ids))
    grid=np.linspace(0,1,LENGTH)
    output=np.empty((len(selection),LENGTH,len(CHANNELS)),np.float32)
    regular=[name for name in CHANNELS if name in names]
    source_cols=[names.index(c) for c in regular]
    dest_cols=[CHANNELS.index(c) for c in regular]
    for row,i in enumerate(selection):
        n=int(lengths[i])
        xy=txy[i,:n]
        t=xy[:,0]
        k=np.searchsorted(t,grid*t[-1]).clip(1,n-1)
        nearest=np.where(grid*t[-1]-t[k-1] <= t[k]-grid*t[-1],k-1,k)
        raw=data[i,:n]
        dst=output[row]
        dst[:,dest_cols]=raw[nearest][:,source_cols]
        dt=np.diff(t).clip(.005)
        velocity=(np.linalg.norm(np.diff(xy[:,1:],axis=0),axis=1)/dt/1.852).clip(0,40)
        cs=raw[:,1:3].astype("float32")
        turn=1-np.sum(cs[1:]*cs[:-1],axis=1).clip(-1,1)
        for name,values in [("turn",turn),("log_gap",np.log1p(dt*4)),("implied",velocity/10),
                            ("motion_mismatch",(velocity-10*raw[1:,0]).clip(-20,20)/5)]:
            dst[:,CHANNELS.index(name)]=values[k-1]
    return ids[selection],np.nan_to_num(output,nan=0,posinf=0,neginf=0)

def kernels():
    rng=np.random.default_rng(2027)
    results=[]
    for i in range(N_KERNELS):
        length=int(rng.choice([5,7,9]));dilation=int(rng.choice([1,2,4,8]))
        cols=rng.choice(len(CHANNELS),rng.choice([1,2,3]),replace=False)
        mix=rng.choice([-1.,1.],len(cols)).astype("float32")/np.sqrt(len(cols))
        coeff=-np.ones(length,np.float32)
        pos=rng.choice(length,length//3,replace=False)
        coeff[pos]=(length-len(pos))/len(pos)
        results.append((dilation,cols,mix.astype("float32"),coeff))
    return results

def response(x,spec):
    dil,cols,mix,coeff=spec
    signal=sum(w*x[:,:,c] for c,w in zip(cols,mix))
    width=signal.shape[1]-dil*(len(coeff)-1)
    return sum(v*signal[:,j*dil:j*dil+width] for j,v in enumerate(coeff))

def run():
    ref_ids=np.load(ART/"seq/unlabelled_ids.npy")
    selection=np.sort(np.random.default_rng(720).choice(len(ref_ids),1200,replace=False))
    _,ref=sequences("unlabelled",selection)
    specs=kernels()
    calibration=[]
    for spec in specs:
        values=response(ref,spec)
        calibration.append(np.quantile(values,[.25,.5,.75]))
    for split in ["train","test"]:
        ids,x=sequences(split)
        parts=[]
        for i,(spec,bias) in enumerate(zip(specs,calibration)):
            r=response(x,spec)
            # Local occurrence rates and positive response amplitude capture repeated and isolated manoeuvres.
            parts.extend((r>v).mean(1) for v in bias)
            parts.append(np.maximum(r-bias[2],0).mean(1))
            parts.append(r.max(1))
        for sl in [slice(None),slice(0,24),slice(-24,None)]:
            parts.extend(x[:,sl,:].mean(1).T)
        out=pd.DataFrame(np.column_stack(parts).astype("float32"),index=pd.Index(ids,name="ship_id"))
        out.columns=[f"k{i}" for i in range(out.shape[1])]
        out.to_parquet(CACHE/f"kernel_{split}.parquet")
        print(split,out.shape,flush=True)

if __name__=="__main__":run()
