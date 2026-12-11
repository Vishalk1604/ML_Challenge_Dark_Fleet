"""Latent clean behaviours with single- and two-vessel episodes in the training reports."""
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.metrics import f1_score

from challenger import RESULT, ROOT, CI, K, CLASSES, SCENARIOS, normalize, labels_for, data, save
from prior_experiments import emission_families, optimize

PAIR = np.array([CI[k] for k in ["fuel_transfer", "catch_transshipment", "rescue_assist", "identity_swap"]])
SINGLE = np.setdiff1d(np.arange(K), PAIR)


def responsibilities(e, prior):
    """Forward/backward sums over every partition of the row sequence into one- or two-ship events."""
    n = len(e)
    single = e[:, SINGLE] * prior[SINGLE]
    pair = e[:-1, PAIR] * e[1:, PAIR] * prior[PAIR]
    s = np.log(single.sum(1).clip(1e-300))
    p = np.log(pair.sum(1).clip(1e-300))
    forward = np.zeros(n+1)
    backward = np.zeros(n+1)
    forward[1] = s[0]
    for i in range(2,n+1):
        forward[i] = np.logaddexp(forward[i-1]+s[i-1],forward[i-2]+p[i-2])
    backward[-2] = s[-1]
    for i in range(n-2,-1,-1):
        backward[i] = np.logaddexp(s[i]+backward[i+1],p[i]+backward[i+2])
    z = np.zeros((n,K))
    z[:,SINGLE] = single * np.exp(forward[:-1]+backward[1:]-forward[-1])[:,None]
    joint = pair * np.exp(forward[:-2]+backward[2:]-forward[-1])[:,None]
    z[:-1,PAIR] += joint
    z[1:,PAIR] += joint
    assert np.max(abs(z.sum(1)-1)) < 1e-5
    return normalize(z)


def fit_model(f, labels, train_mask, nf):
    # Training rows outside this fold contribute no family observation and no report.
    a=train_mask
    counts=np.zeros((nf,K))
    np.add.at(counts,(f[a],labels[a]),1)
    class_prior=(counts.sum(0)+1)/(a.sum()+K)
    base_fam=(counts.sum(1)+.2)/(a.sum()+.2*nf)
    emissions=normalize((counts+1.5*base_fam[:,None]).T).T
    report_prior=np.full((K,K),.15)
    # Approximate 10% annotation noise, with weak diagonal anchors. The data update the rates.
    report_prior+=np.eye(K)*45
    original=np.full((K,K),.025/(K-1))
    np.fill_diagonal(original,.975)
    # Common confusions have independent support from visible signatures.
    # Corruption for otherwise unidentifiable singleton classes is weakly regularised.
    transition=original.copy()
    priors=class_prior.copy()
    priors[PAIR]/=2
    priors/=priors.sum()
    for step in range(16):
        e=np.ones((len(f),K))
        e[a]=emissions[f[a]] * transition[:,labels[a]].T
        z=responsibilities(e,priors)
        expected=z[a]
        number=expected.sum(0)+2
        number[PAIR]/=2
        priors=number/number.sum()
        freq=np.zeros((nf,K))
        np.add.at(freq,f[a],expected)
        emissions=normalize((freq+2*base_fam[:,None]).T).T
        reports=np.zeros((K,K))
        np.add.at(reports,labels[a],expected)
        new=normalize(reports.T+report_prior)
        if np.max(abs(new-transition))<1e-4:
            transition=new
            break
        transition=new
    return z,emissions,transition


def posterior(prior,emissions):
    return normalize(emissions*prior)


def bay_prior(emission,source,counts):
    n=counts.sum()
    q=(counts+.1)/(n+.1*len(counts))
    a=np.vstack([np.sqrt(n)*emission/np.sqrt(q[:,None]),np.sqrt(2000)*np.diag(1/np.sqrt(source)),1e4*np.ones((1,K))])
    b=np.r_[np.sqrt(n*q),np.sqrt(2000*source),1e4]
    p=nnls(a,b)[0]
    return p/p.sum()


def run(x,y,mode):
    test=mode=="test"
    cache=np.load(RESULT/f"{mode}_expert_scores.npz")
    raw,base=cache["raw"],cache["v4"]
    q=x.loc[cache["ids"]]
    tr=x[x.split.eq("train")]
    order=pd.read_csv(ROOT/"data/train_labels.csv").ship_id
    positions=tr.index.get_indexer(order)
    assert (positions>=0).all()
    y_order=y[positions]
    f=pd.Series(emission_families(x),index=x.index)
    # Keep old and new family evidence when two designs disagree on a physical signature.
    original=x.fam.astype(str)
    f=f.where(~original.isin(["f_tow","f_distress","f_dims","f_spoof"]),original)
    cats=pd.Index(f.unique()).sort_values()
    train_f=cats.get_indexer(f.loc[order])
    query_f=cats.get_indexer(f.loc[q.index])
    target_f=cats.get_indexer(f.loc[x.split.eq("unlabelled")])
    target_count=np.bincount(target_f,minlength=len(cats))
    clean=np.zeros_like(raw)
    ratio=np.ones_like(raw)
    div=np.ones_like(raw)
    for i in ([0] if test else range(5)):
        a=np.full(len(tr),True) if test else cache["fold"]!=i
        b=np.full(len(q),True) if test else cache["fold"]==i
        mask=a[positions]
        z,emission,noise=fit_model(train_f,y_order,mask,len(cats))
        src=z[mask].mean(0)
        target=bay_prior(emission,src,target_count)
        table=posterior(src,emission)
        # Invert noisy report probabilities locally with Bayes' rule conditioned on family.
        cond=table[:,:,None]*noise[None,:,:]
        cond/=cond.sum(1,keepdims=True).clip(1e-15)
        mixed=.65*raw[b]+.35*cache["fish"][b]
        clean[b]=np.einsum("nkr,nr->nk",cond[query_f[b]],mixed)
        ratio[b]=target/src
        observed=table@noise
        div[b]=(table[query_f[b]]+1e-4)/(observed[query_f[b]]+1e-4)
        if test:
            pd.DataFrame(noise,index=CLASSES,columns=CLASSES).to_csv(RESULT/"report_transition.csv")
            pd.DataFrame({"source_clean":src,"target_clean":target,"ratio":target/src},index=CLASSES).to_csv(RESULT/"latent_priors.csv")
            alt=z.argmax(1)
            t=pd.DataFrame({"ship_id":order,"reported":np.array(CLASSES)[y_order],"alternative":np.array(CLASSES)[alt],
                            "prob_alternative":z.max(1),"prob_reported":z[np.arange(len(z)),y_order]})
            t=t[(alt!=y_order)&(t.prob_alternative>.80)].sort_values("prob_alternative",ascending=False)
            t.to_csv(RESULT/"paired_report_suspects.csv",index=False)
    np.savez_compressed(RESULT/f"{mode}_latent.npz",clean=clean,ratio=ratio,relative=div)
    w=pd.DataFrame(cache["weights"],columns=SCENARIOS+["decision"])
    initial=pd.read_parquet(RESULT/f"{mode}_decisions.parquet").v4.to_numpy()
    allowed=np.ones(raw.shape,bool)
    for k,fs in {"identity_swap":["f_dims"],"gps_spoofing":["f_dims","f_spoof"],"rescue_assist":["f_tow","f_distress"]}.items():
        allowed[:,CI[k]]=q.fam.isin(fs)
    rows=[]; pred_frame={}
    for name,intensity,power in [("latent_light",.35,.5),("latent_medium",.65,.5),("latent_strong",1,.5),("latent_no_shift",.65,0)]:
        expert=.60*raw+.40*cache["fish"]
        p=(1-intensity)*expert+intensity*clean
        r=ratio**power
        # Keep the empirically supported rescue adaptation of v4.
        r[:,CI["rescue_assist"]]=1
        p=normalize(p*(base/np.maximum(raw,1e-12))*r)
        pred=optimize(p,initial,allowed,w.decision.to_numpy(),w.decision.to_numpy()@p)
        pred_frame[name]=pred
        if test:
            save(name,q.index,pred)
            continue
        for sc in SCENARIOS:
            rows.append(dict(mode=mode,scenario=sc,model=name,macro=f1_score(y,pred,labels=np.arange(K),average="macro",sample_weight=w[sc]),changed=np.sum(pred!=initial)))
    pd.DataFrame(pred_frame,index=q.index).to_parquet(RESULT/f"{mode}_latent_decisions.parquet")
    if not test:
        t=pd.DataFrame(rows)
        t.to_csv(RESULT/f"{mode}_latent_scores.csv",index=False)
        print(mode,t.pivot(index="model",columns="scenario",values="macro").round(5).to_string(),flush=True)


if __name__=="__main__":
    x=data()
    y=labels_for(x)
    for mode in ["time","latitude","test"]:run(x,y,mode)
