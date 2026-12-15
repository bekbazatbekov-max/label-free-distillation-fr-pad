import numpy as np, pandas as pd, glob, zipfile, io
from sklearn.metrics import roc_curve
M=pd.read_csv('data/celeba2_meta.csv'); N=len(M)
subs=np.array(sorted(M.subject.unique())); np.random.default_rng(0).shuffle(subs); n=len(subs)
sp_of={s:('train' if i<0.7*n else 'devel' if i<0.8*n else 'test') for i,s in enumerate(subs)}
split=M.subject.map(sp_of).values; y=M.spoof_type.values.astype(int); live=y==0; subj=M.subject.values
dv=np.where(split=='devel')[0]; te=np.where(split=='test')[0]; lt=live[te]
l2n=lambda F: F/np.maximum(np.linalg.norm(F,axis=1,keepdims=True),1e-12)
def eer(s,l):
    f,t,th=roc_curve(l,s); i=np.nanargmin(np.abs(1-t-f)); return th[i],(f[i]+1-t[i])/2*100
def npz_parts(paths):
    I,F,L=[],[],[]
    for p in paths:
        try: z=np.load(p); g=lambda k: z[k]
        except Exception:
            zz=zipfile.ZipFile(p); g=lambda k: np.load(io.BytesIO(zz.read(k+'.npy')))
        I.append(g('idx')); L.append(g('logit'))
        try: F.append(g('F'))
        except Exception: F.append(None)
    return I,F,L
def load_feat(paths):
    I,Fs,Ls=npz_parts(paths); F=np.zeros((N,128),np.float32); L=np.full(N,-1e9)
    for i,f,l in zip(I,Fs,Ls): F[i]=f; L[i]=l
    return l2n(F),L
def load_logit(paths):
    I,_,Ls=npz_parts(paths); L=np.full(N,-1e9)
    for i,l in zip(I,Ls): L[i]=l
    return L
def sface():
    F=np.zeros((N,128),np.float32)
    for k in range(4):
        z=np.load(f'data/sface_teacher_{k}.npz'); F[z['idx']]=z['F']
    return l2n(F)
def pad_metrics(s):
    thr,_=eer(s[dv],live[dv])
    ap=max(np.mean(s[te][~lt&(y[te]==t)]>=thr) for t in range(1,11))*100; bp=np.mean(s[te][lt]<thr)*100
    return dict(EER=eer(s[te],lt)[1],APCER=ap,BPCER=bp,ACER=(ap+bp)/2), s>=thr
def fr_eval(F,idx,K,rep):
    g=np.random.default_rng(rep); S=subj[idx]; us=np.unique(S); col={s:i for i,s in enumerate(us)}; gal=[]; probe=[]
    for s in us:
        L=idx[(S==s)&live[idx]].copy(); g.shuffle(L); gal.append(L[:K]); probe+=list(L[K:])
    probe=np.array(probe); att=idx[~live[idx]]
    T=l2n(np.stack([F[gg].mean(0) for gg in gal])); Sp=F[probe]@T.T; c=np.array([col[s] for s in subj[probe]]); gen=Sp[np.arange(len(probe)),c]
    m=np.ones_like(Sp,bool); m[np.arange(len(probe)),c]=False
    ca=np.array([col[s] for s in subj[att]]); Sa=(F[att]@T.T)[np.arange(len(att)),ca]
    return dict(Sp=Sp,c=c,gen=gen,imp=Sp[m],att=Sa,probe=probe,attidx=att)
def system(F,P,K=5,reps=5):
    pm,ok=pad_metrics(P); r=[]
    for rep in range(reps):
        d=fr_eval(F,dv,K,rep); t=fr_eval(F,te,K,rep); thr=np.quantile(d['imp'],1-1e-3)
        lab=np.r_[np.ones(len(t['gen'])),np.zeros(len(t['imp']))]
        r.append((np.mean(t['Sp'].argmax(1)==t['c'])*100, eer(np.r_[t['gen'],t['imp']],lab)[1],
                  100-np.mean((t['gen']>=thr)&ok[t['probe']])*100, np.mean((t['att']>=thr)&ok[t['attidx']])*100,
                  np.mean(t['att']>=thr)*100, np.mean(t['imp']>=thr)*100))
    r=np.mean(r,0); return dict(rank1=r[0],verEER=r[1],FRR=r[2],IAPMR=r[3],IAPMR_noPAD=r[4],FMR=r[5],**pm)
