from ylib import *
import json
F='features/'   # feature/logit files exported by the notebooks (see README)
SF=sface()
R18=[load_logit([f]) for f in [F+'pad_r18_s0.npz',F+'pad_r18_s1.npz',F+'pad_r18_s2.npz']]
MV2=[load_logit([F+f'pad_mnv2_s{s}.npz']) for s in range(3)]
FRO=[load_feat([F+f'feat_fro_s{s}_00.npz',F+f'feat_fro_s{s}_01.npz']) for s in range(3)]
MAIN=[load_feat([F+'feat_kd3s0_00.npz',F+'feat_kd3s0_01.npz']),load_feat([F+'feat_kd3s1_00.npz',F+'feat_kd3s1_01.npz']),load_feat([F+'feat_kd3s2_00.npz',F+'feat_kd3s2_01.npz'])]
def bpcer_dev(P,ap):            # threshold set on DEVEL attacks at the given APCER (all attack types pooled), applied to test
    a=np.sort(P[dv][~live[dv]]); thr=np.quantile(a,1-ap)
    return np.mean(P[te][~lt]>=thr)*100, np.mean(P[te][lt]<thr)*100        # realised test APCER, BPCER
def openset(F,P,reps=5):
    pm,ok=pad_metrics(P); out=[]
    for rep in range(reps):
        g=np.random.default_rng(100+rep); S=subj[te]; us=np.unique(S); g.shuffle(us); enr=set(us[:len(us)//2]); col={s:i for i,s in enumerate(us[:len(us)//2])}
        gal=[]; mated=[]; nonm=[]
        for s in us[:len(us)//2]:
            L=te[(S==s)&lt].copy(); g.shuffle(L); gal.append(L[:5]); mated+=list(L[5:])
        for s in us[len(us)//2:]: nonm+=list(te[(S==s)&lt])
        T=l2n(np.stack([F[x].mean(0) for x in gal])); mated=np.array(mated); nonm=np.array(nonm)
        Sm=F[mated]@T.T; c=np.array([col[s] for s in subj[mated]]); Sn=(F[nonm]@T.T).max(1)
        ok_m=Sm.argmax(1)==c; sm=Sm[np.arange(len(mated)),c]
        r=[]
        for fpir in (0.01,0.001):
            t=np.quantile(Sn,1-fpir); r.append(100*np.mean(~(ok_m&(sm>=t))))
        out.append(r)
    return np.mean(out,0)
def summ(name,rows):
    a=np.array(rows); return name,a.mean(0),(a.std(0,ddof=1) if len(a)>1 else 0*a[0])
res={}
for name,pairs in [('SFace+R18',[(SF,R18[s]) for s in range(3)]),('SFace+MNV2',[(SF,MV2[s]) for s in range(3)]),
                   ('Distilled+MNV2',[(FRO[s][0],MV2[s]) for s in range(3)]),('Single',[MAIN[s] for s in range(3)])]:
    rows=[]
    for F,P in pairs:
        r=system(F,P); a1,b1=bpcer_dev(P,0.01); a5,b5=bpcer_dev(P,0.05); fn=openset(F,P)
        rows.append([r['rank1'],r['verEER'],r['FRR'],r['IAPMR'],r['IAPMR_noPAD'],r['EER'],r['APCER'],r['BPCER'],r['ACER'],a1,b1,a5,b5,fn[0],fn[1],r['FMR']])
    n,m,s=summ(name,rows); res[name]=dict(mean=m.tolist(),sd=s.tolist(),seeds=np.array(rows).tolist())
cols=['rank1','verEER','FRR','IAPMR','IAPMRnoPAD','PADEER','APCERw','BPCER','ACER','APCER@1dev','BPCER@1dev','APCER@5dev','BPCER@5dev','FNIR@FPIR1','FNIR@FPIR0.1','FMR']
json.dump(dict(cols=cols,res=res),open('table1.json','w'),indent=1)
for k,v in res.items(): print('%-16s'%k,' '.join('%s=%.2f±%.2f'%(c,m,s) for c,m,s in zip(cols,v['mean'],v['sd'])))
# paired bootstrap of 3-seed mean differences (subject resampling)
st=subj[te]; us=np.unique(st); idx={s:np.where(st==s)[0] for s in us}; rng=np.random.default_rng(0)
def pboot(fa,fb,B=1000):
    base=fa(np.arange(len(te)))-fb(np.arange(len(te))); out=[]
    for _ in range(B):
        ii=np.concatenate([idx[s] for s in rng.choice(us,len(us))]); out.append(fa(ii)-fb(ii))
    return base,np.percentile(out,[2.5,97.5])
def padeer(Ps): return lambda ii: np.mean([eer(P[te][ii],lt[ii])[1] for P in Ps])
def acer_(Ps):
    def f(ii):
        v=[]
        for P in Ps:
            thr,_=eer(P[dv],live[dv]); l=lt[ii]; yy=y[te][ii]; x=P[te][ii]
            v.append((max(np.mean(x[~l&(yy==t)]>=thr) for t in np.unique(yy[~l]))+np.mean(x[l]<thr))*50)
        return np.mean(v)
    return f
for nm,A,B_ in [('Single - Distilled+MNV2 (PAD EER)',[m[1] for m in MAIN],MV2),('Single - SFace+R18 (PAD EER)',[m[1] for m in MAIN],R18)]:
    print(nm,pboot(padeer(A),padeer(B_)))
for nm,A,B_ in [('Single - Distilled+MNV2 (ACER)',[m[1] for m in MAIN],MV2)]:
    print(nm,pboot(acer_(A),acer_(B_),B=500))
