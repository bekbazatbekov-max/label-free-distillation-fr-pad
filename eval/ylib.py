from lib import *
O='onnx/'
def yload(tag):
    z=np.load(O+f'yunet_out_{tag}.npz'); F=np.zeros((N,128),np.float32); L=np.full(N,-1e9); ok=np.zeros(N,bool)
    F[z['idx']]=z['F']; L[z['idx']]=z['logit']; ok[z['idx']]=z['ok']; return l2n(F),L,ok
def ysface():
    z=np.load(O+'yunet_inputs_meta.npz'); F=np.zeros((N,128),np.float32); F[z['idx']]=z['SF']; return l2n(F)
def ysystem(F,P,ok,K=5,reps=5):
    tok=ok[te]; thr,_=eer(P[dv][ok[dv]],live[dv][ok[dv]]); acc=(P>=thr)&ok          # failed detection -> rejected
    pe=eer(P[te][tok],lt[tok])[1]
    ap=max(np.mean(acc[te][~lt&(y[te]==t)]) for t in range(1,11))*100; bp=np.mean(~acc[te][lt])*100
    r=[]
    for rep in range(reps):
        def fe(idx):
            g=np.random.default_rng(rep); S=subj[idx]; us=np.unique(S); col={s:i for i,s in enumerate(us)}; gal=[]; probe=[]
            for s in us:
                Lv=idx[(S==s)&live[idx]].copy(); g.shuffle(Lv); Lg=[i for i in Lv if ok[i]][:K]; gal.append(Lg); probe+=[i for i in Lv if i not in Lg]
            probe=np.array(probe); att=idx[~live[idx]]; T=l2n(np.stack([F[gg].mean(0) for gg in gal]))
            Sp=F[probe]@T.T; c=np.array([col[s] for s in subj[probe]]); gen=Sp[np.arange(len(probe)),c]
            m=np.ones_like(Sp,bool); m[np.arange(len(probe)),c]=False; ca=np.array([col[s] for s in subj[att]]); Sa=(F[att]@T.T)[np.arange(len(att)),ca]
            return dict(Sp=Sp,c=c,gen=gen,imp=Sp[m][np.repeat(ok[probe],Sp.shape[1]-1)],att=Sa,probe=probe,attidx=att)
        d=fe(dv); t=fe(te); th=np.quantile(d['imp'],1-1e-3); pk=ok[t['probe']]
        r.append((np.mean((t['Sp'].argmax(1)==t['c'])&pk)*100, 100-np.mean((t['gen']>=th)&acc[t['probe']])*100, np.mean((t['att']>=th)&acc[t['attidx']])*100))
    r=np.mean(r,0); return dict(rank1=r[0],FRR=r[1],IAPMR=r[2],EER=pe,ACER=(ap+bp)/2,fail_live=100*np.mean(~tok[lt]),fail_att=100*np.mean(~tok[~lt]))
