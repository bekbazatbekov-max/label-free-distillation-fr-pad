from lib import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.metrics import roc_curve
plt.rcParams.update({'font.size':8,'font.family':'serif','pdf.fonttype':42})
OUT='figures/'
# ---- Fig 2: unlabelled faces, 3 seeds, same schedule
x=[0,47,145]; r1=np.array([[84.16,83.67,84.31],[88.68,89.21,88.64],[89.37,89.64,89.42]]); fr=np.array([[23.84,24.57,24.84],[17.25,15.98,15.65],[15.08,15.66,14.85]])
fig,ax=plt.subplots(1,2,figsize=(3.4,1.75))
for a,v,lab,ref,refl,fo in [(ax[0],r1,'Rank-1 (%)',95.74,'SFace teacher',91.92),(ax[1],fr,'FRR at 0.1% FMR (%)',6.35,'SFace teacher',11.33)]:
    a.errorbar(x,v.mean(1),yerr=v.std(1,ddof=1),fmt='o-',color='k',ms=3,lw=1,capsize=2,label='single network')
    a.plot([145],[fo],'s',color='0.35',ms=4,mfc='white',label='FR-only student')
    a.axhline(ref,ls=':',color='0.4',lw=0.8); a.set_xticks([0,47,145]); a.set_xlim(-8,155); a.set_xlabel('Unlabelled faces (k)',fontsize=7); a.set_ylabel(lab)
ax[0].text(150,95.74,'SFace',ha='right',va='bottom',fontsize=6.5,color='0.3'); ax[1].text(-5,6.35,'SFace',ha='left',va='bottom',fontsize=6.5,color='0.3')
ax[0].set_ylim(82,97); ax[1].set_ylim(4,27); ax[0].legend(fontsize=5.5,frameon=False,loc='lower right')
fig.tight_layout(pad=0.3); fig.savefig(OUT+'Fig2.pdf'); fig.savefig('/tmp/fig2.png',dpi=200)
# ---- Fig 3: DET curves (seed 0)
F='features/'   # feature/logit files exported by the notebooks (see README)
SF=sface(); R18=load_logit([F+'pad_r18_s0.npz']); MV2=load_logit([F+'pad_mnv2_s0.npz'])
FRO=load_feat([F+'feat_fro_s0_00.npz',F+'feat_fro_s0_01.npz']); ST=load_feat([F+'feat_kd3s0_00.npz',F+'feat_kd3s0_01.npz'])
def det(ax,s,l,lab,st):
    f,t,_=roc_curve(l,s); fn=1-t; m=(f>0)&(fn>0)
    ax.plot(norm.ppf(f[m]),norm.ppf(fn[m]),st,lw=1,label=lab)
ticks=[0.001,0.01,0.05,0.2,0.5]; tl=['0.1','1','5','20','50']
fig,ax=plt.subplots(1,2,figsize=(3.4,1.9))
for P,lab,st in [(R18,'ResNet-18 PAD','k-'),(MV2,'MobileNetV2 PAD','k--'),(ST[1],'single network','-')]:
    s=P[te]; det(ax[0],s,lt,lab,st if st!='-' else '0.55')
for F,lab,st in [(SF,'SFace','k-'),(FRO[0],'distilled FR','k--'),(ST[0],'single network','0.55')]:
    t=fr_eval(F,te,5,0); s=np.r_[t['gen'],t['imp']]; l=np.r_[np.ones(len(t['gen'])),np.zeros(len(t['imp']))]; det(ax[1],s,l,lab,st)
for a,tt,xl,yl in [(ax[0],'PAD','APCER (%)','BPCER (%)'),(ax[1],'Verification','FMR (%)','FNMR (%)')]:
    a.set_xticks(norm.ppf(ticks)); a.set_xticklabels(tl); a.set_yticks(norm.ppf(ticks)); a.set_yticklabels(tl)
    a.set_xlim(norm.ppf(0.0005),norm.ppf(0.5)); a.set_ylim(norm.ppf(0.0005),norm.ppf(0.5)); a.set_xlabel(xl,fontsize=7); a.set_ylabel(yl,fontsize=7); a.set_title(tt,fontsize=7.5); a.grid(lw=0.3,color='0.85'); a.legend(fontsize=5.3,frameon=False,loc='upper right')
fig.tight_layout(pad=0.3); fig.savefig(OUT+'Fig3.pdf'); fig.savefig('/tmp/fig3.png',dpi=200)
